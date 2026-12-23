# pyright: reportPrivateUsage=false
"""adurham fork: requests that arrive together are spread evenly over their model's instances.

The master's routing once sent a whole burst to one instance: it chose for the next request
before it had counted the last (cb1b563b). Requests no longer go through the master; the API node
chooses, and counts its own. It matters more in our fork than upstream, which breaks ties at
random: ours go to the first instance in the state's order (candidate_instances), so a request
counted any later than the moment its instance is chosen would send a burst to one Studio.
"""

import contextlib
from collections import Counter
from collections.abc import AsyncIterator
from typing import Any

import anyio

from exo.api.main import API
from exo.api.serving_client import ServeStream, ServingClient
from exo.routing.tests.fake_membership import FakeMembership
from exo.shared.models.model_cards import ModelId
from exo.shared.types.common import CommandId, NodeId
from exo.shared.types.profiling import NetworkInterfaceInfo, NodeNetworkInfo
from exo.shared.types.serving import Accepted, ServeFrame, ServeRequest
from exo.shared.types.state import State
from exo.shared.types.text_generation import (
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
)
from exo.shared.types.worker.instances import Instance, InstanceId
from exo.shared.types.worker.runners import RunnerId, RunnerReady
from exo.worker.tests.unittests.conftest import (
    get_mlx_ring_instance,
    get_pipeline_shard_metadata,
)

ME = NodeId("api-node")
NODES = [NodeId(f"node{index}") for index in range(4)]


def instance_on(node: NodeId, model: ModelId) -> Instance:
    """A one-node instance of the model"""
    runner = RunnerId()
    return get_mlx_ring_instance(
        instance_id=InstanceId(),
        model_id=model,
        node_to_runner={node: runner},
        runner_to_shard={runner: get_pipeline_shard_metadata(model, device_rank=0)},
    )


def state_of(*instances: Instance) -> State:
    """All of them ready, on nodes this one has an address of"""
    return State(
        instances={instance.instance_id: instance for instance in instances},
        runners={
            runner: RunnerReady()
            for instance in instances
            for runner in instance.shard_assignments.runner_to_shard
        },
        node_network={
            node: NodeNetworkInfo(
                interfaces=[
                    NetworkInterfaceInfo(name="en0", ip_address=f"192.0.2.{index + 1}")
                ]
            )
            for index, node in enumerate(NODES)
        },
    )


async def sent_by_a_burst(state: State, models: list[ModelId]) -> list[ServeRequest]:
    """What goes out when a request for each of these models arrives at the same time, and none
    of them is answered"""
    sent: list[ServeRequest] = []

    @contextlib.asynccontextmanager
    async def unanswered(
        request: ServeRequest,
    ) -> AsyncIterator[AsyncIterator[ServeFrame | None]]:
        sent.append(request)

        async def frames() -> AsyncIterator[ServeFrame | None]:
            await anyio.sleep_forever()
            yield None

        yield frames()

    api = object.__new__(API)
    api.state = state
    view = FakeMembership(ME, *NODES)
    api.membership = view
    api._serving = ServingClient(
        ME,
        api_port=52415,
        host=None,
        state=lambda: state,
        reachability=view,
        frames_from=unanswered,
    )
    async with anyio.create_task_group() as tg:
        tg.start_soon(api._serving.run)
        await anyio.sleep(0.05)  # the client's task group is up
        for model in models:
            params = TextGenerationTaskParams(
                model=model,
                input=[InputMessage(role="user", content=InputMessageContent("hi"))],
            )
            tg.start_soon(api._try_instances, params, CommandId())
        with anyio.fail_after(5):
            while len(sent) < len(models):
                await anyio.sleep(0.01)
        tg.cancel_scope.cancel()
    return sent


def a_turn(model: ModelId, chat: str, turns: int, size: int = 30_000) -> Any:
    """The request of a chat that has gone on for this many turns"""
    messages = [InputMessage(role="system", content=InputMessageContent("s" * size))]
    for turn in range(turns):
        role = "assistant" if turn % 2 else "user"
        text = InputMessageContent(f"{chat}, message {turn}")
        messages.append(InputMessage(role=role, content=text))
    return TextGenerationTaskParams(model=model, input=messages)


@contextlib.asynccontextmanager
async def an_api(state: State) -> AsyncIterator[API]:
    """The API of a node that reaches all others. Every request is accepted at once, and then
    in flight until its stream is closed"""

    @contextlib.asynccontextmanager
    async def accepted(
        _request: ServeRequest,
    ) -> AsyncIterator[AsyncIterator[ServeFrame | None]]:
        async def frames() -> AsyncIterator[ServeFrame | None]:
            yield Accepted()
            await anyio.sleep_forever()

        yield frames()

    api = object.__new__(API)
    api.state = state
    api.membership = FakeMembership(ME, *NODES)
    api._serving = ServingClient(
        ME,
        api_port=52415,
        host=None,
        state=lambda: state,
        reachability=api.membership,
        frames_from=accepted,
    )
    async with anyio.create_task_group() as tg:
        tg.start_soon(api._serving.run)
        await anyio.sleep(0.05)  # the client's task group is up
        yield api
        tg.cancel_scope.cancel()


async def ask(api: API, params: TextGenerationTaskParams) -> ServeStream:
    with anyio.fail_after(5):
        stream = await api._try_instances(params, CommandId())
    assert isinstance(stream, ServeStream)
    return stream


async def end(api: API, stream: ServeStream) -> None:
    stream.close()
    with anyio.fail_after(5):
        while stream.command_id in api._serving.streams():
            await anyio.sleep(0.01)


async def test_a_chat_stays_where_its_prompt_is_cached() -> None:
    """The instance that has it is busier than the other one: the prompt was read again there."""
    model = ModelId("test/chat")
    async with an_api(state_of(*(instance_on(n, model) for n in NODES[:2]))) as api:
        first = await ask(api, a_turn(model, "the chat", 1))
        home = first.task.instance_id
        await end(api, first)

        side = [await ask(api, a_turn(model, f"side {i}", 1)) for i in range(5)]
        busy = [stream for stream in side if stream.task.instance_id == home]
        assert len(busy) == 3  # five new chats: spread evenly

        turn = await ask(api, a_turn(model, "the chat", 3))
        assert turn.task.instance_id == home

        # That one is full now: better to read the prompt again than to wait there
        turn = await ask(api, a_turn(model, "the chat", 5))
        assert turn.task.instance_id != home
        # and from now on it is cached at the other one
        await end(api, turn)
        await end(api, busy[0])
        turn = await ask(api, a_turn(model, "the chat", 7))
        assert turn.task.instance_id != home


async def test_a_long_prompt_is_sent_away_only_from_a_very_busy_instance() -> None:
    model = ModelId("test/chat")
    async with an_api(state_of(*(instance_on(n, model) for n in NODES[:2]))) as api:
        turn = await ask(api, a_turn(model, "long", 1, size=600_000))
        for turns in range(3, 15, 2):  # none of them ends
            turn = await ask(api, a_turn(model, "long", turns, size=600_000))
            assert api._serving.in_flight() == {turn.task.instance_id: (turns + 1) // 2}
        other = await ask(api, a_turn(model, "long", 15, size=600_000))
        assert other.task.instance_id != turn.task.instance_id


async def test_a_short_prompt_goes_to_the_least_busy_instance() -> None:
    """A health check has to reach every instance"""
    model = ModelId("test/chat")
    async with an_api(state_of(*(instance_on(n, model) for n in NODES[:2]))) as api:
        check = a_turn(model, "check", 1, size=100)
        first, second = await ask(api, check), await ask(api, check)
        assert first.task.instance_id != second.task.instance_id


async def test_requests_that_arrive_together_are_spread_evenly() -> None:
    model = ModelId("test/burst")
    state = state_of(*(instance_on(node, model) for node in NODES))

    sent = await sent_by_a_burst(state, [model] * 12)

    assert Counter(request.target for request in sent) == dict.fromkeys(NODES, 3)


async def test_a_burst_for_two_models_stays_on_each_models_instances() -> None:
    a, b = ModelId("test/a"), ModelId("test/b")
    state = state_of(
        instance_on(NODES[0], a),
        instance_on(NODES[1], a),
        instance_on(NODES[2], b),
        instance_on(NODES[3], b),
    )

    sent = await sent_by_a_burst(state, [a, b] * 6)

    assert Counter(
        (request.task.task_params.model, request.target) for request in sent
    ) == {(a, NODES[0]): 3, (a, NODES[1]): 3, (b, NODES[2]): 3, (b, NODES[3]): 3}
