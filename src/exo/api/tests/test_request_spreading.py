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

import anyio

from exo.api.main import API
from exo.api.serving_client import ServingClient
from exo.routing.tests.fake_membership import FakeMembership
from exo.shared.models.model_cards import ModelId
from exo.shared.types.common import CommandId, NodeId
from exo.shared.types.profiling import NetworkInterfaceInfo, NodeNetworkInfo
from exo.shared.types.serving import ServeFrame, ServeRequest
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
