# pyright: reportPrivateUsage=false, reportAny=false
"""adurham fork: a request its runner reports as Failed ends, for the client waiting on it, with an
error that says so.

Our runners can fail a request and carry on: when the link between the ranks faults they reconnect
it and drop the requests in flight, so that the model stays loaded (Runner.handle_generation_tasks).
All they say of those requests is TaskStatus.Failed. On two real nodes (2026-08-08) nothing passed
that on, and the client waited for good.

Neither the master nor the API sees that status now: the supervisor of the output node's runner
takes it and ends the request's stream (exo.worker.serving). Upstream's runners never report a
request as Failed, so upstream has no test of this."""

import contextlib
import json
from collections.abc import Callable
from typing import cast
from unittest.mock import MagicMock

import anyio
import httpx
import pytest
from fastapi import FastAPI

from exo.api.main import API
from exo.api.serving_client import ServeStream
from exo.routing.tests.fake_membership import FakeMembership
from exo.shared.request_errors import MODEL_FAILED
from exo.shared.types.chunks import Chunk, ErrorChunk, TokenChunk
from exo.shared.types.common import CommandId, NodeId
from exo.shared.types.events import RunnerEvent, RunnerStatusUpdated, TaskStatusUpdated
from exo.shared.types.tasks import (
    LoadModel,
    Shutdown,
    StartWarmup,
    Task,
    TaskId,
    TaskStatus,
    TextGeneration,
)
from exo.shared.types.text_generation import TextGenerationTaskParams
from exo.shared.types.worker.instances import InstanceId
from exo.shared.types.worker.runners import RunnerId, RunnerReady
from exo.utils.channels import MpSender, mp_channel
from exo.worker.engines.base import Builder, Engine
from exo.worker.runner.runner import Runner
from exo.worker.tests.serving_cluster import MODEL, ServingCluster, serving_cluster
from exo.worker.tests.unittests.conftest import get_bound_mlx_ring_instance

API_NODE = NodeId("api")


def fail(cluster: ServingCluster, task_id: TaskId) -> None:
    """Every rank's runner drops the request, reports it Failed, and carries on"""
    assert cluster.agreement is not None
    cluster.agreement._end(task_id, TaskStatus.Failed)


async def read(
    stream: ServeStream, after_three: Callable[[], None] | None = None
) -> list[Chunk]:
    """The request's chunks, calling `after_three` on the third"""
    received: list[Chunk] = []
    with anyio.fail_after(10):
        async with contextlib.aclosing(stream.chunks()) as chunks:
            async for chunk in chunks:
                received.append(chunk)
                if len(received) == 3 and after_three is not None:
                    after_three()
    return received


def texts(chunks: list[Chunk]) -> list[str]:
    return [chunk.text for chunk in chunks if isinstance(chunk, TokenChunk)]


def errors(chunks: list[Chunk]) -> list[str]:
    return [chunk.error_message for chunk in chunks if isinstance(chunk, ErrorChunk)]


def forgotten(cluster: ServingCluster) -> bool:
    """No rank has a request left, nor a stream for one"""
    return not any(
        rank.supervisor.in_progress or rank.supervisor._outputs
        for rank in cluster.ranks
    )


def carrying_on(cluster: ServingCluster) -> bool:
    return not any(rank.supervisor.stopping for rank in cluster.ranks)


@pytest.mark.parametrize("kind", ["text", "image"])
async def test_a_failed_request_ends_with_one_error_and_is_forgotten(kind: str) -> None:
    async with serving_cluster(2, tokens=1000) as cluster:
        client = cluster.clients[API_NODE]
        task = cluster.task() if kind == "text" else cluster.image_task()
        stream = await client.open(task, cluster.instance)
        chunks = await read(stream, lambda: fail(cluster, task.task_id))

        assert errors(chunks) == [MODEL_FAILED]
        assert isinstance(chunks[-1], ErrorChunk)
        assert chunks[-1].finish_reason == "error"
        assert client.streams() == []
        await cluster.settled(lambda: forgotten(cluster))
        assert carrying_on(cluster)


def api_of(cluster: ServingCluster) -> API:
    api = object.__new__(API)
    api.app = FastAPI()
    api.state = cluster.state
    api.membership = FakeMembership(API_NODE, *cluster.rank_nodes)
    api._serving = cluster.clients[API_NODE]
    api._trace_ranks = {}
    api._setup_exception_handlers()
    api.app.post("/v1/chat/completions", response_model=None)(api.chat_completions)
    api.app.post("/v1/images/generations", response_model=None)(api.image_generations)
    return api


@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "whole"])
@pytest.mark.parametrize(
    ("path", "body", "code"),
    [
        (
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
            "model_failed",
        ),
        # Image replies carry no codes of exo's
        ("/v1/images/generations", {"prompt": "a cat", "partial_images": 1}, 500),
    ],
    ids=["text", "image"],
)
async def test_the_client_of_a_failed_request_is_told(
    path: str, body: dict[str, object], code: str | int, stream: bool
) -> None:
    async with serving_cluster(2, tokens=1000) as cluster:

        async def fail_it() -> None:
            await cluster.settled(lambda: all(cluster.in_progress().values()))
            fail(cluster, cluster.in_progress()[cluster.rank_nodes[0]][0])

        cluster.start_soon(fail_it)
        api = httpx.ASGITransport(app=api_of(cluster).app)
        with anyio.fail_after(10):
            async with httpx.AsyncClient(transport=api, base_url="http://exo") as http:
                reply = await http.post(
                    path, json={"model": MODEL, "stream": stream, **body}
                )

    answer = reply.text
    if stream:
        events = [line for line in answer.splitlines() if line.startswith("data: ")]
        assert events[-1] == "data: [DONE]"
        answer = events[-2].removeprefix("data: ")
    assert reply.status_code == (200 if stream else 500)
    error = cast(dict[str, dict[str, object]], json.loads(answer))["error"]
    assert (error["message"], error["code"]) == (MODEL_FAILED, code)


async def test_a_failed_request_leaves_the_others_alone() -> None:
    async with serving_cluster(2, tokens=50) as cluster:
        client = cluster.clients[API_NODE]
        failing = cluster.task("one")
        failing_stream = await client.open(failing, cluster.instance)
        other_stream = await client.open(cluster.task("two"), cluster.instance)
        failed: list[Chunk] = []

        async def read_failing() -> None:
            failed.extend(
                await read(failing_stream, lambda: fail(cluster, failing.task_id))
            )

        cluster.start_soon(read_failing)
        others = await read(other_stream)

        await cluster.settled(lambda: errors(failed) == [MODEL_FAILED])
        assert texts(others) == [f"t{index} " for index in range(50)]
        assert errors(others) == []


@pytest.mark.parametrize("noticed", [True, False])
async def test_a_request_that_fails_once_its_client_has_left_harms_nothing(
    noticed: bool,
) -> None:
    """A request runs on after its client left, until every rank has its cancellation. The
    supervisor finds the stream closed when it next has a chunk for it (`noticed`), or not until
    it reports the failure. It must not take that for the end of the runner's own events: it would
    stop a runner that is fine, and the model would be loaded again."""
    # A request whose prompt is still being read has no chunks
    interval = 0.01 if noticed else 60
    async with serving_cluster(2, tokens=1000, token_interval=interval) as cluster:
        client = cluster.clients[API_NODE]
        output, peer = cluster.ranks
        task = cluster.task()
        stream = await client.open(task, cluster.instance)
        cluster.freeze(peer.node_id)  # The cancellation doesn't reach it
        stream.cancel()
        await cluster.settled(
            lambda: (
                not cluster.hosts[output.node_id].open_requests()
                and bool(output.supervisor._outputs) is not noticed
            )
        )
        assert task.task_id in output.supervisor.in_progress

        fail(cluster, task.task_id)
        await cluster.settled(lambda: forgotten(cluster))
        cluster.wake(peer.node_id)

        assert carrying_on(cluster)
        assert cluster.agreement is not None
        cluster.agreement.token_interval = 0
        after = await client.open(cluster.task("next"), cluster.instance)
        assert len(texts(await read(after))) == 1000


async def test_the_failure_of_a_request_the_supervisor_doesnt_have_harms_nothing() -> (
    None
):
    async with serving_cluster(2, tokens=20) as cluster:
        stream = await cluster.clients[API_NODE].open(cluster.task(), cluster.instance)
        chunks = await read(stream, lambda: fail(cluster, TaskId("not one of its own")))

        assert texts(chunks) == [f"t{index} " for index in range(20)]
        assert errors(chunks) == []
        assert carrying_on(cluster)


def test_a_runner_reports_what_it_drops_to_reconnect_a_link_as_failed() -> None:
    """Where the failures above come from: two requests are in flight as the link faults"""
    instance_id, runner_id = InstanceId(), RunnerId()
    requests = [
        TextGeneration(
            command_id=CommandId(),
            instance_id=instance_id,
            task_params=TextGenerationTaskParams(model=MODEL, input=[]),
        )
        for _ in range(2)
    ]
    engine = MagicMock(spec=Engine, group=MagicMock())
    engine.idle_tick_seconds.return_value = None
    task_sender, task_receiver = mp_channel[Task]()

    def step() -> list[object]:
        if engine.submit.call_count < len(requests):
            return []
        raise RuntimeError("[jaccl] all_reduce STALLED")

    def reset() -> list[TextGeneration]:
        # Not before: a runner that is told to stop doesn't reconnect (test_runner_link_fault)
        task_sender.send(Shutdown(instance_id=instance_id, runner_id=runner_id))
        return requests

    engine.step.side_effect = step
    engine.reset_after_reconnect = MagicMock(side_effect=reset)
    builder = MagicMock(spec=Builder)
    builder.load.return_value = []
    builder.build.return_value = engine
    events = MagicMock(spec=MpSender)
    for task in (
        LoadModel(instance_id=instance_id),
        StartWarmup(instance_id=instance_id),
        *requests,
    ):
        task_sender.send(task)

    Runner(
        get_bound_mlx_ring_instance(instance_id, MODEL, runner_id, NodeId()),
        builder,
        events,
        task_receiver,
    ).main()

    said = [cast(RunnerEvent, call.args[0]) for call in events.send.call_args_list]
    failed = [
        index
        for index, event in enumerate(said)
        if isinstance(event, TaskStatusUpdated)
        and event.task_status == TaskStatus.Failed
    ]
    assert [cast(TaskStatusUpdated, said[index]).task_id for index in failed] == [
        request.task_id for request in requests
    ]
    engine.group.reconnect.assert_called_once()
    # ...and it is ready for the next request
    after = said[failed[-1] + 1]
    assert isinstance(after, RunnerStatusUpdated)
    assert isinstance(after.runner_status, RunnerReady)
