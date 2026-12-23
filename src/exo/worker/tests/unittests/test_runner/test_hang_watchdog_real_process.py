"""The hang watchdog with a real runner process, the real clock and a real SIGKILL.

The supervisor starts a child process in which the real ``Runner`` runs an engine that does what each
request's text says: be cancelled, finish, or hang. Only the timeouts are shorter, and the readings
of the child's memory and stack are fixed (their tools exist only on a Mac)."""

import multiprocessing as mp
import signal
import time
from collections.abc import AsyncIterator, Callable, Generator, Iterable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import BinaryIO, cast

import anyio
import pytest

from exo.shared.models.model_cards import ModelId
from exo.shared.types.common import CommandId, NodeId
from exo.shared.types.events import (
    ChunkGenerated,
    Event,
    RunnerStatusUpdated,
    TaskStatusUpdated,
)
from exo.shared.types.tasks import (
    GenerationTask,
    LoadModel,
    StartWarmup,
    Task,
    TaskId,
    TaskStatus,
    TextGeneration,
)
from exo.shared.types.text_generation import (
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
)
from exo.shared.types.worker.instances import BoundInstance, InstanceId
from exo.shared.types.worker.runner_response import (
    CancelledResponse,
    FinishedResponse,
    ModelLoadingResponse,
)
from exo.shared.types.worker.runners import (
    RunnerFailed,
    RunnerId,
    RunnerReady,
    RunnerRunning,
)
from exo.utils.async_process import AsyncProcess
from exo.utils.channels import MpReceiver, MpSender, Receiver, channel
from exo.worker.disaggregated.server import PrefillRequest
from exo.worker.engines.base import Builder, Engine
from exo.worker.runner import supervisor as supervisor_module
from exo.worker.runner.runner import Runner
from exo.worker.runner.supervisor import RunnerSupervisor
from exo.worker.tests.unittests.conftest import (
    get_mlx_ring_instance,
    get_pipeline_shard_metadata,
)

MODEL = ModelId("test-model")
NODE = NodeId("node")
RUNNER = RunnerId("runner")
INSTANCE = InstanceId("instance")
HANG_TIMEOUT = 1.0  # until the watchdog looks at the runner...
PROBE_INTERVAL = 1.0  # ...and from there until it kills it
# Watched for this long, a runner that is going to be killed has been
QUIET_TIME = 2 * (HANG_TIMEOUT + PROBE_INTERVAL)


def bound() -> BoundInstance:
    return BoundInstance(
        instance=get_mlx_ring_instance(
            instance_id=INSTANCE,
            model_id=MODEL,
            node_to_runner={NODE: RUNNER},
            runner_to_shard={RUNNER: get_pipeline_shard_metadata(MODEL, device_rank=0)},
        ),
        bound_runner_id=RUNNER,
        bound_node_id=NODE,
    )


def a_request(text: str) -> TextGeneration:
    return TextGeneration(
        instance_id=INSTANCE,
        command_id=CommandId(),
        task_params=TextGenerationTaskParams(
            model=MODEL,
            input=[InputMessage(role="user", content=InputMessageContent(text))],
        ),
    )


# --- in the child process


class ObedientEngine(Engine):
    def __init__(self) -> None:
        self._cancelled_tasks: set[TaskId] = set()
        self._submitted: list[GenerationTask] = []

    def warmup(self) -> None: ...

    def submit(self, task: GenerationTask) -> None:
        self._submitted.append(task)

    def step(self) -> Iterable[tuple[TaskId, CancelledResponse | FinishedResponse]]:
        task = self._submitted.pop()
        assert isinstance(task, TextGeneration)
        match str(task.task_params.input[0].content):
            case "be cancelled":
                yield task.task_id, CancelledResponse()
            case "hang":
                time.sleep(600)
            case _:
                yield task.task_id, FinishedResponse()

    def close(self) -> None: ...

    def serve_prefill(self, request: PrefillRequest, wfile: BinaryIO) -> None:
        raise NotImplementedError


class ObedientBuilder(Builder):
    def connect(self, bound_instance: BoundInstance) -> None: ...

    def load(self, bound_instance: BoundInstance) -> Generator[ModelLoadingResponse]:
        yield from ()

    def build(self) -> Engine:
        return ObedientEngine()

    def close(self) -> None: ...


def obedient_runner(
    bound_instance: BoundInstance,
    event_sender: MpSender[Event],
    task_receiver: MpReceiver[Task],
) -> None:
    Runner(bound_instance, ObedientBuilder(), event_sender, task_receiver).main()
    event_sender.close()
    event_sender.join()


class SaysNothingOfAnEnd:
    """In the place of the runner's event sender: whatever ends a request is not sent on."""

    def __init__(self, event_sender: MpSender[Event]) -> None:
        self._event_sender = event_sender

    def send(self, event: Event) -> None:
        if (
            not isinstance(event, TaskStatusUpdated)
            or event.task_status != TaskStatus.Cancelled
        ):
            self._event_sender.send(event)


def forgetful_runner(
    bound_instance: BoundInstance,
    event_sender: MpSender[Event],
    task_receiver: MpReceiver[Task],
) -> None:
    """Goes idle after a cancelled request without saying that it ended."""
    says_too_little = cast(
        MpSender[Event], cast(object, SaysNothingOfAnEnd(event_sender))
    )
    Runner(bound_instance, ObedientBuilder(), says_too_little, task_receiver).main()
    event_sender.close()
    event_sender.join()


def deaf_runner(
    bound_instance: BoundInstance,
    event_sender: MpSender[Event],
    task_receiver: MpReceiver[Task],
) -> None:
    """Says it is ready, and never looks at what it is sent."""
    event_sender.send(
        RunnerStatusUpdated(
            runner_id=bound_instance.bound_runner_id, runner_status=RunnerReady()
        )
    )
    time.sleep(600)


RunnerMain = Callable[[BoundInstance, MpSender[Event], MpReceiver[Task]], None]


# --- in the test


@pytest.fixture(autouse=True)
def quick_watchdog(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(supervisor_module, "HANG_TIMEOUT_SECONDS", HANG_TIMEOUT)
    monkeypatch.setattr(
        supervisor_module, "HANG_PROBE_INTERVAL_SECONDS", PROBE_INTERVAL
    )
    monkeypatch.setattr(supervisor_module, "RUNNER_WATCH_INTERVAL", 0.1)

    def flat_footprint(_pid: int, _seconds: int = 1) -> float:
        return 62.7

    def in_the_gpu(_pid: int, _seconds: int = 2) -> str:
        return "gpu"

    monkeypatch.setattr(
        supervisor_module, "_sample_physical_footprint_gb", flat_footprint
    )
    monkeypatch.setattr(supervisor_module, "_sample_stack_class", in_the_gpu)

    # As exo starts its runners
    before = mp.get_start_method(allow_none=True)
    mp.set_start_method("spawn", force=True)
    yield
    mp.set_start_method(before, force=True)


@dataclass
class Running:
    supervisor: RunnerSupervisor
    to_cluster: Receiver[Event]

    async def until(self, *statuses: type) -> None:
        with anyio.fail_after(30):
            while not isinstance(self.supervisor.status, statuses):
                await anyio.sleep(0.02)

    async def serve(self, text: str) -> TextGeneration:
        """Have the runner pick up a request and go idle again."""
        request = a_request(text)
        await self.supervisor.start_task(request)
        with anyio.fail_after(30):
            while request.task_id in self.supervisor.pending:
                await anyio.sleep(0.02)
        await self.until(RunnerReady)
        return request

    async def reported_lost(self) -> list[CommandId]:
        """The requests whose clients were told of a failure, once the supervisor has stopped."""
        with anyio.fail_after(30):
            return [
                event.command_id
                async for event in self.to_cluster
                if isinstance(event, ChunkGenerated)
            ]


@asynccontextmanager
async def a_running(
    runner: RunnerMain, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Running]:
    def process(
        *, target: object, args: tuple[object, ...], daemon: bool
    ) -> AsyncProcess:
        """The supervisor's own process, except for what runs in it"""
        bound_instance, event_sender, task_receiver, *_ = args
        return AsyncProcess(
            target=runner,
            args=(bound_instance, event_sender, task_receiver),
            daemon=daemon,
        )

    monkeypatch.setattr(supervisor_module, "AsyncProcess", process)
    event_sender, to_cluster = channel[Event]()
    supervisor = await RunnerSupervisor.create(
        bound_instance=bound(), event_sender=event_sender
    )
    async with anyio.create_task_group() as tg:
        tg.start_soon(supervisor.run)
        yield Running(supervisor, to_cluster)
        supervisor.shutdown()


async def brought_up(running: Running) -> None:
    with anyio.fail_after(60):
        while not running.supervisor.runner_process.is_alive():
            await anyio.sleep(0.02)
        await running.supervisor.start_task(LoadModel(instance_id=INSTANCE))
        await running.supervisor.start_task(StartWarmup(instance_id=INSTANCE))
    await running.until(RunnerReady)


async def test_an_idle_runner_outlives_the_watchdog_after_a_dropped_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with a_running(obedient_runner, monkeypatch) as running:
        await brought_up(running)
        process = running.supervisor.runner_process
        pid = process.pid
        for _ in range(2):
            await running.serve("be cancelled")
        await anyio.sleep(QUIET_TIME)
        assert process.is_alive(), f"killed: exit code {process.exitcode}"
        assert not running.supervisor.in_progress
        # And it still works
        await running.serve("finish")
        assert process.is_alive()
        assert process.pid == pid


async def test_a_client_still_waiting_for_a_forgotten_request_is_told(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The runner lives on, so it is not the kill any more that ends the client's stream."""
    async with a_running(forgetful_runner, monkeypatch) as running:
        await brought_up(running)
        process = running.supervisor.runner_process
        forgotten = await running.serve("be cancelled")
        assert forgotten.task_id in running.supervisor.in_progress
        await anyio.sleep(QUIET_TIME)
        assert process.is_alive(), f"killed: exit code {process.exitcode}"
        assert not running.supervisor.in_progress
        running.supervisor.shutdown()
        assert await running.reported_lost() == [forgotten.command_id]


async def test_a_generation_that_goes_silent_is_killed_after_a_dropped_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with a_running(obedient_runner, monkeypatch) as running:
        await brought_up(running)
        await running.serve("be cancelled")
        silent = a_request("hang")
        await running.supervisor.start_task(silent)
        await running.until(RunnerRunning)
        await running.until(RunnerFailed)
        assert running.supervisor.runner_process.exitcode == -signal.SIGKILL
        # And not the dropped one, whose client is long gone
        assert await running.reported_lost() == [silent.command_id]


async def test_a_runner_that_never_acknowledges_a_request_is_killed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with a_running(deaf_runner, monkeypatch) as running:
        await running.until(RunnerReady)
        await anyio.sleep(QUIET_TIME)
        assert running.supervisor.runner_process.is_alive(), "killed while idle"
        ignored = a_request("finish")
        await running.supervisor.start_task(ignored)
        await running.until(RunnerFailed)
        assert running.supervisor.runner_process.exitcode == -signal.SIGKILL
        assert await running.reported_lost() == [ignored.command_id]
