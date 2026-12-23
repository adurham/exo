# pyright: reportPrivateUsage=false
"""adurham fork: an idle runner isn't killed as hung over a request that is long over.

On the live two-Studio lane (21 and 22 December 2026) all 43 kills of the hang watchdog hit a
healthy runner that had been idle for about 70 s. A client had dropped a request, the runner never
said so, and its supervisor kept the request in `in_progress`: work in progress and not a word for
45 s was a hang to the watchdog, but an idle runner has nothing to say.

Two things prevent it now, and either is enough: the runner says that a request was cancelled
(upstream #2580), and the watchdog leaves a runner alone that says it is idle and has acknowledged
everything it was sent.

What a real Runner says goes into a real RunnerSupervisor here. Stand-ins: the engine (there is no
model), the process, what the watchdog asks the system about it, and the clock."""

import subprocess
from collections.abc import Callable, Generator, Iterable, Sequence
from types import SimpleNamespace
from typing import BinaryIO, cast, final
from unittest.mock import MagicMock

import anyio
import pytest

from exo.shared.models.model_cards import ModelId
from exo.shared.request_errors import MODEL_FAILED
from exo.shared.types.chunks import Chunk, ErrorChunk
from exo.shared.types.common import CommandId, NodeId
from exo.shared.types.events import (
    Event,
    RunnerEvent,
    RunnerStatusUpdated,
    TaskAcknowledged,
    TaskStatusUpdated,
)
from exo.shared.types.tasks import (
    GenerationTask,
    LoadModel,
    Shutdown,
    StartWarmup,
    Task,
    TaskId,
    TaskStatus,
    TextGeneration,
)
from exo.shared.types.text_generation import TextGenerationTaskParams
from exo.shared.types.worker.instances import BoundInstance, InstanceId
from exo.shared.types.worker.runner_response import (
    CancelledResponse,
    FinishedResponse,
    ModelLoadingResponse,
)
from exo.shared.types.worker.runners import RunnerId, RunnerReady, RunnerRunning
from exo.utils.async_process import AsyncProcess
from exo.utils.channels import MpReceiver, MpSender, Sender, channel, mp_channel
from exo.worker.disaggregated.server import PrefillRequest
from exo.worker.engines.base import Builder, Engine
from exo.worker.runner import supervisor as supervisor_module
from exo.worker.runner.bootstrap import RunnerTerminationError
from exo.worker.runner.runner import Runner
from exo.worker.runner.supervisor import RunnerStdioHandler, RunnerSupervisor
from exo.worker.tests.unittests.conftest import (
    get_mlx_ring_instance,
    get_pipeline_shard_metadata,
)

MODEL = ModelId("test-model")
NODE = NodeId("node")
RUNNER = RunnerId("runner")
INSTANCE = InstanceId("instance")
BOUND = BoundInstance(
    instance=get_mlx_ring_instance(
        instance_id=INSTANCE,
        model_id=MODEL,
        node_to_runner={NODE: RUNNER},
        runner_to_shard={RUNNER: get_pipeline_shard_metadata(MODEL, device_rank=0)},
    ),
    bound_runner_id=RUNNER,
    bound_node_id=NODE,
)
REQUEST = TextGeneration(
    task_id=TaskId("request"),
    instance_id=INSTANCE,
    command_id=CommandId("command"),
    task_params=TextGenerationTaskParams(model=MODEL, input=[]),
)
# What the runner is given
TASKS: Sequence[Task] = (
    LoadModel(instance_id=INSTANCE),
    StartWarmup(instance_id=INSTANCE),
    REQUEST,
)


@final
class OneAnswerEngine(Engine):
    """Ends every request at once, the way it is told to: cancelled or finished"""

    def __init__(self, answer: CancelledResponse | FinishedResponse) -> None:
        self._cancelled_tasks: set[TaskId] = set()
        self._submitted: list[TaskId] = []
        self._answer = answer

    def warmup(self) -> None: ...

    def submit(self, task: GenerationTask) -> None:
        self._submitted.append(task.task_id)

    def step(
        self,
    ) -> Iterable[tuple[TaskId, Chunk | CancelledResponse | FinishedResponse]]:
        ended, self._submitted = self._submitted, []
        return [(task_id, self._answer) for task_id in ended]

    def close(self) -> None: ...

    def serve_prefill(self, request: PrefillRequest, wfile: BinaryIO) -> None:
        raise NotImplementedError


@final
class OneAnswerBuilder(Builder):
    def __init__(self, answer: CancelledResponse | FinishedResponse) -> None:
        self._answer = answer

    def connect(self, bound_instance: BoundInstance) -> None: ...

    def load(self, bound_instance: BoundInstance) -> Generator[ModelLoadingResponse]:
        yield from ()

    def build(self) -> Engine:
        return OneAnswerEngine(self._answer)

    def close(self) -> None: ...


def says_ready(event: RunnerEvent) -> bool:
    return isinstance(event, RunnerStatusUpdated) and isinstance(
        event.runner_status, RunnerReady
    )


def ends_the_request(event: RunnerEvent) -> bool:
    return (
        isinstance(event, TaskStatusUpdated)
        and event.task_id == REQUEST.task_id
        and event.task_status != TaskStatus.Running
    )


def what_a_runner_says(
    answer: CancelledResponse | FinishedResponse,
) -> list[RunnerEvent]:
    """All a real Runner says from being given its model until it is idle after the request"""
    task_sender, task_receiver = mp_channel[Task]()
    said: list[RunnerEvent] = []
    until_idle: list[RunnerEvent] = []

    def hear(event: RunnerEvent) -> None:
        said.append(event)
        # It is ready once it has warmed up, and again after the request
        if says_ready(event) and len([e for e in said if says_ready(e)]) == 2:
            until_idle.extend(said)
            task_sender.send(Shutdown(instance_id=INSTANCE, runner_id=RUNNER))

    for task in TASKS:
        task_sender.send(task)
    events = cast(MpSender[RunnerEvent], MagicMock(spec=MpSender, send=hear))
    Runner(BOUND, OneAnswerBuilder(answer), events, task_receiver).main()
    assert until_idle, "the runner never went idle after the request"
    return until_idle


@final
class LiveProcess:
    """A runner's process: it is alive, and prints nothing"""

    pid = 9999999  # No process of ours, should a kill get past the stand-in for it
    exitcode = None

    def __init__(self) -> None:
        _, self.stdout = channel[bytes]()
        _, self.stderr = channel[bytes]()

    def is_alive(self) -> bool:
        return True


async def supervisor_told(
    said: Sequence[RunnerEvent], output: Sender[Chunk] | None = None
) -> RunnerSupervisor:
    """A real supervisor that gave its runner TASKS, and has heard all of this from it since"""
    from_runner, heard = channel[RunnerEvent]()
    event_sender, _ = channel[Event]()
    task_sender, _ = mp_channel[Task]()
    cancel_sender, _ = mp_channel[TaskId]()
    process = cast(AsyncProcess, cast(object, LiveProcess()))
    supervisor = RunnerSupervisor(
        shard_metadata=BOUND.bound_shard,
        bound_instance=BOUND,
        runner_process=process,
        _runner_stdio_handler=await RunnerStdioHandler.create(
            stdout_rx=process.stdout, stderr_rx=process.stderr
        ),
        _ev_recv=cast(
            MpReceiver[RunnerEvent | RunnerTerminationError], cast(object, heard)
        ),
        _task_sender=task_sender,
        _event_sender=event_sender,
        _cancel_sender=cancel_sender,
    )
    for task in TASKS:
        await supervisor.start_task(task, output)
    for event in said:
        from_runner.send_nowait(event)
    from_runner.close()
    await supervisor._forward_events()
    return supervisor


async def killed_after(
    supervisor: RunnerSupervisor, monkeypatch: pytest.MonkeyPatch
) -> float | None:
    """How many seconds into a silence of 15 minutes the watchdog kills the runner, if it does"""
    clock = SimpleNamespace(now=0.0)
    kills: list[float] = []

    def always(answer: object) -> Callable[..., object]:
        def stand_in(*_args: object, **_kwargs: object) -> object:
            return answer

        return stand_in

    def kill(_pid: int, _signal: int) -> None:
        kills.append(cast(float, clock.now))

    monkeypatch.setattr(
        supervisor_module,
        "time",
        SimpleNamespace(monotonic=lambda: cast(float, clock.now)),
    )
    monkeypatch.setattr(supervisor_module.os, "kill", kill)
    monkeypatch.setattr(
        supervisor_module.subprocess,
        "run",
        always(subprocess.CompletedProcess(args=(), returncode=0, stdout=b"")),
    )
    # As the live lane logged at every kill: flat footprint, no CPU, stack_class=gpu
    for question, answer in (
        ("_sample_physical_footprint_gb", 62.7),
        ("_sample_stack_class", "gpu"),
        ("_read_ps_cputime_seconds", 100.0),
        ("_host_memsize_bytes", 128 * 1024**3),
        ("_process_is_stopped_or_traced", False),
    ):
        monkeypatch.setattr(supervisor_module, question, always(answer))
    supervisor._last_event_monotonic = 0.0
    for tick in range(5, 901, 5):  # As often as _watch_runner looks
        clock.now = float(tick)
        await supervisor._check_hang()
        if kills:
            return kills[0]
    return None


async def test_an_idle_runner_survives_after_a_normal_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supervisor = await supervisor_told(what_a_runner_says(FinishedResponse()))

    assert not supervisor.in_progress
    assert await killed_after(supervisor, monkeypatch) is None


async def test_an_idle_runner_survives_after_a_client_cancelled_a_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 43 kills on the live lane were this"""
    supervisor = await supervisor_told(what_a_runner_says(CancelledResponse()))

    assert not supervisor.in_progress
    assert await killed_after(supervisor, monkeypatch) is None


async def test_an_idle_runner_survives_after_a_request_failed_in_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The requests a runner drops to reconnect a link (test_task_failed_stream_error)"""
    said = [
        event.model_copy(update={"task_status": TaskStatus.Failed})
        if ends_the_request(event)
        else event
        for event in what_a_runner_says(FinishedResponse())
    ]
    supervisor = await supervisor_told(said)

    assert not supervisor.in_progress
    assert await killed_after(supervisor, monkeypatch) is None


async def test_an_idle_runner_survives_a_request_whose_end_it_never_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whatever the runner forgets to say: that it is idle is enough"""
    said = what_a_runner_says(FinishedResponse())
    supervisor = await supervisor_told([e for e in said if not ends_the_request(e)])

    assert list(supervisor.in_progress) == [REQUEST.task_id]
    assert await killed_after(supervisor, monkeypatch) is None
    assert not supervisor.in_progress
    assert supervisor.has_task(REQUEST.task_id), "or a late copy of it would run"


async def test_a_client_still_waiting_for_such_a_request_is_told(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The kill used to end its stream. Without one, nothing else would, and it would wait for
    good."""
    output, stream = channel[Chunk]()
    said = what_a_runner_says(FinishedResponse())
    supervisor = await supervisor_told(
        [e for e in said if not ends_the_request(e)], output
    )

    assert await killed_after(supervisor, monkeypatch) is None
    with anyio.fail_after(1):
        chunks = [chunk async for chunk in stream]
    assert [c.error_message for c in chunks if isinstance(c, ErrorChunk)] == [
        MODEL_FAILED
    ]


async def test_a_runner_silent_while_generating_is_still_killed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real hang: it took the request up, and nothing came of it"""
    said = what_a_runner_says(FinishedResponse())
    taken_up = next(
        index
        for index, event in enumerate(said)
        if isinstance(event, TaskAcknowledged) and event.task_id == REQUEST.task_id
    )
    supervisor = await supervisor_told(said[: taken_up + 1])

    assert isinstance(supervisor.status, RunnerRunning)
    killed = await killed_after(supervisor, monkeypatch)
    assert killed is not None and 60 <= killed <= 75


async def test_a_runner_that_never_takes_a_request_up_is_still_killed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other real hang: it says it is ready, but it no longer reads its tasks"""
    said = what_a_runner_says(FinishedResponse())
    warmed_up = next(index for index, event in enumerate(said) if says_ready(event))
    supervisor = await supervisor_told(said[: warmed_up + 1])

    assert isinstance(supervisor.status, RunnerReady)
    assert list(supervisor.pending) == [REQUEST.task_id]
    killed = await killed_after(supervisor, monkeypatch)
    assert killed is not None and 60 <= killed <= 75
