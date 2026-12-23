"""The hang watchdog leaves an idle runner alone, also after a client dropped a request.

Seen on a two-node cluster in December 2026: all 43 runners the watchdog killed within 18 hours had
been idle for about 70 s. Their supervisors still held a request in ``in_progress`` that its client
had dropped, because the runner never reported the end of it.

Both sides are the real code: the events come out of a real ``Runner`` and go into a real
``RunnerSupervisor``. Stand-ins: the engine (no model), the process, ``sample``/``ps``/``kill`` and
the clock. test_hang_watchdog_real_process.py has the same with a real process and the real clock.
"""

import asyncio
import contextlib
import subprocess
from collections import deque
from collections.abc import AsyncIterator, Callable, Generator, Iterable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import BinaryIO, cast

import anyio
import pytest

from exo.api.main import API
from exo.api.recent_events import RecentEvents
from exo.shared.models.model_cards import ModelId
from exo.shared.types import commands
from exo.shared.types.chunks import (
    ErrorChunk,
    PrefillProgressChunk,
    TokenChunk,
    ToolCallChunk,
)
from exo.shared.types.commands import ForwarderCommand
from exo.shared.types.common import CommandId, NodeId, SystemId
from exo.shared.types.events import (
    Event,
    IndexedEvent,
    RunnerStatusUpdated,
    StateSnapshot,
    TaskAcknowledged,
    TaskStatusUpdated,
    TestEvent,
)
from exo.shared.types.state import State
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
from exo.shared.types.worker.runners import RunnerId, RunnerReady, RunnerRunning
from exo.utils.async_process import AsyncProcess
from exo.utils.channels import (
    MpReceiver,
    MpSender,
    Receiver,
    channel,
    mp_channel,
)
from exo.utils.keyed_backoff import KeyedBackoff
from exo.worker.disaggregated.server import PrefillRequest
from exo.worker.engines.base import Builder, Engine
from exo.worker.plan import plan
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

Ending = tuple[TaskId, CancelledResponse | FinishedResponse]


def bound(device_rank: int = 0) -> BoundInstance:
    shard = get_pipeline_shard_metadata(MODEL, device_rank, world_size=device_rank + 1)
    return BoundInstance(
        instance=get_mlx_ring_instance(
            instance_id=INSTANCE,
            model_id=MODEL,
            node_to_runner={NODE: RUNNER},
            runner_to_shard={RUNNER: shard},
        ),
        bound_runner_id=RUNNER,
        bound_node_id=NODE,
    )


def a_request(name: str) -> TextGeneration:
    return TextGeneration(
        task_id=TaskId(name),
        instance_id=INSTANCE,
        command_id=CommandId(f"command-{name}"),
        task_params=TextGenerationTaskParams(
            model=MODEL,
            input=[InputMessage(role="user", content=InputMessageContent("hi"))],
        ),
    )


DROPPED = a_request("dropped")
NEXT = a_request("next")


def cancelled(request: TextGeneration) -> Ending:
    return request.task_id, CancelledResponse()


def finished(request: TextGeneration) -> Ending:
    return request.task_id, FinishedResponse()


class ScriptedEngine(Engine):
    """Every step ends the requests its script says, the way it says."""

    def __init__(self, script: Sequence[Sequence[Ending]]) -> None:
        self._cancelled_tasks: set[TaskId] = set()
        self._script = deque(script)

    def warmup(self) -> None: ...

    def submit(self, task: GenerationTask) -> None: ...

    def step(self) -> Iterable[Ending]:
        return self._script.popleft()

    def close(self) -> None: ...

    def serve_prefill(self, request: PrefillRequest, wfile: BinaryIO) -> None:
        raise NotImplementedError


class ScriptedBuilder(Builder):
    def __init__(self, script: Sequence[Sequence[Ending]]) -> None:
        self._script = script

    def connect(self, bound_instance: BoundInstance) -> None: ...

    def load(self, bound_instance: BoundInstance) -> Generator[ModelLoadingResponse]:
        yield from ()

    def build(self) -> Engine:
        return ScriptedEngine(self._script)

    def close(self) -> None: ...


class Collector:
    """Keeps the runner's events, and hands the runner its next task each time it goes idle."""

    def __init__(self, give_next_task: Callable[[], None]) -> None:
        self.events: list[Event] = []
        self._give_next_task = give_next_task

    def send(self, event: Event) -> None:
        self.events.append(event)
        if is_idle(event):
            self._give_next_task()

    def close(self) -> None: ...

    def join(self) -> None: ...


def is_idle(event: Event) -> bool:
    return isinstance(event, RunnerStatusUpdated) and isinstance(
        event.runner_status, RunnerReady
    )


def what_a_real_runner_says(
    requests: Sequence[TextGeneration], script: Sequence[Sequence[Ending]]
) -> tuple[list[Task], list[Event]]:
    """Run the real Runner over load, warm-up and the requests, each once it is idle again.

    Returns the tasks it was given and every event it sent, up to where it last went idle."""
    task_sender, task_receiver = mp_channel[Task]()
    bring_up: list[Task] = [
        LoadModel(instance_id=INSTANCE),
        StartWarmup(instance_id=INSTANCE),
    ]
    when_idle = deque[Task](
        [*requests, Shutdown(instance_id=INSTANCE, runner_id=RUNNER)]
    )
    collector = Collector(lambda: task_sender.send(when_idle.popleft()))
    for task in bring_up:
        task_sender.send(task)
    Runner(
        bound(),
        ScriptedBuilder(script),
        cast(MpSender[Event], cast(object, collector)),
        task_receiver,
    ).main()
    assert not when_idle, "the runner did not go idle after every request"
    last_idle = max(i for i, event in enumerate(collector.events) if is_idle(event))
    return [*bring_up, *requests], collector.events[: last_idle + 1]


def up_to_picking_up(events: list[Event], request: TextGeneration) -> list[Event]:
    """What the runner had said when it had just acknowledged the request."""
    picked_up = next(
        i
        for i, event in enumerate(events)
        if isinstance(event, TaskAcknowledged) and event.task_id == request.task_id
    )
    return events[: picked_up + 1]


def before(events: list[Event], request: TextGeneration) -> list[Event]:
    """What the runner had said before its first word about the request."""
    first_word = next(
        i
        for i, event in enumerate(events)
        if getattr(event, "task_id", None) == request.task_id
    )
    return events[:first_word]


def without_reporting_the_end_of(
    request: TextGeneration, events: list[Event]
) -> list[Event]:
    """What a runner says that drops a cancelled request without a word, as it used to."""
    return [
        event
        for event in events
        if not (
            isinstance(event, TaskStatusUpdated)
            and event.task_id == request.task_id
            and event.task_status == TaskStatus.Cancelled
        )
    ]


def failing_instead_of_finishing(
    request: TextGeneration, events: list[Event]
) -> list[Event]:
    """What a runner says that had to drop a request, to reconnect a link, and carries on."""
    return [
        event.model_copy(update={"task_status": TaskStatus.Failed})
        if isinstance(event, TaskStatusUpdated)
        and event.task_id == request.task_id
        and event.task_status == TaskStatus.Complete
        else event
        for event in events
    ]


class _AliveProcess:
    exitcode = None
    pid = 9999999  # not a real process; os.kill is replaced as well

    def __init__(self) -> None:
        _, self.stdout = channel[bytes]()
        _, self.stderr = channel[bytes]()

    def is_alive(self) -> bool:
        return True


@dataclass
class Supervised:
    """A real supervisor, with this test in the place of its runner."""

    supervisor: RunnerSupervisor
    _from_runner: MpSender[Event | RunnerTerminationError]
    _to_cluster: Receiver[Event]
    given_to_runner: MpReceiver[Task]
    cancels: MpReceiver[TaskId]

    def give(self, tasks: Iterable[Task]) -> None:
        """The bookkeeping of start_task(), which waits for a runner to acknowledge."""
        for task in tasks:
            self.supervisor.pending[task.task_id] = anyio.Event()
            self.supervisor.in_progress[task.task_id] = task

    async def runner_says(self, events: Iterable[Event]) -> list[Event]:
        """Have the supervisor handle the events. Returns what it passed on to the cluster."""
        last = TestEvent()
        for event in (*events, last):
            self._from_runner.send(event)
        passed_on: list[Event] = []
        with anyio.fail_after(10):
            while (event := await self._to_cluster.receive()) != last:
                passed_on.append(event)
        return passed_on

    def passed_on_by_itself(self) -> list[Event]:
        """What it has sent to the cluster since, without a word from its runner."""
        return self._to_cluster.collect()


@asynccontextmanager
async def supervised(device_rank: int = 0) -> AsyncIterator[Supervised]:
    event_sender, to_cluster = channel[Event]()
    task_sender, given_to_runner = mp_channel[Task]()
    cancel_sender, cancels = mp_channel[TaskId]()
    from_runner, to_supervisor = mp_channel[Event | RunnerTerminationError]()
    process = cast(AsyncProcess, cast(object, _AliveProcess()))
    supervisor = RunnerSupervisor(
        shard_metadata=bound(device_rank).bound_shard,
        bound_instance=bound(device_rank),
        runner_process=process,
        _runner_stdio_handler=await RunnerStdioHandler.create(
            stdout_rx=process.stdout, stderr_rx=process.stderr
        ),
        initialize_timeout=400,
        _ev_recv=to_supervisor,
        _task_sender=task_sender,
        _event_sender=event_sender,
        _cancel_sender=cancel_sender,
    )
    # Not in a task group, which would wrap a failed assertion of the test
    forwarding = asyncio.create_task(supervisor._forward_events())  # pyright: ignore[reportPrivateUsage]
    try:
        yield Supervised(supervisor, from_runner, to_cluster, given_to_runner, cancels)
    finally:
        forwarding.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await forwarding


async def killed_at(
    supervisor: RunnerSupervisor, monkeypatch: pytest.MonkeyPatch, *, until: int = 900
) -> int | None:
    """Tick the watchdog every 5 s of silence, as _watch_runner does; when does it kill?"""
    now = 0.0
    kills: list[float] = []

    def always(result: object) -> Callable[..., object]:
        return lambda *_args, **_kwargs: result

    def monotonic() -> float:
        return now

    def kill(*_args: object) -> None:
        kills.append(now)

    monkeypatch.setattr(supervisor_module, "time", SimpleNamespace(monotonic=monotonic))
    monkeypatch.setattr(supervisor_module.os, "kill", kill)
    monkeypatch.setattr(
        supervisor_module.subprocess,
        "run",
        always(
            subprocess.CompletedProcess(args=(), returncode=0, stdout=b"", stderr=b"")
        ),
    )
    # What the live cluster logged at every kill: flat footprint, no CPU, stack_class=gpu
    monkeypatch.setattr(
        supervisor_module, "_sample_physical_footprint_gb", always(62.7)
    )
    monkeypatch.setattr(supervisor_module, "_sample_stack_class", always("gpu"))
    monkeypatch.setattr(supervisor_module, "_read_ps_cputime_seconds", always(100.0))
    monkeypatch.setattr(supervisor_module, "_host_memsize_bytes", always(128 * 1024**3))
    monkeypatch.setattr(
        supervisor_module, "_process_is_stopped_or_traced", always(False)
    )
    supervisor._last_event_monotonic = 0.0  # pyright: ignore[reportPrivateUsage]
    for tick in range(5, until + 1, 5):
        now = float(tick)
        await supervisor._check_hang()  # pyright: ignore[reportPrivateUsage]
        if kills:
            return int(kills[0])
    return None


# --- an idle runner is left alone


async def test_idle_runner_survives_after_a_normal_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks, events = what_a_real_runner_says([NEXT], [[finished(NEXT)]])
    async with supervised() as sup:
        sup.give(tasks)
        await sup.runner_says(events)
        assert not sup.supervisor.in_progress
        assert await killed_at(sup.supervisor, monkeypatch) is None


async def test_idle_runner_survives_after_a_client_dropped_a_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bug: every kill on the live cluster was this."""
    tasks, events = what_a_real_runner_says([DROPPED], [[cancelled(DROPPED)]])
    async with supervised() as sup:
        sup.give(tasks)
        await sup.runner_says(events)
        when = await killed_at(sup.supervisor, monkeypatch)
        assert when is None, f"idle runner killed as hung after {when} s of silence"


async def test_supervisor_forgets_a_dropped_request_at_once() -> None:
    """Not only once the watchdog looks: it holds the whole prompt, and its images."""
    tasks, events = what_a_real_runner_says([DROPPED], [[cancelled(DROPPED)]])
    async with supervised() as sup:
        sup.give(tasks)
        await sup.runner_says(events)
        assert not sup.supervisor.in_progress
        assert DROPPED.task_id in sup.supervisor.completed


async def test_idle_runner_survives_after_a_request_failed_in_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A jaccl reconnect fails the running requests and keeps the runner: same leak."""
    tasks, events = what_a_real_runner_says([NEXT], [[finished(NEXT)]])
    async with supervised() as sup:
        sup.give(tasks)
        await sup.runner_says(failing_instead_of_finishing(NEXT, events))
        assert not sup.supervisor.in_progress
        when = await killed_at(sup.supervisor, monkeypatch)
        assert when is None, f"idle runner killed as hung after {when} s of silence"


async def test_idle_runner_survives_a_request_whose_end_it_never_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The watchdog's own check, for any other way a request may be left behind."""
    tasks, events = what_a_real_runner_says([DROPPED], [[cancelled(DROPPED)]])
    async with supervised() as sup:
        sup.give(tasks)
        await sup.runner_says(without_reporting_the_end_of(DROPPED, events))
        assert DROPPED.task_id in sup.supervisor.in_progress
        when = await killed_at(sup.supervisor, monkeypatch)
        assert when is None, f"idle runner killed as hung after {when} s of silence"
        assert not sup.supervisor.in_progress
        assert planned(sup.supervisor, DROPPED, TaskStatus.Running) is None


# --- a client that still waits is told


async def what_its_client_sees(
    request: TextGeneration, events: Iterable[Event]
) -> list[TokenChunk | ErrorChunk | ToolCallChunk | PrefillProgressChunk]:
    """What a client waiting for this request gets from the real API, which hears these events
    from the cluster. Fails if the client is left waiting."""
    api = object.__new__(API)
    api.node_id = api._master_node_id = NODE  # pyright: ignore[reportPrivateUsage]
    api._system_id = SystemId()  # pyright: ignore[reportPrivateUsage]
    api.state = State(
        tasks={
            request.task_id: request.model_copy(
                update={"task_status": TaskStatus.Running}
            )
        }
    )
    api._text_generation_queues = {}  # pyright: ignore[reportPrivateUsage]
    api._image_generation_queues = {}  # pyright: ignore[reportPrivateUsage]
    api._cancelled_command_ids = set()  # pyright: ignore[reportPrivateUsage]
    api._awaiting_acceptance = {}  # pyright: ignore[reportPrivateUsage]
    api._finished_at = {}  # pyright: ignore[reportPrivateUsage]
    api._recent_events = RecentEvents()  # pyright: ignore[reportPrivateUsage]
    api.command_sender, _commands = channel[ForwarderCommand]()
    from_cluster, api.event_receiver = channel[IndexedEvent | StateSnapshot]()
    for idx, event in enumerate(events):
        from_cluster.send_nowait(IndexedEvent(idx=idx, event=event))

    seen: list[TokenChunk | ErrorChunk | ToolCallChunk | PrefillProgressChunk] = []

    async def client() -> None:
        async for chunk in api._token_chunk_stream(  # pyright: ignore[reportPrivateUsage]
            commands.TextGeneration(
                command_id=request.command_id, task_params=request.task_params
            )
        ):
            seen.append(chunk)

    waiting = asyncio.create_task(client())
    while request.command_id not in api._text_generation_queues:  # pyright: ignore[reportPrivateUsage]
        await anyio.sleep(0)
    hearing = asyncio.create_task(api._apply_state())  # pyright: ignore[reportPrivateUsage]
    try:
        done, _ = await asyncio.wait([waiting], timeout=2)
        assert done, "the client is left waiting: nobody told it that its request ended"
        return seen
    finally:
        for task in (waiting, hearing):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


async def test_every_client_still_waiting_for_a_forgotten_request_is_told(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The kill used to end their streams. Without one, nothing else would."""
    tasks, events = what_a_real_runner_says(
        [DROPPED, NEXT], [[cancelled(DROPPED)], [cancelled(NEXT)]]
    )
    for request in (DROPPED, NEXT):
        events = without_reporting_the_end_of(request, events)
    async with supervised() as sup:
        sup.give(tasks)
        await sup.runner_says(events)
        assert await killed_at(sup.supervisor, monkeypatch) is None
        assert not sup.supervisor.in_progress
        told = sup.passed_on_by_itself()
    for request in (DROPPED, NEXT):
        seen = await what_its_client_sees(request, told)
        assert [type(chunk) for chunk in seen] == [ErrorChunk]


async def test_a_client_waiting_for_a_request_that_failed_in_place_is_told() -> None:
    """The supervisor forgets that one too, so the API has to hear of the failure."""
    tasks, events = what_a_real_runner_says([NEXT], [[finished(NEXT)]])
    async with supervised() as sup:
        sup.give(tasks)
        passed_on = await sup.runner_says(failing_instead_of_finishing(NEXT, events))
    assert [type(chunk) for chunk in await what_its_client_sees(NEXT, passed_on)] == [
        ErrorChunk
    ]


async def test_only_the_rank_that_streams_a_request_tells_its_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 0 may still be answering it: an error from another rank would cut that short."""
    tasks, events = what_a_real_runner_says([DROPPED], [[cancelled(DROPPED)]])
    async with supervised(device_rank=1) as sup:
        sup.give(tasks)
        await sup.runner_says(without_reporting_the_end_of(DROPPED, events))
        assert await killed_at(sup.supervisor, monkeypatch) is None
        assert not sup.supervisor.in_progress
        assert sup.passed_on_by_itself() == []


async def test_a_request_that_arrives_while_a_client_is_told_is_not_forgotten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Telling a client yields to the event loop, where the worker may start the next request."""
    tasks, events = what_a_real_runner_says([DROPPED], [[cancelled(DROPPED)]])
    async with supervised() as sup:
        sup.give(tasks)
        await sup.runner_says(without_reporting_the_end_of(DROPPED, events))

        class SenderDuringWhichARequestArrives:
            async def send(self, _event: Event) -> None:
                sup.give([NEXT])

        monkeypatch.setattr(
            sup.supervisor, "_event_sender", SenderDuringWhichARequestArrives()
        )
        assert await killed_at(sup.supervisor, monkeypatch, until=50) is None
        assert list(sup.supervisor.in_progress) == [NEXT.task_id]
        assert NEXT.task_id not in sup.supervisor.completed


# --- a runner that hangs is still killed


async def test_a_runner_silent_while_generating_is_still_killed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real hang: the request was picked up and nothing came out of it."""
    tasks, events = what_a_real_runner_says([NEXT], [[finished(NEXT)]])
    async with supervised() as sup:
        sup.give(tasks)
        await sup.runner_says(up_to_picking_up(events, NEXT))
        assert isinstance(sup.supervisor.status, RunnerRunning)
        when = await killed_at(sup.supervisor, monkeypatch)
        assert when is not None and 60 <= when <= 75


async def test_a_runner_that_never_picks_a_request_up_is_still_killed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other real hang: the runner says Ready but its task reader is dead."""
    tasks, events = what_a_real_runner_says([NEXT], [[finished(NEXT)]])
    async with supervised() as sup:
        sup.give(tasks)
        await sup.runner_says(before(events, NEXT))
        assert isinstance(sup.supervisor.status, RunnerReady)
        assert NEXT.task_id in sup.supervisor.pending
        when = await killed_at(sup.supervisor, monkeypatch)
        assert when is not None and 60 <= when <= 75


@pytest.mark.parametrize("reported", [True, False], ids=["reported", "not reported"])
async def test_a_generation_that_goes_silent_after_a_dropped_request_is_still_killed(
    monkeypatch: pytest.MonkeyPatch, reported: bool
) -> None:
    """Forgetting the dropped request must not take the next one with it."""
    tasks, events = what_a_real_runner_says(
        [DROPPED, NEXT], [[cancelled(DROPPED)], [finished(NEXT)]]
    )
    said = up_to_picking_up(events, NEXT)
    async with supervised() as sup:
        sup.give(tasks)
        await sup.runner_says(
            said if reported else without_reporting_the_end_of(DROPPED, said)
        )
        when = await killed_at(sup.supervisor, monkeypatch)
        assert when is not None and 60 <= when <= 75
        assert NEXT.task_id in sup.supervisor.in_progress


@pytest.mark.parametrize("reported", [True, False], ids=["reported", "not reported"])
async def test_a_request_never_acknowledged_after_a_dropped_one_is_still_killed(
    monkeypatch: pytest.MonkeyPatch, reported: bool
) -> None:
    """The runner says it is idle, and there is a dropped request to forget, but it has not
    acknowledged the next one: that is not idleness."""
    tasks, events = what_a_real_runner_says(
        [DROPPED, NEXT], [[cancelled(DROPPED)], [finished(NEXT)]]
    )
    said = before(events, NEXT)
    async with supervised() as sup:
        sup.give(tasks)
        await sup.runner_says(
            said if reported else without_reporting_the_end_of(DROPPED, said)
        )
        assert isinstance(sup.supervisor.status, RunnerReady)
        when = await killed_at(sup.supervisor, monkeypatch)
        assert when is not None and 60 <= when <= 75
        assert NEXT.task_id in sup.supervisor.in_progress


# --- a forgotten request stays forgotten


def planned(
    supervisor: RunnerSupervisor, request: TextGeneration, status: TaskStatus | None
) -> Task | None:
    """What the worker does next, with the request in the cluster state in this status, or (None)
    already deleted from it."""
    tasks = (
        {}
        if status is None
        else {request.task_id: request.model_copy(update={"task_status": status})}
    )
    return plan(
        node_id=NODE,
        runners={RUNNER: supervisor},
        global_download_status={NODE: []},
        instances={INSTANCE: bound().instance},
        all_runners={RUNNER: supervisor.status},
        tasks=tasks,
        instance_backoff=KeyedBackoff(),
        download_backoff=KeyedBackoff(),
    )


async def test_a_forgotten_request_is_never_dispatched_again() -> None:
    _, events = what_a_real_runner_says([DROPPED], [[cancelled(DROPPED)]])
    picked_up = up_to_picking_up(events, DROPPED)
    async with supervised() as sup:
        supervisor = sup.supervisor
        await sup.runner_says(
            event
            for event in before(events, DROPPED)
            if isinstance(event, RunnerStatusUpdated)
        )
        # The real start_task() and cancel_task(), as the worker calls them
        assert planned(supervisor, DROPPED, TaskStatus.Pending) is not None
        await supervisor.start_task(DROPPED)
        assert sup.given_to_runner.receive().task_id == DROPPED.task_id
        await sup.runner_says(picked_up[len(before(events, DROPPED)) :])
        await supervisor.cancel_task(DROPPED.task_id)
        assert sup.cancels.receive() == DROPPED.task_id
        await sup.runner_says(events[len(picked_up) :])

        # This node's view of the state lags the master's, so it may still say anything
        assert isinstance(supervisor.status, RunnerReady)
        for status in (*TaskStatus, None):
            assert planned(supervisor, DROPPED, status) is None, status
        await supervisor.start_task(DROPPED)
        assert not supervisor.pending
        assert not supervisor.in_progress
        assert sup.given_to_runner.collect() == []


@pytest.mark.parametrize(
    "script",
    [
        # It ended by itself in the very step its cancellation was agreed in (BatchGenerator)
        pytest.param([[finished(DROPPED), cancelled(DROPPED)], [finished(NEXT)]]),
        pytest.param([[cancelled(DROPPED), finished(DROPPED)], [finished(NEXT)]]),
        # The engine only closes its generation when it gets to run again (SequentialGenerator)
        pytest.param([[cancelled(DROPPED)], [finished(DROPPED), finished(NEXT)]]),
        pytest.param([[cancelled(DROPPED)], [cancelled(DROPPED), finished(NEXT)]]),
    ],
    ids=["finished-cancelled", "cancelled-finished", "finished-later", "said-twice"],
)
async def test_a_late_complete_for_a_dropped_request_is_harmless(
    monkeypatch: pytest.MonkeyPatch, script: Sequence[Sequence[Ending]]
) -> None:
    tasks, events = what_a_real_runner_says([DROPPED, NEXT], script)
    assert statuses_of(DROPPED, events).count(TaskStatus.Cancelled) == 1
    async with supervised() as sup:
        sup.give(tasks)
        passed_on = await sup.runner_says(events)
        assert not sup.supervisor.in_progress
        assert {DROPPED.task_id, NEXT.task_id} <= sup.supervisor.completed
        assert await killed_at(sup.supervisor, monkeypatch) is None
    assert statuses_of(NEXT, passed_on) == [TaskStatus.Running, TaskStatus.Complete]


# --- the other nodes notice nothing


def statuses_of(request: TextGeneration, events: Iterable[Event]) -> list[TaskStatus]:
    return [
        event.task_status
        for event in events
        if isinstance(event, TaskStatusUpdated) and event.task_id == request.task_id
    ]


async def test_a_dropped_request_changes_nothing_in_what_the_node_sends() -> None:
    """What the supervisor passes on goes to the master, on another node as a rule. That node may
    run a build without this change, so it has to get exactly what it always got."""
    tasks, events = what_a_real_runner_says([DROPPED], [[cancelled(DROPPED)]])
    assert statuses_of(DROPPED, events) == [TaskStatus.Running, TaskStatus.Cancelled]
    async with supervised() as sup:
        sup.give(tasks)
        passed_on = await sup.runner_says(events)
    assert passed_on == [
        event
        for event in without_reporting_the_end_of(DROPPED, events)
        if not isinstance(event, TaskAcknowledged)
    ]
