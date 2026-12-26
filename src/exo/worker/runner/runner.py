import gc
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, BinaryIO

from anyio import ClosedResourceError, EndOfStream

from exo.shared.constants import (
    ENABLE_DISAGGREGATION,
    EXO_BATCHED_PREFILL_RENDEZVOUS_MS,
    EXO_DSV4_BATCHED_PREFILL,
    EXO_MAX_CONCURRENT_REQUESTS,
)
from exo.shared.request_priority import (
    PriorityTaskQueue,
    admission_limits,
    classify_task,
    pop_rank_for_limits,
    resolve_request_class,
    small_prompt_tokens,
)
from exo.shared.types.chunks import Chunk
from exo.shared.types.common import CommandId
from exo.shared.types.events import (
    ChunkGenerated,
    RunnerEvent,
    RunnerStatusUpdated,
    TaskAcknowledged,
    TaskStatusUpdated,
)
from exo.shared.types.tasks import (
    ConnectToGroup,
    GenerationTask,
    ImageEdits,
    ImageGeneration,
    LoadModel,
    Shutdown,
    StartWarmup,
    Task,
    TaskId,
    TaskStatus,
    TextGeneration,
)
from exo.shared.types.worker.instances import BoundInstance
from exo.shared.types.worker.runner_response import (
    CancelledResponse,
    FinishedResponse,
)
from exo.shared.types.worker.runners import (
    RunnerConnected,
    RunnerConnecting,
    RunnerIdle,
    RunnerLoaded,
    RunnerLoading,
    RunnerReady,
    RunnerRunning,
    RunnerShutdown,
    RunnerShuttingDown,
    RunnerStatus,
    RunnerWarmingUp,
)
from exo.utils.channels import MpReceiver, MpSender
from exo.utils.loaded_code import loaded_code
from exo.utils.log_format import truncate_for_log
from exo.utils.ports import random_ephemeral_port
from exo.worker.disaggregated.server import (
    PrefillRequest,
    PrefillServer,
)
from exo.worker.engines.base import Builder, Engine
from exo.worker.engines.mlx.phase_marks import runner_phase_marks
from exo.worker.runner.bootstrap import logger

PREFILL_PICKUP_TIMEOUT_SECONDS = 3
PREFILL_FINISH_TIMEOUT_SECONDS = 300

# Reclaim MLX's caching allocator pool back to the OS when the runner goes idle
# (all generation tasks complete). MLX's allocator otherwise holds freed GPU
# buffers indefinitely for reuse; macOS keeps those pages resident (counted as
# "used" by the exo /metrics gauge and dashboard), so an idle runner reports far
# more memory than its actual model footprint — the freed prefill/decode working
# set never returns to the OS until something forces it. Measured 2026-06-20:
# idle DSv4-Flash reported ~110GB/node where the model itself is only ~78GB; the
# ~30GB delta was unreclaimed inactive/compressed standby. One clear_cache at the
# idle transition (NOT in the hot decode loop — so zero steady-state tok/s cost)
# makes the reported number reflect reality and returns the pages for the next
# session's prefill. On by default; set EXO_RECLAIM_ON_IDLE=0 to disable.
_RECLAIM_ON_IDLE = os.environ.get("EXO_RECLAIM_ON_IDLE", "1") != "0"


@dataclass
class PrefillTask:
    request: PrefillRequest
    wfile: BinaryIO
    started: threading.Event
    done: threading.Event


class _TaskStreamClosed:
    pass


WorkItem = Task | PrefillTask | _TaskStreamClosed


class ExitCode(str, Enum):
    AllTasksComplete = "AllTasksComplete"
    Shutdown = "Shutdown"


def _can_mend_link(generator: object) -> bool:
    """Whether the link between the nodes can be mended under the loaded model (adurham fork).

    Not if it is split by layers. Its nodes don't wait for each other: when the link breaks, each
    has sums under way that the other one hasn't come to yet, and not as many as that one. Those
    would go over the mended link, and take the place of what the nodes say next: on the Studios
    it broke again at once. So both runners end, and the model is loaded again."""
    return getattr(generator, "is_split_by_layers", False) is not True


class Runner:
    def __init__(
        self,
        bound_instance: BoundInstance,
        builder: Builder,
        event_sender: MpSender[RunnerEvent],
        task_receiver: MpReceiver[Task],
    ):
        self.event_sender = event_sender
        self.task_receiver = task_receiver
        self.bound_instance = bound_instance

        self.instance, self.runner_id, self.shard_metadata = (
            self.bound_instance.instance,
            self.bound_instance.bound_runner_id,
            self.bound_instance.bound_shard,
        )
        self.model_id = self.shard_metadata.model_card.model_id
        self.device_rank = self.shard_metadata.device_rank

        logger.info("hello from the runner")
        if getattr(self.shard_metadata, "immediate_exception", False):
            raise Exception("Fake exception - runner failed to spin up.")
        if timeout := getattr(self.shard_metadata, "should_timeout", 0):
            time.sleep(timeout)

        self.setup_start_time = time.time()

        self.generator: Builder | Engine = builder

        self.seen: set[TaskId] = set()
        self.active_tasks: dict[
            TaskId,
            GenerationTask,
        ] = {}
        # Concurrency-limit overflow holding area (2026-07-19, root-caused the
        # 2026-07-18 PP stream-never-closed hang -- see the admission-gate
        # comment at the main dispatch loop for the full story). Held here,
        # NOT re-queued onto self._work_queue: a task already marked into
        # `self.seen` that got put back on _work_queue would hit the
        # `item.task_id in self.seen` check on its next pop and be silently
        # DROPPED with just a "repeat task" warning -- recreating a state-loss
        # bug in the exact code meant to prevent one. A local deque also
        # avoids a hot pop/requeue spin against _work_queue for however long
        # the gate stays closed (potentially minutes under PP).
        # Priority-ordered (interactive > short background > long background,
        # with reserves + background aging; see exo/shared/request_priority.py):
        # EXO_PRIORITY_QUEUE=0 turns it into the stock FIFO deque.
        self._deferred_gen_tasks: PriorityTaskQueue[GenerationTask] = (
            PriorityTaskQueue()
        )
        # Cache of (resolved class, is_short_job) per task so an unlabelled
        # task's prompt-token estimate is computed once, not per admission poll.
        self._task_class_cache: dict[TaskId, tuple[str, bool]] = {}

        self._prefill_server: PrefillServer | None = None
        self._prefill_server_port: int | None = None
        self._work_queue: queue.Queue[WorkItem] = queue.Queue()
        self._task_reader_thread: threading.Thread | None = None

        # §G3 park-on-shutdown. ``bootstrap.entrypoint`` sets ``_shutdown_state``
        # (a ds v41 ``ShutdownSignal``) only when ``EXO_DSV41_SHUTDOWN_PARK=1``;
        # left ``None`` the runner keeps its exact pre-G3 blocking idle wait and
        # runs no shutdown-park code. ``_shutdown_budget`` is resolved lazily.
        self._shutdown_state: Any = None
        self._shutdown_budget: Any = None
        # §G3 park-on-delete (2026-12-21): a Shutdown TASK (instance deletion,
        # DELETE /instance) has no ShutdownSignal, so this flag stands in for
        # ``requested`` while shutdown() runs the park before generator.close().
        self._task_shutdown_requested = False
        self._task_shutdown_time: float | None = None

        self._step_beat: float = time.monotonic()
        self._stall_sampler_thread: threading.Thread | None = None
        self._start_stall_sampler()

        logger.info("runner created")
        self.update_status(RunnerIdle())

    def _start_stall_sampler(self) -> None:
        """Diagnostic sampler for step-loop stalls (task #25 admission wedge).

        When ``EXO_STALL_SAMPLER_SECONDS`` is set (> 0), a daemon thread
        watches ``self._step_beat`` — updated every time ``generator.step()``
        returns. If tasks are active and step() hasn't returned for that many
        seconds, it appends every thread's Python stack to
        ``/tmp/exo_stall_rank{rank}_pid{pid}.log`` (throttled to one dump per
        5 s). Repeated dumps sample a silent in-generator loop line-by-line;
        a rank parked in a collective shows the exact mx.eval/all_reduce
        frame. Reads other threads' frames from THIS thread, so it works even
        while the main thread is stuck inside a C call — the case py-spy
        would need root for on macOS. Zero overhead when the env var is
        unset.
        """
        interval = float(os.environ.get("EXO_STALL_SAMPLER_SECONDS", "0") or "0")
        if interval <= 0 or self._stall_sampler_thread is not None:
            return

        def loop() -> None:
            import traceback

            # NOT /tmp — macOS wipes it on reboot, and the dumps matter most
            # when a stall cascades into a SIGKILL → leaked QPs → TB-stack
            # wedge that ends in exactly such a reboot (2026-07-06).
            dump_dir = os.path.expanduser("~/exo_stall_dumps")
            os.makedirs(dump_dir, exist_ok=True)
            path = f"{dump_dir}/exo_stall_rank{self.device_rank}_pid{os.getpid()}.log"
            last_dump = 0.0
            while True:
                time.sleep(1.0)
                if not self.active_tasks:
                    continue
                now = time.monotonic()
                stalled = now - self._step_beat
                if stalled < interval or now - last_dump < 5.0:
                    continue
                last_dump = now
                try:
                    with open(path, "a") as handle:
                        handle.write(
                            f"\n===== stall={stalled:.1f}s wall={time.time():.3f} "
                            f"active={list(self.active_tasks.keys())} =====\n"
                        )
                        for thread_id, frame in sys._current_frames().items():  # noqa: SLF001
                            handle.write(f"--- thread {thread_id} ---\n")
                            handle.write("".join(traceback.format_stack(frame)))
                except Exception:  # noqa: BLE001
                    pass

        self._stall_sampler_thread = threading.Thread(
            target=loop, name="stall-sampler", daemon=True
        )
        self._stall_sampler_thread.start()

    def _start_prefill_server(self) -> int | None:
        if not ENABLE_DISAGGREGATION:
            return None
        if self.device_rank != 0:
            return None
        if self._prefill_server_port is not None:
            return self._prefill_server_port

        def resolve(request: PrefillRequest, wfile: BinaryIO) -> bool:
            req = PrefillTask(
                request=request,
                wfile=wfile,
                started=threading.Event(),
                done=threading.Event(),
            )
            self._work_queue.put(req)
            if not req.started.wait(timeout=PREFILL_PICKUP_TIMEOUT_SECONDS):
                logger.warning(
                    f"Prefill request {request.request_id} not picked up within "
                    f"{PREFILL_PICKUP_TIMEOUT_SECONDS}s — runner busy"
                )
                return False
            if not req.done.wait(timeout=PREFILL_FINISH_TIMEOUT_SECONDS):
                logger.warning(
                    f"Prefill request {request.request_id} did not finish within "
                    f"{PREFILL_FINISH_TIMEOUT_SECONDS}s"
                )
            return True

        port = random_ephemeral_port()
        self._prefill_server = PrefillServer(resolve=resolve, host="0.0.0.0", port=port)
        self._prefill_server_port = port
        return self._prefill_server_port

    def _start_task_reader(self) -> None:
        if self._task_reader_thread is not None:
            return

        def loop() -> None:
            try:
                with self.task_receiver:
                    for task in self.task_receiver:
                        self._work_queue.put(task)
            except (EndOfStream, ClosedResourceError):
                pass
            except BaseException:
                # DIAGNOSTIC (2026-08-16, design doc Section 116): any other
                # exception here used to propagate to threading's default
                # handler, which writes a bare "Exception in thread
                # task-reader:" to stderr -- and on the RDMA bring-up path
                # that line is immediately buried under thousands of
                # "IOConnectUnmapMemory failed: kr=0xe00002c2" lines, so the
                # traceback is effectively lost. That left the TP two-link
                # hang (runner accepts a task, emits no event for 45s, hang
                # watchdog SIGKILLs it) with no diagnosable cause.
                #
                # Log it through loguru instead, which lands in exo.log with
                # the full traceback and a stable prefix to grep for.
                logger.opt(exception=True).critical(
                    "[TASK_READER_DIED] task-reader thread raised; the runner "
                    "will stop consuming tasks and the hang watchdog will "
                    "SIGKILL it ~45s later"
                )
            finally:
                self._work_queue.put(_TaskStreamClosed())

        self._task_reader_thread = threading.Thread(target=loop, name="task-reader")
        self._task_reader_thread.start()

    def _serve_prefill(self, req: PrefillTask) -> None:
        req.started.set()
        try:
            assert isinstance(self.generator, Engine)
            self.generator.serve_prefill(req.request, req.wfile)
        except Exception:
            logger.opt(exception=True).warning(
                f"Failed to serve prefill request {req.request.request_id}"
            )
        finally:
            req.done.set()

    def update_status(self, status: RunnerStatus):
        # Diagnostic logging (2026-07-19, EXO_PP_SPEC_FINISH_LOG=1): pairs
        # with the [PP_SPEC_FINISH] lines in batch_generate.py's
        # _step_pp_spec -- correlating "rank X decided is_eos=True at
        # call_n=N" against "rank X's runner status transitioned to Ready at
        # wall-clock T" (or never did) is the fastest way to confirm/refute
        # the silent-miscount hang hypothesis without a py-spy dump. Kept
        # off by default (same gate as the finish-decision log) since this
        # fires on every status transition, not just PP-spec ones.
        if os.environ.get("EXO_PP_SPEC_FINISH_LOG", "0") == "1":
            logger.info(
                f"[PP_SPEC_FINISH] rank={self.device_rank} "
                f"status_transition -> {status.__class__.__name__}"
            )
        self.current_status = status
        self.event_sender.send(
            RunnerStatusUpdated(
                runner_id=self.runner_id, runner_status=self.current_status
            )
        )

    def send_task_status(self, task_id: TaskId, task_status: TaskStatus):
        self.event_sender.send(
            TaskStatusUpdated(task_id=task_id, task_status=task_status)
        )

    def acknowledge_task(self, task: Task):
        self.event_sender.send(TaskAcknowledged(task_id=task.task_id))

    def main(self):
        self._start_task_reader()
        # §G3: the polling loop is live now, so a shutdown signal arms the fast
        # path instead of unwinding (see ShutdownSignal.on_signal). Set before the
        # first blocking wait so no signal can land in the gap.
        if getattr(self, "_shutdown_state", None) is not None:
            self._shutdown_state.runner_active = True
        try:
            while True:
                if self._shutdown_pending():
                    # §G3 step 1: stop admitting new requests; fall to the finally
                    # which runs the abort + force checkpoint + clean exit.
                    self._arm_shutdown_engine()
                    break
                item = self._next_work_item()
                if item is None:
                    continue  # an idle tick ran; go back to waiting
                if isinstance(item, _TaskStreamClosed):
                    break
                if isinstance(item, PrefillTask):
                    self._serve_prefill(item)
                    continue
                if item.task_id in self.seen:
                    logger.warning("repeat task - potential error")
                    continue
                self.seen.add(item.task_id)
                self.handle_first_task(item)
                if isinstance(self.current_status, RunnerShutdown):
                    break
        finally:
            # §G3 steps (3)+(4): if a shutdown is armed, abort any turn the drain
            # could not finish and force-checkpoint the remaining dirty
            # conversations HERE, before bootstrap's finally releases the MLX
            # pool. Never raises.
            self._run_shutdown_park()
            if self._prefill_server is not None:
                self._prefill_server.stop()
                self._prefill_server = None
            self.task_receiver.close()
            if self._task_reader_thread is not None:
                self._task_reader_thread.join(timeout=5)
                self._task_reader_thread = None

    # ------------------------------------------------- §G3 park-on-shutdown

    def _told_to_stop(self) -> bool:
        """Whether a Shutdown waits to be taken up (adurham fork)"""
        with self._work_queue.mutex:
            return any(isinstance(it, Shutdown) for it in self._work_queue.queue)

    def _shutdown_pending(self) -> bool:
        """§G3: True once a park-on-shutdown signal has been observed.

        Always False with the fast path off (``_shutdown_state`` is None), so the
        default runner touches none of the code below.
        """
        st = getattr(self, "_shutdown_state", None)
        return st is not None and st.park and bool(st.requested)

    def _shutdown_budget_or_default(self) -> Any:
        b = getattr(self, "_shutdown_budget", None)
        if b is None:
            from exo.worker.engines.mlx.dsv41.shutdown import shutdown_budget

            b = shutdown_budget()
            self._shutdown_budget = b
        return b

    def _arm_shutdown_engine(self) -> None:
        """§G3 step 1: tell the engine to stop admitting new turns (idempotent)."""
        eng = self.generator
        if isinstance(eng, Engine) and hasattr(eng, "begin_shutdown"):
            try:
                eng.begin_shutdown()
            except Exception:  # noqa: BLE001 - never block the shutdown
                logger.debug("[DSV41] §G3 begin_shutdown failed", exc_info=True)

    def _shutdown_drain_expired(self) -> bool:
        """§G3 step 2: True once the in-flight turn's drain window is over."""
        st = getattr(self, "_shutdown_state", None)
        if st is None or not st.park or not st.requested or st.signal_time is None:
            return False
        return (
            time.monotonic()
            >= st.signal_time + self._shutdown_budget_or_default().drain_s
        )

    def _abort_inflight_for_shutdown(self) -> None:
        """§G3 step 3 (runner side): the drain timed out — fail the in-flight
        streams. The engine's conversations are aborted and dropped from
        residency by ``_run_shutdown_park`` -> ``engine.shutdown_park`` (nothing
        is ever parked mid-turn)."""
        for task_id in list(self.active_tasks.keys()):
            self.send_task_status(task_id, TaskStatus.Failed)
            self.active_tasks.pop(task_id, None)
        logger.warning(
            "[DSV41] §G3 drain expired; aborting the in-flight turn "
            "(nothing parked mid-turn; the last generation stays on disk)."
        )

    def _run_shutdown_park(self) -> None:
        """§G3 steps (3)+(4) in the runner finally; never raises."""
        st = getattr(self, "_shutdown_state", None)
        task_req = bool(getattr(self, "_task_shutdown_requested", False))
        if st is None or not st.park or not (st.requested or task_req):
            return
        eng = self.generator
        if not isinstance(eng, Engine) or not hasattr(eng, "shutdown_park"):
            return
        signal_time = st.signal_time if st.requested else self._task_shutdown_time
        try:
            out = eng.shutdown_park(
                signal_time=signal_time,
                budget=self._shutdown_budget_or_default(),
            )
            logger.info(
                f"[DSV41] §G3 shutdown park complete: "
                f"aborted={len(out.aborted)} attempted={out.parked_count} "
                f"deadline_hit={out.deadline_hit}"
            )
        except Exception as exc:  # noqa: BLE001 - never break the clean exit
            logger.warning(
                f"[DSV41] §G3 shutdown park raised ({type(exc).__name__}: {exc}); "
                "continuing with the clean exit (previous generation kept)."
            )

    def _next_work_item(self) -> WorkItem | None:
        """Block for the next work item, or run ONE engine idle tick.

        Unchanged blocking ``get()`` unless the runner is Ready AND the engine
        asks for idle ticks (DSv4.1 with ``EXO_DSV41_CKPT=1``, plan §G1): then
        the wait is bounded by the engine's tick interval and, on timeout, the
        engine's ``idle_tick`` runs HERE, on the runner thread that owns every
        MLX call (never a separate thread). ``request_pending`` lets the tick
        abort its work the moment a new item lands. Returns ``None`` after a
        tick so the caller re-enters the wait.
        """
        tick: float | None = None
        gen = self.generator
        if isinstance(self.current_status, RunnerReady) and isinstance(gen, Engine):
            try:
                tick = gen.idle_tick_seconds()
            except Exception:  # noqa: BLE001 - a bad hook must not stop serving
                tick = None
        # §G3: while a park-on-shutdown signal is armed the wait MUST be bounded
        # even if the engine offers no idle ticks, so the flag is observed well
        # within GRACE. ``_shutdown_state`` is None with the fast path off, so the
        # default path below is byte-for-byte the pre-G3 blocking ``get()``.
        st = getattr(self, "_shutdown_state", None)
        if tick is None and st is None:
            return self._work_queue.get()
        timeout = tick
        if st is not None:
            timeout = st.poll_s if timeout is None else min(timeout, st.poll_s)
        try:
            return self._work_queue.get(timeout=timeout)
        except queue.Empty:
            pass
        if tick is not None:
            assert isinstance(gen, Engine)
            gen.idle_tick(request_pending=lambda: not self._work_queue.empty())
        return None

    def handle_first_task(self, task: Task):
        self.send_task_status(task.task_id, TaskStatus.Running)

        match task:
            case ConnectToGroup() if isinstance(self.current_status, RunnerIdle):
                assert isinstance(self.generator, Builder)
                logger.info("runner connecting")
                self.update_status(RunnerConnecting())
                self.acknowledge_task(task)

                self.generator.connect(self.bound_instance)

                self.send_task_status(task.task_id, TaskStatus.Complete)
                self.update_status(RunnerConnected())
                logger.info("runner connected")

            # we load the model if it's connected with a group, or idle without a group. we should never tell a model to connect if it doesn't need to
            case LoadModel() if isinstance(self.generator, Builder) and (
                isinstance(self.current_status, (RunnerConnected, RunnerIdle))
            ):
                total_layers = (
                    self.shard_metadata.end_layer - self.shard_metadata.start_layer
                )
                logger.info("runner loading")
                logger.info(f"running {loaded_code('exo', 'mlx_lm')}")

                self.update_status(
                    RunnerLoading(layers_loaded=0, total_layers=total_layers)
                )
                self.acknowledge_task(task)

                for load_progress in self.generator.load(self.bound_instance):
                    self.update_status(
                        RunnerLoading(
                            layers_loaded=load_progress.layers_loaded,
                            total_layers=load_progress.total,
                        )
                    )

                self.generator = self.generator.build()
                # Liveness hook for non-zero ranks during long prefills: the
                # engine calls this (throttled) from its prefill-progress
                # callback, since rank != 0 sends no PrefillProgressChunk and
                # a prefill outlasting EXO_RUNNER_HANG_TIMEOUT_SECONDS would
                # otherwise get this healthy runner SIGKILLed (same class as
                # the decode-side heartbeat in handle_generation_tasks).
                self.generator.heartbeat = lambda: self.update_status(
                    self.current_status
                )

                self.send_task_status(task.task_id, TaskStatus.Complete)
                self.update_status(RunnerLoaded())
                logger.info("runner loaded")

            case StartWarmup() if isinstance(self.current_status, RunnerLoaded):
                assert isinstance(self.generator, Engine)
                logger.info("runner warming up")

                self.update_status(RunnerWarmingUp())
                self.acknowledge_task(task)

                self._warmup_with_reconnect()

                logger.info(
                    f"runner initialized in {time.time() - self.setup_start_time} seconds"
                )

                self._start_prefill_server()
                self.send_task_status(task.task_id, TaskStatus.Complete)
                self.update_status(
                    RunnerReady(prefill_server_port=self._prefill_server_port)
                )
                logger.info("runner ready")

            case TextGeneration() | ImageEdits() | ImageGeneration() if isinstance(
                self.current_status, RunnerReady
            ):
                return_code = self.handle_generation_tasks(starting_task=task)
                if return_code == ExitCode.Shutdown:
                    return

            case Shutdown():
                self.shutdown(task)
                return

            case _:
                raise ValueError(
                    f"Received {task.__class__.__name__} outside of state machine in {self.current_status=}"
                )

    def _warmup_with_reconnect(self) -> None:
        """Run engine warmup, retrying through jaccl transport faults.

        The first reliable collectives after QP creation intermittently hit a
        unidirectional dead UC path (observed 2026-07-06, 2 of 3 warmups:
        reliable_all_reduce drain deadline with rank 0 all_recv=0 while
        rank 1 all_recv=7 — one direction drops everything for the whole
        15 s window). A warmup crash previously took BOTH runners down and
        left the instance as a permanent WARMING UP zombie. Treat the same
        fault class the step() loop already recovers from as retryable:
        group.reconnect() (both ranks fault → both reach the reconnect
        coordinator barrier, which re-syncs them) and re-run warmup.

        Watchdog interaction (2026-08-20): reconnect() now performs a FULL
        device teardown/rebuild (reconnect_fresh), measured at 16-20 s per
        cycle on the live cluster. A bad-luck sequence of 2-3 stall+reconnect
        cycles is 60-100+ s of REAL recovery work, all of it inside native
        calls that emit no events — so the supervisor's hang watchdog
        (HANG_TIMEOUT_SECONDS, default 45 s) SIGKILLed the runner mid-recovery
        before its own retry budget was spent (confirmed live: SIGKILL 9 s
        after a successful second reconnect_fresh COMPLETE).

        The fix is a progress signal, not a bigger timeout: each checkpoint
        below re-emits the current status through the SAME event channel the
        supervisor already uses to bump _last_event_monotonic. Both bump
        points are backed by *verified* forward progress, not a blind
        heartbeat:
          - reconnect START: the warmup call raised, i.e. control actually
            returned from the native collective to the interpreter. A truly
            wedged runner never gets here.
          - reconnect COMPLETE: a full device teardown/rebuild finished.
        Nothing bumps the clock for a retry that stalls again without a
        successful reconnect in between, and the loop is bounded by
        `attempts`, so a genuinely wedged runner still dies one
        HANG_TIMEOUT window after its last real progress.
        """
        assert isinstance(self.generator, Engine)
        attempts = int(os.environ.get("EXO_WARMUP_RECONNECT_ATTEMPTS", "2"))
        for attempt in range(attempts + 1):
            try:
                self.generator.warmup()
                return
            except Exception as warmup_err:  # noqa: BLE001
                group = getattr(self.generator, "group", None)
                message = str(warmup_err)
                recoverable = (
                    group is not None
                    and attempt < attempts
                    and _can_mend_link(self.generator)
                    and any(
                        marker in message
                        for marker in (
                            "STALLED",
                            "[Event::wait] Timed out",
                            "drain_acks",
                            "all_reduce",
                            "[jaccl]",
                        )
                    )
                )
                if not recoverable:
                    raise
                logger.warning(
                    f"jaccl transport fault during warmup "
                    f"(attempt {attempt + 1}/{attempts + 1}): {message}. "
                    "Reconnecting group and retrying warmup."
                )
                assert group is not None
                # Progress checkpoint 1 (reconnect STARTING). Control returned
                # from the native collective into the interpreter, which a
                # wedged runner can never do. Re-emitting the current status
                # goes out on the runner->supervisor event channel and resets
                # the supervisor's hang clock, buying this reconnect_fresh
                # cycle (~16-20 s measured) a full HANG_TIMEOUT window.
                self.update_status(self.current_status)
                try:
                    group.reconnect()  # pyright: ignore[reportAny]
                except Exception as reconnect_err:
                    logger.error(
                        f"jaccl reconnect during warmup failed "
                        f"({reconnect_err!r}); propagating original fault."
                    )
                    raise warmup_err from reconnect_err
                # Progress checkpoint 2 (reconnect COMPLETE). A full device
                # teardown/rebuild finished — concrete evidence of forward
                # progress, so the next warmup attempt starts with a fresh
                # watchdog window rather than inheriting the elapsed
                # stall + reconnect time.
                self.update_status(self.current_status)

    def shutdown(self, task: Task):
        logger.info("runner shutting down")
        self.update_status(RunnerShuttingDown())
        self.acknowledge_task(task)
        # §G3 park-on-delete (2026-12-21): an instance deletion (DELETE
        # /instance -> Shutdown task) must preserve the resident KV exactly as
        # the SIGTERM path does, BEFORE generator.close() drops the sessions.
        # Same gate as the signal path (EXO_DSV41_SHUTDOWN_PARK=1 -> the
        # ShutdownSignal exists in _shutdown_state); the worker waits
        # EXO_SHUTDOWN_TASK_TIMEOUT_SECONDS for this task's completion, so the
        # park runs while the ack is still pending. Default-off: with the gate
        # unset this block is skipped and behaviour is unchanged.
        st = getattr(self, "_shutdown_state", None)
        if st is not None and getattr(st, "park", False):
            self._task_shutdown_time = time.monotonic()
            self._task_shutdown_requested = True
            try:
                self._arm_shutdown_engine()
                self._run_shutdown_park()
            finally:
                self._task_shutdown_requested = False
        self.generator.close()
        import gc

        gc.collect()
        try:
            self.send_task_status(task.task_id, TaskStatus.Complete)
            self.update_status(RunnerShutdown())
        except ClosedResourceError:
            # The supervisor stops listening as soon as it has the acknowledgement
            self.current_status = RunnerShutdown()

    def submit_generation(self, task: GenerationTask):
        assert isinstance(self.generator, Engine)
        self.active_tasks[task.task_id] = task
        self.generator.submit(task)

    def _task_class_and_short(self, task: GenerationTask) -> tuple[str, bool]:
        """Resolved ``(request class, is_short_job)`` for a task.

        Uses the same rules as exo.shared.request_priority.classify_task so
        the runner's admission queue, the engine's prefill picker and the
        fork's mlx-vlm lane agree.  An unlabelled non-streaming request's
        "short job" status needs its prompt token count; that is estimated
        once via the engine's ``count_prompt_tokens`` hook when it is
        available (EXO_SMALL_PROMPT_TOKENS, default 1500), otherwise such a
        request is treated as long.  Labelled requests (Hermes sends
        X-MLX-Class) never need the estimate: ``normal`` is always short,
        ``background`` is always long, ``interactive`` is a user turn.
        """
        cached = self._task_class_cache.get(task.task_id)
        if cached is not None:
            return cached
        params = getattr(task, "task_params", None)
        if params is None:
            result = ("background", False)
        else:
            label = getattr(params, "request_class", "") or ""
            if label not in ("interactive", "normal", "background"):
                label = ""
            resolved = resolve_request_class(
                label, bool(getattr(params, "stream", False))
            )
            prompt_tokens: int | None = None
            if label == "" and resolved != "interactive" and small_prompt_tokens() > 0:
                estimator = getattr(self.generator, "count_prompt_tokens", None)
                if callable(estimator):
                    try:
                        prompt_tokens = estimator(params)
                    except Exception:
                        prompt_tokens = None
            result = classify_task(params, prompt_tokens)
        self._task_class_cache[task.task_id] = result
        return result

    def _running_class_pairs(self) -> list[tuple[str, bool]]:
        return [self._task_class_and_short(task) for task in self.active_tasks.values()]

    def _queue_deferred_task(self, task: GenerationTask) -> None:
        resolved, is_short = self._task_class_and_short(task)
        self._deferred_gen_tasks.put(task, request_class=resolved, is_short=is_short)

    def _take_next_deferred_task(self) -> GenerationTask | None:
        """Pop the next admissible deferred task under the reserve rules.

        Mirrors the fork's ``_collect_pending_requests._take``: once no
        background slot is left only interactive work may pass (max_rank 0);
        once the long-background quota is used up only interactive + short
        jobs may pass (max_rank 1); otherwise anything (max_rank 2)."""
        bg_capacity, long_capacity = admission_limits(
            EXO_MAX_CONCURRENT_REQUESTS, self._running_class_pairs()
        )
        rank = pop_rank_for_limits(bg_capacity, long_capacity)
        try:
            return self._deferred_gen_tasks.pop(max_rank=rank)
        except IndexError:
            return None

    def _dispatch_generation_task(self, item: GenerationTask) -> None:
        """Acknowledge + submit a generation task that has cleared the
        concurrency-limit admission gate. Factored out (2026-07-19) so both
        the main dispatch loop and the deferred-task drain (after a slot
        frees up) share identical acknowledge/submit ordering."""
        self.acknowledge_task(item)
        self.submit_generation(item)

    def handle_generation_tasks(self, starting_task: GenerationTask):
        assert isinstance(self.current_status, RunnerReady)
        assert isinstance(self.generator, Engine)

        # Round-11 b1 (task_received): the study's server_received_ts anchor.
        # Kept coincident with the "received chat request" log line below by
        # design -- begin() must fire before any other work in this method so
        # every subsequent b2-b11 delta is measured relative to this instant.
        runner_phase_marks.begin()
        logger.info(f"received chat request: {truncate_for_log(starting_task)}")
        self.update_status(RunnerRunning())
        logger.info("runner running")
        self.acknowledge_task(starting_task)
        self.seen.add(starting_task.task_id)

        self.submit_generation(starting_task)

        # Rendezvous window for batched prefill: when ``EXO_DSV4_BATCHED_PREFILL``
        # is on, drain the work queue briefly BEFORE the first step() call so
        # any concurrent c=2+ requests can land in the engine's queue at the
        # same step() iteration as ``starting_task``. Without this, the first
        # task's prefill blocks the runner thread before any subsequent task
        # can even reach the engine, and the batched-prefill gate at
        # ``BatchGenerator.step()`` never sees ``len(queue) >= 2``.
        # Latency cost: ``EXO_BATCHED_PREFILL_RENDEZVOUS_MS`` added to c=1
        # first-token times when batched prefill is on. So an engine that reads
        # prompts one by one anyway (``batches_prefill`` False) does not wait.
        if (
            EXO_DSV4_BATCHED_PREFILL
            and EXO_BATCHED_PREFILL_RENDEZVOUS_MS > 0
            and getattr(self.generator, "batches_prefill", True)
        ):
            rendezvous_deadline = (
                time.monotonic() + EXO_BATCHED_PREFILL_RENDEZVOUS_MS / 1000.0
            )
            # EXO_MAX_CONCURRENT_REQUESTS is now a top-level import (2026-07-19
            # admission-gate fix) -- removed the redundant local import that
            # used to live here. IMPORTANT: leaving a conditionally-executed
            # local `from ... import EXO_MAX_CONCURRENT_REQUESTS` anywhere in
            # this method makes Python treat the name as function-local for
            # the ENTIRE method body (assignment-anywhere-in-scope rule), which
            # would make the new admission-gate code further down in this same
            # method raise UnboundLocalError whenever this `if` doesn't
            # execute. Do not reintroduce a local import of this name here.

            extras_seen = 0
            while time.monotonic() < rendezvous_deadline and (
                len(self.active_tasks) < EXO_MAX_CONCURRENT_REQUESTS
            ):
                remaining = rendezvous_deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    item = self._work_queue.get(timeout=remaining)
                except queue.Empty:
                    break
                # Stash non-generation items (PrefillTask, _TaskStreamClosed,
                # other commands) back into the queue so the existing main
                # loop handles them — only batch GenerationTasks at this
                # rendezvous point.
                if isinstance(item, GenerationTask):
                    if item.task_id in self.seen:
                        continue
                    self.seen.add(item.task_id)
                    self.acknowledge_task(item)
                    self.submit_generation(item)
                    extras_seen += 1
                else:
                    # Re-enqueue and exit rendezvous early so the loop can
                    # handle this item promptly.
                    self._work_queue.put(item)
                    break
            if extras_seen > 0:
                logger.info(
                    f"Rendezvous batched {extras_seen + 1} concurrent tasks "
                    f"(window={EXO_BATCHED_PREFILL_RENDEZVOUS_MS}ms)"
                )

        # Track A probe: per-cycle attribution (gated MLX_GPU_TIME=1).
        # Helps separate generator.step() wall from send_chunk + queue
        # overhead between cycles.
        import os as _os

        _runner_probe = bool(_os.environ.get("MLX_GPU_TIME"))
        _probe_log_every = int(_os.environ.get("MLX_GPU_TIME_LOG_EVERY", "32"))
        _probe_cycle_count = 0
        _probe_sum_step_ns = 0
        _probe_sum_send_ns = 0
        _probe_sum_total_ns = 0
        _probe_last_total_start: float = 0.0
        if _runner_probe:
            _probe_last_total_start = time.perf_counter()

        self._step_beat = time.monotonic()
        while self.active_tasks:
            if self._shutdown_pending():
                # §G3 step 2/3: a shutdown is armed. Keep draining the in-flight
                # turn (its normal step below) until the drain window expires,
                # then abort it — never park mid-turn.
                self._arm_shutdown_engine()
                if self._shutdown_drain_expired():
                    self._abort_inflight_for_shutdown()
                    break
            if _runner_probe:
                _t_step_start = time.perf_counter()
            try:
                results = self.generator.step()
                self._step_beat = time.monotonic()
            except Exception as step_err:
                # In-place recovery of a c>=2 jaccl transport wedge. Both ranks
                # surface the fault (StallWatch on the rank owning the lost
                # completion; Event::wait total-timeout on the peer), so both
                # reach group.reconnect(), whose coordinator barrier re-syncs
                # them. We reset the QPs, drop the in-flight batch (clients
                # retry those requests), and resume serving with the 72GB model
                # RESIDENT — instead of exiting -> full instance re-place (~90s
                # reload). Only jaccl transport faults are recoverable this way;
                # anything else (or a reconnect that itself fails, e.g. the
                # driver rejects RESET) propagates and the instance re-places.
                grp = getattr(self.generator, "group", None)
                _msg = str(step_err)
                _recoverable = (
                    grp is not None
                    and _can_mend_link(self.generator)
                    and any(
                        marker in _msg
                        for marker in (
                            "STALLED",
                            "[Event::wait] Timed out",
                            "drain_acks",
                            "all_reduce",
                            "[jaccl]",
                        )
                    )
                )
                if not _recoverable:
                    raise
                if self._told_to_stop():
                    # adurham fork: the instance is gone, most likely because its other
                    # node is. Nobody is there to reconnect to: the attempt would last
                    # until this process is killed, and a killed process leaves its RDMA
                    # connection open (see bootstrap._graceful_sigterm)
                    logger.warning(f"jaccl transport fault as it stops: {_msg}")
                    raise
                import os as _os_diag

                if _os_diag.environ.get("MLX_DIAG_HOLD_WEDGE"):
                    # DIAGNOSTIC ONLY: hold the wedge open (do NOT reconnect or
                    # re-place) so the PEER stays parked in its real stuck
                    # location for clean sampling — instead of thrashing into a
                    # model reload that contaminates every capture. Pair with a
                    # large EXO_RUNNER_HANG_TIMEOUT_SECONDS.
                    import time as _time_diag

                    logger.warning(
                        f"[DIAG] jaccl fault ({_msg}); HOLDING wedge open for "
                        "300s (MLX_DIAG_HOLD_WEDGE) — sample the peer NOW."
                    )
                    _time_diag.sleep(300)
                    raise step_err
                logger.warning(
                    f"jaccl transport fault in generator.step(): {_msg}. "
                    "Attempting in-place reconnect (both ranks) to avoid a re-place."
                )
                try:
                    grp.reconnect()
                except Exception as rc_err:
                    logger.error(
                        f"jaccl reconnect failed ({rc_err!r}); propagating for re-place."
                    )
                    raise step_err from rc_err
                dropped = self.generator.reset_after_reconnect()
                for task_id in list(self.active_tasks.keys()):
                    self.send_task_status(task_id, TaskStatus.Failed)
                    self.active_tasks.pop(task_id, None)
                logger.warning(
                    f"jaccl reconnect complete; dropped {len(dropped)} in-flight "
                    "sequence(s), resumed serving with model resident."
                )
                break
            if _runner_probe:
                _t_step_end = time.perf_counter()

            finished: list[TaskId] = []
            _n_results_this_cycle = 0
            for task_id, result in results:
                _n_results_this_cycle += 1
                match result:
                    case CancelledResponse():
                        # Said once, so the supervisor can forget the request
                        if task_id in self.active_tasks:
                            self.send_task_status(task_id, TaskStatus.Cancelled)
                        finished.append(task_id)
                    case FinishedResponse():
                        self.send_task_status(task_id, TaskStatus.Complete)
                        finished.append(task_id)
                    case other:
                        self.send_chunk(other, self.active_tasks[task_id].command_id)

            for task_id in finished:
                self.active_tasks.pop(task_id, None)

            # Admit deferred tasks now that capacity may have opened up
            # (2026-07-19 admission-gate fix -- see the dispatch-loop gate
            # below for the full rationale). Checked right after popping
            # `finished` so a just-completed task's slot is picked up on
            # the VERY NEXT loop iteration rather than waiting for another
            # work-queue poll cycle, which matters most for PP's
            # EXO_MAX_CONCURRENT_REQUESTS=1 case (want the next request to
            # start decoding immediately, not after an arbitrary queue-poll
            # delay).
            while (
                self._deferred_gen_tasks
                and len(self.active_tasks) < EXO_MAX_CONCURRENT_REQUESTS
            ):
                next_deferred = self._take_next_deferred_task()
                if next_deferred is None:
                    break
                self._dispatch_generation_task(next_deferred)

            # Liveness heartbeat. Under sustained c>=2, when a request is
            # admitted into a running batch the batched generator can decode
            # for many seconds (batch-size transition) WITHOUT yielding any
            # response — step() returns [] every cycle even though the GPU is
            # busy and the runner is healthy. With no event emitted, the
            # supervisor's hang watchdog (_last_event_monotonic) SIGKILLs a
            # working runner (false positive). A returned-but-empty step()
            # proves liveness (a genuine hang stuck INSIDE step() never returns,
            # so it is still caught). Re-emit the current status, throttled, to
            # reset the watchdog clock. Cheap: only fires during such stalls.
            if self.active_tasks:
                _hb_now = time.monotonic()
                # Results only count as implicit liveness on rank 0: send_chunk
                # drops ChunkGenerated on every other rank (the c=2 dedup
                # guard), so a NON-zero rank that is healthily streaming emits
                # ZERO events for the whole stream — its supervisor's hang
                # watchdog then SIGKILLs it after HANG_TIMEOUT of normal
                # decode, and the peer rank dies on ECONNRESET mid-collective
                # (both 2026-07-06 c=2 kills; very likely the original task
                # #25 false-positive too). Non-zero ranks therefore heartbeat
                # unconditionally, throttled to one status re-emit per 15 s.
                if _n_results_this_cycle > 0 and self.device_rank == 0:
                    self._last_hb_monotonic = _hb_now
                elif _hb_now - getattr(self, "_last_hb_monotonic", 0.0) >= 15.0:
                    self.update_status(self.current_status)
                    self._last_hb_monotonic = _hb_now

            if _runner_probe:
                _t_loop_end = time.perf_counter()
                # total = step + send_chunks + finished_pop + queue check
                _step_ns = int((_t_step_end - _t_step_start) * 1e9)
                _send_ns = int((_t_loop_end - _t_step_end) * 1e9)
                _total_ns = int((_t_loop_end - _probe_last_total_start) * 1e9)
                _probe_last_total_start = _t_loop_end
                _probe_cycle_count += 1
                _probe_sum_step_ns += _step_ns
                _probe_sum_send_ns += _send_ns
                _probe_sum_total_ns += _total_ns
                if _probe_cycle_count % _probe_log_every == 0:
                    n = _probe_cycle_count
                    sys.stderr.write(
                        f"[RUNNER_LOOP pid={_os.getpid()}] "
                        f"cycles={n} ntasks={_n_results_this_cycle} "
                        f"avg_step_ms={_probe_sum_step_ns / n / 1e6:.2f} "
                        f"avg_send_ms={_probe_sum_send_ns / n / 1e6:.2f} "
                        f"avg_total_ms={_probe_sum_total_ns / n / 1e6:.2f}\n"
                    )
                    sys.stderr.flush()

            try:
                item = self._work_queue.get_nowait()
            except queue.Empty:
                continue
            if isinstance(item, _TaskStreamClosed):
                return ExitCode.Shutdown
            if isinstance(item, PrefillTask):
                self._serve_prefill(item)
                continue
            if item.task_id in self.seen:
                logger.warning("repeat task - potential error")
                continue
            self.seen.add(item.task_id)
            match item:
                case TextGeneration() | ImageGeneration() | ImageEdits():
                    # Admission gate (2026-07-19, root-caused the 2026-07-18
                    # PP stream-never-closed hang -- see the deque comment
                    # near self._deferred_gen_tasks' declaration for the
                    # full story). PP mode's speculative decode path keeps
                    # per-request state in singular ExoBatchGenerator
                    # instance attributes; admitting a 2nd concurrent
                    # generation task while one is active silently
                    # corrupts/orphans the first. EXO_MAX_CONCURRENT_REQUESTS
                    # is forced to 1 for Pipeline sharding in start_cluster.sh
                    # specifically so this gate actually enforces "PP is
                    # single-request-only" instead of that constraint being
                    # documentation-only. Defer rather than reject: the task
                    # is already ack'd into `self.seen` (dedup-safe) and
                    # waits in `_deferred_gen_tasks` until a slot frees up
                    # (drained right after `finished` tasks are popped,
                    # above in this same loop).
                    if len(self.active_tasks) < EXO_MAX_CONCURRENT_REQUESTS:
                        self._dispatch_generation_task(item)
                    else:
                        logger.info(
                            f"deferring task {item.task_id} -- at concurrency "
                            f"limit ({len(self.active_tasks)}/"
                            f"{EXO_MAX_CONCURRENT_REQUESTS} active)"
                        )
                        self._queue_deferred_task(item)
                case Shutdown():
                    self.shutdown(item)
                    return ExitCode.Shutdown
                case _:
                    raise ValueError(
                        f"Received {item.__class__.__name__} outside of state machine in {self.current_status=}"
                    )

        # All active tasks drained → runner is going idle. Reclaim the MLX
        # caching allocator pool now so the freed prefill/decode working set
        # returns to the OS instead of sitting as resident standby that inflates
        # the reported memory (see _RECLAIM_ON_IDLE). This runs ONLY on the
        # idle transition, never inside the per-token decode loop, so there is
        # no steady-state throughput cost. gc.collect() first breaks the MLX
        # array-graph ref cycles so clear_cache can actually release the buffers.
        self._task_class_cache.clear()
        if _RECLAIM_ON_IDLE:
            try:
                import mlx.core as mx

                gc.collect()
                mx.clear_cache()
                logger.info("runner idle: reclaimed MLX allocator pool")
            except Exception:
                logger.debug("idle reclaim failed", exc_info=True)

        self.update_status(RunnerReady(prefill_server_port=self._prefill_server_port))
        logger.info("runner ready")

        return ExitCode.AllTasksComplete

    def send_chunk(
        self,
        chunk: Chunk,
        command_id: CommandId,
    ):
        assert isinstance(self.generator, Engine)
        # CRITICAL: only rank 0 emits ChunkGenerated. Both ranks run the
        # full TP forward and reach this method on every accepted token; if
        # both send, the API receives every token twice and the user sees
        # 'FALCONFALCON-MERCURY-MERCURY-7749-7749' instead of
        # 'FALCON-MERCURY-7749'. Upstream removed this guard
        # (origin/main@2026-05-25); we keep it because our TP-on-2-machines
        # topology requires deduplication at the emission point.
        if self.device_rank != 0:
            return
        self.event_sender.send(ChunkGenerated(command_id=command_id, chunk=chunk))
