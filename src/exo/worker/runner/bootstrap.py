import ctypes
import gc
import multiprocessing
import os
import resource
import signal
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from typing import Any, Self, cast

import loguru

from exo.shared.types.events import Event, RunnerEvent
from exo.shared.types.tasks import Task, TaskId
from exo.shared.types.worker.instances import (
    BoundInstance,
    Instance,
    MlxJacclInstance,
)
from exo.utils.channels import ClosedResourceError, MpReceiver, MpSender
from exo.worker.engines.base import Builder
from exo.worker.engines.mlx.models.spec_registry import fast_synch_allowed

logger: "loguru.Logger" = loguru.logger


@dataclass(frozen=True)
class RunnerTerminationError:
    """Records the cause of a runner subprocess termination.

    Sent back from the runner to the parent supervisor via the event
    channel just before the runner exits. The supervisor uses this to
    decide whether to restart the runner or fail the instance.
    """

    exception_type: str
    exception_message: str
    exception_repr: str
    traceback: str

    @classmethod
    def from_exception(cls, e: Exception) -> Self:
        return cls(
            exception_type=type(e).__qualname__,
            exception_message=str(e),
            exception_repr=repr(e),
            traceback="".join(
                traceback.TracebackException.from_exception(e).format(chain=True)
            ),
        )

    def __str__(self) -> str:
        return f"{self.exception_type}: {self.exception_message}\n{self.traceback}"


# QoS classes from <sys/qos.h>. Apple's documented values for
# pthread_set_qos_class_self_np().
_QOS_CLASSES = {
    "user_interactive": 0x21,
    "user_initiated": 0x19,
    "default": 0x15,
    "utility": 0x11,
    "background": 0x09,
}


def _set_self_qos_class_darwin(qos_class_name: str) -> None:
    """Pin the calling thread's QoS class on macOS via pthread_set_qos_class_self_np.

    On a multi-runner Mac Studio, sibling Python processes can drift to
    different QoS classes under contention; macOS may then deprioritize
    one of them, producing a stratified throughput pattern. Pinning each
    runner to user_initiated at startup keeps them on equal footing.

    No-op on non-Darwin platforms or if the API is unavailable.
    """
    if sys.platform != "darwin":
        return
    qos_value = _QOS_CLASSES.get(qos_class_name.lower())
    if qos_value is None:
        logger.warning(
            f"Unknown EXO_RUNNER_QOS={qos_class_name!r}; "
            f"valid values: {sorted(_QOS_CLASSES.keys())}. Skipping QoS pin."
        )
        return
    try:
        libsystem = ctypes.CDLL("/usr/lib/libSystem.dylib", use_errno=True)
        # int pthread_set_qos_class_self_np(qos_class_t qos_class, int relative_priority)
        fn = libsystem.pthread_set_qos_class_self_np
        fn.argtypes = [ctypes.c_uint, ctypes.c_int]
        fn.restype = ctypes.c_int
        rc = int(fn(qos_value, 0))  # pyright: ignore[reportAny]
        if rc != 0:
            err = ctypes.get_errno()
            logger.warning(
                f"pthread_set_qos_class_self_np({qos_class_name}) failed: rc={rc} errno={err}"
            )
            return
        logger.info(f"Runner QoS class pinned to {qos_class_name}")
    except OSError as e:
        logger.warning(f"Could not load libSystem to set QoS class: {e}")
    except AttributeError:
        logger.warning(
            "pthread_set_qos_class_self_np unavailable on this libSystem; skipping QoS pin"
        )


def _maybe_register_profiler_hook() -> None:
    """Install an mlx-lm profiler hook based on ``EXO_PROFILER`` / ``EXO_PROFILER_LEVEL``.

    ``EXO_PROFILER`` is a comma-separated list of hook variants:
      * ``spans`` — per-span wall-time accumulator (replaces the old
        ``EXO_MINIMAX_TRACE``); dumps on SIGUSR1 / atexit.
      * ``layer_memory`` — per-layer Metal memory snapshots (replaces the
        old ``EXO_PROFILE_LAYERS``); ``EXO_PROFILER_LEVEL=2`` adds pre-layer
        snapshots in addition to the post-layer ones.

    Unset / empty ⇒ no hook registered, all calls short-circuit to no-ops.
    """
    raw = os.environ.get("EXO_PROFILER", "").strip()
    if not raw:
        return

    requested = {p.strip().lower() for p in raw.split(",") if p.strip()}
    valid = {"spans", "layer_memory"}
    unknown = requested - valid
    if unknown:
        logger.warning(
            f"Unknown EXO_PROFILER variants {sorted(unknown)}; valid: "
            f"{sorted(valid)}. Skipping unknown."
        )
    requested &= valid
    if not requested:
        return

    try:
        from mlx_lm.profiler import (
            CompositeHook,
            MemorySnapshotHook,
            SpanProfilerHook,
            install_signal_dump,
            register,
        )
    except ImportError as e:
        logger.warning(f"Profiler hook unavailable in mlx-lm: {e}")
        return

    hooks: list[object] = []
    span_hook: SpanProfilerHook | None = None
    if "spans" in requested:
        span_hook = SpanProfilerHook()
        hooks.append(span_hook)
    if "layer_memory" in requested:
        level = int(os.environ.get("EXO_PROFILER_LEVEL", "1"))
        hooks.append(MemorySnapshotHook(level=level))

    if not hooks:
        return

    if len(hooks) == 1:
        register(hooks[0])  # pyright: ignore[reportArgumentType]
    else:
        register(CompositeHook(*hooks))  # pyright: ignore[reportArgumentType]

    if span_hook is not None:
        install_signal_dump(span_hook)
    logger.info(f"mlx-lm profiler hook registered: {sorted(requested)}")


def _release_gpu_memory_before_exit() -> None:
    """Free the model's Metal buffers BEFORE the process exits.

    The caller must have dropped its builder/runner references first — this
    only collects and returns the pool. A runner that merely unwinds on
    SIGTERM leaves its ~60-80 GB of wired Metal pages to be reclaimed
    post-mortem by the kernel — observed as ~a minute of depressed
    ``ramAvailable`` after a kill, during which a quick relaunch's JIT
    placement 503s ("no admissible placement"); and once (2026-07-09, m4-2)
    as 61 GB orphaned in the compressor with no owning process, needing a
    reboot. Dropping the model graph, draining in-flight command buffers,
    and clearing the MLX allocator pool here — while the process is still
    alive — releases the buffers back to the OS deterministically instead.
    Best-effort: any failure (including a second SIGTERM landing as
    SystemExit mid-release) falls back to the old exit-time reclaim.
    """
    try:
        # Break MLX array-graph ref cycles so the freed model graph actually
        # lands in the allocator pool (same discipline as the idle-transition
        # reclaim in runner.py).
        gc.collect()

        import mlx.core as mx

        # Drain in-flight command buffers so their buffers are releasable,
        # then return the whole pool to the OS.
        mx.synchronize()
        mx.clear_cache()
        logger.info("Released MLX buffers before exit")
    except BaseException as e:  # noqa: BLE001
        logger.warning(f"Best-effort MLX buffer release on exit failed: {e!r}")


def use_fast_synch(instance: Instance, override: str | None) -> bool:
    """Whether MLX should synchronise its CPU and GPU work by spinning on shared memory.

    It saves latency on every hand-over between the GPU and the CPU, which an RDMA
    (JACCL) instance makes for each collective. Over the TCP ring it makes no measurable
    difference to a model's speed, and it breaks down when two runners share a Mac's GPU:
    both models slow to a crawl, the ring fails with EFAULT, or the GPU deadlocks.
    A model family can turn it off for its models (FamilySpec.fast_synch).
    `--fast-synch` / `--no-fast-synch` (EXO_FAST_SYNCH) override the choice.
    """
    # adurham fork: start_cluster.sh exports EXO_FAST_SYNCH=1, so accept 1/0 as
    # aliases. Without this, "1" fell through to the instance-type rule and
    # silently turned fast synch OFF for ring instances (deployed: always on).
    if override in ("true", "1"):
        return True
    if override in ("false", "0"):
        return False
    # adurham fork: a family's rule is about its own model code, so it doesn't apply to a card
    # with an engine of its own (dsv41, which was built and measured with fast synch).
    return isinstance(instance, MlxJacclInstance) and all(
        shard.model_card.engine is not None
        or fast_synch_allowed(shard.model_card.model_type)
        for shard in instance.shard_assignments.runner_to_shard.values()
    )


# How long an orphaned runner may take to unwind after SIGTERM before it is ended outright:
# the dsv41 shutdown park's window (15 s) and a margin.
_ORPHAN_GRACE_SECONDS = 20.0


def exit_with_parent() -> None:
    """End this process as soon as the process that started it (the node) is gone.

    A runner waits on pipes to its node, and holds both ends of them, so it never sees an end
    of file when the node dies: killed with SIGKILL (a crash, or the OS ending it), exo leaves
    its runners running for good, each holding its model's memory, and a restarted exo can't
    load the model. multiprocessing gives a spawned process the read end of a pipe whose write
    end only its parent holds, while the parent's Process object for it is open (it can't be
    closed, nor collected, while the child runs): `parent_process().join()` returns when the
    parent dies, and not before, so this can't fire while the node lives.

    The thread needs the GIL to exit. A runner inside native code that holds it exits only once
    that call returns: a lower rank orphaned in MLX's ring set-up, which waits in accept with
    the GIL held (JACCL's set-up may too), keeps its process and the instance's port, though no
    model memory. A watcher that doesn't need the GIL would close that gap."""
    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def watch() -> None:
        parent.join()
        # adurham fork: unwind as on SIGTERM first. os._exit runs no destructors, so a runner
        # with live RDMA queue pairs would leak them on the Thunderbolt NIC, which wedges
        # Apple's stack until a reboot (see _graceful_sigterm in entrypoint). Without a
        # handler (or before it is installed) SIGTERM ends the process right here.
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(_ORPHAN_GRACE_SECONDS)
        # Still here: stuck in native code. No one is left to tell or to clean up for: the
        # node's memory and GPU state go with this process, and its resource tracker releases
        # its semaphores once it is gone
        os._exit(1)

    threading.Thread(target=watch, name="exit-with-parent", daemon=True).start()


def entrypoint(
    bound_instance: BoundInstance,
    event_sender: MpSender[Event | RunnerTerminationError],
    task_receiver: MpReceiver[Task],
    cancel_receiver: MpReceiver[TaskId],
    _logger: "loguru.Logger",
    refused: str | None = None,
) -> None:
    """`refused` is why this runner must not start (its model's environment file can't be used):
    it is reported as any other failure of a runner is (adurham fork)."""
    global logger
    logger = _logger

    exit_with_parent()

    # Graceful SIGTERM → clean interpreter exit. Exo runners hold live
    # RoCE/RDMA queue pairs (jaccl TP). The C++ JACCLGroup/Connection objects
    # live in a function-static map (mlx distributed.cpp:142) whose destructors
    # (destroy_qp/dealloc_pd/close_device) only run on a NORMAL process exit.
    # Python's default SIGTERM disposition terminates the process WITHOUT
    # running atexit/static destructors → the QPs are leaked on the Thunderbolt
    # NIC, which accumulates and wedges the Apple TB stack ("No device
    # connected", needs an OS reboot). By translating SIGTERM into SystemExit
    # we unwind cleanly: the try/finally below runs, the interpreter exits
    # normally, and the C++ static destructors free the RDMA resources.
    # (root cause: warm-mem fact 526; 2026-06-08)
    def _graceful_sigterm(_signum, _frame):
        logger.info("Runner received SIGTERM — exiting cleanly to tear down RDMA.")
        raise SystemExit(0)

    # Plan §G3: park-on-shutdown is a DEFAULT-OFF fast path. With the gate unset
    # the handler above is installed UNCHANGED (exact pre-G3 behaviour). With it
    # armed, a ShutdownSignal is installed for SIGTERM (+SIGINT): it records the
    # request and lets the runner's main loop drive the drain / abort /
    # force-checkpoint sequence, unwinding directly (the SystemExit above) ONLY
    # when the signal lands before that loop exists (during builder setup / load),
    # so the RDMA-teardown guarantee is preserved in every case. Duplicate signals
    # are idempotent no-ops.
    from exo.worker.engines.mlx.dsv41.shutdown import (
        ShutdownSignal,
        shutdown_park_enabled,
    )

    shutdown_signal: Any = None
    if shutdown_park_enabled():
        shutdown_signal = ShutdownSignal(park=True)
        shutdown_signal.install()
        logger.info("[DSV41] §G3 park-on-shutdown armed (EXO_DSV41_SHUTDOWN_PARK=1).")
    else:
        try:
            signal.signal(signal.SIGTERM, _graceful_sigterm)
        except (ValueError, OSError):
            # Not on the main thread (shouldn't happen for the runner entrypoint),
            # or signals unavailable — non-fatal; fall back to default disposition.
            logger.warning("Could not install SIGTERM handler in runner entrypoint.")

    # Live Python-stack dumper for the PP+DSpark decode-loop stall investigation
    # (2026-07-21). `sample <pid>` only shows the native C stack (mostly opaque
    # core.cpython-313-darwin.so frames) once execution is inside MLX's C++
    # eval()/Event::wait() -- it can't show WHICH Python call chain got there
    # or which array/spec-cycle is being awaited. faulthandler.dump_traceback
    # walks Python thread states directly via the signal handler WITHOUT
    # needing the GIL, so it still works even while the main thread is parked
    # inside a C++ nanosleep loop (confirmed by a second-opinion consult during
    # this investigation -- py-spy needs sudo on macOS and doesn't support
    # --native there either, so this is the more portable option).
    #
    # Gated behind a MARKER FILE (/tmp/exo_faulthandler_enabled), not an env
    # var: an earlier attempt at EXO_RUNNER_FAULTHANDLER=1 forwarded through
    # start_cluster.sh's env allowlist silently never reached the runner
    # subprocess despite the forwarding line being structurally identical to
    # a working one (root cause never pinned down). A marker file can be
    # `touch`ed directly on each node's filesystem over SSH at any time,
    # completely sidestepping the launcher's env plumbing -- no relaunch
    # needed to arm/disarm it on a FUTURE runner start, though the CURRENT
    # process only reads this once at entrypoint() time, so a runner that's
    # already running needs one restart to pick this specific check up. An
    # armed-but-unfired SIGUSR1 handler costs ~nothing until triggered, so
    # checking this near-unconditionally on every runner start is safe.
    if os.path.exists("/tmp/exo_faulthandler_enabled"):
        import faulthandler

        _fh_path = f"/tmp/faulthandler_dump_{os.getpid()}.txt"
        try:
            # File must stay open for the life of the process -- faulthandler
            # writes to it later, asynchronously, on receipt of SIGUSR1. A
            # `with` block would close it immediately after this line.
            _fh_file = open(_fh_path, "a")  # noqa: SIM115
            faulthandler.register(
                signal.SIGUSR1, file=_fh_file, all_threads=True, chain=False
            )
            logger.info(
                f"faulthandler registered on SIGUSR1 (dumps to {_fh_path}) "
                "for live stall Python-stack capture."
            )
        except (ValueError, OSError) as e:
            logger.warning(f"Could not register faulthandler on SIGUSR1: {e}")

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(max(soft, 2048), hard), hard))

    # Enable core dumps when EXO_RUNNER_COREDUMP=1. Defaults to off; gated
    # because production cores can pin tens of GB of address space to disk
    # on a SEGV. Pair with `sudo chmod 1777 /cores/` (or sysctl
    # kern.corefile=<writable-path>) so the unprivileged runner can land
    # the file.
    if os.environ.get("EXO_RUNNER_COREDUMP") == "1":
        try:
            resource.setrlimit(
                resource.RLIMIT_CORE,
                (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
            )
            logger.info("Core dumps enabled (RLIMIT_CORE=unlimited)")
        except (ValueError, OSError) as e:
            logger.warning(f"Failed to raise RLIMIT_CORE: {e}")

    # Pin QoS so siblings on the same machine don't drift apart under contention.
    # Defaults to user_initiated on Darwin; set EXO_RUNNER_QOS=off to disable.
    qos_choice = os.environ.get("EXO_RUNNER_QOS", "user_initiated")
    if qos_choice.lower() != "off":
        _set_self_qos_class_darwin(qos_choice)

    fast_synch = use_fast_synch(
        bound_instance.instance, os.environ.get("EXO_FAST_SYNCH")
    )
    os.environ["MLX_METAL_FAST_SYNCH"] = "1" if fast_synch else "0"

    logger.info(f"Fast synch flag: {os.environ['MLX_METAL_FAST_SYNCH']}")

    _maybe_register_profiler_hook()

    # Downcast the union-typed sender to MpSender[RunnerEvent] for the internal
    # Builder/Runner machinery that only knows RunnerEvent. MpSender is variant-
    # safe in practice; the cast is just to appease the type checker.
    event_sender_downcast: MpSender[RunnerEvent] = cast(
        MpSender[RunnerEvent], event_sender
    )

    # Import main after setting global logger - this lets us just import logger from this module
    try:
        if refused is not None:
            raise RuntimeError(refused)
        from exo.worker.runner.runner import Runner

        builder: Builder | None

        if bound_instance.is_image_model:
            from exo.worker.engines.image.builder import MfluxBuilder

            builder = MfluxBuilder(
                event_sender_downcast, cancel_receiver, bound_instance.bound_shard
            )
        else:
            from exo.worker.engines.mlx.patches import apply_mlx_patches

            apply_mlx_patches()

            # Engine dispatch for the MLX family. The DSv4.1 (EXL3) engine and
            # the generic MlxBuilder differ only in load/build; the card's
            # ``engine`` field picks between them (see
            # exo.worker.engines.mlx.dsv41.dispatch).
            from exo.worker.engines.mlx.dsv41.dispatch import make_mlx_family_builder

            # evil sharing of the event sender
            builder = make_mlx_family_builder(
                bound_instance,
                event_sender=event_sender_downcast,
                cancel_receiver=cancel_receiver,
            )
        runner = Runner(bound_instance, builder, event_sender_downcast, task_receiver)
        if shutdown_signal is not None:
            # §G3: hand the runner the signal state; with it set (park armed) the
            # idle wait is bounded and main() runs the shutdown sequence.
            runner._shutdown_state = shutdown_signal
        runner.main()

    except ClosedResourceError:
        logger.warning("Runner communication closed unexpectedly")
    except Exception as e:
        # Use plain traceback.format_exc() instead of logger.opt(exception=e),
        # which invokes loguru's better_exceptions diagnose pass. That pass
        # introspects every frame's locals; with Hermes-sized payloads
        # (large prompts + tool definitions in the local scope) it deadlocks
        # for minutes inside _format_value, freezing the runner mid-crash.
        # While the runner hangs in the formatter, the peer rank busy-polls
        # the RDMA collective forever — wedging the entire cluster on what
        # should have been a clean runner-restart cycle.
        #
        # ExceptionGroup unwrap: traceback.format_exc() collapses
        # BaseExceptionGroup sub-exception tracebacks (shows only the group
        # wrapper, hiding the real generation frame). Recurse into the group
        # and format each leaf sub-exception's traceback so the actual source
        # line surfaces. Critical for diagnosing TaskGroup-wrapped generation
        # crashes (e.g. Qwen3.6 vanilla-path 'dictionary changed size').
        def _format_with_subexc(exc: BaseException) -> str:
            tb = "".join(
                traceback.TracebackException.from_exception(
                    exc, capture_locals=False
                ).format(chain=True)
            )
            if isinstance(exc, BaseExceptionGroup):
                for sub in exc.exceptions:
                    tb += "\n--- sub-exception ---\n" + _format_with_subexc(sub)
            return tb

        logger.warning(
            f"Runner {bound_instance.bound_runner_id} crashed with critical exception {e}\n"
            f"{_format_with_subexc(e)}"
        )
        # Notify the supervisor with the upstream-style RunnerTerminationError.
        # Supervisor (~/repos/exo/src/exo/worker/runner/supervisor.py) catches
        # this and constructs the RunnerFailed status itself with the right
        # diagnostics field (which is now required on RunnerFailed).
        event_sender.send(RunnerTerminationError.from_exception(e))
    finally:
        # Unbind this frame's builder/runner references — the last strong
        # refs to the engine + model graph — so the pre-exit release below
        # can actually return the model's Metal buffers to the OS.
        builder = None
        runner = None
        _release_gpu_memory_before_exit()
        try:
            event_sender.close()
            task_receiver.close()
        finally:
            event_sender.join()
            task_receiver.join()
            logger.info("bye from the runner")
