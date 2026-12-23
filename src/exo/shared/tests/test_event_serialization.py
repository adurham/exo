from exo.shared.models.model_cards import ModelId
from exo.shared.types.chunks import ErrorChunk
from exo.shared.types.common import NodeId, SessionId, SystemId
from exo.shared.types.events import LocalForwarderEvent, RunnerStatusUpdated
from exo.shared.types.serving import ServeFrame, serve_frames
from exo.shared.types.worker.runners import RunnerFailed, RunnerId
from exo.worker.runner.diagnostics import (
    KnownRunnerDiagnostic,
    RunnerMetalGpuTimeout,
    RunnerRingSocketReceivingError,
)


def _diagnostics() -> list[KnownRunnerDiagnostic]:
    return [
        RunnerMetalGpuTimeout(
            message=(
                "[METAL] Command buffer execution failed: Caused GPU Timeout "
                "Error (00000002:kIOGPUCommandBufferCallbackErrorTimeout)"
            ),
            evidence=("stderr line 1", "stderr line 2"),
        ),
        RunnerRingSocketReceivingError(
            message="[ring] Receiving from socket 7 failed with errno 54",
            evidence=(),
            error_number=54,
            error_name="ECONNRESET",
            error_description="Connection reset by peer",
        ),
    ]


def test_runner_failure_with_diagnostics_roundtrip() -> None:
    """LocalForwarderEvent → JSON → LocalForwarderEvent with runner diagnostics.

    Regression test: TaggedModel's wrap-validator re-validates the parsed
    JSON payload in Python mode, where a strict ``tuple[str, ...]`` field
    rejected the JSON array (a ``list``). Every node receiving an event
    that carried a diagnostic (e.g. the one emitted when a degenerating
    stream is killed for a GPU timeout) then died on an unhandled
    ValidationError in the router — taking the whole cluster down.
    """
    event = LocalForwarderEvent(
        origin_idx=1,
        origin=SystemId("test-system"),
        session=SessionId(master_node_id=NodeId("node-a"), election_clock=1),
        event=RunnerStatusUpdated(
            runner_id=RunnerId("02684512-c859-4ffa-8771-2aaaaaaaaaaa"),
            runner_status=RunnerFailed(
                error_message="Runner shutdown before completing command",
                diagnostics=_diagnostics(),
            ),
        ),
    )

    restored = LocalForwarderEvent.model_validate_json(event.model_dump_json())

    assert restored == event
    assert restored.model_dump_json() == event.model_dump_json()


def test_error_chunk_with_diagnostics_roundtrip() -> None:
    """The same diagnostics on a request's stream, one JSON line from the node that runs it to
    the API (the ErrorChunk was an event every node read while requests went through the
    master)."""
    frame: ServeFrame = ErrorChunk(
        model=ModelId("mlx-community/DeepSeek-V4-Flash"),
        error_message="Runner shutdown before completing command",
        diagnostics=_diagnostics(),
    )

    line = serve_frames.dump_json(frame)

    assert serve_frames.validate_json(line) == frame
    assert serve_frames.dump_json(serve_frames.validate_json(line)) == line
