"""A fault of the link between an instance's nodes, in the middle of an answer (adurham fork)"""

import time

import pytest

from exo.shared.types.events import TaskStatusUpdated
from exo.shared.types.tasks import TaskStatus
from exo.shared.types.worker.runner_response import GenerationResponse
from exo.worker.runner.llm_inference import batch_generator

from . import test_concurrency_admission_gate as gate


class _Link(gate.MockGroup):
    def __init__(self) -> None:
        self.reconnects = 0

    def reconnect(self) -> None:
        self.reconnects += 1


class _FailsOnce(gate.HoldingExoBatchGenerator):
    failed = False

    def step(self) -> list[tuple[int, GenerationResponse]]:
        if not self.failed:
            self.failed = True
            # What the node tells the runner meanwhile has arrived by then
            time.sleep(0.3)
            raise RuntimeError(
                "[jaccl] all_reduce STALLED rank=0 (no forward progress)"
            )
        return super().step()

    def reset_after_reconnect(self) -> list[int]:
        self._held.clear()
        return [0]


@pytest.fixture
def link(monkeypatch: pytest.MonkeyPatch) -> _Link:
    link = _Link()
    monkeypatch.setattr(gate, "MockGroup", lambda: link)
    monkeypatch.setattr(gate, "HoldingExoBatchGenerator", _FailsOnce)
    return link


def test_the_runner_reconnects_and_serves_the_next_request(
    link: _Link, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Told to stop once the second request is done
    monkeypatch.setattr(gate, "TASK_A_ID", gate.TASK_B_ID)
    events, _ = gate._run_with_gate(monkeypatch, max_concurrent=1)  # pyright: ignore[reportPrivateUsage]
    assert link.reconnects == 1
    ended = {
        event.task_id: event.task_status
        for event in events
        if isinstance(event, TaskStatusUpdated)
        and event.task_status in (TaskStatus.Complete, TaskStatus.Failed)
    }
    assert ended[gate.CHAT_TASK_A.task_id] == TaskStatus.Failed
    assert ended[gate.CHAT_TASK_B.task_id] == TaskStatus.Complete


def test_the_link_is_not_mended_under_a_model_that_is_split_by_layers(
    link: _Link, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What its nodes had under way would go over the mended link, and break it again: on the
    Studios it did. The runner ends, on both nodes, and the model is loaded anew."""
    monkeypatch.setattr(batch_generator, "split_by_layers", lambda _: object())
    with pytest.raises(RuntimeError, match="STALLED"):
        gate._run_with_gate(monkeypatch, max_concurrent=1)  # pyright: ignore[reportPrivateUsage]
    assert link.reconnects == 0


def test_a_runner_told_to_stop_does_not_reconnect(
    link: _Link, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its instance is gone, because the other node is: to a game, say. The attempt would last
    until this process is killed, which leaves its RDMA connection open."""
    monkeypatch.setattr(gate, "CHAT_TASK_B", gate.SHUTDOWN_TASK)
    with pytest.raises(RuntimeError, match="STALLED"):
        gate._run_with_gate(monkeypatch, max_concurrent=1)  # pyright: ignore[reportPrivateUsage]
    assert link.reconnects == 0
