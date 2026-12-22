"""Runner admission priority/reserve tests (EXO_PRIORITY_QUEUE).

Drives Runner._take_next_deferred_task / _queue_deferred_task on a bare
Runner object with fake TextGeneration-shaped tasks; no engine/model needed.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import exo.worker.runner.runner as runner_mod
from exo.shared.request_priority import PriorityTaskQueue
from exo.worker.runner.runner import Runner

_ENV_KNOBS = (
    "EXO_PRIORITY_QUEUE",
    "EXO_INTERACTIVE_RESERVE",
    "EXO_SHORT_RESERVE",
    "EXO_SMALL_PROMPT_TOKENS",
    "EXO_BG_MAX_WAIT_S",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV_KNOBS:
        monkeypatch.delenv(name, raising=False)


def _task(
    task_id: str, request_class: str = "", stream: bool = False
) -> SimpleNamespace:
    return SimpleNamespace(
        task_id=task_id,
        task_params=SimpleNamespace(request_class=request_class, stream=stream),
    )


def _runner(
    *, max_concurrent: int, prompt_tokens: int | None = None
) -> Runner:
    runner = object.__new__(Runner)
    runner.active_tasks = {}
    runner._deferred_gen_tasks = PriorityTaskQueue()
    runner._task_class_cache = {}
    runner.generator = (
        SimpleNamespace(count_prompt_tokens=lambda _params: prompt_tokens)
        if prompt_tokens is not None
        else SimpleNamespace()
    )
    del max_concurrent
    return runner


def _queue(runner: Runner, *tasks: Any) -> None:
    for task in tasks:
        runner._queue_deferred_task(task)


def test_runner_queue_orders_interactive_then_short_then_long(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner(max_concurrent=3)
    monkeypatch.setattr(runner_mod, "EXO_MAX_CONCURRENT_REQUESTS", 3)
    runner.active_tasks = {"a0": _task("a0", "interactive", stream=True)}
    _queue(
        runner,
        _task("long", "background"),
        _task("short", "normal"),
        _task("user", "interactive", stream=True),
    )

    first = runner._take_next_deferred_task()
    assert first is not None and first.task_id == "user"
    runner.active_tasks["user"] = first

    second = runner._take_next_deferred_task()
    assert second is not None and second.task_id == "short"
    runner.active_tasks["short"] = second

    third = runner._take_next_deferred_task()
    assert third is not None and third.task_id == "long"


def test_runner_queue_keeps_interactive_reserved_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner(max_concurrent=2)
    monkeypatch.setattr(runner_mod, "EXO_MAX_CONCURRENT_REQUESTS", 2)
    runner.active_tasks = {"bg1": _task("bg1", "background")}
    _queue(runner, _task("bg2", "background"), _task("user", "interactive"))

    # bg_total = 2 - 1 = 1; the single background row is already running, so
    # only the interactive request may pass (max_rank 0).
    picked = runner._take_next_deferred_task()
    assert picked is not None and picked.task_id == "user"
    runner.active_tasks["user"] = picked

    # Both slots full -> background cannot take the reserved slot.
    assert runner._take_next_deferred_task() is None


def test_runner_queue_keeps_short_reserved_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner(max_concurrent=3)
    monkeypatch.setattr(runner_mod, "EXO_MAX_CONCURRENT_REQUESTS", 3)
    runner.active_tasks = {"bg1": _task("bg1", "background")}
    _queue(
        runner,
        _task("long2", "background"),
        _task("short1", "normal"),
    )

    # bg_total=2, long_total=1; one long bg row already runs -> long quota 0,
    # so the short job passes ahead of the queued long job.
    picked = runner._take_next_deferred_task()
    assert picked is not None and picked.task_id == "short1"
    runner.active_tasks["short1"] = picked

    # Background capacity is now exhausted (bg1 + short1 = 2 = bg_total).
    assert runner._take_next_deferred_task() is None


def test_runner_queue_aging_serves_old_background_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner(max_concurrent=4)
    monkeypatch.setattr(runner_mod, "EXO_MAX_CONCURRENT_REQUESTS", 4)
    clock = SimpleNamespace(now=0.0)
    runner._deferred_gen_tasks = PriorityTaskQueue(
        max_bg_wait_s=25.0, clock=lambda: clock.now
    )
    _queue(runner, _task("old-bg", "background"))
    clock.now = 30.0
    _queue(runner, _task("fresh-user", "interactive"))

    picked = runner._take_next_deferred_task()
    assert picked is not None and picked.task_id == "old-bg"


def test_task_classification_labels() -> None:
    runner = _runner(max_concurrent=4, prompt_tokens=900)
    assert runner._task_class_and_short(_task("a", "normal")) == ("normal", True)
    assert runner._task_class_and_short(_task("b", "background")) == (
        "background",
        False,
    )
    assert runner._task_class_and_short(
        _task("c", "interactive", stream=True)
    ) == ("interactive", False)
    # Unlabelled: stream rule + prompt-token estimate for short jobs.
    assert runner._task_class_and_short(_task("d", stream=True)) == (
        "interactive",
        False,
    )
    assert runner._task_class_and_short(_task("e", stream=False)) == (
        "background",
        True,
    )


def test_unlabelled_large_prompt_is_long() -> None:
    runner = _runner(max_concurrent=4, prompt_tokens=5000)
    assert runner._task_class_and_short(_task("e", stream=False)) == (
        "background",
        False,
    )


def test_priority_disabled_is_fifo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_PRIORITY_QUEUE", "0")
    runner = _runner(max_concurrent=4)
    monkeypatch.setattr(runner_mod, "EXO_MAX_CONCURRENT_REQUESTS", 4)
    _queue(
        runner,
        _task("long", "background"),
        _task("user", "interactive"),
    )
    picked = runner._take_next_deferred_task()
    assert picked is not None and picked.task_id == "long"
