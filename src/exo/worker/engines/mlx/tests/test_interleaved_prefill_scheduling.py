"""Scheduling-level tests for decode-during-prefill in ExoBatchGenerator.

Exercises ``_advance_interleaved_prefill`` / ``_interleave_deferral`` /
``_reserve_mlx_uid`` on a bare ``object.__new__(ExoBatchGenerator)`` with
fake drivers: no model, no mlx compute.  Pins the fork's cadence:
EXO_DECODE_PER_PREFILL=16 decode steps per EXO_PREFILL_CAP_ACTIVE=512-token
chunk while an interactive row decodes; 4 decode steps per full chunk when
only background rows decode; full speed with no decoders; priority-ordered
prefill selection; and cleanup on cancel/failure.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import pytest

from exo.worker.engines.mlx.generator.batch_generate import (
    ExoBatchGenerator,
    _PendingInterleavedPrefill,
    _tokens_each,
)
from exo.worker.engines.mlx.generator.generate import PrefillCancelled

_ENV_KNOBS = (
    "EXO_DECODE_PER_PREFILL",
    "EXO_PREFILL_CAP_ACTIVE",
    "EXO_BG_DECODE_PER_PREFILL",
    "EXO_EQUALS_SHARE",
    "EXO_PRIORITY_QUEUE",
    "EXO_BG_MAX_WAIT_S",
    "EXO_INTERACTIVE_RESERVE",
    "EXO_SHORT_RESERVE",
    "EXO_SMALL_PROMPT_TOKENS",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV_KNOBS:
        monkeypatch.delenv(name, raising=False)


class _FakeDriver:
    def __init__(
        self, finish_after: int = 1, fail: BaseException | None = None
    ) -> None:
        self.finish_after = finish_after
        self.fail = fail
        self.calls: list[int] = []

    def advance(self, chunk_tokens: int | None = None) -> bool:
        self.calls.append(int(chunk_tokens or 0))
        if self.fail is not None:
            raise self.fail
        return len(self.calls) >= self.finish_after

    def result(self) -> tuple[float, int, list[Any]]:
        return (42.0, 7, [])


def _task(request_class: str, stream: bool) -> SimpleNamespace:
    return SimpleNamespace(
        task_params=SimpleNamespace(request_class=request_class, stream=stream)
    )


def _entry(
    uid: int,
    driver: _FakeDriver,
    *,
    request_class: str = "background",
    is_short: bool = False,
    queued_at: float | None = None,
) -> tuple[_PendingInterleavedPrefill, list[tuple[float, int, list[Any]]]]:
    finalized: list[tuple[float, int, list[Any]]] = []
    entry = _PendingInterleavedPrefill(
        uid=uid,
        driver=driver,  # type: ignore[arg-type]
        finalize=lambda tps, n, snaps: finalized.append((tps, n, snaps)),
        request_class=request_class,
        is_short=is_short,
        prompt_tokens=1000,
        queued_at=time.monotonic() if queued_at is None else queued_at,
    )
    return entry, finalized


def _bare_generator() -> ExoBatchGenerator:
    gen = object.__new__(ExoBatchGenerator)
    gen.model = SimpleNamespace(layers=[])
    gen.group = None
    gen._pp_spec_active = False
    gen._batched_decode_active = False
    gen._mlx_gen = SimpleNamespace(_uid_count=5, prefill_step_size=4096)
    gen.prefill_step_size = None
    gen._active_tasks = {}
    gen._pending_prefills = []
    gen._interleave_decode_steps = 0
    gen._update_fence_arming = lambda: None  # type: ignore[method-assign]
    return gen


def test_interactive_decoder_gets_16_decodes_per_512_chunk() -> None:
    gen = _bare_generator()
    gen._active_tasks = {1: _task("interactive", True)}
    driver = _FakeDriver(finish_after=2)
    entry, finalized = _entry(7, driver, request_class="background")
    gen._pending_prefills = [entry]

    for _ in range(15):
        gen._advance_interleaved_prefill()
    assert driver.calls == []
    gen._advance_interleaved_prefill()
    assert driver.calls == [512]
    assert finalized == []

    for _ in range(15):
        gen._advance_interleaved_prefill()
    assert driver.calls == [512]
    gen._advance_interleaved_prefill()
    assert driver.calls == [512, 512]
    assert finalized == [(42.0, 7, [])]
    assert gen._pending_prefills == []


def test_a_step_with_drafts_counts_for_the_tokens_it_brings() -> None:
    """16 tokens for those who are written, however many steps they take (adurham fork)"""
    gen = _bare_generator()
    gen._active_tasks = {1: _task("interactive", True)}
    driver = _FakeDriver(finish_after=9)
    gen._pending_prefills = [_entry(7, driver)[0]]

    for uids in ([1, 1, 1], [1, 1, 1, 1], [1], [1, 1, 1, 1], [1, 1, 1]):
        gen._advance_interleaved_prefill(_tokens_each(uids))
    assert driver.calls == []
    gen._advance_interleaved_prefill(_tokens_each([1]))
    assert driver.calls == [512]


def test_what_a_step_brought_is_counted_for_each_reply() -> None:
    assert _tokens_each([]) == 1
    assert _tokens_each([3, 5]) == 1
    assert _tokens_each([3, 3, 3, 5]) == 2


def test_background_only_decoders_get_4_decodes_and_full_chunk() -> None:
    gen = _bare_generator()
    gen._active_tasks = {1: _task("background", False)}
    driver = _FakeDriver(finish_after=1)
    entry, finalized = _entry(8, driver, request_class="interactive")
    gen._pending_prefills = [entry]

    for _ in range(3):
        gen._advance_interleaved_prefill()
    assert driver.calls == []
    gen._advance_interleaved_prefill()
    assert driver.calls == [4096]
    assert finalized == [(42.0, 7, [])]


def test_background_decoders_keep_going_beside_a_background_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Until a prompt comes that is more urgent (adurham fork)"""
    monkeypatch.setenv("EXO_EQUALS_SHARE", "1")
    gen = _bare_generator()
    gen._active_tasks = {1: _task("background", False)}
    driver, user_driver = _FakeDriver(finish_after=9), _FakeDriver(finish_after=2)
    gen._pending_prefills = [_entry(8, driver)[0]]

    for _ in range(32):
        gen._advance_interleaved_prefill()
    assert driver.calls == [512, 512]

    gen._pending_prefills.append(_entry(9, user_driver, request_class="interactive")[0])
    for _ in range(8):
        gen._advance_interleaved_prefill()
    assert user_driver.calls == [4096, 4096]
    # It has been read: both are of the same kind again
    for _ in range(16):
        gen._advance_interleaved_prefill()
    assert driver.calls == [512, 512, 512]


def test_no_decoders_advances_every_step_with_full_chunk() -> None:
    gen = _bare_generator()
    driver = _FakeDriver(finish_after=1)
    entry, finalized = _entry(9, driver)
    gen._pending_prefills = [entry]

    gen._advance_interleaved_prefill()
    assert driver.calls == [4096]
    assert finalized == [(42.0, 7, [])]
    assert gen._pending_prefills == []


def test_priority_chooses_interactive_pending_prefill_first() -> None:
    gen = _bare_generator()
    gen._active_tasks = {1: _task("interactive", True)}
    bg_driver = _FakeDriver(finish_after=1)
    user_driver = _FakeDriver(finish_after=1)
    bg_entry, bg_finalized = _entry(10, bg_driver, request_class="background")
    user_entry, user_finalized = _entry(11, user_driver, request_class="interactive")
    gen._pending_prefills = [bg_entry, user_entry]

    for _ in range(16):
        gen._advance_interleaved_prefill()
    assert user_driver.calls == [512]
    assert bg_driver.calls == []
    assert user_finalized == [(42.0, 7, [])]
    assert [p.uid for p in gen._pending_prefills] == [10]

    for _ in range(16):
        gen._advance_interleaved_prefill()
    assert bg_driver.calls == [512]
    assert bg_finalized == [(42.0, 7, [])]
    assert gen._pending_prefills == []


def test_prefill_cancelled_drops_pending_and_the_step_goes_on() -> None:
    """Raised, it would take the tokens with it that this step has for the others. That its
    client is gone is reported by the caller, in the same step."""
    gen = _bare_generator()
    gen._active_tasks = {1: _task("interactive", True)}
    driver = _FakeDriver(finish_after=1, fail=PrefillCancelled())
    entry, finalized = _entry(12, driver)
    other, _ = _entry(13, _FakeDriver(finish_after=99))
    gen._pending_prefills = [entry, other]

    for _ in range(16):
        gen._advance_interleaved_prefill()
    assert len(driver.calls) == 1
    assert gen._pending_prefills == [other]
    assert finalized == []


def test_any_other_failure_of_a_prefill_drops_pending_and_reraises() -> None:
    gen = _bare_generator()
    gen._active_tasks = {1: _task("interactive", True)}
    entry, _finalized = _entry(12, _FakeDriver(fail=RuntimeError("[jaccl] stalled")))
    gen._pending_prefills = [entry]

    with pytest.raises(RuntimeError, match="stalled"):
        for _ in range(16):
            gen._advance_interleaved_prefill()
    assert gen._pending_prefills == []


def test_reserve_mlx_uid_skips_forward() -> None:
    gen = _bare_generator()
    gen._mlx_gen = SimpleNamespace(_uid_count=5)
    assert gen._reserve_mlx_uid() == 5
    assert gen._mlx_gen._uid_count == 6
    assert gen._reserve_mlx_uid() == 6
    assert gen._mlx_gen._uid_count == 7


def test_interleave_supported_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    gen = _bare_generator()
    assert gen._interleave_prefill_supported() is True

    monkeypatch.setenv("EXO_DECODE_PER_PREFILL", "1")
    assert gen._interleave_prefill_supported() is False
    monkeypatch.delenv("EXO_DECODE_PER_PREFILL")
    assert gen._interleave_prefill_supported() is True

    gen.group = SimpleNamespace(size=lambda: 2)  # type: ignore[assignment]
    assert gen._interleave_prefill_supported() is False
    gen.group = None

    gen._batched_decode_active = True
    assert gen._interleave_prefill_supported() is False
    gen._batched_decode_active = False

    gen._mlx_gen = SimpleNamespace(_uid_count=0, mtp=object())
    assert gen._interleave_prefill_supported() is False
    gen._mlx_gen = SimpleNamespace(_uid_count=0, prefill_step_size=4096)
    assert gen._interleave_prefill_supported() is True


def test_interleave_deferral_gate() -> None:
    gen = _bare_generator()
    params = SimpleNamespace(request_class="background", stream=False)

    # Nothing active: synchronous prefill stays the fast path, for one chunk.
    for uncached, deferred in ((10, None), (4096, None), (4097, ("background", False))):
        assert (
            gen._interleave_deferral(
                task_params=params,
                prompt_tokens_len=5000,
                vision=None,
                use_remote=False,
                uncached_tokens=uncached,
            )
            == deferred
        )

    gen._active_tasks = {1: _task("interactive", True)}
    assert gen._interleave_deferral(
        task_params=params,
        prompt_tokens_len=5000,
        vision=None,
        use_remote=False,
    ) == ("background", False)

    normal = SimpleNamespace(request_class="normal", stream=False)
    assert gen._interleave_deferral(
        task_params=normal,
        prompt_tokens_len=5000,
        vision=None,
        use_remote=False,
    ) == ("normal", True)

    interactive = SimpleNamespace(request_class="interactive", stream=True)
    assert gen._interleave_deferral(
        task_params=interactive,
        prompt_tokens_len=10,
        vision=None,
        use_remote=False,
    ) == ("interactive", False)

    # Vision / remote-prefill requests always keep the synchronous path.
    assert (
        gen._interleave_deferral(
            task_params=params,
            prompt_tokens_len=5000,
            vision=object(),  # type: ignore[arg-type]
            use_remote=False,
        )
        is None
    )
    assert (
        gen._interleave_deferral(
            task_params=params,
            prompt_tokens_len=5000,
            vision=None,
            use_remote=True,
        )
        is None
    )


def test_prompts_that_arrive_together_use_the_prefix_cache() -> None:
    """The batched pass starts from empty caches: on one rank it must never run."""
    gen = _bare_generator()
    gen._set_fence_async_engine = lambda arm: None  # type: ignore[method-assign]
    submitted: list[str] = []
    gen.submit = lambda name: submitted.append(name) or len(submitted)  # type: ignore

    def batched(tasks: object) -> list[int]:
        raise AssertionError("read again from the first token")

    gen._submit_batched_eligible = batched  # type: ignore[method-assign]
    assert gen.interleaves_prefill
    assert gen.submit_batched([("a",), ("b",)]) == [1, 2]  # type: ignore[list-item]
    assert submitted == ["a", "b"]


@pytest.mark.parametrize("ranks", [1, 2])
def test_only_an_engine_that_batches_prompts_waits_for_them(
    monkeypatch: pytest.MonkeyPatch, ranks: int
) -> None:
    from exo.worker.runner.llm_inference import batch_generator

    monkeypatch.setattr(batch_generator, "EXO_DSV4_BATCHED_PREFILL", True)
    engine = object.__new__(batch_generator.BatchGenerator)
    engine._gen = _bare_generator()
    engine._gen.group = SimpleNamespace(size=lambda: ranks)
    assert engine.batches_prefill is (ranks > 1)
    monkeypatch.setattr(batch_generator, "EXO_DSV4_BATCHED_PREFILL", False)
    assert engine.batches_prefill is False
