"""Unit tests for exo.shared.request_priority (pure Python, no mlx).

Pins the fork-mirrored scheduling rules: X-MLX-Class header parsing, the
unlabelled stream rule, short/long background classification, slot reserves,
queue ordering with background aging, the pending-prefill picker, and the
decode-during-prefill chunk budget.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from exo.shared import request_priority as rp

_ENV_KNOBS = (
    "EXO_PRIORITY_QUEUE",
    "EXO_INTERACTIVE_RESERVE",
    "EXO_SHORT_RESERVE",
    "EXO_SMALL_PROMPT_TOKENS",
    "EXO_BG_MAX_WAIT_S",
    "EXO_DECODE_PER_PREFILL",
    "EXO_PREFILL_CAP_ACTIVE",
    "EXO_BG_DECODE_PER_PREFILL",
    "EXO_UNLABELED_CLASS",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV_KNOBS:
        monkeypatch.delenv(name, raising=False)


class TestDefaults:
    def test_defaults_match_fork_production_lane(self) -> None:
        assert rp.priority_enabled() is True
        assert rp.interactive_reserve() == 1
        assert rp.short_reserve() == 1
        assert rp.small_prompt_tokens() == 1500
        assert rp.bg_max_wait_s() == 25.0
        assert rp.decode_per_prefill() == 16
        assert rp.prefill_cap_active() == 512
        assert rp.bg_decode_per_prefill() == 4
        assert rp.unlabeled_class() == "stream"

    def test_priority_can_be_disabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("EXO_PRIORITY_QUEUE", "0")
        assert rp.priority_enabled() is False


class TestRequestClass:
    def test_header_values(self) -> None:
        assert rp.class_from_header("background") == "background"
        assert rp.class_from_header("  Normal ") == "normal"
        assert rp.class_from_header("INTERACTIVE") == "interactive"

    def test_header_unknown_or_missing_is_unlabelled(self) -> None:
        assert rp.class_from_header("urgent") == ""
        assert rp.class_from_header(None) == ""
        assert rp.class_from_header(42) == ""

    def test_explicit_label_wins_over_stream(self) -> None:
        assert rp.resolve_request_class("background", stream=True) == "background"
        assert rp.resolve_request_class("interactive", stream=False) == "interactive"

    def test_unlabelled_stream_rule(self) -> None:
        assert rp.resolve_request_class("", stream=True) == "interactive"
        assert rp.resolve_request_class("", stream=False) == "background"

    def test_unlabelled_class_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("EXO_UNLABELED_CLASS", "normal")
        assert rp.resolve_request_class("", stream=True) == "normal"
        assert rp.resolve_request_class("", stream=False) == "normal"
        # Unknown env value falls back to the stream rule.
        monkeypatch.setenv("EXO_UNLABELED_CLASS", "whatever")
        assert rp.resolve_request_class("", stream=True) == "interactive"


def _params(request_class: str = "", stream: bool = False) -> SimpleNamespace:
    return SimpleNamespace(request_class=request_class, stream=stream)


class TestClassify:
    def test_normal_label_is_always_short(self) -> None:
        assert rp.classify_task(_params("normal", stream=False), 99_999) == (
            "normal",
            True,
        )

    def test_background_label_is_always_long(self) -> None:
        assert rp.classify_task(_params("background", stream=False), 10) == (
            "background",
            False,
        )

    def test_interactive_never_short(self) -> None:
        assert rp.classify_task(_params("interactive", stream=True), 10) == (
            "interactive",
            False,
        )

    def test_unlabelled_non_stream_short_by_prompt_size(self) -> None:
        assert rp.classify_task(_params("", stream=False), 900) == ("background", True)
        assert rp.classify_task(_params("", stream=False), 1500) == (
            "background",
            True,
        )
        assert rp.classify_task(_params("", stream=False), 1501) == (
            "background",
            False,
        )
        # Unknown prompt size -> long (never guessed short).
        assert rp.classify_task(_params("", stream=False), None) == (
            "background",
            False,
        )

    def test_request_class_of_uses_stream_rule(self) -> None:
        assert rp.request_class_of(_params("", stream=True)) == "interactive"
        assert rp.request_class_of(_params("background", stream=True)) == "background"
        assert rp.is_interactive_task(_params("interactive", stream=False)) is True


class TestAdmissionLimits:
    def test_empty_lane_reserves(self) -> None:
        # max 8, reserve 1 -> background may use 7; short reserve 1 -> long 6.
        assert rp.admission_limits(8, []) == (7, 6)

    def test_background_rows_cannot_take_interactive_reserved_slot(self) -> None:
        running = [("background", False)] * 7
        assert rp.admission_limits(8, running) == (0, 0)

    def test_interactive_rows_do_not_consume_background_capacity(self) -> None:
        running = [("interactive", False)] * 7
        assert rp.admission_limits(8, running) == (7, 6)

    def test_long_background_rows_cannot_take_short_reserved_slot(self) -> None:
        # 6 long bg rows fill the long quota; one short slot stays free.
        running = [("background", False)] * 6
        bg_cap, long_cap = rp.admission_limits(8, running)
        assert bg_cap == 1
        assert long_cap == 0
        # A short background row does not count as long.
        running_short = [("background", False)] * 5 + [("background", True)]
        bg_cap2, long_cap2 = rp.admission_limits(8, running_short)
        assert bg_cap2 == 1
        assert long_cap2 == 1

    def test_single_slot_admits_a_lone_background_request(self) -> None:
        assert rp.admission_limits(1, []) == (1, 1)

    def test_reserves_disabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("EXO_INTERACTIVE_RESERVE", "0")
        monkeypatch.setenv("EXO_SHORT_RESERVE", "0")
        running = [("background", False)] * 2
        assert rp.admission_limits(4, running) == (2, 2)

    def test_pop_rank(self) -> None:
        assert rp.pop_rank_for_limits(0, 5) == rp.RANK_INTERACTIVE
        assert rp.pop_rank_for_limits(3, 0) == rp.RANK_SHORT
        assert rp.pop_rank_for_limits(3, 2) == rp.RANK_ANY


class _Clock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class TestPriorityTaskQueue:
    def test_lane_order(self) -> None:
        clock = _Clock()
        q: rp.PriorityTaskQueue[str] = rp.PriorityTaskQueue(clock=clock)
        q.put("long", request_class="background", is_short=False)
        q.put("short", request_class="normal", is_short=True)
        q.put("user", request_class="interactive", is_short=False)
        assert q.counts() == (1, 1, 1)
        assert len(q) == 3
        assert q.pop() == "user"
        assert q.pop() == "short"
        assert q.pop() == "long"
        with pytest.raises(IndexError):
            q.pop()

    def test_max_rank_gates_background(self) -> None:
        q: rp.PriorityTaskQueue[str] = rp.PriorityTaskQueue(clock=_Clock())
        q.put("long", request_class="background")
        q.put("short", request_class="normal", is_short=True)
        # rank 0: interactive only -> nothing admissible.
        with pytest.raises(IndexError):
            q.pop(max_rank=rp.RANK_INTERACTIVE)
        # rank 1: short allowed, long still blocked.
        assert q.pop(max_rank=rp.RANK_SHORT) == "short"
        with pytest.raises(IndexError):
            q.pop(max_rank=rp.RANK_SHORT)
        assert q.pop(max_rank=rp.RANK_ANY) == "long"

    def test_aging_serves_old_background_ahead_of_interactive(self) -> None:
        clock = _Clock(0.0)
        q: rp.PriorityTaskQueue[str] = rp.PriorityTaskQueue(
            max_bg_wait_s=25.0, clock=clock
        )
        q.put("old-bg", request_class="background")
        clock.now = 30.0
        q.put("fresh-user", request_class="interactive")
        assert q.pop() == "old-bg"
        assert q.pop() == "fresh-user"

    def test_not_aged_background_stays_behind_interactive(self) -> None:
        clock = _Clock(0.0)
        q: rp.PriorityTaskQueue[str] = rp.PriorityTaskQueue(
            max_bg_wait_s=25.0, clock=clock
        )
        q.put("bg", request_class="background")
        clock.now = 10.0
        q.put("user", request_class="interactive")
        assert q.pop() == "user"
        assert q.pop() == "bg"

    def test_aging_does_not_bypass_max_rank_zero(self) -> None:
        clock = _Clock(0.0)
        q: rp.PriorityTaskQueue[str] = rp.PriorityTaskQueue(
            max_bg_wait_s=1.0, clock=clock
        )
        q.put("old-bg", request_class="background")
        clock.now = 100.0
        q.put("user", request_class="interactive")
        assert q.pop(max_rank=rp.RANK_INTERACTIVE) == "user"

    def test_disabled_queue_is_fifo(self) -> None:
        q: rp.PriorityTaskQueue[str] = rp.PriorityTaskQueue(
            enabled=False, clock=_Clock()
        )
        q.put("long", request_class="background")
        q.put("user", request_class="interactive")
        q.put("short", request_class="normal", is_short=True)
        assert q.counts() == (3, 0, 0)
        assert [q.pop(), q.pop(), q.pop()] == ["long", "user", "short"]

    def test_remove_drops_matching_items(self) -> None:
        q: rp.PriorityTaskQueue[str] = rp.PriorityTaskQueue(clock=_Clock())
        q.put("a", request_class="interactive")
        q.put("b", request_class="background")
        assert q.remove(lambda item: item == "a") == 1
        assert len(q) == 1
        assert q.pop() == "b"


def _entry(request_class: str, is_short: bool, queued_at: float) -> SimpleNamespace:
    return SimpleNamespace(
        request_class=request_class, is_short=is_short, queued_at=queued_at
    )


class TestPickPendingPrefill:
    def test_interactive_first(self) -> None:
        entries = [
            _entry("background", False, 0.0),
            _entry("normal", True, 0.0),
            _entry("interactive", False, 0.0),
        ]
        assert rp.pick_pending_prefill(entries, now=1.0) == 2

    def test_short_before_long(self) -> None:
        entries = [
            _entry("background", False, 0.0),
            _entry("normal", True, 0.0),
        ]
        assert rp.pick_pending_prefill(entries, now=1.0) == 1

    def test_aged_background_goes_first(self) -> None:
        entries = [
            _entry("background", False, 0.0),
            _entry("interactive", False, 26.0),
        ]
        assert rp.pick_pending_prefill(entries, now=26.0) == 0

    def test_fifo_when_disabled(self) -> None:
        entries = [
            _entry("background", False, 0.0),
            _entry("interactive", False, 0.0),
        ]
        assert rp.pick_pending_prefill(entries, now=1.0, enabled=False) == 0

    def test_empty(self) -> None:
        assert rp.pick_pending_prefill([], now=1.0) is None

    def test_the_interactive_prompt_with_the_fewest_new_tokens(self) -> None:
        cold, turn = (_entry("interactive", False, t) for t in (0.0, 5.0))
        cold.remaining_tokens, turn.remaining_tokens = 45_000, 3_000
        assert rp.pick_pending_prefill([cold, turn], now=6.0) == 1
        cold.remaining_tokens = 2_000  # it is nearly done
        assert rp.pick_pending_prefill([cold, turn], now=6.0) == 0
        turn.remaining_tokens = 2_000
        assert rp.pick_pending_prefill([cold, turn], now=6.0) == 0

    def test_short_prompts_do_not_hold_back_a_long_one(self) -> None:
        """New short prompts all the time: the long one still gets its chunks."""
        cold = _entry("interactive", False, 0.0)
        cold.remaining_tokens = 45_000
        chunks = []
        for second in range(1, 100):
            turn = _entry("interactive", False, float(second))
            turn.remaining_tokens = 1_000
            if rp.pick_pending_prefill([cold, turn], now=float(second)) == 0:
                cold.last_advanced = float(second)
                chunks.append(second)
        assert chunks == [26, 52, 78]

    def test_an_aged_background_prompt_gets_one_chunk_at_a_time(self) -> None:
        """Not all of them, while the user's own turn waits."""
        long = _entry("background", False, 0.0)
        turn = _entry("interactive", False, 20.0)
        chunks = []
        for second in range(20, 80):
            if rp.pick_pending_prefill([long, turn], now=float(second)) == 0:
                long.last_advanced = float(second)
                chunks.append(second)
            else:
                turn.last_advanced = float(second)
        assert chunks == [26, 52, 78]

    def test_of_two_that_waited_the_interactive_one_is_next(self) -> None:
        entries = [
            _entry("background", False, 0.0),
            _entry("interactive", False, 5.0),
        ]
        assert rp.pick_pending_prefill(entries, now=40.0) == 1


class TestChunkBudget:
    def test_idle_uses_full_step(self) -> None:
        assert rp.choose_chunk_budget(
            4096, active_decoders=0, protect_decode=False
        ) == (
            4096,
            1,
        )

    def test_interactive_decoder_gets_capped_chunks_and_k_decodes(self) -> None:
        assert rp.choose_chunk_budget(4096, active_decoders=2, protect_decode=True) == (
            512,
            16,
        )

    def test_only_background_decoders_full_chunk_fewer_decodes(self) -> None:
        assert rp.choose_chunk_budget(
            4096, active_decoders=2, protect_decode=False
        ) == (4096, 4)

    def test_cap_never_exceeds_prefill_step(self) -> None:
        assert rp.choose_chunk_budget(256, active_decoders=1, protect_decode=True) == (
            256,
            16,
        )

    def test_env_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("EXO_DECODE_PER_PREFILL", "8")
        monkeypatch.setenv("EXO_PREFILL_CAP_ACTIVE", "256")
        monkeypatch.setenv("EXO_BG_DECODE_PER_PREFILL", "2")
        assert rp.choose_chunk_budget(4096, active_decoders=1, protect_decode=True) == (
            256,
            8,
        )
        assert rp.choose_chunk_budget(
            4096, active_decoders=1, protect_decode=False
        ) == (4096, 2)

    def test_protect_decode_for(self) -> None:
        assert rp.protect_decode_for(["background", "interactive"]) is True
        assert rp.protect_decode_for(["background", "normal"]) is False
        assert rp.protect_decode_for([]) is False
        assert rp.protect_decode_for(["background"], ["background"]) is False

    def test_a_prompt_goes_first_only_if_it_is_more_urgent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EXO_EQUALS_SHARE", "1")
        keeps = rp.protect_decode_for
        assert keeps(["background"], ["background"]) is True
        assert keeps(["normal", "background"], ["normal"]) is True
        assert keeps(["interactive"], ["interactive"]) is True
        # One of those that wait is enough
        assert keeps(["background"], ["background", "interactive"]) is False
        assert keeps(["background"], ["normal"]) is False
        assert keeps(["normal", "background"], ["interactive"]) is False
        # Nobody is written, or nobody waits
        assert keeps([], ["background"]) is False
        assert keeps(["background"], []) is False
