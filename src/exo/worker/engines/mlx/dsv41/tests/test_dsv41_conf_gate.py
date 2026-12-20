"""EXO_DSV41_CONF_GATE: verify only the leading draft rows the DSpark head is confident about (default OFF).

The gate never changes WHICH tokens a round commits (they are always the target's own argmaxes); it changes how many rows the verify forward is fed. These tests pin the width rule, the env parsing, the
product contract (never fewer than 2 rows by default) and the cross-rank agreement; the lane A/B (panel + loop rate) pins the throughput.
"""

from __future__ import annotations

import types
from typing import Any

import mlx.core as mx
import pytest

from exo.worker.engines.mlx.dsv41 import rounds


@pytest.mark.parametrize(
    ("conf", "gamma", "tau", "min_g", "want"),
    [
        ([0.9, 0.9, 0.9], 3, 0.6, 2, 3),        # every position confident: the full draft
        ([0.9, 0.9, 0.3], 3, 0.6, 2, 2),        # the third is not: two rows
        ([0.9, 0.3, 0.9], 3, 0.6, 2, 2),        # a later confident position does not count past a gap (LEADING run)
        ([0.2, 0.9, 0.9], 3, 0.6, 2, 2),        # nothing leading: the floor
        ([0.2, 0.9, 0.9], 3, 0.6, 1, 1),        # the floor is configurable (1 is the experiment, not the contract)
        ([0.2, 0.2, 0.2], 3, 0.6, 3, 3),        # a floor of 3 turns the gate into a no-op
        ([0.6, 0.6, 0.6], 3, 0.6, 2, 3),        # >= tau: the boundary is inclusive
        ([float("nan"), 0.9, 0.9], 3, 0.6, 2, 2),   # a NaN is never confident
        ([0.9, 0.9, 0.9], 2, 0.6, 2, 2),        # never above the drafted width
        ([0.9, 0.9, 0.9], 1, 0.6, 2, 1),        # ... even when the floor is higher than the draft
        ([], 3, 0.6, 2, 2),
    ],
)
def test_gate_width(conf: list[float], gamma: int, tau: float, min_g: int, want: int) -> None:
    assert rounds.gate_width(conf, gamma, tau, min_g) == want
    assert rounds.gate_width(conf, gamma, tau, min_g, "position") == want


@pytest.mark.parametrize(
    ("conf", "gamma", "tau", "min_g", "want"),
    [
        ([0.9, 0.9, 0.5], 3, 0.4, 2, 3),        # running product 0.9, 0.81, 0.405: all three pay (the per-position rule at 0.6 would drop the third)
        ([0.5, 0.9, 0.9], 3, 0.4, 1, 3),        # 0.5, 0.45, 0.405: all three pay although the FIRST row alone is under 0.6
        ([0.5, 0.5, 0.9], 3, 0.4, 1, 1),        # 0.5, 0.25: the second row does not pay
        ([0.5, 0.5, 0.9], 3, 0.4, 2, 2),        # ... but the floor holds
        ([0.9, 0.9, 0.9], 3, 0.9, 1, 1),        # 0.9, 0.81: only the first row clears 0.9
        ([0.9, 0.9, 0.9], 3, 0.729, 1, 3),      # 0.9 ** 3 = 0.729 and the boundary is inclusive (floating point: 0.9*0.9*0.9 >= 0.729)
        ([float("nan"), 0.9, 0.9], 3, 0.4, 1, 1),   # a NaN poisons the product: never confident
        ([0.9, 0.9, 0.9], 2, 0.4, 2, 2),        # never above the drafted width
        ([], 3, 0.4, 2, 2),
    ],
)
def test_gate_width_product_rule(conf: list[float], gamma: int, tau: float, min_g: int, want: int) -> None:
    assert rounds.gate_width(conf, gamma, tau, min_g, "product") == want


def test_the_two_rules_disagree_where_the_product_form_is_right() -> None:
    conf = [0.5, 0.9, 0.9]
    assert rounds.gate_width(conf, 3, 0.6, 1, "position") == 1         # a weak first draft ends the leading run
    assert rounds.gate_width(conf, 3, 0.4, 1, "product") == 3          # but three rows still pay: P(all accepted) stays above the row's break-even


@pytest.mark.parametrize(
    ("env", "want"),
    [({}, "position"), ({"EXO_DSV41_CONF_GATE_RULE": "product"}, "product"), ({"EXO_DSV41_CONF_GATE_RULE": " PRODUCT "}, "product"),
     ({"EXO_DSV41_CONF_GATE_RULE": "position"}, "position"), ({"EXO_DSV41_CONF_GATE_RULE": "bogus"}, "position")],   # a typo cannot change the rule
)
def test_rule_setting(monkeypatch: pytest.MonkeyPatch, env: dict[str, str], want: str) -> None:
    monkeypatch.delenv("EXO_DSV41_CONF_GATE_RULE", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert rounds._conf_gate_rule() == want


@pytest.mark.parametrize(
    ("raw", "want"), [(None, 0), ("", 0), ("0", 0), ("5", 5), ("3", 3), ("12", 8), ("-2", 0), ("x", 0)],       # off by default; clamped into 0..8; a typo cannot turn it on
)
def test_draft_width_setting(monkeypatch: pytest.MonkeyPatch, raw: str | None, want: int) -> None:
    monkeypatch.delenv("EXO_DSV41_DRAFT_WIDTH", raising=False)
    if raw is not None:
        monkeypatch.setenv("EXO_DSV41_DRAFT_WIDTH", raw)
    assert rounds._draft_width_setting() == want


@pytest.mark.parametrize(
    ("env", "want"),
    [
        ({}, (None, 2)),                                                     # off by default
        ({"EXO_DSV41_CONF_GATE": ""}, (None, 2)),
        ({"EXO_DSV41_CONF_GATE": "0"}, (None, 2)),
        ({"EXO_DSV41_CONF_GATE": "-0.5"}, (None, 2)),
        ({"EXO_DSV41_CONF_GATE": "abc"}, (None, 2)),                         # a typo cannot turn it on
        ({"EXO_DSV41_CONF_GATE": "0.6"}, (0.6, 2)),                          # the contract floor is the default
        ({"EXO_DSV41_CONF_GATE": "0.5", "EXO_DSV41_CONF_GATE_MIN_G": "1"}, (0.5, 1)),
        ({"EXO_DSV41_CONF_GATE": "0.5", "EXO_DSV41_CONF_GATE_MIN_G": "9"}, (0.5, 3)),   # clamped into 1..3
        ({"EXO_DSV41_CONF_GATE": "0.5", "EXO_DSV41_CONF_GATE_MIN_G": "x"}, (0.5, 2)),
    ],
)
def test_settings(monkeypatch: pytest.MonkeyPatch, env: dict[str, str], want: tuple[float | None, int]) -> None:
    for k in ("EXO_DSV41_CONF_GATE", "EXO_DSV41_CONF_GATE_MIN_G"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert rounds._conf_gate_settings() == want


def test_round_gate_reads_the_draft_and_decides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rounds, "_FORCE_GATE_WIDTH", None)
    drafted = mx.array([[11, 22, 33]], dtype=mx.int32)
    conf = mx.array([[0.95, 0.7, 0.1]], dtype=mx.float32)
    engine = types.SimpleNamespace(_agreement=None)                        # no coord group: the local decision stands
    g, ms = rounds._round_gate(engine, drafted, conf, 3, 0.6, 2)
    assert g == 2 and ms >= 0.0
    g, _ = rounds._round_gate(engine, drafted, conf, 3, 0.99, 2)
    assert g == 2                                                          # nothing confident enough: the floor
    g, _ = rounds._round_gate(engine, drafted, mx.array([[0.9, 0.9, 0.9]], dtype=mx.float32), 3, 0.6, 2)
    assert g == 3


def test_round_gate_agrees_across_ranks_through_the_coord_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both TP ranks must verify the same number of rows. The local decision goes through ``mx_min_int`` on the coord group and the result is what is used."""
    import exo.worker.engines.mlx.utils_mlx as utils

    seen: list[tuple[int, Any]] = []

    def fake_min(value: int, group: Any) -> int:
        seen.append((value, group))
        return 2                                                           # the other rank decided 2

    monkeypatch.setattr(utils, "mx_min_int", fake_min)
    monkeypatch.setattr(rounds, "_FORCE_GATE_WIDTH", None)
    group = object()
    engine = types.SimpleNamespace(_agreement=types.SimpleNamespace(group=group))
    drafted = mx.array([[1, 2, 3]], dtype=mx.int32)
    g, _ = rounds._round_gate(engine, drafted, mx.array([[0.9, 0.9, 0.9]], dtype=mx.float32), 3, 0.6, 2)
    assert seen == [(3, group)]                                            # this rank wanted 3 ...
    assert g == 2                                                          # ... and verifies what the group agreed on


def test_warmup_hook_forces_the_width(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rounds, "_FORCE_GATE_WIDTH", 2)
    engine = types.SimpleNamespace(_agreement=None)
    drafted = mx.array([[1, 2, 3]], dtype=mx.int32)
    g, _ = rounds._round_gate(engine, drafted, mx.array([[0.99, 0.99, 0.99]], dtype=mx.float32), 3, 0.6, 2)
    assert g == 2                                                          # the 3-row shape gets compiled even when the head is sure


# --------------------------------------------------------------------------
# EXO_DSV41_GATE_AGREE=main: the agreement on the verify width over the MODEL group (one tiny RDMA all_sum of a one-hot vector) instead of the TCP coord group
# --------------------------------------------------------------------------


class _FakeGroup:
    def size(self) -> int:
        return 2


def _fake_all_sum(peer_g: int, calls: list[tuple[int, ...]]) -> Any:
    """A two-rank all_sum: this rank's vector plus the peer's one-hot of ``peer_g``."""

    def fake(x: Any, group: Any = None, stream: Any = None) -> Any:
        calls.append(tuple(int(v) for v in x.tolist()))
        peer = mx.array([1.0 if i == peer_g else 0.0 for i in range(int(x.shape[0]))], dtype=mx.float32)
        return x + peer

    return fake


@pytest.mark.parametrize(("mine", "peer", "want"), [(3, 3, 3), (3, 2, 2), (2, 3, 2), (1, 3, 1), (2, 2, 2), (3, 1, 1)])
def test_agree_width_main_is_the_minimum_over_the_ranks(monkeypatch: pytest.MonkeyPatch, mine: int, peer: int, want: int) -> None:
    calls: list[tuple[int, ...]] = []
    monkeypatch.setattr(mx.distributed, "all_sum", _fake_all_sum(peer, calls))
    assert rounds._agree_width_main(_FakeGroup(), mine, 3) == want
    assert calls == [tuple(1 if i == mine else 0 for i in range(4))]          # ONE collective of gamma + 1 floats: the one-hot of this rank's width


def test_round_gate_main_agreement_does_not_touch_the_coord_group(monkeypatch: pytest.MonkeyPatch) -> None:
    import exo.worker.engines.mlx.utils_mlx as utils

    def boom(value: int, group: Any) -> int:
        raise AssertionError("the coord group must not be used with EXO_DSV41_GATE_AGREE=main")

    calls: list[tuple[int, ...]] = []
    monkeypatch.setattr(utils, "mx_min_int", boom)
    monkeypatch.setattr(mx.distributed, "all_sum", _fake_all_sum(2, calls))        # the other rank decided 2
    monkeypatch.setattr(rounds, "_FORCE_GATE_WIDTH", None)
    monkeypatch.setattr(rounds, "_GATE_AGREE", "main")
    engine = types.SimpleNamespace(_agreement=types.SimpleNamespace(group=object()), group=_FakeGroup())
    drafted = mx.array([[1, 2, 3]], dtype=mx.int32)
    g, ms = rounds._round_gate(engine, drafted, mx.array([[0.9, 0.9, 0.9]], dtype=mx.float32), 3, 0.6, 2)
    assert g == 2 and len(calls) == 1
    assert rounds._GATE_PARTS[0] >= 0.0 and rounds._GATE_PARTS[1] >= 0.0 and ms >= rounds._GATE_PARTS[1]       # the telemetry the [ROUNDMEM] line carries (gev= / gag=)


def test_round_gate_main_with_a_single_rank_group_falls_back_to_the_coord_path(monkeypatch: pytest.MonkeyPatch) -> None:
    import exo.worker.engines.mlx.utils_mlx as utils

    seen: list[int] = []
    monkeypatch.setattr(utils, "mx_min_int", lambda value, group: seen.append(value) or value)
    monkeypatch.setattr(rounds, "_FORCE_GATE_WIDTH", None)
    monkeypatch.setattr(rounds, "_GATE_AGREE", "main")
    one = types.SimpleNamespace(size=lambda: 1)
    engine = types.SimpleNamespace(_agreement=types.SimpleNamespace(group=object()), group=one)
    g, _ = rounds._round_gate(engine, mx.array([[1, 2, 3]], dtype=mx.int32), mx.array([[0.9, 0.9, 0.9]], dtype=mx.float32), 3, 0.6, 2)
    assert g == 3 and seen == [3]
