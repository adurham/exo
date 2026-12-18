"""CPU-only tests for the verify-row routing control (``dsv41/verify_route.py``): routing statistics, the shadow evaluator and the real-cut scope.

No GPU, no checkpoint. ``run_shadow`` is exercised against the fork's REAL ``ModelCache`` with the REAL ``spec.snap`` / ``spec.rollback`` and a stub body whose forward
has the same cache effects as the engine's (it writes the window ring and the compressor carry of every fed row and advances the offset), so "a shadow run leaves the cache
byte-identical" is proven against the production rollback, not a mock of it.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from exo.worker.engines.mlx.dsv41 import verify_route as vr

from ._stub_harness import StubBody

V = 16                       # toy vocabulary
ROWS = 4


# ---------------------------------------------------------------------------
# routing statistics
# ---------------------------------------------------------------------------

def test_route_stats_dedup_potential_and_rank_mass() -> None:
    st = vr.RouteStats()
    # layer 3: four rows that all hit the SAME six experts -> 6 distinct of 24 slots, full adjacent overlap
    idx = np.tile(np.array([[5, 9, 11, 40, 41, 77]]), (4, 1))
    w = np.tile(np.array([[0.40, 0.25, 0.15, 0.10, 0.06, 0.04]]), (4, 1)) * 1.5
    st.add_layer(3, idx, w)
    # layer 4: four rows with pairwise DISJOINT experts -> 24 distinct, zero overlap
    idx2 = np.arange(24).reshape(4, 6)
    w2 = np.tile(np.array([[0.30, 0.25, 0.20, 0.15, 0.06, 0.04]]), (4, 1)) * 1.5
    st.add_layer(4, idx2, w2)
    st.rounds = 1
    s = st.summary(off=1234)
    assert s["slots"] == 24 and s["rows"] == 4 and s["k"] == 6
    assert s["U_mean"] == pytest.approx((6 + 24) / 2)
    assert s["dedup_saving"] == pytest.approx(1 - 15 / 24)
    assert s["adj_overlap"] == pytest.approx((1.0 + 0.0) / 2)
    assert s["mass_rank56"] == pytest.approx(((0.06 + 0.04) + (0.06 + 0.04)) / 2)
    assert s["mass_rank456"] == pytest.approx(((0.10 + 0.06 + 0.04) + (0.15 + 0.06 + 0.04)) / 2)
    assert s["layers"]["3"]["u"] == 6 and s["layers"]["4"]["u"] == 24
    assert s["U_hist"] == {"6": 1, "24": 1}


def test_route_stats_ignores_unnormalised_scale() -> None:
    a, b = vr.RouteStats(), vr.RouteStats()
    idx = np.arange(24).reshape(4, 6)
    w = np.tile(np.array([[0.4, 0.3, 0.1, 0.1, 0.06, 0.04]]), (4, 1))
    a.add_layer(0, idx, w)
    b.add_layer(0, idx, w * 7.5)                      # route_scale is irrelevant: shares are what count
    assert a.summary(0)["mass_rank56"] == pytest.approx(b.summary(0)["mass_rank56"])


# ---------------------------------------------------------------------------
# shadow statistics
# ---------------------------------------------------------------------------

def _rec(ids_full, p1, margin, variants) -> dict[str, Any]:
    return {"ids_full": np.array(ids_full), "p1": np.array(p1, dtype=np.float32), "margin": np.array(margin, dtype=np.float32),
            "variants": {n: (np.array(i), np.array(g, dtype=np.float32)) for n, (i, g) in variants.items()}}


def test_shadow_stats_agreement_flips_and_acceptance() -> None:
    # draft d1 d2 d3 = 7 8 9; the full model accepts d1, d2 and rejects d3 (target = 7 8 3 ...) -> accepted = 2, committed rows 0..2
    draft, target, accepted = [7, 8, 9], [7, 8, 3, 5], 2
    rec = _rec(
        ids_full=[7, 8, 3, 5], p1=[0.99, 0.95, 0.60, 0.5], margin=[6.0, 4.0, 0.3, 0.2],
        variants={
            "same": ([7, 8, 3, 5], [0, 0, 0, 0]),
            # row 1 flips (confident, p1 .95) and row 2 flips (near tie, p1 .60): the variant would also accept d3 falsely? ids_v[2]=9 == draft[2] -> false accept only if acc_v > accepted
            "flip": ([7, 4, 9, 5], [0, 4.0, 0.2, 0]),
        })
    st = vr.ShadowStats()
    st.observe(rec, draft, target, accepted, off=100)
    s = st.summary(100)
    assert s["control_bad"] == 0 and s["control_rows"] == 3
    same, flip = s["variants"]["same"], s["variants"]["flip"]
    assert same["agree"] == 1.0 and same["flips"] == 0 and same["tok_per_round_var"] == 3.0 and same["false_acc"] == 0
    assert flip["rows"] == 3 and flip["flips"] == 2 and flip["conf_flips"] == 1 and flip["tie_flips"] == 1
    assert flip["agree"] == pytest.approx(1 / 3, abs=1e-4)
    assert flip["mean_gap"] == pytest.approx((4.0 + 0.2) / 2)
    # the variant rejects d2 (ids_v[1]=4 != 8) -> accepts only d1: 2 tokens vs the full model's 3, one false reject, no false accept
    assert flip["tok_per_round_var"] == 2.0 and flip["tok_per_round_full"] == 3.0
    assert flip["false_rej"] == 1 and flip["false_acc"] == 0
    assert flip["rounds_all_same"] == 0.0 and same["rounds_all_same"] == 1.0
    # forward-time profiling: cumulative sums feed the report's window means
    rec["t_full"], rec["t"] = 110.0, {"same": 100.0, "flip": 90.0}
    st.observe(rec, draft, target, accepted, off=101)
    s2 = st.summary(101)
    assert s2["t_full_ms"] == 110.0 and s2["t_full_n"] == 1
    assert s2["variants"]["same"]["t_ms"] == 100.0 and s2["variants"]["flip"]["raw"]["t_n"] == 1


def test_shadow_stats_false_accept_and_control_mismatch() -> None:
    draft, target, accepted = [7, 8, 9], [7, 2, 0, 0], 1                 # full model accepts only d1; commits rows 0..1
    rec = _rec(ids_full=[7, 2, 0, 0], p1=[0.9, 0.9, 0.9, 0.9], margin=[3, 3, 3, 3],
               variants={"lenient": ([7, 8, 9, 1], [0, 1.0, 1.0, 0])})   # variant would accept d2 and d3 as well
    st = vr.ShadowStats()
    st.observe(rec, draft, target, accepted, off=0)
    v = st.summary(0)["variants"]["lenient"]
    assert v["false_acc"] == 2 and v["tok_per_round_var"] == 4.0 and v["tok_per_round_full"] == 2.0
    assert v["flips"] == 1                                              # only row 1 is a COMMITTED row
    # a control that disagrees with the real argmax is surfaced (rollback / scope broken)
    st2 = vr.ShadowStats()
    bad = _rec(ids_full=[7, 3, 0, 0], p1=[1, 1, 1, 1], margin=[1, 1, 1, 1], variants={})
    st2.observe(bad, draft, target, accepted, off=0)
    assert st2.summary(0)["control_bad"] == 1


# ---------------------------------------------------------------------------
# run_shadow against the real cache / rollback
# ---------------------------------------------------------------------------

def _cache_bytes(cache: Any) -> dict[str, bytes]:
    """Everything a later forward can READ: the offset, the window ring and the LIVE carry rows ``[0, offset % ratio)``.

    The carry rows above that are dead by construction (``spec.rollback`` canonicalises them to zero / -inf instead of restoring them: "the next compressor call
    prepends only start_pos % ratio rows"), so a byte comparison of the whole buffer would flag a documented, unobservable difference.
    """
    off = int(cache.offset)
    out: dict[str, bytes] = {"offset": str(off).encode()}
    for i, lc in enumerate(cache.layers):
        out[f"win{i}"] = np.asarray(lc.win_kv.astype(mx.float32)).tobytes()
        if lc.comp_state is not None:
            m = off % max(int(lc.ratio or 0), 1)
            out[f"kv{i}"] = np.asarray(lc.comp_state.kv_state[:, :m]).tobytes()
            out[f"sc{i}"] = np.asarray(lc.comp_state.score_state[:, :m]).tobytes()
    return out


class _ShadowModel:
    """Stub body + synthetic full-vocab logits. The row's top token is ``(offset + row) % V`` with a runner-up at ``+1``; a policy whose id contains ``k=3`` flips row 2."""

    def __init__(self, body: StubBody) -> None:
        self.body = body
        self.calls: list[str | None] = []

    def __call__(self, ids: Any, cache: Any, argmax: bool = False, **kw: Any) -> Any:
        from mlx_lm.models.deepseek_v41 import moe

        pos = int(cache.offset)
        n = int(np.asarray(ids).shape[1])
        self.body(ids, cache, last_logit_only=False, return_taps=False, argmax=True)     # the real cache effects, offset += n
        key = moe.policy_key()
        self.calls.append(key)
        lg = np.zeros((1, n, V), dtype=np.float32)
        for r in range(n):
            top = (pos + r) % V
            lg[0, r, top] = 6.0
            lg[0, r, (top + 1) % V] = 2.0
            if key is not None and "k=3" in key and r == 2:
                lg[0, r, top] = 1.0                                   # the reduced model prefers the runner-up
        return mx.array(lg)


def test_run_shadow_restores_the_cache_and_scores_variants() -> None:
    from mlx_lm.models.deepseek_v41 import moe, spec

    body = StubBody(initial_capacity=4, engram_layer_ids=())
    cache = body.make_cache(1, 64)
    model = _ShadowModel(body)
    # some committed history first
    cache.ensure_capacity(16)
    body(mx.array([list(range(1, 11))]), cache, argmax=True)
    position = int(cache.offset)
    before = _cache_bytes(cache)
    verify_in = mx.array([[3, 4, 5, 6]])
    cache.ensure_capacity(position + ROWS)
    snapshot = spec.snap(cache, position, ROWS)
    policies = [("k=3", moe.RoutePolicy.parse("k=3,mask")), ("k=5", moe.RoutePolicy.parse("k=5,mask"))]
    raw = vr.run_shadow(model, cache, verify_in, snapshot, position, policies)
    # cache back to exactly the pre-verify state, scope closed, one forward per variant + the control
    assert _cache_bytes(cache) == before
    assert moe._ACTIVE_POLICY is None
    assert model.calls == [None, "k=3,mask", "k=5,mask"]
    assert moe.route_log_drain() == []
    assert tuple(raw["full"].shape) == (ROWS, V) and set(raw["variants"]) == {"k=3", "k=5"}
    assert raw["t_full"] > 0 and set(raw["t"]) == {"k=3", "k=5"} and all(v > 0 for v in raw["t"].values())       # in-situ forward wall times (profiling)
    rec = vr.digest(raw)
    assert rec["t_full"] == raw["t_full"] and rec["t"] == raw["t"]
    # control argmax: the row's top token; p1 / margin come from the full logits
    assert [int(t) for t in rec["ids_full"]] == [(position + r) % V for r in range(ROWS)]
    assert float(rec["p1"][0]) == pytest.approx(float(np.exp(6.0) / (np.exp(6.0) + np.exp(2.0) + (V - 2))), rel=1e-4)
    assert float(rec["margin"][0]) == pytest.approx(4.0)
    ids3, gap3 = rec["variants"]["k=3"]
    ids5, gap5 = rec["variants"]["k=5"]
    assert [int(t) for t in ids5] == [int(t) for t in rec["ids_full"]]           # k=5 does not flip anything here
    assert int(ids3[2]) == (position + 2 + 1) % V and int(ids3[0]) == int(rec["ids_full"][0])
    assert float(gap3[2]) == pytest.approx(6.0 - 2.0)                            # full logit lost: top 6.0 vs runner-up 2.0
    # a second shadow run on the SAME snapshot (the production rollback follows) is still exact
    rec2 = vr.digest(vr.run_shadow(model, cache, verify_in, snapshot, position, policies))
    assert _cache_bytes(cache) == before
    assert [int(t) for t in rec2["ids_full"]] == [int(t) for t in rec["ids_full"]]
    # and the real round's own rollback to a committed prefix still works after the shadow runs
    body(verify_in, cache, argmax=True)
    spec.rollback(cache, snapshot, position + 2, spec.stashes(cache))
    assert int(cache.offset) == position + 2


# ---------------------------------------------------------------------------
# env
# ---------------------------------------------------------------------------

@pytest.fixture()
def _fresh_env(monkeypatch: pytest.MonkeyPatch):
    for name in (vr.ENV_CUT, vr.ENV_SHADOW, vr.ENV_STATS):
        monkeypatch.delenv(name, raising=False)
    vr._cut_cache[:] = [False, None]
    vr._shadow_cache[:] = [False, []]
    vr._stats_every_cache[:] = [False, 0]
    yield monkeypatch
    vr._cut_cache[:] = [False, None]
    vr._shadow_cache[:] = [False, []]
    vr._stats_every_cache[:] = [False, 0]


def test_everything_defaults_off(_fresh_env) -> None:
    assert vr.cut_policy() is None
    assert vr.shadow_policies() == [] and not vr.shadow_enabled()
    assert vr.stats_every() == 0
    from mlx_lm.models.deepseek_v41 import moe

    with vr.real_scope():
        assert moe._ACTIVE_POLICY is None


def test_shadow_specs_are_forced_to_mask_mode_and_cut_is_not(_fresh_env) -> None:
    from mlx_lm.models.deepseek_v41 import moe

    _fresh_env.setenv(vr.ENV_SHADOW, "k=4+ k=4,norenorm ;rows=6/4/3/3")
    pols = vr.shadow_policies()
    assert [n for n, _ in pols] == ["k=4", "k=4,norenorm", "rows=6/4/3/3"]
    assert all(not p.uniform() for _, p in pols)                       # uniform specs became MASK mode: production shapes, no recompile
    _fresh_env.setenv(vr.ENV_CUT, "k=4")
    pol = vr.cut_policy()
    assert pol is not None and pol.uniform()
    with vr.real_scope():
        assert moe._ACTIVE_POLICY is pol
    assert moe._ACTIVE_POLICY is None


def test_bad_specs_fail_loudly_not_silently(_fresh_env) -> None:
    _fresh_env.setenv(vr.ENV_CUT, "k=0")
    with pytest.raises(ValueError):
        vr.cut_policy()

def test_digest_applies_the_production_ban_masks_to_control_and_variants() -> None:
    """With ban sets, every argmax (control and variants) is the MASKED argmax -- what the engine's ban path would commit."""
    lg_full = np.zeros((ROWS, V), dtype=np.float32)
    lg_var = np.zeros((ROWS, V), dtype=np.float32)
    for r in range(ROWS):
        lg_full[r, r] = 6.0
        lg_full[r, r + 4] = 2.0
        lg_var[r, r] = 6.0
        lg_var[r, r + 4] = 2.0
    lg_var[2, 2], lg_var[2, 9] = 1.0, 6.0                              # the variant moves row 2 to token 9
    rec = {"full": mx.array(lg_full), "variants": {"v": mx.array(lg_var)}}
    plain = vr.digest(rec)
    assert [int(t) for t in plain["ids_full"]] == [0, 1, 2, 3] and [int(t) for t in plain["variants"]["v"][0]] == [0, 1, 9, 3]
    banned = vr.digest(rec, [set(), {1}, {2}, set()])                  # row 1: ban its top token (-> runner-up 5); row 2: ban token 2
    assert [int(t) for t in banned["ids_full"]] == [0, 5, 6, 3]        # row 2 full: token 2 banned -> runner-up 6
    assert [int(t) for t in banned["variants"]["v"][0]] == [0, 5, 9, 3]
    # gap = the FULL model's logit lost by the variant's choice (unmasked full logits): row 2: 6.0 - logit_full[9] (=0)
    assert float(banned["variants"]["v"][1][2]) == pytest.approx(6.0)