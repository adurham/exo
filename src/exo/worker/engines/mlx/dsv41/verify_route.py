"""Verify-row routing control for the DSv4.1 speculative round (quality-gated, default OFF).

WHY. At ~500K context the decode round is ~111 ms and the GPU is 94% busy; the routed experts are ~43 ms of the ~97 ms base round (24 expert slots per layer x 40 layers at the 4-row
verify, 0.15 ms fixed + 0.0385 ms per slot per layer). Fewer experts per verify row is the only lever of that size left, and it is lossy, so this module is built to MEASURE before anything ships:

  EXO_DSV41_ROUTE_STATS=N      routing statistics of the real verify rows (needs ``DSV41_ROUTE_LOG=1`` in the same env): per layer the weight mass of the lowest-ranked experts and
                               how many DISTINCT experts the 4 rows x 6 slots hit (kernel-level dedup potential), every N rounds.
  EXO_DSV41_VERIFY_SHADOW=a+b  SHADOW evaluation ('+' or ';' separates variants; '+' survives the launcher's shell). Every round, before the real verify forward, the same verify rows are run once with the full routing (control) and once per policy
                               (``mlx_lm.models.deepseek_v41.moe.RoutePolicy`` spec, forced to MASK mode so no shape changes and no compute is saved), each followed by a full-reject
                               ``spec.rollback`` to the pre-verify state; then the REAL full-routing verify runs and commits exactly as in production. The committed stream is therefore always the
                               full model's, and every variant is scored teacher-forced on the rows the round commits (argmax agreement, flips by the full model's confidence, the acceptance the variant
                               would have produced, false accepts). Costs ~(1 + #variants) extra forwards per round: diagnostics only, never for a speed measurement.
  DSV41_VERIFY_CUT=<spec>      the REAL cut: the speculative verify forward runs under the policy (uniform k -> the expert call really gets [rows, k] slots). Prefill, tail refeeds and the
                               DSpark draft head never see it. Both TP ranks must run identical values (start_cluster.sh forwards one env to both).

All three are read from the environment of the runner process.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
from typing import Any

import mlx.core as mx
import numpy as np

from exo.worker.runner.bootstrap import logger

ENV_CUT = "DSV41_VERIFY_CUT"
ENV_SHADOW = "EXO_DSV41_VERIFY_SHADOW"
ENV_STATS = "EXO_DSV41_ROUTE_STATS"

#: Cap on individually logged flipped rows per process (the cumulative counters are never capped).
_MAX_FLIP_LINES = 4000
#: A flip counts as CONFIDENT when the full model's top-1 probability on that row exceeds this.
CONFIDENT_P = 0.9
#: ... and as a NEAR-TIE flip when the full model's top-1/top-2 logit margin is below this.
NEAR_TIE_MARGIN = 1.0


def _moe() -> Any:
    from mlx_lm.models.deepseek_v41 import moe

    return moe


# ---------------------------------------------------------------------------
# env
# ---------------------------------------------------------------------------

_cut_cache: list[Any] = [False, None]
_shadow_cache: list[Any] = [False, []]
_stats_every_cache: list[Any] = [False, 0]


def cut_policy() -> Any:
    """The parsed real-cut policy (``DSV41_VERIFY_CUT``) or None."""
    if not _cut_cache[0]:
        raw = os.environ.get(ENV_CUT, "").strip()
        _cut_cache[1] = _moe().RoutePolicy.parse(raw) if raw else None
        _cut_cache[0] = True
        if _cut_cache[1] is not None:
            logger.warning(f"[VERIFY-CUT] speculative verify rows route with {_cut_cache[1].id!r} (quality-gated lever)")
    return _cut_cache[1]


def shadow_policies() -> list[tuple[str, Any]]:
    """``[(name, policy)]`` of the shadow variants, each forced to mask mode."""
    if not _shadow_cache[0]:
        out: list[tuple[str, Any]] = []
        for spec in (s.strip() for s in re.split(r"[;+]", os.environ.get(ENV_SHADOW, ""))):
            if not spec:
                continue
            pol = _moe().RoutePolicy.parse(spec)
            if pol.uniform():                                   # force MASK mode: shapes (and so kernels) stay those of production
                pol = _moe().RoutePolicy.parse(spec + ",mask")
            out.append((spec, pol))
        _shadow_cache[1] = out
        _shadow_cache[0] = True
        if out:
            logger.warning(f"[VERIFY-SHADOW] shadow variants {[n for n, _ in out]} (diagnostic: ~{1 + len(out)} extra forwards per round)")
    return _shadow_cache[1]


def stats_every() -> int:
    if not _stats_every_cache[0]:
        try:
            _stats_every_cache[1] = max(0, int(os.environ.get(ENV_STATS, "0") or 0))
        except ValueError:
            _stats_every_cache[1] = 0
        _stats_every_cache[0] = True
    return int(_stats_every_cache[1])


def shadow_enabled() -> bool:
    return bool(shadow_policies())


def real_scope() -> Any:
    """Context manager for the REAL verify forward: the configured cut, or a no-op."""
    pol = cut_policy()
    return _moe().route_scope(pol) if pol is not None else contextlib.nullcontext()


# ---------------------------------------------------------------------------
# routing statistics (real verify rows)
# ---------------------------------------------------------------------------


class RouteStats:
    """Cumulative routing statistics of the real verify rows, per layer and overall."""

    def __init__(self) -> None:
        self.rounds = 0
        self.t = 0                                    # rows per round (last seen)
        self.k = 0
        self.layers: dict[int, dict[str, float]] = {}
        self.hist_u: dict[int, int] = {}
        self.tot = {"n": 0, "u": 0.0, "u01": 0.0, "ov": 0.0, "ov_n": 0, "m56": 0.0, "m456": 0.0, "m6": 0.0, "top1": 0.0, "rows": 0}

    def add_layer(self, layer: int, idx: np.ndarray, w: np.ndarray) -> None:
        t, k = idx.shape
        self.t, self.k = t, k
        share = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-20)
        ws = -np.sort(-share, axis=1)                                   # descending
        m56 = float(ws[:, max(k - 2, 0):].sum(axis=1).mean()) if k >= 3 else 0.0
        m456 = float(ws[:, max(k - 3, 0):].sum(axis=1).mean()) if k >= 4 else 0.0
        m6 = float(ws[:, -1].mean())
        u = int(len(np.unique(idx)))
        u01 = int(len(np.unique(idx[:2]))) if t >= 2 else k
        ov = 0.0
        for r in range(1, t):
            ov += len(set(idx[r].tolist()) & set(idx[r - 1].tolist())) / k
        ov_n = max(t - 1, 0)
        d = self.layers.setdefault(layer, {"n": 0, "u": 0.0, "m56": 0.0, "m456": 0.0, "ov": 0.0, "ov_n": 0})
        d["n"] += 1
        d["u"] += u
        d["m56"] += m56
        d["m456"] += m456
        d["ov"] += ov
        d["ov_n"] += ov_n
        self.hist_u[u] = self.hist_u.get(u, 0) + 1
        T = self.tot
        T["n"] += 1
        T["u"] += u
        T["u01"] += u01
        T["ov"] += ov
        T["ov_n"] += ov_n
        T["m56"] += m56
        T["m456"] += m456
        T["m6"] += m6
        T["top1"] += float(ws[:, 0].mean())

    def summary(self, off: int) -> dict[str, Any]:
        T = self.tot
        n = max(T["n"], 1)
        slots = self.t * self.k
        per_layer = {str(l): {"u": round(d["u"] / d["n"], 2), "m56": round(d["m56"] / d["n"], 4), "m456": round(d["m456"] / d["n"], 4)}
                     for l, d in sorted(self.layers.items())}
        return {
            "off": off, "rounds": self.rounds, "rows": self.t, "k": self.k, "slots": slots,
            "U_mean": round(T["u"] / n, 3), "U01_mean": round(T["u01"] / n, 3),
            "dedup_saving": round(1 - (T["u"] / n) / max(slots, 1), 4),
            "adj_overlap": round(T["ov"] / max(T["ov_n"], 1) if T["ov_n"] else 0.0, 4),
            "mass_rank56": round(T["m56"] / n, 4), "mass_rank456": round(T["m456"] / n, 4),
            "mass_rank6": round(T["m6"] / n, 4), "top1_share": round(T["top1"] / n, 4),
            "U_hist": {str(u): c for u, c in sorted(self.hist_u.items())},
            "layers": per_layer,
        }


_route_stats = RouteStats()


def observe_route(offset: int) -> None:
    """Fold the real verify forward's routing (moe route log) into the statistics; log every N rounds."""
    every = stats_every()
    moe = _moe()
    if every <= 0 or not moe.route_log_enabled():
        return
    recs = moe.route_log_drain()
    if not recs:
        return
    try:
        for layer, idx, w in recs:
            _route_stats.add_layer(int(layer), np.array(idx), np.array(w))
    except Exception as exc:  # noqa: BLE001 - diagnostics never break a round
        logger.warning(f"[ROUTE] stats failed: {type(exc).__name__}: {exc}")
        return
    _route_stats.rounds += 1
    if _route_stats.rounds % every == 0:
        logger.info("[ROUTE] " + json.dumps(_route_stats.summary(offset), separators=(",", ":")))


def reset_route_stats() -> None:
    global _route_stats
    _route_stats = RouteStats()


def begin_real() -> None:
    """Discard route-log entries left by earlier forwards so the next drain holds the real verify only."""
    moe = _moe()
    if moe.route_log_enabled():
        moe.route_log_drain()


# ---------------------------------------------------------------------------
# shadow evaluation
# ---------------------------------------------------------------------------


def run_shadow(model: Any, cache: Any, verify_in: Any, snapshot: Any, position: int, policies: list[tuple[str, Any]]) -> dict[str, Any]:
    """Run the control and every variant on the verify rows, rolling the cache back after each.

    Returns ``{"full": [rows, V] fp32, "variants": {name: [rows, V] fp32}}`` (evaluated full-vocab logits; scoring is :func:`digest`,
    after the real round knows its draft and its ban masks). The cache, the draft window and the compressor carries are exactly as
    before the call (``spec.rollback`` to ``position`` = a full reject, the same snapshot every time: its saved rows are values,
    never views of a buffer a later forward writes).
    """
    from mlx_lm.models.deepseek_v41 import spec

    moe = _moe()
    moe.route_log_drain()

    def forward(policy: Any) -> tuple[Any, float]:
        t0 = time.perf_counter()
        with moe.route_scope(policy):
            lg = model(verify_in, cache, argmax=False)                  # [1, rows, V] fp32, full vocab on every rank
        mx.eval(lg)
        dt = (time.perf_counter() - t0) * 1e3                           # wall of the whole forward (graph build overlapped with GPU execution, as in a round)
        st = spec.stashes(cache)
        spec.rollback(cache, snapshot, position, st)
        moe.route_log_drain()
        return lg[0].astype(mx.float32), dt

    full, t_full = forward(None)
    rec: dict[str, Any] = {"full": full, "variants": {}, "t_full": t_full, "t": {}}
    for name, pol in policies:
        rec["variants"][name], rec["t"][name] = forward(pol)
    return rec


def digest(rec: dict[str, Any], penalties: Any = None) -> dict[str, Any]:
    """Host-side scoring inputs from :func:`run_shadow` logits: per row the full model's argmax, top-1 probability and top-1/top-2 logit margin, and per variant
    its argmax and the full-model logit lost by taking it (``gap``). ``penalties`` (the real round's per-row ban sets, or None) is applied to every argmax exactly
    as the production ban path applies it, so a variant is scored against what the engine would really have committed."""
    full = rec["full"]
    top2 = mx.sort(mx.topk(full, 2, axis=-1), axis=-1)                  # ascending: [:, 0] runner-up, [:, 1] max
    p1 = mx.exp(top2[:, 1] - mx.logsumexp(full, axis=-1))
    margin = top2[:, 1] - top2[:, 0]
    mx.eval(p1, margin)

    def pick(lg: Any) -> np.ndarray:
        if penalties is None:
            return np.array(mx.argmax(lg, axis=-1))
        from exo.worker.engines.mlx.dsv41.no_repeat import argmax_after_ban_detailed

        ids, *_ = argmax_after_ban_detailed(lg, penalties)
        return np.array(ids)

    out: dict[str, Any] = {"ids_full": pick(full), "p1": np.array(p1), "margin": np.array(margin), "variants": {},
                           "t_full": rec.get("t_full"), "t": dict(rec.get("t") or {})}
    for name, lg in rec["variants"].items():
        ids_v = pick(lg)
        choice = mx.take_along_axis(full, mx.array(ids_v)[:, None], axis=-1)[:, 0]
        gap = top2[:, 1] - choice                                       # full-model logit lost by taking the variant's token
        mx.eval(gap)
        out["variants"][name] = (ids_v, np.array(gap))
    return out


class ShadowStats:
    """Cumulative per-variant counters over the rows a round commits (accepted drafts + the bonus row)."""

    def __init__(self) -> None:
        self.rounds = 0
        self.control_bad = 0                                            # control vs real argmax disagreements (must stay 0)
        self.control_rows = 0
        self.t_full_sum = 0.0                                           # wall ms of the full-routing shadow forward (the in-situ reference for the ablations)
        self.t_full_n = 0
        self.v: dict[str, dict[str, float]] = {}
        self.flip_lines = 0

    def _slot(self, name: str) -> dict[str, float]:
        return self.v.setdefault(name, {"rows": 0, "agree": 0, "flips": 0, "conf_flips": 0, "tie_flips": 0, "gap_sum": 0.0, "gap_conf_sum": 0.0,
                                        "tok_full": 0, "tok_var": 0, "false_acc": 0, "false_rej": 0, "rounds": 0, "committed_same": 0, "t_sum": 0.0, "t_n": 0})

    def observe(self, rec: dict[str, Any], draft: list[int], target: list[int], accepted: int, off: int) -> None:
        self.rounds += 1
        if rec.get("t_full") is not None:
            self.t_full_sum += float(rec["t_full"])
            self.t_full_n += 1
        ids_full, p1, margin = rec["ids_full"], rec["p1"], rec["margin"]
        n_commit = min(accepted + 1, len(target))
        self.control_rows += n_commit
        self.control_bad += int(sum(int(ids_full[i]) != int(target[i]) for i in range(n_commit)))
        for name, (ids_v, gap) in rec["variants"].items():
            d = self._slot(name)
            tv = (rec.get("t") or {}).get(name)
            if tv is not None:
                d["t_sum"] += float(tv)
                d["t_n"] += 1
            d["rounds"] += 1
            d["rows"] += n_commit
            same = True
            for i in range(n_commit):
                if int(ids_v[i]) == int(target[i]):
                    d["agree"] += 1
                else:
                    same = False
                    d["flips"] += 1
                    conf = float(p1[i]) > CONFIDENT_P
                    tie = float(margin[i]) < NEAR_TIE_MARGIN
                    d["conf_flips"] += int(conf)
                    d["tie_flips"] += int(tie)
                    d["gap_sum"] += float(gap[i])
                    d["gap_conf_sum"] += float(gap[i]) if conf else 0.0
                    if self.flip_lines < _MAX_FLIP_LINES:
                        self.flip_lines += 1
                        logger.info("[SHADOW-FLIP] " + json.dumps(
                            {"v": name, "off": off, "row": i, "full": int(target[i]), "var": int(ids_v[i]), "p1": round(float(p1[i]), 4),
                             "margin": round(float(margin[i]), 3), "gap": round(float(gap[i]), 3)}, separators=(",", ":")))
            d["committed_same"] += int(same)
            acc_v = 0
            while acc_v < len(draft) and acc_v < len(ids_v) and int(ids_v[acc_v]) == int(draft[acc_v]):
                acc_v += 1
            d["tok_full"] += accepted + 1
            d["tok_var"] += acc_v + 1
            d["false_acc"] += max(0, acc_v - accepted)
            d["false_rej"] += max(0, accepted - acc_v)

    def summary(self, off: int) -> dict[str, Any]:
        out: dict[str, Any] = {"off": off, "rounds": self.rounds, "control_bad": self.control_bad, "control_rows": self.control_rows, "variants": {},
                               "t_full_ms": round(self.t_full_sum / max(self.t_full_n, 1), 2), "t_full_sum": round(self.t_full_sum, 2), "t_full_n": self.t_full_n}
        for name, d in self.v.items():
            rows = max(d["rows"], 1)
            out["variants"][name] = {
                "rows": int(d["rows"]), "agree": round(d["agree"] / rows, 5), "flips": int(d["flips"]),
                "conf_flips": int(d["conf_flips"]), "tie_flips": int(d["tie_flips"]),
                "mean_gap": round(d["gap_sum"] / max(d["flips"], 1), 3),
                "tok_per_round_full": round(d["tok_full"] / max(d["rounds"], 1), 3),
                "tok_per_round_var": round(d["tok_var"] / max(d["rounds"], 1), 3),
                "false_acc": int(d["false_acc"]), "false_rej": int(d["false_rej"]),
                "rounds_all_same": round(d["committed_same"] / max(d["rounds"], 1), 4),
                "t_ms": round(d["t_sum"] / max(d["t_n"], 1), 2),
                "raw": {k: (round(v, 4) if isinstance(v, float) else int(v)) for k, v in d.items()},
            }
        return out


_shadow_stats = ShadowStats()
_SHADOW_LOG_EVERY = 8


def observe_shadow(rec: dict[str, Any], draft: list[int], target: list[int], accepted: int, off: int, penalties: Any = None) -> None:
    """Score the shadow record against the real round's outcome; log the cumulative summary every few rounds."""
    try:
        _shadow_stats.observe(digest(rec, penalties), draft, target, accepted, off)
        if _shadow_stats.rounds % _SHADOW_LOG_EVERY == 0:
            logger.info("[SHADOW] " + json.dumps(_shadow_stats.summary(off), separators=(",", ":")))
    except Exception as exc:  # noqa: BLE001 - diagnostics never break a round
        logger.warning(f"[SHADOW] observe failed: {type(exc).__name__}: {exc}")


def reset_shadow_stats() -> None:
    global _shadow_stats
    _shadow_stats = ShadowStats()