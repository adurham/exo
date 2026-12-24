"""Multi-turn session wiring for the DSv4.1 engine.

WHAT THIS IS. The engine's conversation store, and the piece that turns a
request's prompt into a turn on a LIVE cache instead of a fresh one. Without it
``use_prefix_cache`` would be a lie: the engine would re-prefill the whole prompt
on every request. With it, turn N+1 of a conversation prefills only the delta
(``turn-2 prefill < 10% of turn 1``), which is the multi-turn acceptance bar.

It is deliberately NOT ``serve.Session``. That class owns a whole turn -- prefill
AND the speculative decode loop via ``spec.generate`` -- while this engine drives
decode with ``rounds._one_round``, whose contract the engine tests pin (fenced
prefill chunks, one anchor, tap-fed draft window). So this module takes the half
that is about STATE from the mlx-lm fork's ``session_cache.SessionCache``
(prefix match, rewind, checkpoint, token history) and leaves the decode loop to
the engine:

* :class:`Conversation` wraps one ``SessionCache`` -- the live ``ModelCache``
  (window ring + compressed KV + compressor carry + index keys + engram id
  history) -- plus the DSpark draft window that must stay in step with it.
* :meth:`Conversation.prefill` feeds a turn's NEW rows with the engine's own
  chunk loop (:func:`engine_prefill`: ``last_logit_only`` per chunk, a
  model-level eval fence every K layers, no post-prefill decode-prime probe, one
  sync per chunk) and returns the anchor row's logits. The prefill's per-chunk
  taps are pushed into the draft window here, so its ``n_ctx`` tracks
  ``cache.offset`` exactly.
* :meth:`Conversation.finish` checkpoints the whole turn (cache + history) so the
  next turn can extend it and :meth:`Conversation.cancel` can roll it back.

Reuse is exact: ``SessionCache`` rewinds to the newest checkpoint at or below the
common prefix and re-feeds only the delta, so a reused prefix is bitwise the
state a full prefill would have produced for the same chunk boundaries (the
fork's own suite measures cache-state |delta| = 0 with matching chunk plans).

MEASURED: see ``bench/pV7_engine_e2e.py`` for the command and the numbers.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import numpy as np

from exo.worker.engines.mlx.dsv41.errors import Dsv41UnsupportedFeature
from exo.worker.runner.bootstrap import logger

try:                                                        # DSV41_COMPILE_TRACE=1 (mlx_lm/compile_trace.py): per-chunk mx.compile retrace cost on the [PREFILLMEM] line
    from mlx_lm import compile_trace as _compile_trace
except Exception:  # noqa: BLE001
    _compile_trace = None

if TYPE_CHECKING:  # pragma: no cover - typing only (park imports this module)
    from exo.worker.engines.mlx.dsv41.park import ParkedStore

__all__ = [
    "Conversation",
    "Dsv41Sessions",
    "GreedySession",
    "TurnOutcome",
    "choose_prefill_step",
    "engine_prefill",
    "plan_prefill_stop",
]

#: Rows of shared prefix required before a resident conversation is reused for a
#: prompt that is not an exact extension of it. Deliberately not 0: every pair of
#: chat prompts shares the system header, and rewinding a big conversation to
#: "fix" a twenty-token overlap is worse than starting cold.
MIN_REUSE_TOKENS = 64

#: SSD parking of idle conversations (see ``dsv41/park.py``). Enabled by
#: default; ``EXO_DSV41_PARK=0`` disables it and makes eviction hard-discard, as
#: it was before. The park store itself owns the directory / budget / min-token
#: gates (``EXO_DSV41_PARK_DIR`` / ``EXO_DSV41_PARK_MAX_GB`` /
#: ``EXO_DSV41_PARK_MIN_TOKENS``).
PARK_ENV = "EXO_DSV41_PARK"


def _park_enabled() -> bool:
    """Whether SSD parking is on (default on; ``0``/``false``/``no``/``off`` off)."""
    return os.environ.get(PARK_ENV, "1").strip().lower() not in (
        "0", "false", "no", "off")


#: Layer spacing for the model-level eval fence on the engine prefill path. The
#: mlx-lm ``Model.__call__`` commits the chunk every ``_fence_every`` layers of a
#: multi-row forward (same ops, same dtypes -- fenced and unfenced are
#: bit-identical), which releases a chunk's O(context) indexer/compressor
#: transients as it progresses instead of holding them until the final
#: ``mx.eval``. ``0`` disables.
#: Plan §G1: after-turn idle checkpointing (keep-resident park). Default OFF:
#: with it unset nothing below runs and the runner's blocking idle wait is
#: unchanged.
CKPT_ENV = "EXO_DSV41_CKPT"
#: Re-checkpoint once this many rows were added since the last generation.
CKPT_MIN_DELTA_ENV = "EXO_DSV41_CKPT_MIN_DELTA"
DEFAULT_CKPT_MIN_DELTA = 2048
#: ...and only after the conversation has been idle this long (seconds).
CKPT_IDLE_S_ENV = "EXO_DSV41_CKPT_IDLE_S"
DEFAULT_CKPT_IDLE_S = 20.0
#: Runner idle-tick cadence (seconds) while EXO_DSV41_CKPT is on.
CKPT_TICK_S_ENV = "EXO_DSV41_CKPT_TICK_S"
DEFAULT_CKPT_TICK_S = 2.0
#: Back-off (seconds) after a checkpoint that FAILED (write error / ENOSPC /
#: not acked by every rank) before that conversation is tried again.
CKPT_RETRY_S_ENV = "EXO_DSV41_CKPT_RETRY_S"
DEFAULT_CKPT_RETRY_S = 120.0


def ckpt_enabled() -> bool:
    """Whether §G1 idle checkpointing is on (``EXO_DSV41_CKPT``, default OFF)."""
    raw = os.environ.get(CKPT_ENV)
    if raw is None:
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _read_float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return float(default)
    try:
        return float(raw)
    except ValueError:
        logger.warning(f"[DSV41] ignoring non-float {name}={raw!r}; using {default}")
        return float(default)


def ckpt_tick_seconds() -> float | None:
    """The runner idle-tick interval, or ``None`` when checkpointing is off."""
    if not ckpt_enabled():
        return None
    return max(0.05, _read_float_env(CKPT_TICK_S_ENV, DEFAULT_CKPT_TICK_S))


PREFILL_FENCE_EVERY_ENV = "EXO_PREFILL_FENCE_EVERY"
DEFAULT_PREFILL_FENCE_EVERY = 2

#: Per-chunk transient budget in DECIMAL megabytes for the chunk-size policy:
#: the indexer's worst-case score row for a chunk is ``step * offset * 4`` bytes
#: (fp32, [1, n, nb] with nb ~= end_pos/ratio), so the chunk shrinks as the
#: context grows to keep that row within the budget.
PREFILL_TRANSIENT_BUDGET_ENV = "EXO_PREFILL_TRANSIENT_BUDGET_MB"
DEFAULT_PREFILL_TRANSIENT_BUDGET_MB = 2048
#: Bytes per decimal MB (the budget env is named in MB, sizes are bytes).
_MBYTES_PER_MB = 1_000_000

#: Periodic checkpoint ladder during a turn's delta prefill. ``SessionCache.plan``
#: rewinds to the newest checkpoint at or below the prompt's longest common
#: prefix, so with checkpoints only at offset 0 and turn ends a ONE-row
#: undershoot below the newest turn end rewinds to 0 and re-feeds the whole
#: context (measured live: a 30033-row follow-up re-fed all 30007 rows, 112.5 s
#: instead of seconds). A ladder checkpoint every ``spacing`` rows bounds that
#: re-feed to ~``spacing`` rows. ``0`` disables the ladder. Explicit
#: ``checkpoint_spacing`` on :class:`Conversation` overrides the env.
CHECKPOINT_SPACING_ENV = "EXO_DSV41_CHECKPOINT_SPACING_ROWS"
DEFAULT_CHECKPOINT_SPACING_ROWS = 1024

#: End-anchored margin rung: force one checkpoint within ``margin`` rows of a
#: turn's delta END, so the confirmed 1-3-row BPE-seam undershoot at the seam
#: costs ~``margin`` rows of refeed instead of a full context. Grid rungs alone
#: would miss the seam. ``0`` disables it; a call no longer than ``margin`` is
#: skipped (its prompt-end checkpoint already anchors it).
CHECKPOINT_MARGIN_ENV = "EXO_DSV41_CHECKPOINT_MARGIN_ROWS"
DEFAULT_CHECKPOINT_MARGIN_ROWS = 512

#: Retained checkpoints per conversation (body rings + carries + draft window).
#: Retention bounds the ladder's memory; the ladder (spacing) bounds worst-case
#: re-feed. Never prune offset 0 (the sibling mlx-lm ``snapshot()`` change keeps
#: it): pure-newest-N silently degrades an old-prefix rewind to rewind-to-0.
CHECKPOINT_KEEP_ENV = "EXO_DSV41_CHECKPOINT_KEEP"
DEFAULT_CHECKPOINT_KEEP = 32


def _read_int_env(name: str, default: int) -> int:
    """Integer env override, falling back to ``default`` on a bad value.

    A malformed override must not crash a worker at engine-construction time;
    the fallback keeps the node serving with the documented default.
    """
    raw = os.environ.get(name)
    if raw is None:
        return int(default)
    try:
        return int(raw)
    except ValueError:
        logger.warning(
            f"[DSV41] ignoring non-integer {name}={raw!r}; using {default}"
        )
        return int(default)


def _indexer_row_bytes() -> int:
    """Bytes per element of the indexer's offset-scaling transient, probed at import.

    The chunk policy charges ``step * offset * <this>`` bytes for the indexer's
    per-chunk transient; this function reports the charge of the DEPLOYED shape.

    * Classic path (``DSV41_INDEXER_HIER`` off): the materialized ``[b, n, nb]``
      score row, fp32 (4 B) or bf16 (2 B, the shipped row) per element.
    * M2 hierarchical path (``DSV41_INDEXER_HIER`` on, the shipped default): the
      row is never materialized. The offset-scaling transient is the block-maxima
      buffer ``[b, n, nb/block]`` fp32 plus its negated ``argpartition`` twin --
      ``2 * 4 / block`` bytes per element = 1 B at the default ``block=8``. Billing
      the vanished row here would shrink chunks from ~524K offset onward for a
      buffer that no longer exists (the M2 deep-chunk reclaim).

    Both gates are read by ``mlx_lm`` at ITS import, so the deployed value is a
    process-lifetime constant. Falls back to fp32's 4 on import trouble.
    """
    import importlib

    try:
        indexer = importlib.import_module("mlx_lm.models.deepseek_v41.indexer")
        if bool(getattr(indexer, "_HIER", False)):  # noqa: B009 - set at mlx-lm import
            block = max(1, int(getattr(indexer, "_HIER_BLOCK", 8)))  # noqa: B009
            # ceil(2 * 4 / block) as an int: 1 at block=8, 2 at block=4.
            return max(1, -(-8 // block))
        dtype = getattr(indexer, "_ROW_DTYPE")  # noqa: B009 - set at mlx-lm import
        return int(dtype.size)  # pyright: ignore[reportAny] - mlx dtype is untyped
    except Exception:  # noqa: BLE001 - a dtype probe must never crash the worker
        return 4


_INDEXER_ROW_BYTES = _indexer_row_bytes()


def choose_prefill_step(
    offset: int,
    total: int,
    base: int,
    budget_bytes: int,
    floor: int = 128,
    row_bytes: int = 4,
) -> int:
    """Rows for the next prefill chunk under a transient-memory budget.

    Pure policy (no model, no MLX), so the schedule is unit-testable on the CPU.
    ``offset`` is the absolute cache position the chunk starts at and ``total``
    the absolute row this feed ends at (so ``total - offset`` rows remain). The
    indexer's per-chunk transient grows with ``step * offset`` (its logical
    length ``nb`` is the END position, which is ~offset here); it costs
    ``step * offset * row_bytes`` bytes (``row_bytes`` = the DEPLOYED charge:
    the score-row element size under the classic path -- 4 fp32, 2 bf16 -- or
    the block-maxima pair under M2 -- 1 at block=8; see
    :func:`_indexer_row_bytes`). We therefore keep the full ``base``
    chunk while that row fits in ``budget_bytes`` and shrink as the context
    grows. ``base`` is also the ceiling (only shrinking, never growing), and
    ``floor`` is the smallest chunk ever chosen (throughput does not profit from
    going lower). The result is clamped to the rows remaining and to at least 1,
    so ``total <= offset`` (nothing left) yields 1.
    """
    offset = max(int(offset), 0)
    remaining = int(total) - offset
    if remaining <= 0:
        return 1
    worst_row = max(1, int(row_bytes)) * max(offset, 1)  # bytes per row of the score row
    rows = min(int(base), max(int(floor), int(budget_bytes) // worst_row))
    return max(1, min(rows, remaining))


def plan_prefill_stop(
    done: int,
    total: int,
    step: int,
    *,
    tail_margin: int,
) -> int:
    """Delta-relative end row of the next prefill chunk, with a seam tail cut.

    Pure policy (no model, no MLX), so the schedule is unit-testable on the CPU.
    ``done`` rows of this feed are already in the cache, ``total`` is the feed's
    length and ``step`` the chunk the budget policy chose. Usually the chunk
    ends at ``min(done + step, total)``. When that would put the feed's final
    boundary at ``total`` with more than ``tail_margin`` rows since the previous
    chunk end, the last chunk is split so an INTERMEDIATE boundary lands at or
    just above ``total - tail_margin`` (inside the margin window, below
    ``total``). That boundary is where the margin rung can checkpoint just
    before a prompt's end, so the next turn's 1-3-row BPE-seam undershoot
    rewinds there instead of to the previous base-step boundary (up to ``step``
    rows back).

    Two guards keep this free at the edges:

    * a feed no longer than ``tail_margin`` is not split (its start is already a
      checkpoint within the margin window; the prompt-end checkpoint anchors it);
    * the penultimate piece is kept at least the prefill floor (128 rows, or
      ``tail_margin`` when that is smaller) long: if ``total - tail_margin``
      would be closer than that to ``done``, the cut moves up to
      ``done + floor``, which still lies inside the margin window.

    The result is deterministic from ``(done, total, step, tail_margin)`` and
    does not read any rank-local state: every TP rank running the same feed
    must get the same chunk sizes (shapes cross all_sum collectives).
    """
    stop = min(int(done) + int(step), int(total))
    margin = max(0, int(tail_margin))
    if margin <= 0 or stop < int(total):
        return stop
    remaining = int(total) - int(done)
    if remaining <= margin:
        return stop
    return max(int(total) - margin, int(done) + min(128, margin))


def _resolve_transient_budget_bytes(transient_budget_mb: int | None) -> int:
    """Transient budget in bytes: explicit MB wins, else the env, else default."""
    mb = (
        _read_int_env(PREFILL_TRANSIENT_BUDGET_ENV, DEFAULT_PREFILL_TRANSIENT_BUDGET_MB)
        if transient_budget_mb is None
        else int(transient_budget_mb)
    )
    return max(1, mb) * _MBYTES_PER_MB


def _resolve_fence_every(fence_every: int | None) -> int:
    """Fence spacing: explicit value wins, else the env, else the default."""
    if fence_every is None:
        return max(0, _read_int_env(PREFILL_FENCE_EVERY_ENV, DEFAULT_PREFILL_FENCE_EVERY))
    return max(0, int(fence_every))


def _resolve_tail_margin(tail_margin: int | None) -> int:
    """Seam tail margin: explicit from Conversation; unset disables (0).

    Deliberately not env-resolved here: ``Conversation`` owns the single env
    read (``EXO_DSV41_CHECKPOINT_MARGIN_ROWS``, same value as its margin rung)
    and passes it explicitly, so a direct driver caller cannot silently apply a
    second, differently-resolved margin (shapes must match across TP ranks).
    """
    return 0 if tail_margin is None else max(0, int(tail_margin))


class _LayerProf:
    """``EXO_PREFILL_LAYER_PROF=1`` (profiling only; run with ``EXO_PREFILL_FENCE_EVERY=1`` and ``MLX_GPU_TIME=1`` for one row per layer): wraps the model's fence hook and records, per fence, the wall time
    since the previous fence and the GPU-busy time of the command buffers committed in between (``mx.metal.gpu_time_ns``). ``wall - gpu`` is the part a fence cannot hide: host graph building, allocator
    and driver waits. The model sets ``_fence_layer`` before each call. Observation only: the inner (liveness) hook still runs and a failure here never reaches the forward."""

    def __init__(self, model: Any, inner: Callable[[], None] | None) -> None:
        self.model = model
        self.inner = inner
        self.rows: list[tuple[int, float, float]] = []
        self.split_rows: list[tuple[int, str, float, float]] = []
        self.t = time.perf_counter()
        self.g = self._gpu()

    @staticmethod
    def _gpu() -> int:
        try:
            return int(mx.metal.gpu_time_ns())
        except Exception:  # noqa: BLE001
            return 0

    def __call__(self) -> None:
        t, g = time.perf_counter(), self._gpu()
        self.rows.append((int(getattr(self.model, "_fence_layer", -1)), t - self.t, (g - self.g) / 1e9))
        self.t, self.g = t, g
        if self.inner is not None:
            self.inner()

    def split(self, layer: int, part: str) -> None:
        """Called by the model right after the attention / FFN half of ``layer`` was evaluated (EXO_PREFILL_LAYER_PROF=split)."""
        t, g = time.perf_counter(), self._gpu()
        self.split_rows.append((layer, part, t - self.t, (g - self.g) / 1e9))
        self.t, self.g = t, g

    def _kind(self, layer_id: int) -> str:
        try:
            lyr = self.model.layers[layer_id]
            attn = getattr(lyr, "attn", None)
            ratio = getattr(attn, "ratio", None)
            parts = [f"ratio={ratio}" if ratio else "swa"]
            if getattr(lyr, "engram", None) is not None:
                parts.append("engram")
            return " ".join(parts)
        except Exception:  # noqa: BLE001
            return "?"

    def report(self, rows: int, wall_s: float, gpu_s: float) -> None:
        agg: dict[int, list[float]] = {}
        for layer, wall, gpu in self.rows:
            a = agg.setdefault(layer, [0.0, 0.0, 0.0])
            a[0] += wall
            a[1] += gpu
            a[2] += 1
        fw = sum(a[0] for a in agg.values())
        fg = sum(a[1] for a in agg.values())
        lines = [
            f"[LAYERPROF] rows={rows} fences={len(self.rows)} prefill wall={wall_s:.2f}s gpu={gpu_s:.2f}s | inside fences wall={fw:.2f}s gpu={fg:.2f}s | outside (embed/head/tail) wall={wall_s - fw:.2f}s gpu={gpu_s - fg:.2f}s"
        ]
        if self.split_rows:
            sp: dict[tuple[int, str], list[float]] = {}
            for layer, part, wall, gpu in self.split_rows:
                a = sp.setdefault((layer, part), [0.0, 0.0, 0.0])
                a[0] += wall
                a[1] += gpu
                a[2] += 1
            for (layer, part), (w, g, n) in sorted(sp.items(), key=lambda kv: (kv[0][0], kv[0][1] != "attn")):
                lines.append(f"[LAYERPROF] L{layer:02d}.{part} {self._kind(layer):<16} n={int(n)} wall={w * 1000:8.1f} ms gpu={g * 1000:8.1f} ms gap={(w - g) * 1000:7.1f} ms ({100 * g / max(w, 1e-9):4.0f}% busy)")
        for layer in sorted(agg):
            w, g, n = agg[layer]
            lines.append(f"[LAYERPROF] L{layer:02d} {self._kind(layer):<16} n={int(n)} wall={w * 1000:8.1f} ms gpu={g * 1000:8.1f} ms gap={(w - g) * 1000:7.1f} ms ({100 * g / max(w, 1e-9):4.0f}% busy)")
        logger.info("\n".join(lines))


def engine_prefill(
    model: Any,
    ids: Any,
    cache: Any,
    *,
    chunk: int | None = None,
    long_chunk: int | None = None,
    long_threshold: int | None = None,
    fence_every: int | None = None,
    transient_budget_bytes: int | None = None,
    tail_margin: int | None = None,
    last_logit_only: bool = True,
    argmax: bool = False,
    return_taps: bool = False,
    taps_out: Any = None,
    progress: Any = None,
    taps_cb: Any = None,  # pyright: ignore[reportAny]
    fence_hook: Callable[[], None] | None = None,
    **rest: Any,
) -> Any:
    """The engine's prefill loop, as a driver for ``SessionCache``.

    Same signature and chunk policy as ``prefill.prefill``/``chunked_prefill`` so
    ``SessionCache`` can take it as ``prefill_fn``, but with the engine's own
    shape: every chunk is one ``last_logit_only`` forward (intermediate chunks
    need no full-row head projection), one sync each, no periodic pool clears
    and no post-prefill decode-prime probe. A reused-prefix turn and a cold turn
    run this SAME loop, so session reuse cannot change the tokens it produces.

    Transient bound (a 1M-token prefill must not OOM a 128 GiB node):

    * **eval fences** -- the whole loop runs with ``model._fence_every`` set
      (from ``fence_every``, else ``EXO_PREFILL_FENCE_EVERY``, default 2), so
      ``Model.__call__`` commits each multi-row chunk in K-layer command buffers
      instead of one giant lazy graph. That releases each layer's O(context)
      indexer score rows / compressor ``kv_all`` copies as the chunk progresses
      instead of pinning them until the final ``mx.eval``. Fences change no op
      and no dtype (fenced and unfenced runs are bit-identical); single-row
      (decode) forwards ignore them. The previous value is restored in a
      ``finally``.
    * **transient-budget chunking** -- unless the caller pins ``long_threshold``
      (legacy fixed-crossover behaviour, kept for compatibility and for
      ``SessionCache._prefill_planned``), the chunk size comes from
      :func:`choose_prefill_step`: the indexer's per-chunk transient for a
      chunk is ``step * offset * row_bytes`` (``row_bytes`` follows the deployed
      shape -- see :func:`_indexer_row_bytes`), so the chunk stays at ``chunk`` while
      that row fits ``transient_budget_bytes`` (else
      ``EXO_PREFILL_TRANSIENT_BUDGET_MB``, default 2048 MB) and shrinks to a
      128-row floor as the context grows.
    * **tail seam boundary** -- on that budget path, when the final chunk would
      leave no chunk end within ``tail_margin`` rows of the feed's end,
      :func:`plan_prefill_stop` splits the last chunk so an intermediate chunk
      ends at or just above ``end - tail_margin``. The margin rung then
      checkpoints there
      (instead of only at the prompt end, which the next turn's BPE-seam
      undershoot sits below). ``tail_margin`` comes explicitly from
      :class:`Conversation` (its ``checkpoint_margin``, resolved once from
      ``EXO_DSV41_CHECKPOINT_MARGIN_ROWS``, default 512); unset/0 disables.
      Callers that pin a fixed ``long_threshold`` (including
      ``_prefill_planned``'s image-span plan) keep their exact chunk boundaries
      and skip the cut.

    ``taps_out`` collects the per-chunk DSpark taps (the draft window's context
    feed); ``progress`` is ``fn(chunks, rows_done, elapsed_s)`` and doubles as
    the engine's cancellation point. ``taps_cb`` -- optional -- is
    ``fn(chunk_taps_dict)`` called at each chunk END, right after that chunk's
    taps are committed (``mx.eval``), so a caller can feed them into the draft
    window immediately and keep ``draft_ctx == offset`` at every chunk boundary
    (which is what makes a mid-prefill checkpoint a consistent pair). Taps are
    still collected into ``taps_out`` for compatibility; the two are
    independent and a caller that feeds per chunk must NOT also batch-feed
    ``taps_out`` (double-apply).

    ``fence_hook`` is the fence-point liveness callback: it is installed on the
    model as ``model._fence_hook`` for the duration of the loop (the sibling
    mlx-lm change calls it after each model-level ``mx.eval`` fence), so each
    multi-row chunk re-emits the runner's status at a point backed by K layers
    of actually-committed compute. The previous value is restored in a
    ``finally``, exactly like the fence spacing. It only reaches the model
    thread; this driver never calls it directly.
    """
    del rest  # tolerated, unused driver keywords (forward compatibility)
    if isinstance(ids, mx.array):
        ids_mx = ids if ids.ndim == 2 else ids[None]
    else:
        ids_mx = mx.array(np.asarray(ids, dtype=np.int64)[None])
    total = int(ids_mx.shape[1])
    if total == 0:
        raise ValueError("engine_prefill: empty ids")

    base = 512 if chunk is None else int(chunk)
    long_step = 128 if long_chunk is None else int(long_chunk)
    # ``long_threshold`` is None for the engine's own path (budget policy); a
    # caller that sets it explicitly (e.g. SessionCache's forced chunk plan)
    # gets the legacy fixed-crossover branch, which takes precedence.
    threshold = None if long_threshold is None else int(long_threshold)
    # ``transient_budget_bytes`` is already bytes (the partial in Conversation
    # resolved the MB env); absent => resolve the env/default here.
    budget_bytes = (
        _resolve_transient_budget_bytes(None)
        if transient_budget_bytes is None
        else int(transient_budget_bytes)
    )
    want_taps = bool(return_taps or taps_out is not None)

    # Log the EFFECTIVE transient controls once per prefill call: both knobs
    # were previously read from env but never forwarded by the launcher, so the
    # deployed values were invisible. One line per call is noise-free and makes
    # the live config checkable from the runner log.
    _fence_eff = _resolve_fence_every(fence_every)
    _tail_eff = _resolve_tail_margin(tail_margin)
    hook_on = bool(_fence_eff > 0 and fence_hook is not None)
    logger.info(
        f"[DSV41] prefill controls: fence_every={_fence_eff} "
        f"transient_budget_mb={budget_bytes // _MBYTES_PER_MB} "
        f"score_row_bytes={_indexer_row_bytes()} "
        f"tail_margin={_tail_eff} "
        f"fence_hook={'on' if hook_on else 'off'} "
        f"(rows={total}, base={base})"
    )
    if fence_hook is not None and _fence_eff == 0:
        # The hook rides the model-level eval fence; with no fence it is never
        # called, so a long prefill emits nothing and the supervisor's hang
        # watchdog may SIGKILL a healthy runner. Loud once per prefill.
        logger.warning(  # pyright: ignore[reportUnknownMemberType]
            "[DSV41] liveness hook unavailable: fence_every=0 "
            "(EXO_PREFILL_FENCE_EVERY resolved to 0), so no fence point fires"
        )

    t0 = time.perf_counter()
    out = None
    done = 0
    nchunks = 0
    last_taps = None
    _prefill_mem_every = max(0, _read_int_env("EXO_DSV41_PREFILL_MEM", 0))
    _ph = [0.0] * 8                              # wall/gpu seconds: model(), mx.eval(handle), taps_cb, progress (logged as [PREFILLPHASES] when EXO_DSV41_PREFILL_MEM is on)
    _gn = lambda: int(mx.metal.gpu_time_ns()) if _prefill_mem_every else 0  # noqa: E731
    try:
        _gpu0_ns = int(mx.metal.gpu_time_ns())          # MLX_GPU_TIME=1: GPU-busy time of the prefill (wall - gpu = host / allocator / driver wait)
    except Exception:  # noqa: BLE001
        _gpu0_ns = 0
    fence_prev = getattr(model, "_fence_every", None)
    hook_prev = getattr(model, "_fence_hook", None)  # pyright: ignore[reportAny]
    model._fence_every = _fence_eff
    _prof_mode = os.environ.get("EXO_PREFILL_LAYER_PROF", "")
    layer_prof = _LayerProf(model, fence_hook) if (_fence_eff > 0 and _prof_mode in ("1", "true", "on", "split", "split2")) else None
    model._fence_hook = layer_prof if layer_prof is not None else fence_hook
    if layer_prof is not None and _prof_mode in ("split", "split2"):
        from mlx_lm.models.deepseek_v41 import model as _dsv41_model

        _dsv41_model.set_split_hook(layer_prof.split)
        if _prof_mode == "split2":
            from mlx_lm.models.deepseek_v41 import subprof as _dsv41_subprof

            _dsv41_subprof.set_hook(layer_prof.split)
    try:
        while done < total:
            _ct_prev = _compile_trace.snapshot() if _compile_trace is not None and _compile_trace.ACTIVE else None   # DSV41_COMPILE_TRACE=1: mx.compile retraces of this chunk
            offset: int = int(cache.offset)
            if threshold is not None:
                step = long_step if offset >= threshold else base
            else:
                # The chunk policy measures the future context length, so it
                # must receive the ABSOLUTE end position (offset + rows still
                # to feed), never the delta's row count: a resumed session's
                # delta starts at offset > 0, and `total - offset` would go
                # negative partway through, pinning the policy to the 1-row
                # floor for the whole tail (each remaining row as its own
                # single-row forward). Same-frame inputs keep fresh and delta
                # feeds on one schedule.
                step = choose_prefill_step(
                    offset,
                    offset + (total - done),
                    base,
                    budget_bytes,
                    row_bytes=_indexer_row_bytes(),
                )
            if threshold is None and _tail_eff > 0:
                # Seam tail cut: keep an intermediate boundary tail_margin rows
                # before the prompt end so the margin rung can checkpoint just
                # above the next turn's BPE-seam undershoot. Skipped when a
                # caller pins long_threshold (the image-span / chunk_plan path
                # in SessionCache._prefill_planned), whose piece boundaries are
                # load-bearing and must stay exact.
                stop = plan_prefill_stop(done, total, step, tail_margin=_tail_eff)
            else:
                stop = min(done + step, total)
            piece = ids_mx[:, done:stop]
            last = stop == total
            _t0, _g0 = time.perf_counter(), _gn()
            res = model(
                piece,
                cache,
                last_logit_only=True if not last else last_logit_only,
                return_taps=want_taps,
                argmax=argmax if last else False,
            )
            _t1, _g1 = time.perf_counter(), _gn()
            handle, taps = res if isinstance(res, tuple) else (res, None)
            if taps is not None and taps_out is not None:
                taps_out.append(taps)
                last_taps = taps
            mx.eval(handle, *(taps.values() if taps else []))
            _t2, _g2 = time.perf_counter(), _gn()
            if taps_cb is not None and taps is not None:
                # Per-chunk draft feed: BEFORE the caller's progress point (and
                # therefore before any checkpoint it drives), so the draft window
                # sits at the same row as the body cache at that boundary.
                taps_cb(taps)
            _t3, _g3 = time.perf_counter(), _gn()
            _ph[0] += _t1 - _t0
            _ph[1] += (_g1 - _g0) / 1e9
            _ph[2] += _t2 - _t1
            _ph[3] += (_g2 - _g1) / 1e9
            _ph[4] += _t3 - _t2
            _ph[5] += (_g3 - _g2) / 1e9
            if last:
                out = handle
            done = stop
            nchunks += 1
            if _prefill_mem_every and nchunks % _prefill_mem_every == 0:
                # EXO_DSV41_PREFILL_MEM=N: the allocator's own view every N chunks (never vmmap the live runner: it stalls the peer's collective)
                logger.info(
                    f"[PREFILLMEM] chunk={nchunks} rows={done}/{total} off={int(cache.offset)} step={step} t={time.perf_counter() - t0:.1f}s "
                    f"gpu={(int(mx.metal.gpu_time_ns()) - _gpu0_ns) / 1e9 if _gpu0_ns else 0.0:.1f}s "
                    f"active={mx.get_active_memory() / 2**30:.2f} cache={mx.get_cache_memory() / 2**30:.2f} peak={mx.get_peak_memory() / 2**30:.2f} GiB"
                    + (f" {_compile_trace.line(_ct_prev)}" if _ct_prev is not None else "")
                )
            if progress is not None:
                _t4, _g4 = time.perf_counter(), _gn()
                progress(nchunks, done, time.perf_counter() - t0)
                _ph[6] += time.perf_counter() - _t4
                _ph[7] += (_gn() - _g4) / 1e9
    finally:
        model._fence_every = fence_prev if fence_prev is not None else 0
        model._fence_hook = hook_prev
    if _prefill_mem_every:
        logger.info(
            f"[PREFILLPHASES] rows={total} total={time.perf_counter() - t0:.2f}s | model() wall={_ph[0]:.2f}s gpu={_ph[1]:.2f}s | mx.eval(handle) wall={_ph[2]:.2f}s gpu={_ph[3]:.2f}s | "
            f"taps_cb (draft feed + checkpoint) wall={_ph[4]:.2f}s gpu={_ph[5]:.2f}s | progress wall={_ph[6]:.2f}s gpu={_ph[7]:.2f}s"
        )
    if layer_prof is not None:
        if _prof_mode in ("split", "split2"):
            from mlx_lm.models.deepseek_v41 import model as _dsv41_model

            _dsv41_model.set_split_hook(None)
            if _prof_mode == "split2":
                from mlx_lm.models.deepseek_v41 import subprof as _dsv41_subprof

                _dsv41_subprof.set_hook(None)
        layer_prof.report(total, time.perf_counter() - t0, (int(mx.metal.gpu_time_ns()) - _gpu0_ns) / 1e9 if _gpu0_ns else 0.0)
    if getattr(model, "_fence_hook_failed", False):  # pyright: ignore[reportAny]
        # The model-side wrapper latches this after a hook bug (it disables the
        # hook and logs once at WARNING). Surface it at CRITICAL: from here on
        # the runner is silent during this prefill even though it is healthy,
        # which is exactly the false-hang class this hook exists to prevent.
        logger.critical(  # pyright: ignore[reportUnknownMemberType]
            "[DSV41] prefill fence liveness hook FAILED and was disabled for "
            "subsequent forwards; a long prefill may now go silent (see the "
            "model-side warning) and a healthy runner may be killed"
        )
        model._fence_hook_failed = False
    if return_taps:
        return out, (last_taps if last_taps is not None else {})
    return out


@dataclass
class TurnOutcome:
    """One turn's fed rows plus the numbers the engine reports.

    ``tokens`` is filled in by the engine once its decode rounds have run; the
    prefill half of the turn only produces ``anchor_logits``.
    """

    anchor_logits: mx.array | None
    prompt_tokens: int
    prefill_tokens: int
    reused_tokens: int
    cache_offset: int
    tokens: list[int] = field(default_factory=list)
    hit: bool = False
    prefill_seconds: float = 0.0
    rewound_from: int | None = None
    committed: bool = False

    @property
    def reuse_ratio(self) -> float:
        return self.prefill_tokens / self.prompt_tokens if self.prompt_tokens else 0.0

    def __str__(self) -> str:
        return (
            f"prompt={self.prompt_tokens} prefill={self.prefill_tokens} "
            f"reuse={self.reused_tokens} cache={self.cache_offset}"
            + (f" rewind={self.rewound_from}" if self.rewound_from is not None else "")
            + ("" if self.committed else " UNCOMMITTED")
        )


def _ids_of(ids: Any) -> np.ndarray:
    arr = np.array(ids) if isinstance(ids, mx.array) else np.asarray(ids)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 1:
        raise ValueError(f"session ids must be [n] or [1, n], got {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.int64)


def conv_tokens_np(conv: Any) -> np.ndarray:
    """The token history of a conversation as ``int64`` numpy WITHOUT rebuilding a Python list.

    ``Conversation.tokens`` is ``[int(t) for t in self.cache.tokens]`` (22-28 ms per access at 491K tokens, on the request path via ``Dsv41Sessions.get`` and at every checkpoint hash / park decision), while
    the cache already holds the same values as an array. Read-only use: the array is the cache's own, never mutate it.
    """
    cache = getattr(conv, "cache", None)
    arr = getattr(cache, "tokens", None) if cache is not None else None
    if arr is None:
        arr = conv.tokens
    return np.asarray(arr, dtype=np.int64)


def _newest_boundary(cache: Any) -> int:  # pyright: ignore[reportAny]
    """Newest checkpoint position of a ``SessionCache`` (>= 0; offset 0 exists).

    The mlx-lm cache is dynamic, so strict pyright sees ``boundaries`` as
    ``list[Unknown]``; this local helper keeps that noise out of the call sites.
    """
    return int(max(cache.boundaries))  # pyright: ignore[reportAny]


def _has_boundary(cache: Any, pos: int) -> bool:  # pyright: ignore[reportAny]
    """Whether ``pos`` is already a checkpoint of ``cache`` (dedupe test)."""
    return bool(pos in cache.boundaries)  # pyright: ignore[reportAny]


class Conversation:
    """One conversation's live cache, draft window and token history.

    Serves both decode modes: the engine's round drafts and verifies when a head
    is attached (``uses_draft``), and steps one row at a time otherwise. The
    session state is identical either way.
    """

    def __init__(
        self,
        model: Any,
        head: Any | None,
        *,
        max_seq_len: int,
        chunk: int | None = None,
        long_chunk: int | None = None,
        long_threshold: int | None = None,
        transient_budget_mb: int | None = None,
        max_snapshots: int | None = None,
        checkpoint_spacing: int | None = None,
        checkpoint_margin: int | None = None,
        eos_id: int = 1,
        progress: Any = None,
        fence_hook: Callable[[], None] | None = None,
    ) -> None:
        from mlx_lm.models.deepseek_v41 import session_cache as _sc

        self.model = model
        self.head = head
        self.uses_draft = head is not None
        self.eos_id = int(eos_id)
        # Checkpoint-ladder cadence. Explicit values win (tests); otherwise the
        # env, else the documented defaults. ``spacing`` 0 disables the grid
        # ladder and ``margin`` 0 disables the end-anchored rung; ``keep`` is the
        # retained-snapshot cap handed to the SessionCache (which also keeps
        # offset 0 -- see the sibling snapshot() change).
        self._spacing = max(0, _read_int_env(CHECKPOINT_SPACING_ENV,
                                             DEFAULT_CHECKPOINT_SPACING_ROWS)
                            if checkpoint_spacing is None else int(checkpoint_spacing))
        self._margin = max(0, _read_int_env(CHECKPOINT_MARGIN_ENV,
                                            DEFAULT_CHECKPOINT_MARGIN_ROWS)
                           if checkpoint_margin is None else int(checkpoint_margin))
        keep = (_read_int_env(CHECKPOINT_KEEP_ENV, DEFAULT_CHECKPOINT_KEEP)
                if max_snapshots is None else int(max_snapshots))
        #: One warning per conversation when the draft window is out of lockstep
        #: at a cadence point; we then SKIP the checkpoint rather than snapshot
        #: an inconsistent pair.
        self._lockstep_warned = False
        #: ``total`` of the prefill call in flight (the end-anchored rung's
        #: reference); set/cleared around ``cache.append_turn``.
        self._prefill_total: int | None = None
        #: The end-anchored margin rung fires once per prefill call.
        self._margin_rung_done = False
        # Transient bound: run the prefill driver under an eval fence, and pass
        # the per-chunk byte budget the driver's chunk-size policy honours.
        # All three are driver-only keywords SessionCache does not forward, so
        # they ride ``prefill_fn`` via ``functools.partial``; ``inspect.signature``
        # on a partial keeps the underlying ``**rest``, so SessionCache still
        # sees the ``chunk``/``long_chunk``/``long_threshold`` capabilities.
        # ``fence_hook`` (the fence-point liveness callback) rides the same
        # partial: it is the ONLY path by which it reaches ``engine_prefill``,
        # since the mlx-lm-side SessionCache is untouched by this change (see
        # the design's exo driver contract). Both the conv/general
        # (``SessionCache._prefill_call``) and the planned
        # (``SessionCache._prefill_planned``) feed paths call this partial, so
        # the hook is installed on both.
        prefill_fn = functools.partial(
            engine_prefill,
            fence_every=None,  # None => the driver reads EXO_PREFILL_FENCE_EVERY
            transient_budget_bytes=_resolve_transient_budget_bytes(transient_budget_mb),
            # Same margin the end-anchored rung uses: the driver cuts a chunk
            # boundary that many rows before the prompt end so the rung has a
            # boundary to checkpoint at (before the next turn's seam). Both TP
            # ranks run the same Conversation config/env, so shapes agree.
            tail_margin=self._margin,
            fence_hook=fence_hook,
            # Feed each chunk's taps into the draft window as that chunk
            # completes -- the precondition for a mid-prefill checkpoint being a
            # CONSISTENT (body, draft) pair. The old post-delta batch feed is
            # therefore skipped in prefill().
            taps_cb=self._on_chunk_taps,
        )
        try:
            self.cache = _sc.SessionCache(
                model,
                max_seq_len=int(max_seq_len),
                max_snapshots=keep,
                prefill_fn=prefill_fn,
                chunk=chunk,
                long_chunk=long_chunk,
                long_threshold=long_threshold,
                progress=progress,
            )
        except _sc.CapacityError as e:  # pragma: no cover - defensive
            raise Dsv41UnsupportedFeature(
                f"DSV4.1 conversation does not fit this instance's cache: {e}"
            ) from e
        #: The DSpark draft window (``head.make_cache(1)``): primed from the
        #: prefill's per-chunk taps, appended to by the engine's verify rounds
        #: (``rounds._one_round``), and checkpointed with the body cache.
        self.draft_state: Any | None = None
        #: Draft-window copies keyed by cache checkpoint position: a cache rewind
        #: must rewind the draft window to the same row, or the two drift apart.
        self._draft_snaps: dict[int, list[tuple[Any, int]] | None] = {0: None}
        #: Next-token logits at each prompt-end checkpoint, so an exact repeat
        #: of a prompt (zero new rows) still has an anchor.
        self._anchor_at: dict[int, Any] = {}
        self._gen: list[int] = []
        #: Cache rows already in place when the CURRENT turn started; the
        #: generated history is aligned to position ``_base + k`` for entry ``k``.
        self._base = 0
        self.n_turns = 0
        self._inflight = False
        #: §G1 dirty tracking. ``ckpt_offset`` is the cache offset of the newest
        #: generation known to be on disk on EVERY rank (-1 = never), so
        #: ``dirty_tokens`` is the delta a checkpoint would add. ``ckpt_hash`` is
        #: the ``prefix_hash`` of the checkpointed token stream: an offset-only
        #: test misses a rewind+refeed to the SAME offset on a different branch
        #: (MED-1), so ``stream_changed`` compares against it.
        #: ``last_turn_end_ts`` (monotonic) is set at the turn-commit point.
        self.ckpt_offset = -1
        self.ckpt_hash = ""
        self.last_turn_end_ts = 0.0

    # -- §G1 dirty tracking ---------------------------------------------
    @property
    def dirty_tokens(self) -> int:
        """Rows added since the last committed disk generation (all rows if never)."""
        return self.offset - max(self.ckpt_offset, 0)

    @property
    def stream_changed(self) -> bool:
        """Whether the LIVE token stream differs from the checkpointed one.

        ``dirty_tokens`` is offset-only, so a turn that rewinds to a lower row
        and refeeds back to the SAME offset on a different branch reads as clean
        (``dirty_tokens == 0``) and its stale generation would be believed
        current (MED-1). Comparing the checkpointed stream's hash catches it.

        ``True`` when never checkpointed. When ``ckpt_offset`` is set but no
        stream hash was ever recorded (a manual/legacy state, or a hashing
        failure), this is ``False``: with no recorded identity there is nothing
        to differ FROM, so the caller falls back to the offset-only test --
        exactly the pre-MED-1 behaviour.
        """
        if self.ckpt_offset < 0:
            return True
        if not self.ckpt_hash:
            return False
        from mlx_lm.models.deepseek_v41 import session_cache as _sc

        try:
            live = _sc.prefix_hash(conv_tokens_np(self))
        except Exception:  # noqa: BLE001 - unhashable stream -> conservatively dirty
            return True
        return self.ckpt_hash != live

    @property
    def ever_checkpointed(self) -> bool:
        return self.ckpt_offset >= 0

    # -- introspection ----------------------------------------------------
    @property
    def offset(self) -> int:
        return int(self.cache.offset)

    @property
    def tokens(self) -> list[int]:
        return [int(t) for t in self.cache.tokens]

    @property
    def generated(self) -> list[int]:
        return list(self._gen)

    def draft_ctx(self) -> int:
        """Rows the draft window holds (must equal ``offset`` between turns)."""
        try:
            return int(self.draft_state[0].n_ctx)
        except Exception:  # pragma: no cover - no draft window
            return -1

    def summary(self) -> str:
        return (
            f"Conversation(turns={self.n_turns} cache={self.offset} "
            f"generated={len(self._gen)} draft_ctx={self.draft_ctx()}"
            + (" INFLIGHT" if self._inflight else "")
            + ")"
        )

    # -- turn -------------------------------------------------------------
    def prefill(self, prompt_ids: Any, *, chunk_plan: Any = None) -> TurnOutcome:
        """Feed this turn's NEW rows onto the live cache; returns the anchor.

        ``anchor_logits`` is the last fed row's logits: its argmax is this turn's
        first token, and it is what the engine hands to its first round.
        """
        from mlx_lm.models.deepseek_v41 import session_cache as _sc

        ids = _ids_of(prompt_ids)
        if ids.shape[0] == 0:
            raise ValueError("session turn: empty prompt")
        # Collecting the whole turn's per-chunk tap dicts is O(context) (~14 GB at
        # 300K) and is not needed: the per-chunk callback feeds the draft window
        # as each chunk lands. It used to be load-bearing because dropping it
        # ALSO passed taps_out=None, which made want_taps false on the mlx side,
        # so taps were never computed, the callback never fired, and a turn
        # extending a resident session died with "the draft window holds <N> rows
        # but the cache is at <M>". With the collector always passed and a
        # discard sink in place of the list, retention is gone and the feed is
        # intact -- measured at 300K: 23.86 vs 13.5 tok/s, peak 122.9 vs 132.4 GB,
        # with 300K deltas reusing 299,008 tokens in 13.2 s. Default is now the
        # sink; EXO_DSV41_PREFILL_TAPS_LIST=1 restores the list for attribution.
        _force_list = _read_int_env("EXO_DSV41_PREFILL_TAPS_LIST", 0)
        _want_taps_list = self.head is not None and _force_list > 0

        class _TapSink(list):
            """A list that keeps only the last chunk's taps.

            ``want_taps`` on the mlx side is ``taps_out is not None``, so this
            object must stay non-None for the per-chunk taps to be COMPUTED and
            handed to ``taps_cb`` (that is what feeds the draft window). It just
            does not retain the whole turn's dicts: O(context) of hidden states
            the caller never reads again.
            """

            def append(self, item: Any) -> None:
                self.clear()
                super().append(item)

        taps: list = [] if _want_taps_list else _TapSink()
        t0 = time.perf_counter()
        # The end-anchored margin rung's reference and its once-per-call latch;
        # cleared in the finally so a failed append cannot leave them stale.
        self._prefill_total = int(ids.shape[0])
        self._margin_rung_done = False
        try:
            # Rewind the draft window to the row the body cache will rewind to
            # BEFORE the delta is fed. The per-chunk callback advances the draft
            # as each chunk lands, so it must start from the same base the body
            # starts from -- otherwise feeding inside ``append_turn`` and
            # restoring after it would fight (the restore would wipe the feed,
            # or leave the draft a whole delta behind).
            _, draft_base, _ = self.cache.plan(ids)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            if self.draft_state is not None and self.draft_ctx() not in (-1, draft_base):
                self._restore_draft(draft_base)  # pyright: ignore[reportUnknownArgumentType]
            res = self.cache.append_turn(
                ids,
                argmax=False,
                return_taps=False,
                # ALWAYS pass the collector: ``want_taps`` on the mlx side is
                # ``taps_out is not None``, so passing None here does not merely
                # stop the retention -- it stops the taps being COMPUTED, which
                # stops ``taps_cb`` firing per chunk, which leaves the DSpark
                # draft window frozen while the body cache advances. That is the
                # "draft window holds N rows but the cache is at M" failure.
                # ``taps`` is either the real list or the discard sink.
                taps_out=taps,
                chunk_plan=chunk_plan,
                checkpoint=False,
            )
        except _sc.CapacityError as e:
            raise Dsv41UnsupportedFeature(
                f"DSV4.1 session out of context: {e}"
            ) from e
        except _sc.RollbackError as e:
            raise Dsv41UnsupportedFeature(f"DSV4.1 session rewind failed: {e}") from e
        finally:
            self._prefill_total = None
            self._margin_rung_done = False
        pre_s = time.perf_counter() - t0
        logits = res.logits
        if logits is None and int(res.tokens_prefilled) == 0:
            logits = self._anchor_at.get(self.offset)
        if logits is None:
            raise Dsv41UnsupportedFeature(
                "DSV4.1 session: this turn fed no new rows (the prompt is an exact "
                "cache hit) and the cache holds no anchor logits for it; append the "
                "new user text (or the previous reply) and retry."
            )
        self._base = self.offset - int(res.tokens_prefilled)
        # The delta's taps were fed PER CHUNK (``taps_cb``, before any ladder
        # checkpoint), so the draft window already sits at ``offset``. The
        # collected ``taps`` list is retained for compatibility but MUST NOT be
        # batch-fed again (double-apply). Only a driver that did NOT run the
        # per-chunk callback leaves ``draft_ctx`` behind and needs the fallback.
        if self.draft_ctx() not in (-1, self.offset):
            self._feed_taps(taps)  # pyright: ignore[reportUnknownMemberType]
        if self.draft_state is not None and self.draft_ctx() != self.offset:
            raise RuntimeError(
                f"DSV4.1 session: the draft window holds {self.draft_ctx()} rows "
                f"but the cache is at {self.offset}: they must advance together."
            )
        # Checkpoint the prompt end: a follow-up turn whose re-rendered reply
        # differs from the generated tokens then reuses this whole prompt.
        self._checkpoint()
        self._anchor_at[self.offset] = logits
        self._inflight = True
        return TurnOutcome(
            anchor_logits=logits,
            prompt_tokens=int(ids.shape[0]),
            prefill_tokens=int(res.tokens_prefilled),
            reused_tokens=int(res.tokens_reused),
            cache_offset=self.offset,
            hit=bool(res.hit),
            prefill_seconds=pre_s,
            rewound_from=res.rolled_back_from,
        )

    def _feed_taps(self, taps: list) -> None:  # pyright: ignore[reportMissingTypeArgument]
        """Push the prefill's per-chunk DSpark taps into the draft window.

        ``taps`` is a list of per-chunk tap dicts (the batch path); the
        per-chunk cadence path feeds one chunk at a time through here too.
        """
        if self.head is None or not taps:
            return
        ids = list(self.model.args.dspark_target_layer_ids)
        if self.draft_state is None:
            self.draft_state = self.head.make_cache(1)
        for chunk_taps in taps:
            cat = mx.concatenate([chunk_taps[layer] for layer in ids], axis=-1)
            self.head.append_ctx(cat, self.draft_state)

    def _feed_chunk_taps(self, chunk_taps: Any) -> None:  # pyright: ignore[reportAny]
        """Feed ONE chunk's taps into the draft window immediately."""
        self._feed_taps([chunk_taps])  # pyright: ignore[reportUnknownMemberType]

    def _on_chunk_taps(self, chunk_taps: Any) -> None:  # pyright: ignore[reportAny]
        """Per-chunk callback from ``engine_prefill``: draft feed + cadence.

        ORDER IS LOAD-BEARING. The chunk's taps are fed FIRST (this chunk's
        rows), so ``draft_ctx == offset`` holds when the margin and grid checks
        below decide to checkpoint; a checkpoint at this boundary therefore
        snapshots a CONSISTENT (body, draft) pair. ``engine_prefill`` calls this
        at each chunk end, after that chunk's taps are evaluated.
        """
        self._feed_chunk_taps(chunk_taps)
        self._margin_rung()
        self.maybe_checkpoint()
        # Per-chunk memory timeline (EXO_DSV41_CACHE_PROFILE=1): the chunk end is
        # the one eval-clean boundary during prefill, so a peak reset here makes
        # peak_memory_usage describe THIS chunk instead of the run. Answers the
        # question a turn-level peak cannot: is the transient chunk-width scratch
        # (scales with step size) or fixed per-chunk machinery (does not)?
        if os.environ.get("EXO_DSV41_CACHE_PROFILE"):
            try:
                import mlx.core as _mxp

                self._chunk_idx = getattr(self, "_chunk_idx", 0) + 1
                logger.info(
                    f"[MEMPROF chunk] n={self._chunk_idx} offset={self.offset} "
                    f"active={_mxp.get_active_memory() / 1e9:.2f}GB "
                    f"peak={_mxp.get_peak_memory() / 1e9:.2f}GB"
                )
                _mxp.reset_peak_memory()
            except Exception:
                pass

    def _margin_rung(self) -> None:
        """Force ONE checkpoint within ``margin`` rows of the prefill's end.

        Grid rungs land on multiples of ``spacing`` and can leave the delta end
        up to ``spacing`` rows past the newest rung -- exactly where the
        confirmed 1-3-row BPE-seam undershoot bites. This rung puts a checkpoint
        at the first chunk boundary at/after ``total - margin``, so the seam
        undershoot costs ~``margin`` rows of refeed. Skipped for calls no longer
        than ``margin`` (their prompt-end checkpoint already anchors them), and
        fires at most once per prefill call.
        """
        if self._margin <= 0 or self._margin_rung_done:
            return
        total = self._prefill_total
        if total is None or total <= self._margin:
            return
        if self.offset < total - self._margin:
            return
        self._margin_rung_done = True
        self.maybe_checkpoint(force=True)

    def maybe_checkpoint(self, *, force: bool = False) -> bool:
        """Take a ladder checkpoint when the cadence says so (or ``force``).

        Returns whether a snapshot was taken. The grid cadence fires when the
        newest existing boundary is at least ``spacing`` rows behind the cache
        offset (``spacing == 0`` disables it). Never snapshots when a boundary
        already equals ``self.offset`` (dedupe -- a refeed re-crossing a rung
        must not add a duplicate). Verifies the draft/body lockstep invariant
        first: with a draft window present, ``draft_ctx`` must equal ``offset``,
        else the checkpoint is SKIPPED with a one-time warning rather than
        snapshotting an inconsistent pair.
        """
        if not force:
            if self._spacing <= 0:
                return False
            newest = _newest_boundary(self.cache)
            if self.offset - newest < self._spacing:
                return False
        if _has_boundary(self.cache, self.offset):
            return False
        if self.draft_state is not None and self.draft_ctx() != self.offset:
            if not self._lockstep_warned:
                self._lockstep_warned = True
                logger.warning(  # pyright: ignore[reportUnknownMemberType]
                    "[DSV41] checkpoint cadence skipped: the draft window holds "
                    f"{self.draft_ctx()} rows but the cache is at {self.offset}; "
                    "refusing to checkpoint an inconsistent (body, draft) pair"
                )
            return False
        self._checkpoint()
        return True

    def mark_rows(self, ids: Any) -> None:
        """Book-keeping append for rows the engine's decode loop fed itself."""
        arr = _ids_of(ids)
        self.cache.mark_seen(arr)
        self._gen.extend(int(t) for t in arr)

    def finish(self, *, checkpoint: bool = True) -> None:
        """Close the turn: checkpoint the cache for the next one.

        ``checkpoint=False`` leaves it uncommitted so :meth:`cancel` has something
        real to roll back to (the engine always checkpoints).
        """
        if checkpoint:
            self._checkpoint()
            self._inflight = False
            # §G1: the turn-commit point (``draft n_ctx == offset`` holds here).
            # ``dirty_tokens`` is derived from ``offset - ckpt_offset``; the
            # idle clock starts now.
            self.last_turn_end_ts = time.monotonic()
        self.n_turns += 1

    def _checkpoint(self) -> None:
        """Snapshot the body cache and the draft window at the same row."""
        self.cache.snapshot()
        if self.draft_state is not None:
            saved = [(w.win_kv + 0, int(w.n_ctx)) for w in self.draft_state]
            mx.eval([kv for kv, _ in saved])
            self._draft_snaps[self.offset] = saved
        self._prune_stale_snaps()

    def _prune_stale_snaps(self) -> None:
        """Drop draft/anchor checkpoints with no body boundary (kept in lockstep).

        ``SessionCache`` prunes the body snapshots itself (retention + rewind);
        the draft-window and anchor dicts must follow, or a rewind to a dropped
        boundary leaves orphan keys behind. Called after every checkpoint and
        after a cancel/rewind.
        """
        keep = set(self.cache.boundaries)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
        for pos in [p for p in self._draft_snaps if p not in keep]:
            del self._draft_snaps[pos]
        for pos in [p for p in self._anchor_at if p not in keep]:
            del self._anchor_at[pos]

    def _restore_draft(self, pos: int) -> None:
        """Put the draft window back to the row the body cache was rewound to."""
        if pos not in self._draft_snaps:
            raise RuntimeError(
                f"DSV4.1 session: the cache rewound to {pos} but no draft-window "
                f"checkpoint exists there (have {sorted(self._draft_snaps)})."
            )
        saved = self._draft_snaps[pos]
        if saved is None or self.draft_state is None:
            self.draft_state = None
            return
        for w, (kv, n_ctx) in zip(self.draft_state, saved, strict=True):
            w.win_kv = kv + 0
            w.n_ctx = n_ctx

    def sync_history(self, prompt_ids: Any, turn: "TurnOutcome") -> None:
        """Align the token history with the rows the cache ACTUALLY holds.

        The engine's decode rounds feed rows with ``model(...)`` directly (they
        bypass the prefill driver), so ``SessionCache``'s own history never sees
        them. Reconcile it here, once per turn: after the turn the cache holds the
        prompt's rows plus every generated token except the LAST one (that token is
        the next turn's anchor and has not been fed). The write is direct because
        ``SessionCache.mark_seen`` refuses to be used as a catch-up (it requires the
        two views to already agree), and this module owns the engine side of that
        contract.
        """
        prompt = _ids_of(prompt_ids)
        rows = np.asarray(turn.tokens[: max(0, len(turn.tokens) - 1)], dtype=np.int64)
        # Absolute rows: the full prompt (reused prefix + this turn's prefill)
        # plus every generated token but the last.
        want = int(prompt.shape[0]) + int(rows.shape[0])
        held = int(self.cache.offset)
        if held != want:
            raise RuntimeError(
                f"DSV4.1 session: the cache holds {held} rows but this turn fed "
                f"{want} (prefill={turn.prefill_tokens}, reuse={turn.reused_tokens}); "
                "the decode rounds and the cache are out of step."
            )
        with contextlib.suppress(Exception):  # pragma: no cover - no stand-in history
            self.cache._ids = np.ascontiguousarray(np.concatenate([prompt, rows]))
        self._gen = [int(t) for t in turn.tokens]

    def cancel(self) -> int:
        """Roll the in-flight turn back: cache, and the generated history.

        ``_base`` is the offset the turn started from, so the history is truncated
        to the rows the cache still holds (``offset - _base`` entries).
        """
        if not self._inflight:
            return 0
        # Back to the turn START (the prompt-end checkpoint is newer than it).
        if self._base in self.cache.boundaries:  # pyright: ignore[reportUnknownMemberType]
            dropped = int(self.cache.rewind(self._base))
        else:
            dropped = int(self.cache.cancel())
        if self.draft_ctx() != -1:
            self._restore_draft(self.offset)
        # The rewind dropped every body snapshot above the target; the draft and
        # anchor dicts must drop the same keys (no orphans > the rewind target).
        self._prune_stale_snaps()
        keep = max(0, self.offset - self._base)
        if len(self._gen) > keep:
            del self._gen[keep:]
        self._inflight = False
        return dropped

    def close(self) -> None:
        self.cache.del_cache()
        self.draft_state = None


class GreedySession(Conversation):
    """A conversation with no DSpark head: same protocol, no drafting."""


@dataclass
class _Entry:
    session: Any
    last_used: float = field(default_factory=time.monotonic)


class Dsv41Sessions:
    """The engine's conversation store: bounded LRU of conversations.

    ``get(prompt_ids, key=...)`` returns the conversation this request belongs
    to: the one named by ``key`` when the client supplied a conversation id, else
    the resident conversation sharing the longest prefix with ``prompt_ids`` (at
    least :data:`MIN_REUSE_TOKENS` rows), else a new cold one.
    """

    def __init__(
        self,
        model: Any,
        head: Any | None,
        *,
        max_seq_len: int,
        chunk: int | None = None,
        long_chunk: int | None = None,
        long_threshold: int | None = None,
        transient_budget_mb: int | None = None,
        max_sessions: int = 2,
        max_snapshots: int | None = None,
        checkpoint_spacing: int | None = None,
        checkpoint_margin: int | None = None,
        eos_id: int = 1,
        use_draft: bool = True,
        progress: Callable[[int, int, float], None] | None = None,
        fence_heartbeat: Callable[[], None] | None = None,
        park_store: Any = None,
        fingerprint: Any = None,
        coordinator: Any = None,
        rank: int | None = None,
    ) -> None:
        self.model = model
        self.head = head if use_draft else None
        self.max_seq_len = int(max_seq_len)
        self.max_sessions = max(1, int(max_sessions))
        self.kw = dict(
            chunk=chunk,
            long_chunk=long_chunk,
            long_threshold=long_threshold,
            transient_budget_mb=transient_budget_mb,
            max_snapshots=max_snapshots,
            checkpoint_spacing=checkpoint_spacing,
            checkpoint_margin=checkpoint_margin,
            eos_id=eos_id,
        )
        #: Forwarded to Conversation -> SessionCache (kept OUT of ``self.kw`` so
        #: its value type does not widen the dict and break ``**`` unpacking).
        #: Without it the engine's per-chunk prefill-progress hook is unreachable
        #: and a prefill longer than the supervisor's hang-watchdog window emits
        #: no events, so a healthy runner is SIGKILLed mid-prefill.
        self._progress: Callable[[int, int, float], None] | None = progress
        #: Forwarded to Conversation -> SessionCache -> engine_prefill as the
        #: fence-point liveness hook (``model._fence_hook``). Kept OUT of
        #: ``self.kw`` for the same type-reason as ``_progress``: it is a
        #: callable, not a construction scalar, and must not reach the parked
        #: store's ``conv_kw`` (a restored conversation takes a fresh hook).
        self._fence_heartbeat: Callable[[], None] | None = fence_heartbeat
        self._entries: "collections.OrderedDict[str, _Entry]" = collections.OrderedDict()
        self.stats = collections.Counter()
        #: An injected park store (the tests pass one rooted at ``tmp_path``);
        #: ``None`` builds the default store lazily on the first eviction.
        self._park: "ParkedStore | None" = park_store
        #: The engine's build fingerprint (plan §G2), computed once by the
        #: engine and forwarded to the lazily-built park store so every manifest
        #: it writes is tagged and every restore is gated. ``None`` (tests, a
        #: fingerprintless engine) makes the store degrade gracefully.
        self._fingerprint = fingerprint
        #: Latched once a park-store build fails, so it is not retried per eviction.
        self._park_failed = False
        #: Plan §G4: the cross-rank park/restore coordinator (a
        #: ``coord.ParkCoordinator`` over the engine's coord subgroup), or
        #: ``None`` for a single rank / PP mode (local-only, pre-G4 behaviour).
        #: When set, EVERY park and restore call site takes part in the
        #: cross-rank exchange unconditionally -- even when parking is disabled
        #: or the store failed to build on this rank -- so a peer can never
        #: block on a missing counterpart.
        self._coordinator = coordinator
        #: This rank (tags park dir names + manifests); ``None`` = unknown.
        self._rank = rank
        #: §G1 checkpoint policy (read once; identical on every rank because
        #: the env is). ``_ckpt_backoff`` maps a conversation's prefix hash to
        #: the monotonic time it may be retried after an AGREED failure;
        #: ``_ckpt_cooldown_until`` is the global back-off after an agreed no-go.
        self.ckpt_min_delta = max(0, _read_int_env(CKPT_MIN_DELTA_ENV, DEFAULT_CKPT_MIN_DELTA))
        self.ckpt_idle_s = max(0.0, _read_float_env(CKPT_IDLE_S_ENV, DEFAULT_CKPT_IDLE_S))
        self.ckpt_retry_s = max(0.0, _read_float_env(CKPT_RETRY_S_ENV, DEFAULT_CKPT_RETRY_S))
        self._ckpt_backoff: dict[str, float] = {}
        self._ckpt_cooldown_until = 0.0

    # -- key resolution ---------------------------------------------------
    @staticmethod
    def key_for(prompt_ids: Any, key: str | None) -> str:
        from mlx_lm.models.deepseek_v41 import session_cache as _sc

        if key:
            return f"id:{key}"
        return "p:" + _sc.prefix_hash(_ids_of(prompt_ids))

    def get(
        self, prompt_ids: Any, key: str | None = None, *, reuse: bool = True
    ) -> Conversation:
        """The conversation this request belongs to.

        ``reuse=False`` (set by the engine for an image-carrying request) skips
        BOTH the resident prefix match AND the parked-store restore and opens a
        cold conversation. An image span is only valid inside the forward whose
        cache offset is 0, so a request whose prefill carries image spans must
        not join a conversation whose cache is already advanced: reuse would
        delta-prefill from a nonzero offset, which the vision splice refuses
        (that RuntimeError used to escape step() and kill the runner). The
        caller drops the conversation when the request finishes.
        """
        from mlx_lm.models.deepseek_v41 import session_cache as _sc

        ids = _ids_of(prompt_ids)
        if not reuse:
            self.stats["cold"] += 1
            logger.info(
                f"[DSV41] session forced cold: image-carrying request must not "
                f"reuse a resident conversation (this {len(ids)}-token prompt)."
            )
            return self._open("cold:" + _sc.prefix_hash(ids))
        if key:
            entry = self._entries.get(f"id:{key}")
            if entry is not None:
                self._entries.move_to_end(f"id:{key}")
                self.stats["reuse"] += 1
                return entry.session
            # Not resident: a parked session with the same conversation key is
            # the best possible match (no prefix threshold -- the client named it).
            restored = self._restore_parked(ids, key=key)
            if restored is not None:
                return restored
            return self._open(f"id:{key}")

        best, best_lcp = None, 0
        for k, entry in self._entries.items():
            lcp = _sc.common_prefix_len(ids, conv_tokens_np(entry.session))
            if lcp > best_lcp:
                best, best_lcp = k, lcp
        if best is not None and best_lcp >= MIN_REUSE_TOKENS:
            self._entries.move_to_end(best)
            self.stats["reuse"] += 1
            logger.info(
                f"[DSV41] session reuse: this {len(ids)}-token prompt matches a "
                f"resident conversation on {best_lcp} rows"
            )
            return self._entries[best].session
        # No resident match: consult the parked store before paying a cold
        # prefill. A hit restores the conversation (and its cache) from SSD.
        restored = self._restore_parked(ids, key=None)
        if restored is not None:
            return restored
        self.stats["cold"] += 1
        return self._open("p:" + _sc.prefix_hash(ids))

    # -- parking ----------------------------------------------------------

    def _park_store(self) -> "ParkedStore | None":
        """The park store (injected by tests, else built once from the env).

        Built lazily: a worker that never overflows its store never pays for it,
        and a store that cannot be constructed is not retried per eviction.
        """
        if self._park is not None:
            return self._park
        if self._park_failed:
            return None
        try:
            from exo.worker.engines.mlx.dsv41.park import ParkedStore

            self._park = ParkedStore(
                self.model, self.head,
                # ``fence_hook`` must ride the store's own conversation-build
                # path (like ``progress``): a restored parked conversation gets
                # a FRESH liveness hook, and without it a long delta prefill on
                # a restored conversation would emit no fence events and could
                # be SIGKILLed as hung. It is carried here, NOT in ``conv_kw``
                # (which is the bare construction-scalar dict).
                conv_kw=dict(self.kw, fence_hook=self._fence_heartbeat),
                progress=self._progress,
                # The engine's build fingerprint (plan §G2): forwarded so the
                # store stamps it into every manifest and gates every restore.
                fingerprint=self._fingerprint,
                # Plan §G4: cross-rank coordination + the rank tag.
                coordinator=self._coordinator,
                rank=self._rank,
            )
            return self._park
        except Exception as exc:  # noqa: BLE001 - parking is best-effort
            logger.warning(
                f"[DSV41] park store unavailable ({type(exc).__name__}: {exc}); "
                "eviction will hard-discard"
            )
            self._park_failed = True
            return None

    def _restore_parked(self, ids: Any, *, key: str | None) -> Conversation | None:
        """Try to restore a parked session for ``ids``; ``None`` on any miss.

        With a §G4 coordinator the restore is a cluster decision: every rank
        restores the same generation or every rank goes cold. This rank takes
        part even when parking is disabled or its store is unavailable (it
        then contributes "no candidates", forcing COLD everywhere) -- skipping
        the exchange would leave the peer blocked in it. Local errors degrade
        inside the driver; only a transport failure of the collective itself
        propagates (a real fault, as for ``RankAgreement``).
        """
        if self._coordinator is not None:
            from exo.worker.engines.mlx.dsv41.park import coordinated_restore

            store = self._park_store() if _park_enabled() else None
            conv = coordinated_restore(self._coordinator, store, ids, key=key)
        else:
            if not _park_enabled():
                return None
            store = self._park_store()
            if store is None:
                return None
            try:
                conv = store.try_restore(ids, key=key)
            except Exception as exc:  # noqa: BLE001 - restore never breaks a request
                logger.warning(
                    f"[DSV41] parked restore failed ({type(exc).__name__}: {exc}); "
                    "falling back to a cold open")
                self.stats["park_failed"] += 1
                return None
        if conv is None:
            return None
        store_key = self.key_for(ids, key)
        # §G1: the restored generation is on disk on every rank (the restore
        # was agreed / is local-only), so it is clean at its offset AND at its
        # token stream identity.
        conv.ckpt_offset = int(conv.offset)
        try:
            conv.ckpt_hash = self._ckpt_hash(conv)
        except Exception:  # noqa: BLE001 - unhashable stream stays conservatively dirty
            conv.ckpt_hash = ""
        conv.last_turn_end_ts = time.monotonic()
        self._entries[store_key] = _Entry(conv)
        self.stats["restored"] += 1
        logger.info(
            f"[DSV41] parked session restored: {len(conv_tokens_np(conv))} rows from SSD "
            f"(key={store_key})"
        )
        return conv

    def _open(self, key: str) -> Conversation:
        session = Conversation(
            self.model,
            self.head,
            max_seq_len=self.max_seq_len,
            progress=self._progress,
            fence_hook=self._fence_heartbeat,
            **self.kw,
        )
        self._entries[key] = _Entry(session)
        while len(self._entries) > self.max_sessions:
            victim_key, victim = self._entries.popitem(last=False)
            # Preserve the conversation id (if any) so a parked session can be
            # found by key later; prefix-keyed entries carry no client id.
            ckey = victim_key[3:] if victim_key.startswith("id:") else None
            self._evict(victim.session, key=ckey)
        return session

    def _evict(self, session: Any, *, key: str | None = None) -> None:
        """Park an idle conversation to SSD if possible, else close it outright.

        Parking is best-effort and must never raise: any failure (disabled,
        too short, mid-flight, unsafe draft window, disk error) falls back to the
        original hard ``close()``. The path is deliberately conservative --
        ``drop``/``close``/``cancel_all`` never reach here, so explicit
        discards stay hard.
        """
        parked = False
        # §G1: a conversation whose newest generation is already on disk on
        # EVERY rank (agreed checkpoint, nothing added since) need not be
        # rewritten on eviction. ``clean`` is derived from agreed bookkeeping
        # only, so it is identical on every rank; with a coordinator the
        # exchanges still run (store=None -> nothing written, nothing pruned).
        clean = bool(
            ckpt_enabled()
            and getattr(session, "ever_checkpointed", False)
            and getattr(session, "dirty_tokens", 1) == 0
            # A same-offset branch change is NOT clean: the on-disk generation is
            # the pre-rewind branch and must be rewritten on eviction (MED-1).
            and not getattr(session, "stream_changed", True)
        )
        if self._coordinator is not None:
            # §G4: always take part in the cross-rank park exchange (agree N,
            # ack, ack-gated prune), even when this rank cannot park.
            from exo.worker.engines.mlx.dsv41.park import coordinated_park

            store = self._park_store() if (_park_enabled() and not clean) else None
            try:
                parked = coordinated_park(self._coordinator, store, session, key=key)
            except Exception as exc:  # noqa: BLE001 - session.close() must run
                # Defense-in-depth: ``coordinated_park`` is documented never to
                # raise, but if it somehow does, a propagating exception here
                # would skip ``session.close()`` below (leaking this evicted
                # session's KV) and, under TP, strand the peer mid-forward.
                # Degrade to a plain discard instead.
                logger.warning(
                    f"[DSV41] coordinated park failed "
                    f"({type(exc).__name__}: {exc}); discarding"
                )
                self.stats["park_failed"] += 1
                parked = False
            parked = parked or clean
        elif clean and _park_enabled():
            parked = True  # newest generation already on disk (§G1)
        elif _park_enabled():
            store = self._park_store()
            if store is not None:
                try:
                    parked = bool(store.park(session, key=key))
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        f"[DSV41] park of an evicted session failed "
                        f"({type(exc).__name__}: {exc}); discarding"
                    )
                    self.stats["park_failed"] += 1
                    parked = False
        if parked:
            self.stats["parked"] += 1
            logger.info(
                f"[DSV41] parked an idle conversation to SSD "
                f"({len(conv_tokens_np(session))} rows)"
            )
        else:
            logger.info("[DSV41] session store evicting an idle conversation")
        session.close()
        self.stats["evicted"] += 1

    # -- §G1: after-turn idle checkpoint ----------------------------------

    def _ckpt_min_tokens(self) -> int:
        """PARK_MIN_TOKENS for the checkpoint gate.

        From an INJECTED store when there is one (tests), else straight from the
        env -- deliberately NOT from a lazily-built store, whose construction can
        fail on one rank only: the gate must be a function of state every rank
        shares (conversation state + env), or one rank would enter the idle
        collective alone.
        """
        if self._park is not None:
            return int(self._park.min_tokens)
        from exo.worker.engines.mlx.dsv41.park import DEFAULT_MIN_TOKENS, ENV_MIN_TOKENS

        return _read_int_env(ENV_MIN_TOKENS, DEFAULT_MIN_TOKENS)

    def checkpoint_candidate(
        self,
        now: float | None = None,
        *,
        force: bool = False,
        exclude: set[str] | None = None,
    ) -> tuple[str, Any] | None:
        """The ONE conversation an idle tick should checkpoint, or ``None``.

        PURE LOCAL gate (no collectives, no disk): a resident conversation
        qualifies when it is between turns, ``offset >= PARK_MIN_TOKENS``, it is
        dirty (``dirty_tokens >= EXO_DSV41_CKPT_MIN_DELTA``) or was never
        checkpointed, it has been idle ``>= EXO_DSV41_CKPT_IDLE_S`` since its
        turn committed, and it is not in an agreed retry back-off. Most recently
        used first. Inputs are conversation state (identical on every rank: same
        request stream, same deterministic LRU) + env + the monotonic clock.

        ``force`` (§G3 step 4) relaxes only the TIME gates — the idle-since-turn
        wait, the global no-go cooldown and the per-conversation back-off — so a
        shutdown can park the remaining dirty conversations now. The
        between-turns invariant is NOT relaxed: an in-flight conversation is
        still skipped, and so is one below ``PARK_MIN_TOKENS`` or with no
        committed turn. ``exclude`` skips entry keys already attempted this
        shutdown (so the force loop tries each conversation at most once).
        """
        if not ckpt_enabled() or not _park_enabled():
            return None
        now = time.monotonic() if now is None else float(now)
        if not force and now < self._ckpt_cooldown_until:
            return None
        min_tokens = self._ckpt_min_tokens()
        best: tuple[float, str, Any] | None = None
        for k, entry in self._entries.items():
            if exclude and k in exclude:
                continue
            conv = entry.session
            try:
                if conv._inflight or conv.cache is None or conv.cache.cache is None:
                    continue
                if conv.last_turn_end_ts <= 0.0:
                    continue  # no committed turn yet
                if conv.offset < min_tokens:
                    continue
                if (conv.ever_checkpointed and not conv.stream_changed
                        and conv.dirty_tokens < max(self.ckpt_min_delta, 1)):
                    # Clean: the generation on disk still matches both the offset
                    # AND the token stream. A same-offset branch change bypasses
                    # this (MED-1).
                    continue
                if not force and now - conv.last_turn_end_ts < self.ckpt_idle_s:
                    continue
                if not force and now < self._ckpt_backoff.get(self._ckpt_hash(conv), 0.0):
                    continue
            except Exception:  # noqa: BLE001 - a broken conversation is skipped
                continue
            if best is None or conv.last_turn_end_ts > best[0]:
                best = (conv.last_turn_end_ts, k, conv)
        return None if best is None else (best[1], best[2])

    @staticmethod
    def _ckpt_hash(conv: Any) -> str:
        from mlx_lm.models.deepseek_v41 import session_cache as _sc

        return _sc.prefix_hash(conv_tokens_np(conv))

    def maybe_checkpoint(
        self,
        *,
        request_pending: Callable[[], bool] | None = None,
        candidate: tuple[str, Any] | None = None,
        now: float | None = None,
        on_unit: Callable[[Any], None] | None = None,
    ) -> Any:
        """Disk-checkpoint at most ONE idle conversation; it STAYS RESIDENT.

        NOT ``Conversation.maybe_checkpoint`` (the in-memory DSpark ladder
        rung): this is the manager-level §G1 entry point, called by the engine's
        idle tick on the ENGINE THREAD while no request is active. Writes a new
        generation through :func:`park.checkpoint_conversation` (G4 agreed N +
        ack-gated prune, G5 atomic commit), one unit at a time, polling
        ``request_pending`` between units (any rank pending -> every rank aborts,
        previous generation kept).

        Returns the :class:`coord.CheckpointOutcome`, or ``None`` when no
        conversation qualifies (nothing exchanged, nothing written). Never
        raises on local errors.

        Bookkeeping follows the AGREED result only, so it stays symmetric
        across ranks: every rank acked -> ``ckpt_offset = offset`` (clean);
        agreed failure -> per-conversation back-off; agreed no-go (ranks not
        ready / different candidates) -> short global cooldown; abort for a
        pending request -> no back-off (the next idle period retries).

        ``candidate`` lets the engine pass the one it already selected in its
        local gate (so the gate and the checkpoint cannot disagree).
        """
        from exo.worker.engines.mlx.dsv41.park import checkpoint_conversation

        now_v = time.monotonic() if now is None else float(now)
        cand = candidate if candidate is not None else self.checkpoint_candidate(now_v)
        if cand is None:
            return None
        store_key, conv = cand
        ckey = store_key[3:] if store_key.startswith("id:") else None
        store = None
        try:
            store = self._park_store()
        except Exception:  # noqa: BLE001 - this rank reports ok=0
            store = None
        try:
            khash = self._ckpt_hash(conv)
        except Exception:  # noqa: BLE001
            khash = ""
        t0 = time.monotonic()
        out = checkpoint_conversation(
            self._coordinator, store, conv, key=ckey,
            request_pending=request_pending, on_unit=on_unit,
        )
        self.stats["ckpt_attempt"] += 1
        if not out.go:
            self.stats["ckpt_nogo"] += 1
            self._ckpt_cooldown_until = time.monotonic() + max(self.ckpt_retry_s / 4.0, 1.0)
        elif out.all_committed:
            conv.ckpt_offset = int(conv.offset)
            # Record the checkpointed stream's identity so a later same-offset
            # branch change is seen as dirty (MED-1).
            conv.ckpt_hash = khash
            self._ckpt_backoff.pop(khash, None)
            self.stats["ckpt_committed"] += 1
            logger.info(
                f"[DSV41] checkpointed an idle conversation to SSD, kept resident "
                f"({conv.offset} rows, gen={out.generation}, "
                f"{time.monotonic() - t0:.2f}s)"
            )
        elif out.pending_abort:
            self.stats["ckpt_aborted"] += 1
        else:
            self.stats["ckpt_failed"] += 1
            if khash:
                self._ckpt_backoff[khash] = time.monotonic() + self.ckpt_retry_s
            logger.warning(
                f"[DSV41] idle checkpoint failed ({out.reason}); previous "
                "generation kept, conversation stays resident"
            )
        return out

    def drop(self, session: Any) -> None:
        """Forget + close a conversation (a one-off request has finished).

        The cache is released immediately, so a later request cannot be answered
        from a conversation nobody asked to keep (an image request, or one that
        disabled prefix reuse).
        """
        for k, entry in list(self._entries.items()):
            if entry.session is session:
                del self._entries[k]
                entry.session.close()
                self.stats["dropped"] += 1
                return

    def cancel_all(self) -> int:
        """Cancel every in-flight turn (the post-reconnect / cancel-all path)."""
        dropped = 0
        for entry in self._entries.values():
            dropped += int(entry.session.cancel())
        return dropped

    # -- §G3: park-on-shutdown -------------------------------------------

    def abort_inflight(self) -> list[str]:
        """ABORT every in-flight turn and DROP it from residency (§G3 step 3).

        Called only after the shutdown drain timed out. The turn is NOT parked —
        the between-turns-only parking invariant is absolute, so a conversation
        whose cache holds a partial turn is discarded, not serialized. Its last
        committed §G1 generation stays on disk untouched and remains the restore
        point; only the aborted turn's delta is lost. Returns the dropped entry
        keys.
        """
        dropped: list[str] = []
        for k, entry in list(self._entries.items()):
            conv = entry.session
            if not getattr(conv, "_inflight", False):
                continue
            dropped.append(k)
            del self._entries[k]
            try:
                conv.close()
            except Exception as exc:  # noqa: BLE001 - a leak must not stop exit
                logger.warning(
                    f"[DSV41] §G3 abort: closing in-flight session {k} failed "
                    f"({type(exc).__name__}: {exc}); dropping anyway."
                )
            self.stats["shutdown_aborted"] += 1
        if dropped:
            logger.info(
                f"[DSV41] §G3 abort: dropped {len(dropped)} in-flight "
                "conversation(s) from residency (last generation kept on disk)."
            )
        return dropped

    def force_checkpoint_all(
        self,
        *,
        deadline: float,
        now: Callable[[], float] = time.monotonic,
        exclude: set[str] | None = None,
        precheck: Callable[[], bool] | None = None,
        request_pending: Callable[[], bool] | None = None,
    ) -> tuple[list[tuple[str, Any]], bool]:
        """Force-checkpoint remaining dirty BETWEEN-TURNS conversations (§G3 (4)).

        Most-recently-used first, at most one attempt per conversation, through
        the existing §G1/§G4 ``maybe_checkpoint`` path (G4 agreed N + per-unit
        CKPT_POLL + ack-gated prune) so it stays rank-invariant and COLD-safe.
        Stops at ``deadline`` (or sooner): ``precheck()`` (the engine's
        agree_on_tasks pairing) is consulted before EVERY attempt and a False
        stands the whole loop down — a peer mid-``step()`` must not have this
        rank's checkpoint collective mispair. Returns ``(results, deadline_hit)``
        where each result is ``(key, CheckpointOutcome)``.
        """
        attempted = set() if exclude is None else set(exclude)
        results: list[tuple[str, Any]] = []
        deadline_hit = False
        while True:
            if now() >= deadline:
                deadline_hit = True
                logger.info(
                    "[DSV41] §G3 force-checkpoint: shutdown park deadline reached; "
                    f"stopping after {len(results)} attempt(s)."
                )
                break
            if precheck is not None and not precheck():
                logger.info(
                    "[DSV41] §G3 force-checkpoint: peer is not at the shutdown "
                    "point; standing down (previous generation kept)."
                )
                break
            cand = self.checkpoint_candidate(force=True, now=now(), exclude=attempted)
            if cand is None:
                break
            key, _conv = cand
            attempted.add(key)
            out = self.maybe_checkpoint(
                candidate=cand, now=now(), request_pending=request_pending
            )
            results.append((key, out))
            if out is None or not out.all_committed:
                # A no-go / failure means the ranks are not in lockstep this
                # shutdown (candidate mismatch, a peer mid-request, a write
                # failure): STOP rather than issue another collective at a
                # possibly divergent program point. COLD-safe — every prior
                # generation stays on disk.
                logger.info(
                    "[DSV41] §G3 force-checkpoint: attempt not committed "
                    f"({getattr(out, 'reason', 'none')}); stopping the loop."
                )
                break
        return results, deadline_hit

    def close(self) -> None:
        for entry in self._entries.values():
            entry.session.close()
        self._entries.clear()
