import gc
import os
import threading
import time
import zlib
from collections.abc import Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Callable, NamedTuple

import mlx.core as mx
import numpy as np
import numpy.typing as npt
import psutil
from mlx_lm.models.cache import (
    ArraysCache,
    CacheList,
    KVCache,
    PoolingCache,
    QuantizedKVCache,
    RotatingKVCache,
)
from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.shared.types.memory import Memory
from exo.worker.engines.mlx.cache_copy import copy_rotating_kv_cache, detached_copy
from exo.worker.engines.mlx.constants import (
    CACHE_GROUP_SIZE,
    KV_CACHE_BITS,
    TURBOQUANT_BITS,
    TURBOQUANT_ENABLED,
    TURBOQUANT_RESIDUAL,
    TURBOQUANT_SKETCH_DIM,
)
from exo.worker.engines.mlx.kv_park import (
    KVParkStore,
    decode_states as kv_park_decode_states,
    encode_states as kv_park_encode_states,
    store_for as kv_park_store_for,
)
from exo.worker.engines.mlx.models.deepseek_v4.cache import copy_deepseek_v4_cache
from exo.worker.engines.mlx.models.deepseek_v4.model import DeepseekV4Cache
from exo.worker.engines.mlx.phase_marks import runner_phase_marks
from exo.worker.engines.mlx.types import KVCacheType, Model, SnapshotCache
from exo.worker.engines.mlx.utils_mlx import (
    get_coord_group,
    mx_all_same_int,
    mx_any,
)
from exo.worker.runner.bootstrap import logger

if TYPE_CHECKING:
    from exo.worker.engines.mlx.vision import MediaRegion


# Fraction of device memory above which LRU eviction kicks in.
# Smaller machines need more aggressive eviction.
# adurham fork: a 128 GB Studio never evicts a cached chat on its own. 1.0 is "never":
# eviction there is only the explicit maxPrefixSessions cap; the wired limit
# (iogpu.wired_limit_mb = RAM - 8 GiB) is the ceiling, and crossing it fails an
# allocation instead of dropping someone's chat.
def _default_memory_threshold() -> float:
    total_gb = Memory.from_bytes(psutil.virtual_memory().total).in_gb
    if total_gb >= 128:
        return 1.0
    if total_gb >= 64:
        return 0.80
    if total_gb >= 32:
        return 0.75
    return 0.70


_MEMORY_THRESHOLD = float(
    os.environ.get("EXO_MEMORY_THRESHOLD", _default_memory_threshold())
)

# Per-rank tracing for cross-rank divergence hunts. When 1, KVPrefixCache
# logs every lookup/eviction/insert with rank tag and prompt fingerprint so
# both nodes' worker logs can be diffed to detect rank-divergent state.
# Default off — pure observability, no behavior change.
_PREFIX_CACHE_TRACE = bool(int(os.environ.get("EXO_PREFIX_CACHE_TRACE", "0")))

# Max non-sliceable-layer snapshots retained PER LEAF after a multi-turn merge.
#
# THE MULTI-TURN LEAK FIX. ``update_kv_cache`` merges the leaf's existing
# snapshots (those with ``token_count <= restore_pos``) with the new turn's
# snapshots. In a continuing conversation ``restore_pos`` climbs monotonically,
# so the ``<= restore_pos`` filter never drops anything — the leaf accumulated
# one full per-layer snapshot set EVERY turn, forever. On DSv4-Flash each
# snapshot holds a PoolingCache per sparse (compress_ratio=128) layer, so the
# leak was exactly +21 (1,P,512)/(1,P,128) bf16 pool tensors per turn
# (~0.2-0.4 GB/turn, ~29 GB over a long Hermes session; survives idle AND
# session-end because the leaf lives in the persistent trie). Verified via gc
# heap census + a standalone repro (leaf_snapshots and live PoolingCache count
# both grew monotonically with turns).
#
# Bound it to the most-recent (deepest token_count) snapshots, mirroring the
# producer-side ``_SNAPSHOT_RETENTION`` cap in generator/generate.py. The
# continuation case (next turn's prefix hit lands at ~the prior full length)
# always finds the deepest retained snapshot; only partial hits SHORTER than
# the shallowest retained snapshot degrade to a full re-prefill (correctness-
# safe, just slower for that rare case). 4 covers the current turn's tail plus
# the immediately-preceding turn's, with O(1) memory.
_LEAF_SNAPSHOT_RETENTION = int(os.environ.get("EXO_LEAF_SNAPSHOT_RETENTION", "4"))

# The same for caches that share their rows (Qwen4's QSA). A snapshot of these costs only the
# states of the linear-attention layers, 61 MB for the 35B at any depth.
_SHARED_LEAF_SNAPSHOT_RETENTION = int(
    os.environ.get("EXO_SHARED_LEAF_SNAPSHOT_RETENTION", "10")
)
# A prompt with another end than the cached one takes its slot, and the old end is gone, if that
# is no longer than this (4 s to read again), and if a cancelled request leaves no more than the
# second number to read again (15 s).
_MAX_REWRITTEN_TOKENS = 4096
_MAX_LOST_TOKENS = 16384
# But a prompt that leaves a cached chat in its first turn is most likely a new chat with the
# same system prompt, and both keep a slot. That needs a copy of the rows they share, 24 KB per
# token. If they share more than this, it is one chat for sure, or not worth 1.5 GB.
_OWN_SLOT_TOKENS = 65536
# If no more than this is missing, it is only what the template puts after the last message
# (<think></think>) and leaves out in the next turn.
_ENDING_TOKENS = 64

# ── Cache-eviction timing instrumentation ─────────────────────────────────────
#
# When 1, KVPrefixCache._evict_if_needed / get_memory_used_percentage /
# add_kv_cache emit structured `[CACHE_EVICT_TIMING]` lines that pin down
# where the multi-hundred-second stalls observed on the DSv4-Flash PP cluster
# (2026-07-19) are actually spent. Off by default; when off the only per-call
# overhead is a single dict lookup + `if False`.
#
# Emitted tags (all grep-able):
#   [CACHE_EVICT_TIMING] get_mem_pct  — one line per slow call to
#       KVPrefixCache.get_memory_used_percentage (>= EXO_CACHE_EVICT_TIMING_MS,
#       default 50ms) so the local-psutil vs. all_gather split is visible.
#   [CACHE_EVICT_TIMING] evict_summary — one line per _evict_if_needed call:
#       total wall-time, # of get_memory_used_percentage calls, # of leaves
#       evicted, leaves/total_bytes before and after, and time spent inside
#       mx.clear_cache() + gc.collect() so we can tell whether the stall is
#       the psutil poll, the all_gather rendezvous, the buffer-pool reclaim,
#       or the eviction loop itself.
#   [CACHE_EVICT_TIMING] add_kv_cache — one line per add_kv_cache call
#       (only when the enclosed _evict_if_needed was slow) giving the total
#       add_kv_cache wall-time and the prompt length, so cost can be
#       correlated with cache scale.
_CACHE_EVICT_TIMING_LOG = bool(int(os.environ.get("EXO_CACHE_EVICT_TIMING_LOG", "0")))
_CACHE_EVICT_TIMING_MS = float(os.environ.get("EXO_CACHE_EVICT_TIMING_MS", "50"))


class _EvictTimingCtx:
    """Per-_evict_if_needed accumulator. Reset at method entry, read at exit.

    Kept as a mutable instance attribute (rather than thread-local) because
    KVPrefixCache calls are already serialized by the runner's request lock
    and the surrounding batch-generator loop; a fresh context per call keeps
    the accounting scope crisp.
    """

    __slots__ = (
        "get_mem_calls",
        "get_mem_total_s",
        "get_mem_local_total_s",
        "get_mem_allgather_total_s",
        "clear_cache_total_s",
        "gc_total_s",
        "evictions",
    )

    def __init__(self) -> None:
        self.get_mem_calls: int = 0
        self.get_mem_total_s: float = 0.0
        self.get_mem_local_total_s: float = 0.0
        self.get_mem_allgather_total_s: float = 0.0
        self.clear_cache_total_s: float = 0.0
        self.gc_total_s: float = 0.0
        self.evictions: int = 0


class CacheSnapshot:
    """Snapshot of states at a known token position."""

    def __init__(
        self,
        states: list[
            RotatingKVCache
            | ArraysCache
            | CacheList
            | DeepseekV4Cache
            | SnapshotCache
            | None
        ],
        token_count: int,
    ):
        self.states = states
        self.token_count = token_count


def _detached_copy(a: mx.array) -> mx.array:
    """Return an array that is safe to hold across in-place mutations of `a`.

    MLX arrays use copy-on-write: an in-place __setitem__ on the source forks a
    fresh backing allocation, so readers of the old array keep seeing the old
    data. `mx.array(a)` is a near-free lazy alias that rides that same COW
    guarantee. Callers that need fully detached storage (the rotating caches'
    snapshots) use `cache_copy.detached_copy` (numpy round-trip) instead — the
    slice path used by the radix trie uses this fast alias.
    """
    return mx.array(a)


def _preserves_auxiliary_kv_state(c: object) -> bool:
    """True for cache types whose state is more than position-sliceable K/V.

    Qwen4's ``QSAKVCache`` / ``QSAQuantizedKVCache`` mark themselves with
    ``preserve_auxiliary_kv_state = True``: besides keys/values they carry the
    raw indexer keys/positions and block summaries. Exo's trie can only slice
    plain K/V (``_slice_layer_kv``), so these caches must be treated as whole
    non-sliceable layer states (leaf copy + snapshot restore) or the indexer
    state is silently dropped and the next forward crashes in
    ``update_indexer``. Any future cache type can opt in with the same marker.
    """
    return bool(getattr(c, "preserve_auxiliary_kv_state", False))


def _copy_state_value(value: Any) -> Any:
    """Detached copy of an mx.array / tuple / list / dict cache-state tree."""
    if value is None or isinstance(value, (int, float, bool, str)):
        return value
    if isinstance(value, mx.array):
        return _detached_copy(value)
    if isinstance(value, tuple):
        return tuple(_copy_state_value(v) for v in value)
    if isinstance(value, list):
        return [_copy_state_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _copy_state_value(v) for k, v in value.items()}
    return deepcopy(value)


def _copy_aux_kv_cache(cache: Any) -> Any:
    """Detached copy of a cache that preserves auxiliary KV state.

    Generic over the ``.state`` property/setter contract that mlx-lm caches
    implement (QSAKVCache, QSAQuantizedKVCache, BatchQSAKVCache, ...). Built via
    ``__new__`` + the state setter so no class-specific constructor args are
    needed; scalar metadata not covered by ``state`` (step, metadata_revision)
    is copied explicitly.

    A cache with ``share()`` (QSA) only ever adds rows, so all its copies can use the same
    buffers, and it makes a real copy itself when two of them continue differently. An alias
    of its arrays instead costs a full copy of the buffers (5.9 GB at 250K tokens) at the
    next write of the live cache, for every snapshot.
    """
    share = getattr(cache, "share", None)
    if callable(share):
        return share()
    copy = type(cache).__new__(type(cache))
    copy.state = _copy_state_value(cache.state)
    for attr in ("step", "metadata_revision"):
        if hasattr(cache, attr):
            setattr(copy, attr, getattr(cache, attr))
    return copy


def _copy_arrays_cache(ac: ArraysCache) -> ArraysCache:
    entries: list[mx.array | None] = []
    for entry in ac.cache:
        if entry is None:
            entries.append(None)
            continue
        assert isinstance(entry, mx.array)
        entries.append(_detached_copy(entry))
    copy = ArraysCache(len(entries))
    copy.cache = entries  # type: ignore[reportUnknownMemberType]
    # Preserve batching/window metadata (Qwen4LinearCache uses lengths and
    # left_padding for batched causal-window updates; dropping them on copy made
    # restored snapshots silently use the single-row window path).
    copy.left_padding = (
        _detached_copy(ac.left_padding) if ac.left_padding is not None else None
    )
    copy.lengths = _detached_copy(ac.lengths) if ac.lengths is not None else None
    return copy


def _clone_snapshot_state(state: Any) -> Any:
    """Copy one non-sliceable layer state chosen from a leaf/snapshot."""
    if _preserves_auxiliary_kv_state(state):
        return _copy_aux_kv_cache(state)
    if isinstance(state, ArraysCache):
        return _copy_arrays_cache(state)
    if isinstance(state, DeepseekV4Cache):
        return copy_deepseek_v4_cache(state)
    if isinstance(state, SnapshotCache):
        return state.prefix_cache_snapshot()
    return deepcopy(state)


def _copy_pooling_cache(pc: "PoolingCache") -> "PoolingCache":
    """Detached copy of a PoolingCache without ``deepcopy``.

    THE LEAK FIX: ``_copy_cache_list`` previously fell through to
    ``deepcopy(inner)`` for PoolingCache layers (the DSv4 sparse-attention
    pooled KV). ``deepcopy`` of an object holding ``mx.array``s builds copies
    via a memo dict that, combined with the arrays' live compute-graph refs,
    are not promptly collected when the owning leaf snapshot is replaced each
    turn — so the (1, P, 512)/(1, P, 128) bf16 pool tensors accumulated ~one
    set per sparse layer per turn (verified via gc heap census: holder =
    PoolingCache in a list, count climbing monotonically; ~0.2-0.4 GB/turn).

    THE CONTAMINATION FIX (2026-07-28): the original leak fix assumed
    ``_detached_copy`` (a plain ``mx.array(a)`` COW alias) was sufficient
    because standard MLX in-place writes always fork a fresh backing buffer
    on the FIRST write after an alias exists, leaving the alias's old data
    intact — see ``_detached_copy``'s docstring. That assumption does not
    hold for ``PoolingCache.update_and_fetch_deferred`` in mlx-lm: once
    ``self._pool_storage`` exceeds ``_POOL_DEFER_COPY_MAX_BYTES`` (default
    32MiB — i.e. once a conversation runs long enough that the compressed
    pool grows past a few thousand tokens), that method's "LARGE pools" path
    explicitly holds NO pre-write reference and DONATES the buffer: it
    slice-writes new tokens directly into the SAME backing storage our
    ``_detached_copy`` alias points at, with no COW fork at all (deliberate,
    for the O(1) in-place perf win — see that method's docstring). Any
    snapshot holding one of these COW aliases therefore silently mutates
    underneath the radix-trie prefix cache as later, UNRELATED requests
    continue writing into the live PoolingCache — confirmed live via a
    hard_eval run and a targeted reproduction: a later request sharing the
    cached boilerplate-prompt prefix restored a "frozen" snapshot whose
    sparse-attention (PoolingCache) layers had been overwritten by an
    entirely different task's decode tokens, producing coherent answers to
    the WRONG task (e.g. a Dijkstra's-algorithm request returning an
    unrelated earlier LRU-cache implementation). This is a correctness bug,
    not a perf one — a stale-buffer read is far worse than the leak this
    helper was written to fix.

    Fix: use ``_detached_copy_numpy`` (the same real independent-storage
    helper ``copy_rotating_kv_cache`` already uses for the identical class
    of buffer-donation hazard) for the three PoolingCache buffers, and force
    materialization with ``mx.eval`` before returning so the copy is fully
    realized before the live cache's next donating write can race it.
    """
    copy = PoolingCache(pc.ratio)
    copy.remainder = pc.remainder
    copy._pool_offset = pc._pool_offset
    copy._pending_offset_bump = getattr(pc, "_pending_offset_bump", 0)
    copy._pool_storage = (
        detached_copy(pc._pool_storage) if pc._pool_storage is not None else None
    )
    copy.buf_kv = detached_copy(pc.buf_kv) if pc.buf_kv is not None else None
    copy.buf_gate = detached_copy(pc.buf_gate) if pc.buf_gate is not None else None
    mx.eval(
        *(a for a in (copy._pool_storage, copy.buf_kv, copy.buf_gate) if a is not None)
    )
    return copy


def _copy_cache_list(cl: CacheList) -> CacheList:
    inners: list[object] = list(cl)  # type: ignore[reportUnknownArgumentType]
    copied: list[object] = []
    for inner in inners:
        if _preserves_auxiliary_kv_state(inner):
            copied.append(_copy_aux_kv_cache(inner))
        elif isinstance(inner, RotatingKVCache):
            snap = copy_rotating_kv_cache(inner)
            copied.append(snap if snap is not None else deepcopy(inner))
        elif isinstance(inner, ArraysCache):
            copied.append(_copy_arrays_cache(inner))
        elif isinstance(inner, PoolingCache):
            copied.append(_copy_pooling_cache(inner))
        else:
            copied.append(deepcopy(inner))
    return CacheList(*copied)


def _detached_copy_or_none(a: mx.array | None) -> mx.array | None:
    if a is None:
        return None
    out = _detached_copy(a)
    mx.eval(out)
    return out


def copy_snapshot_entry(
    entry: Any | None,
) -> Any | None:
    if entry is None:
        return None
    if _preserves_auxiliary_kv_state(entry):
        return _copy_aux_kv_cache(entry)
    if isinstance(entry, RotatingKVCache):
        snap = copy_rotating_kv_cache(entry)
        return snap if snap is not None else deepcopy(entry)
    if isinstance(entry, ArraysCache):
        return _copy_arrays_cache(entry)
    if isinstance(entry, CacheList):
        return _copy_cache_list(entry)
    if isinstance(entry, DeepseekV4Cache):
        return copy_deepseek_v4_cache(entry)
    if isinstance(entry, SnapshotCache):
        return entry.prefix_cache_snapshot()
    return None


def snapshot_ssm_states(cache: KVCacheType, token_count: int) -> CacheSnapshot:
    """Snapshot non-sliceable layer states at the caller-supplied real
    prefill token position.

    ``token_count`` MUST be the caller's own authoritative count of real
    tokens processed so far (e.g. ``processed`` from prefill()'s progress
    loop, or a disaggregated-prefill final_offset) -- NOT derived from the
    cache object itself. ROOT CAUSE this fixes (2026-07-23, found via live
    rank-tagged diagnostic logging immediately after fixing the sibling
    CacheList-structural-non-trimmable bug): the old implementation used
    ``cache_length(cache) = max(_entry_length(c) for c in cache)``, and
    ``_entry_length`` falls back to ``c.size()`` for CacheList entries.
    ``CacheList.size() = max(sub.size() for sub in caches)`` -- but
    ``RotatingKVCache.size()`` is WINDOW-CAPPED residency count
    (``min(offset, max_size)``, e.g. capped at 128 for DeepSeek-V4's
    sliding-window layers) and ``PoolingCache.size()`` is a POOLED-SLOT
    count (``pooled.shape[1]``, roughly ``real_tokens / compress_ratio``)
    -- NEITHER represents "real tokens processed" once context exceeds the
    window/compression boundary. For a PP rank whose ENTIRE shard is
    CacheList-wrapped (compress_ratio 4 or 128, no bare RotatingKVCache
    layers), this made every captured snapshot's token_count come back
    ~4x too small vs the real prefill depth (confirmed live: 2062 real
    tokens -> token_count=512; 20045 -> 4864; 150022 -> 37376, consistent
    ~4.0-4.1x ratio matching compress_ratio=4). That systematically wrong,
    rank-specific token_count then broke _find_nearest_snapshot's
    target-vs-token_count comparison, which fed the PP cross-rank
    prefix-hit-length agreement (pipeline_agree_prefix_hit_length) --
    "unanimous or cold" correctly protected against ever using the wrong
    value (no correctness risk), but real cache reuse on that rank stayed
    broken for this SEPARATE reason even after the sibling CacheList fix.
    cache_length()/`.size()` are intentionally per-type-semantic (window
    residency, pooled slots) for cache-management purposes elsewhere in
    this file and in disaggregated/serve.py -- NOT redefined here; this
    function alone now takes its token position from the caller instead.
    See references/cache-list-structural-vs-state-non-trimmable-2026-07-23.md
    (exo-cluster-development skill) for the full investigation.
    """
    states: list[Any | None] = []
    for c in cache:
        if _preserves_auxiliary_kv_state(c):
            states.append(_copy_aux_kv_cache(c))
        elif isinstance(c, ArraysCache):
            states.append(_copy_arrays_cache(c))
        elif isinstance(c, RotatingKVCache):
            states.append(copy_rotating_kv_cache(c))
        elif isinstance(c, CacheList) and not bool(c.is_trimmable()):  # type: ignore[reportUnknownMemberType]
            states.append(_copy_cache_list(c))
        elif isinstance(c, DeepseekV4Cache):
            states.append(copy_deepseek_v4_cache(c))
        elif isinstance(c, SnapshotCache):
            states.append(c.prefix_cache_snapshot())
        else:
            states.append(None)
    return CacheSnapshot(states=states, token_count=token_count)


def _find_nearest_snapshot(
    snapshots: list[CacheSnapshot],
    target_token_count: int,
) -> CacheSnapshot | None:
    best: CacheSnapshot | None = None
    for snap in snapshots:
        if snap.token_count <= target_token_count and (
            best is None or snap.token_count > best.token_count
        ):
            best = snap
    return best


def _select_spaced_snapshots(
    snapshots: list[CacheSnapshot],
    keep: int,
) -> list[CacheSnapshot]:
    """Choose ``keep`` snapshots SPREAD EVENLY across the available token range
    (endpoints inclusive), instead of the deepest ``keep`` bunched at the tip.

    The old policy kept the ``keep`` deepest snapshots by token_count. On a
    continuing conversation each turn extends by a small suffix and leaves a
    snapshot near the new tip, so the deepest ``keep`` all cluster within ~1-2K
    of the leaf's tip. That is great for a pure append (next turn re-diverges at
    the tip) but useless for a turn whose prompt diverges further back — a
    thinking model dropping its previous reasoning trace, a context edit, an
    automatic compaction. When the divergence falls BELOW the shallowest
    retained snapshot, ``_find_nearest_snapshot`` returns None and the whole
    prompt is cold re-prefilled even though ~all of it is resident in the trie
    (observed: a 112,873-token leaf, prompt shrank to 108,176 → divergence at
    108,130 → full 108K re-prefill, ~6 min, despite a 99% trie prefix match).

    Fix: ALWAYS keep the shallowest and deepest available snapshots, and spread
    the remaining ``keep-2`` slots over evenly-spaced target depths in between,
    snapping each target to the nearest available snapshot at-or-below it. This
    guarantees ``_find_nearest_snapshot`` returns a usable restore point for ANY
    divergence at-or-above the leaf's earliest snapshot — the worst-case
    re-prefill is bounded by the largest gap between retained snapshots (range /
    (keep-1)), never the whole context. Keeping the deepest preserves the cheap
    pure-continuation hit; keeping the shallowest is what actually fixes the
    observed bug (deepest-N dropped it). Same ``keep`` count, so the per-leaf
    memory ceiling is unchanged.

    Returns snapshots sorted ascending by token_count.
    """
    if keep <= 0:
        return []
    uniq = sorted(snapshots, key=lambda s: s.token_count)
    if len(uniq) <= keep:
        return uniq
    shallowest = uniq[0]
    deepest = uniq[-1]
    if keep == 1:
        return [deepest]
    # Anchor both endpoints; fill the interior with evenly-spaced targets snapped
    # to the nearest available snapshot at-or-below each target.
    chosen: dict[int, CacheSnapshot] = {
        shallowest.token_count: shallowest,
        deepest.token_count: deepest,
    }
    span = deepest.token_count - shallowest.token_count
    interior = keep - 2
    for i in range(1, interior + 1):
        target = shallowest.token_count + (span * i) // (keep - 1)
        snap = _find_nearest_snapshot(uniq, target)
        if snap is not None and snap.token_count not in chosen:
            chosen[snap.token_count] = snap
    # Even spacing can collide (sparse set) and leave slots unused — backfill
    # with the deepest still-unchosen snapshots so the full budget is used.
    if len(chosen) < keep:
        for snap in reversed(uniq):
            if snap.token_count not in chosen:
                chosen[snap.token_count] = snap
                if len(chosen) >= keep:
                    break
    return sorted(chosen.values(), key=lambda s: s.token_count)


def _thin_snapshots(snapshots: list[CacheSnapshot], keep: int) -> list[CacheSnapshot]:
    """``keep`` snapshots: close to each other near both ends of the prompt, far apart between.

    A prompt mostly changes near its end (an agent takes back its last steps), or has only the
    start in common with a cached one (the system prompt and tools of another chat). So the way
    back to the next snapshot should be a part of the distance to the nearer end. With
    ``_select_spaced_snapshots``, a chat of 338K tokens of which the last 1.5K had changed was
    read again from 50K (2026-12-23, 8 minutes).
    """
    kept = sorted(
        {snap.token_count: snap for snap in snapshots}.values(),
        key=lambda snap: snap.token_count,
    )
    depths = [snap.token_count for snap in kept]
    while len(kept) > max(keep, 2):

        def gap_without(i: int) -> float:
            to_an_end = min(depths[i], depths[-1] - depths[i])
            return (depths[i + 1] - depths[i - 1]) / (to_an_end + 1024)

        least_needed = min(range(1, len(kept) - 1), key=gap_without)
        del kept[least_needed], depths[least_needed]
    return kept


def shares_rows(states: Sequence[object] | None) -> bool:
    """Whether copies of these layer caches (of at least one) use the same buffers (QSA)."""
    return any(callable(getattr(state, "share", None)) for state in states or ())


def _retained_snapshots(snapshots: list[CacheSnapshot]) -> list[CacheSnapshot]:
    """Those of the snapshots of a prompt that it keeps."""
    if any(shares_rows(snap.states) for snap in snapshots):
        return _thin_snapshots(snapshots, _SHARED_LEAF_SNAPSHOT_RETENTION)
    if len(snapshots) > _LEAF_SNAPSHOT_RETENTION:
        return _select_spaced_snapshots(snapshots, _LEAF_SNAPSHOT_RETENTION)
    return snapshots


def _at_depth(cache: Any, depth: int) -> Any:
    """The first ``depth`` rows of a cache that shares them."""
    part = cache.share()
    part.trim(part.offset - depth)
    return part


def _slim_aux_states(states: list[Any], depth: int) -> list[Any]:
    """The QSA states of ``states`` trimmed to ``depth``, with buffers of their own of
    exactly depth rows (a parked file's arrays are its base depth long; sharing them
    would keep a whole loaded history alive for a shallower restore)."""
    out: list[Any] = []
    for c in states:
        if c is None or not _preserves_auxiliary_kv_state(c):
            out.append(c)
            continue
        part = _at_depth(c, depth)
        arrays, meta = kv_park_encode_states([part])
        arrays = {k: mx.array(np.asarray(v)) for k, v in arrays.items()}
        out.append(kv_park_decode_states(arrays, meta)[0])
    return out


def _with_own_rows(
    snapshots: list[CacheSnapshot], cache: KVCacheType
) -> list[CacheSnapshot]:
    """The snapshots of a prompt, with the rows of ``cache``, which has all of it.

    Some come from another chat with the same start, or from before the end of the prompt was
    replaced, and would keep the buffers of that one alive. The rows are the same."""
    if not shares_rows(cache):
        return snapshots
    own: list[CacheSnapshot] = []
    for snap in snapshots:
        states = [
            _at_depth(whole, state.offset)  # type: ignore[reportOptionalMemberAccess]
            if shares_rows([state, whole])
            else state
            for state, whole in zip(snap.states, cache, strict=True)
        ]
        own.append(CacheSnapshot(states=states, token_count=snap.token_count))
    return own


def _unseen_shared_nbytes(entry: object, seen: set[int]) -> int | None:
    """Bytes of the buffers of a cache that shares them (QSA), without the ones in
    ``seen``, which gets them. None for all other caches."""
    history = getattr(entry, "history", None)
    if history is None:
        return None
    total = 0
    for array in history.arrays():  # type: ignore[reportAny]
        if id(array) not in seen:  # type: ignore[reportAny]
            seen.add(id(array))  # type: ignore[reportAny]
            total += int(array.nbytes)  # type: ignore[reportAny]
    return total


def _unseen_state_nbytes(entry: object, seen: set[int]) -> int:
    """Bytes of the arrays of a recurrent layer (ArraysCache), without the ones in ``seen``."""
    if not isinstance(entry, ArraysCache):
        return 0
    arrays = [a for a in entry.cache if isinstance(a, mx.array) and id(a) not in seen]
    seen.update(id(a) for a in arrays)
    return sum(int(a.nbytes) for a in arrays)


def _snapshot_nbytes(snap: CacheSnapshot, seen: set[int] | None = None) -> int:
    """Best-effort live-array byte total of one snapshot's stored states.
    Read-only; used for the [SNAPMEM] retention-cost log line. Never raises.
    ``seen`` has the shared buffers that are already counted."""
    total = 0
    seen = set() if seen is None else seen

    def _attr_bytes(obj: object) -> int:
        acc = 0
        for attr in (
            "keys",
            "values",
            "_pool_storage",
            "buf_kv",
            "buf_gate",
            "index_keys",
            "index_position_ids",
            "index_block_keys",
        ):
            arr = getattr(obj, attr, None)
            nb = getattr(arr, "nbytes", None)
            if isinstance(nb, int):
                acc += nb
        return acc

    for st in snap.states:
        if st is None:
            continue
        shared = _unseen_shared_nbytes(st, seen)
        if shared is not None:
            total += shared
            continue
        total += _attr_bytes(st) + _unseen_state_nbytes(st, seen)
        sub = getattr(st, "caches", None)
        if isinstance(sub, (list, tuple)):
            for c in sub:  # type: ignore[reportUnknownVariableType]
                total += _attr_bytes(c)  # type: ignore[reportUnknownArgumentType]
    return total


def is_non_trimmable_cache_entry(c: object) -> bool:
    """A cache entry is non-trimmable if `trim(n)` can't roll back its full
    state — meaning the prefill +2 rollback must snapshot+restore it instead.

    CacheList is treated as unconditionally non-trimmable (structural, by
    TYPE) rather than checking its current momentary `is_trimmable()`
    state. ROOT CAUSE this fixes (2026-07-23, found via live rank-tagged
    diagnostic logging on a 2-node PP cluster): the old state-based check
    (`not c.is_trimmable()`) is evaluated on a cache that was JUST
    constructed by `make_kv_cache()`, before any forward pass has run —
    a fresh `RotatingKVCache.offset` is always 0 (< max_size, so
    trimmable) and a fresh `PoolingCache.pooled` is always None (so
    trimmable), meaning `CacheList.is_trimmable()` == `all(...)` is
    ALWAYS True at that call site regardless of the model's real
    architecture, so the state check could never actually detect a
    non-trimmable CacheList composition. For DeepSeek-V4-Flash sharded
    Pipeline-Parallel across 2 ranks, one rank's shard happened to have
    zero bare RotatingKVCache/ArraysCache layers (every layer wrapped in
    CacheList) — that rank's `has_non_kv_caches()` deterministically
    returned False on every request, so it never captured KV-prefix-cache
    snapshots, so its `get_kv_cache()` restore path always fell back to a
    cold prefill (never a correctness issue, just permanently disabled
    prefix-cache reuse on that rank specifically). This mirrors
    `_sliceable_layer_mask`'s existing, already-proven-correct treatment
    of CacheList: that function ALREADY marks every CacheList entry as
    non-sliceable unconditionally (never checks momentary state) — this
    makes `has_ssm`/snapshot-capture agree with that existing invariant
    instead of silently disagreeing with it. See
    references/cache-list-structural-vs-state-non-trimmable-2026-07-23.md
    (exo-cluster-development skill) for the full investigation.
    """
    return isinstance(
        c, (ArraysCache, RotatingKVCache, CacheList, DeepseekV4Cache, SnapshotCache)
    ) or _preserves_auxiliary_kv_state(c)


def has_non_kv_caches(cache: KVCacheType) -> bool:
    """Check if a cache contains any ArraysCache (SSM) entries."""
    return any(is_non_trimmable_cache_entry(c) for c in cache)


def _array_like_nbytes(value: Any) -> int:
    """Sum nbytes across an mx.array, a list of mx.arrays, or None-ish values."""
    if value is None:
        return 0
    if isinstance(value, list):
        total = 0
        for item in value:  # type: ignore[reportUnknownVariableType]
            nb = getattr(item, "nbytes", None)  # type: ignore[reportUnknownArgumentType]
            if nb is not None:
                total += int(nb)  # type: ignore[reportAny]
        return total
    nb = getattr(value, "nbytes", None)
    if nb is None:
        return 0
    return int(nb)  # type: ignore[reportAny]


def _cache_object_nbytes(cache_entry: Any) -> int:
    """Byte size of a single per-layer cache object.

    Prefer the standard ``.nbytes`` property that every mlx-lm cache class
    implements (``_BaseCache.nbytes``: KVCache, RotatingKVCache, ArraysCache,
    QuantizedKVCache, PoolingCache, BatchPoolingCache, BatchRotatingKVCache,
    CacheList, ...). ``CacheList.nbytes`` recurses over its sub-caches.

    WHY THIS MATTERS (root-caused 2026-09-23). The previous implementation
    hand-rolled the attribute walk (``keys``/``values``/``state``) and returned
    ZERO for every ``CacheList`` layer, because:

      * CacheList exposes no ``.keys``/``.values``, and
      * ``CacheList.state`` returns a LIST OF TUPLES ``[(sub.state, type_name),
        ...]``; ``_array_like_nbytes`` iterates a list and reads ``.nbytes`` off
        each ITEM, but the items are tuples, which have no ``.nbytes``.

    DeepSeek-V4's ``make_cache()`` wraps EVERY sparse layer in
    ``CacheList(RotatingKVCache, PoolingCache, ...)``. Measured on the real
    structure at 273K depth: the old code reported 0.75 MiB for what is
    actually 2.68 GiB of KV — a ~3570x undercount.

    CONSEQUENCE: ``_total_bytes()`` under-reported by orders of magnitude, so
    the ``max_bytes`` ("byte cap") eviction branch in ``_evict_if_needed`` could
    never fire for DSv4 no matter how much KV was retained — the cap was
    configured and "wired end-to-end" but structurally unreachable. That is also
    why the eviction log only ever showed "session cap N" evictions.

    Falls back to the legacy attribute walk for any object lacking ``.nbytes``
    (keeps test doubles / future cache types working).
    """
    nb = getattr(cache_entry, "nbytes", None)
    # `nbytes` on the base class raises NotImplementedError for unknown types;
    # treat any failure as "not available" and fall back.
    if nb is not None:
        try:
            return int(nb)
        except (NotImplementedError, TypeError, ValueError):
            pass
    total = 0
    for attr in ("keys", "values", "state"):
        total += _array_like_nbytes(getattr(cache_entry, attr, None))
    return total


class _TrieNode:
    """Radix-trie node. Owns a contiguous edge of tokens and their per-layer KV slice.

    The root is a sentinel with depth 0, no parent, and no edge. Every non-root
    node carries `edge_tokens` (the range from parent.depth to self.depth) and,
    for positionally-sliceable layers, per-layer key/value slices covering that
    range. Non-sliceable layers (ArraysCache/RotatingKVCache) aren't stored in
    the trie — their state lives on the leaf, recovered via snapshot.

    Sharing: a single node is reached by multiple leaves iff their prompts all
    share its full prefix. `ref_count` = number of leaves whose terminal node is
    this node or a descendant.
    """

    __slots__ = (
        "parent",
        "edge_tokens",
        "depth",
        "edge_keys",
        "edge_values",
        "snapshot",
        "media_regions",
        "children",
        "ref_count",
    )

    def __init__(
        self,
        parent: "_TrieNode | None",
        edge_tokens: mx.array,
        depth: int,
        edge_keys: "list[Any] | None",
        edge_values: "list[Any] | None",
        snapshot: CacheSnapshot | None,
        media_regions: list["MediaRegion"],
    ):
        self.parent = parent
        self.edge_tokens = edge_tokens
        self.depth = depth
        # Per-layer key/value slices covering the edge's token range, or None
        # for layers whose cache type isn't positionally sliceable (those live
        # on the leaf). Entries may also be a list[mx.array] for QuantizedKVCache
        # layers, where each layer holds a list of (quantized, scales, biases).
        self.edge_keys: list[Any] | None = edge_keys
        self.edge_values: list[Any] | None = edge_values
        self.snapshot = snapshot
        self.media_regions = media_regions
        self.children: dict[int, "_TrieNode"] = {}
        self.ref_count = 0

    @property
    def edge_length(self) -> int:
        return int(self.edge_tokens.shape[0])

    def edge_nbytes(self) -> int:
        total = 0
        if self.edge_keys is not None:
            for k in self.edge_keys:
                total += _array_like_nbytes(k)
        if self.edge_values is not None:
            for v in self.edge_values:
                total += _array_like_nbytes(v)
        if self.snapshot is not None:
            for state in self.snapshot.states:
                if state is None:
                    continue
                total += _cache_object_nbytes(state)
        return total


class _Leaf:
    """Terminal session entry. Anchored at a trie node representing its full prompt."""

    __slots__ = (
        "leaf_id",
        "node",
        "full_tokens",
        "prefill_tps",
        "last_used",
        "pinned",
        "leaf_layer_caches",
        "leaf_snapshots",
        "low_priority",
        "high_priority",
        "clock",
        "first_turn",
    )

    def __init__(
        self,
        leaf_id: int,
        node: _TrieNode,
        full_tokens: mx.array,
        prefill_tps: float,
        last_used: int,
        pinned: bool,
        leaf_layer_caches: list[object | None],
        leaf_snapshots: list[CacheSnapshot] | None,
        low_priority: bool = False,
        high_priority: bool = False,
    ):
        self.leaf_id = leaf_id
        self.node = node
        self.full_tokens = full_tokens
        self.prefill_tps = prefill_tps
        self.last_used = last_used
        self.pinned = pinned
        # Full per-layer cache for non-sliceable layer types (ArraysCache/RotatingKVCache).
        # Entry is None for sliceable layers (those live in the trie).
        self.leaf_layer_caches = leaf_layer_caches
        # Snapshots supplied by the generator, used to restore ArraysCache/RotatingKVCache
        # layers at a given depth during partial-prefix hits.
        self.leaf_snapshots = leaf_snapshots
        # Best-effort background session (from a non-default request service_tier).
        # Eviction drops low-priority leaves before interactive ones so a
        # background aux call (e.g. compression) never evicts a live conversation.
        self.low_priority = low_priority
        # Protected interactive session (from a `service_tier: priority` request).
        # Eviction drops high-priority leaves LAST — after low-priority and
        # normal-priority leaves are exhausted — so a long-lived interactive
        # conversation with an expensive hot KV cache survives any competing
        # leaf (background flex aux OR an untagged co-equal session) and memory
        # pressure, keeping the cache hot to avoid a multi-minute re-prefill.
        # Never absolute: the in-flight/sole leaf is protected separately, and a
        # high-priority leaf can still be evicted when nothing else remains (no
        # starvation).
        self.high_priority = high_priority
        # KVPrefixCache._clock when it was last used
        self.clock = 0
        # The last snapshot of the prompt that got this slot: the end of the chat's first turn
        self.first_turn = self.deepest_snapshot()

    def deepest_snapshot(self) -> int:
        return max((snap.token_count for snap in self.leaf_snapshots or []), default=0)


class _Incoming(NamedTuple):
    """A prompt that is not stored yet, as far as ``KVPrefixCache._worth`` needs it."""

    full_tokens: mx.array
    leaf_snapshots: list[CacheSnapshot] | None


class _CacheProxy:
    """Dict-like proxy giving per-leaf access to a materialized full KV cache.

    Materializes on __getitem__ so callers doing `prefix_cache.caches[leaf_id]`
    get the combined trie-path + leaf-only layers as a single KVCacheType.
    """

    def __init__(
        self, leaf_ids: list[int], materialize: "Callable[[int], KVCacheType]"
    ):
        self._leaf_ids = leaf_ids
        self._materialize = materialize

    def __len__(self) -> int:
        return len(self._leaf_ids)

    def __contains__(self, leaf_id: object) -> bool:
        return leaf_id in self._leaf_ids

    def __getitem__(self, leaf_id: int) -> KVCacheType:
        return self._materialize(leaf_id)

    def keys(self) -> list[int]:
        return list(self._leaf_ids)


class KVPrefixCache:
    """Radix-trie KV prefix cache with shared storage across sessions.

    Sessions that share a token prefix share the underlying per-layer K/V
    tensors for that prefix. A session is a leaf; an internal node holds
    storage for a range of tokens common to ≥1 descendant leaves.

    Sliceable layers (KVCache/QuantizedKVCache/non-rotated RotatingKVCache)
    are dedup'd via trie edges. Non-sliceable layers (ArraysCache/SSM,
    post-rotation RotatingKVCache) keep a full-copy on each leaf and restore
    via the caller-supplied snapshot list — same as before.

    External contract preserved:
      - pin(leaf_id) / clear() / add_kv_cache / update_kv_cache / get_kv_cache
      - .prompts (dict[leaf_id, mx.array])
      - .caches (dict-like proxy, materializes on access)
      - .prefill_tps (dict[leaf_id, float])
      - get_memory_used_percentage()
    """

    def __init__(
        self,
        group: mx.distributed.Group | None,
        max_sessions: int | None = None,
        max_bytes: int | None = None,
        max_kv_tokens: int | None = None,
        kv_cache_bits: int | None = None,
        park_tag: str | None = None,
    ):
        self._root = _TrieNode(
            parent=None,
            edge_tokens=mx.array([], dtype=mx.int32),
            depth=0,
            edge_keys=None,
            edge_values=None,
            snapshot=None,
            media_regions=[],
        )
        self._leaves: dict[int, _Leaf] = {}
        self._next_leaf_id: int = 0
        self._access_counter: int = 0
        self._group = group
        self._max_sessions = max_sessions
        self._max_bytes = max_bytes
        self._max_kv_tokens = max_kv_tokens
        # Leaf id of the session currently being served (set on a get_kv_cache
        # hit, cleared when its add/update completes). Eviction NEVER drops this
        # leaf — evicting the in-flight session is always counterproductive: it
        # guarantees a full re-prefill of that exact context on the very next
        # turn, and (with MTP) can pull KV out from under the draft proposer
        # mid-cycle. This mirrors vLLM/sglang, which "touch" a request's
        # computed blocks (bump ref_count, pull them off the free queue) so the
        # active sequence's KV is structurally un-evictable. See the
        # re-prefill-loop forensics: a 142,384-token leaf was evicted under a
        # transient memory peak, then re-prefilled next turn — 270:1
        # prefill:decode.
        self._active_leaf_id: int | None = None
        # How many tokens the prompt of the last lookup had in common with a cached one. More
        # than could be restored means that there was no snapshot at that place.
        self.last_match_length = 0
        # While memory is freed: how full it was before, and how much was freed since
        self._freeing: tuple[float, int] | None = None
        # What the most valuable prompt that was evicted so far was worth, see _worth
        self._clock = 0
        # While room is made for it: the prompt that will be stored next
        self._incoming: _Incoming | None = None
        # Per-instance KV quantization override; see BaseInstance.kv_cache_bits.
        # Forwarded to `make_kv_cache` on every cache-miss path so an instance
        # can opt in (positive int), opt out (0), or defer to the global env
        # (None) independently of siblings on the same process.
        self._kv_cache_bits = kv_cache_bits
        # Leaves the session cap evicts are parked on the node's SSD (kv_park.py) and put back
        # when a prompt starts with the parked one. None (no park_tag) = no parking.
        self._park: KVParkStore | None = kv_park_store_for(park_tag)
        self._preparked: tuple[int, int] | None = None
        # Populated only while an _evict_if_needed call is in flight (and only
        # when EXO_CACHE_EVICT_TIMING_LOG=1). get_memory_used_percentage
        # checks `is not None` to attribute its wall-time to the enclosing
        # eviction call. See _EvictTimingCtx docstring.
        self._evict_timing: _EvictTimingCtx | None = None

    def _trace(self, msg: str) -> None:
        if not _PREFIX_CACHE_TRACE:
            return
        rank = self._group.rank() if self._group is not None else 0
        logger.info(f"[prefix-cache trace rank={rank}] {msg}")

    @staticmethod
    def _fingerprint(tokens: mx.array) -> str:
        """Short fingerprint for cross-rank prompt-identity check."""
        n = int(tokens.shape[0])
        if n == 0:
            return "len=0"
        head: list[int] = np.asarray(tokens[: min(8, n)]).tolist()  # type: ignore[assignment]
        tail: list[int] = np.asarray(tokens[max(0, n - 8) :]).tolist()  # type: ignore[assignment]
        return f"len={n} head={head} tail={tail}"

    # ── Dict-like views for external callers / tests ───────────────────────
    @property
    def prompts(self) -> dict[int, mx.array]:
        return {lid: leaf.full_tokens for lid, leaf in self._leaves.items()}

    @property
    def prefill_tps(self) -> dict[int, float]:
        return {lid: leaf.prefill_tps for lid, leaf in self._leaves.items()}

    @property
    def caches(self) -> _CacheProxy:
        return _CacheProxy(list(self._leaves.keys()), self._materialize_full_leaf_cache)

    # ── Public API ─────────────────────────────────────────────────────────
    def pin(self, leaf_id: int) -> None:
        leaf = self._leaves.get(leaf_id)
        if leaf is not None:
            leaf.pinned = True

    def release_active_leaf(self) -> None:
        """Clear the in-flight-session eviction guard without an add/update.

        Used when a local ``get_kv_cache`` hit is subsequently REJECTED by
        cross-rank prefix-hit-length agreement (this rank's local match
        differed from a peer's, so the whole cluster falls back to a cold
        prefill for this turn). Without this, ``_active_leaf_id`` would
        stay pointed at a leaf this turn never actually continues via
        add/update, permanently protecting it from eviction it should
        otherwise be eligible for.
        """
        self._active_leaf_id = None

    def same_on_every_rank(self, *plan: int) -> bool:
        """Whether every rank has the same prompts cached, and has found the same for a new one
        (``plan``: what decides in which pieces it is read). One can lose a prompt by a failure
        of its own, such as memory that isn't there when it stores it. Tensor parallel ranks
        would then read different parts of a prompt, or wait for each other for good (adurham
        fork). Every rank has to call this, and gets the same answer."""
        # Which one it is, too: their numbers go up by one with each that is stored
        cached = ((it.leaf_id, len(it.full_tokens)) for it in self._leaves.values())
        contents = (*plan, *cached)
        digest = zlib.crc32(repr(contents).encode()) & 0x7FFFFFFF
        return mx_all_same_int(digest, get_coord_group(self._group))

    def clear(self) -> None:
        self._leaves.clear()
        self._root.children.clear()
        self._root.ref_count = 0
        self._next_leaf_id = 0
        self._active_leaf_id = None

    def add_kv_cache(
        self,
        prompt_tokens: mx.array,
        cache: KVCacheType,
        ssm_snapshots: list[CacheSnapshot] | None = None,
        media_regions: list["MediaRegion"] | None = None,
        prefill_tps: float = 0.0,
        low_priority: bool = False,
        high_priority: bool = False,
        started_from: int | None = None,
        restore_pos: int = 0,
    ) -> int:
        """Insert a new session. Splits existing edges at divergence points.

        ``started_from`` is the leaf whose snapshot at ``restore_pos`` it started from.
        Returns the newly assigned leaf id.
        """
        donor = None if started_from is None else self._leaves.get(started_from)
        if donor is not None and shares_rows(donor.leaf_layer_caches):
            # The other leaf can be evicted, and then the next chat with the same start
            # finds these here.
            inherited = self._snapshots_for(donor, prompt_tokens, restore_pos)
            ssm_snapshots = _with_own_rows(
                _retained_snapshots(inherited + (ssm_snapshots or [])), cache
            )
        timing_on = _CACHE_EVICT_TIMING_LOG
        _t_add_start = time.perf_counter() if timing_on else 0.0
        self._prepark_cold()  # one cold leaf to disk in the background, ahead of eviction
        self._incoming = _Incoming(prompt_tokens, ssm_snapshots)
        try:
            self._evict_if_needed()
        finally:
            self._incoming = None
        _t_after_evict = time.perf_counter() if timing_on else 0.0

        # Measure how much of this new session already exists in the trie so we
        # can see cross-session dedup in the logs.
        _, shared_depth = self._longest_prefix_match(prompt_tokens, [])

        sliceable_mask = _sliceable_layer_mask(cache)
        node = self._insert_path(
            prompt_tokens=prompt_tokens,
            cache=cache,
            sliceable_mask=sliceable_mask,
            ssm_snapshots=ssm_snapshots,
            media_regions=media_regions or [],
        )

        leaf_layer_caches = _extract_non_sliceable_layers(cache, sliceable_mask)

        leaf_id = self._next_leaf_id
        self._next_leaf_id += 1
        self._access_counter += 1
        leaf = _Leaf(
            leaf_id=leaf_id,
            node=node,
            full_tokens=prompt_tokens,
            prefill_tps=prefill_tps,
            last_used=self._access_counter,
            pinned=False,
            leaf_layer_caches=leaf_layer_caches,
            leaf_snapshots=list(ssm_snapshots) if ssm_snapshots else None,
            low_priority=low_priority,
            high_priority=high_priority,
        )
        leaf.clock = self._clock
        self._leaves[leaf_id] = leaf
        self._increment_ref_count(node)
        if self._max_bytes is not None:
            # The byte check at the top of add_kv_cache ran before this session existed;
            # check again with it counted, never evicting the session just stored (the
            # alternative was an over-budget cache until the next add).
            while self._is_over_bytes(self._max_bytes) and len(self._leaves) > 1:
                if not self._evict_lru_once(
                    f"byte cap {self._max_bytes}", keep=leaf_id
                ):
                    break
        self._trace(
            f"add_kv_cache leaf={leaf_id} leaves={len(self._leaves)} "
            f"access_counter={self._access_counter} "
            f"prompt={self._fingerprint(prompt_tokens)}"
        )

        total_len = int(prompt_tokens.shape[0])
        unique = total_len - shared_depth
        share_pct = (shared_depth * 100 // total_len) if total_len > 0 else 0
        logger.info(
            f"KV cache added: {total_len} tokens (leaf {leaf_id}) "
            f"[shared_prefix={shared_depth} tok ({share_pct}%), unique={unique} tok, "
            f"trie_leaves={len(self._leaves)}, trie_bytes={self._total_bytes()}]"
        )
        if timing_on:
            _t_add_end = time.perf_counter()
            evict_ms = (_t_after_evict - _t_add_start) * 1000.0
            total_ms = (_t_add_end - _t_add_start) * 1000.0
            if total_ms >= _CACHE_EVICT_TIMING_MS:
                logger.info(
                    f"[CACHE_EVICT_TIMING] add_kv_cache "
                    f"total_ms={total_ms:.1f} "
                    f"evict_ms={evict_ms:.1f} "
                    f"insert_ms={total_ms - evict_ms:.1f} "
                    f"prompt_tokens={total_len} "
                    f"trie_leaves={len(self._leaves)} "
                    f"trie_bytes={self._total_bytes()}"
                )
        return leaf_id

    def update_kv_cache(
        self,
        leaf_id: int,
        prompt_tokens: mx.array,
        cache: KVCacheType,
        snapshots: list[CacheSnapshot] | None,
        restore_pos: int,
        media_regions: list["MediaRegion"] | None = None,
        prefill_tps: float = 0.0,
        low_priority: bool = False,
        high_priority: bool = False,
    ) -> None:
        """Extend an existing leaf with new suffix tokens and refreshed cache.

        Fast path: if the old leaf's full path is a prefix of the new prompt
        (the common case — same conversation continuing), attach a new edge
        carrying only the suffix tokens and their K/V slice. No re-slicing of
        the shared prefix, no trie rebuild.

        Slow path: the prompt diverged (e.g. a system-prompt edit) — tear down
        the old path and re-insert the whole prompt.
        """
        leaf = self._leaves.get(leaf_id)
        if leaf is None:
            logger.info(
                f"KV cache update: leaf {leaf_id} not found, falling back to add"
            )
            self._trace(
                f"update_kv_cache leaf={leaf_id} NOT_FOUND leaves={len(self._leaves)} "
                f"restore_pos={restore_pos} prompt={self._fingerprint(prompt_tokens)}"
            )
            self.add_kv_cache(
                prompt_tokens=prompt_tokens,
                cache=cache,
                ssm_snapshots=snapshots,
                media_regions=media_regions,
                prefill_tps=prefill_tps,
                low_priority=low_priority,
                high_priority=high_priority,
            )
            return
        # Refresh the priority class from this turn's request. The extend path
        # mutates this leaf object in place, and _rebuild_leaf_in_place preserves
        # it from here onto the rebuilt leaf — so this single assignment covers
        # both paths.
        leaf.low_priority = low_priority
        leaf.high_priority = high_priority
        merged = self._snapshots_for(leaf, prompt_tokens, restore_pos)
        self._trace(
            f"update_kv_cache leaf={leaf_id} leaves={len(self._leaves)} "
            f"old_depth={leaf.node.depth} new_length={int(prompt_tokens.shape[0])} "
            f"restore_pos={restore_pos} "
            f"merged_snaps={len(merged)}"
            f"+{len(snapshots) if snapshots else 0} "
            f"prompt={self._fingerprint(prompt_tokens)}"
        )

        if snapshots:
            merged.extend(snapshots)
        # Bound the per-leaf snapshot set. Without this the merge above grows by
        # one full per-layer snapshot set every turn of a continuing
        # conversation (``restore_pos`` climbs monotonically, so the
        # ``<= restore_pos`` filter never drops a prior snapshot) — the DSv4
        # multi-turn PoolingCache leak (~0.2-0.4 GB/turn).
        #
        # Keep ``_LEAF_SNAPSHOT_RETENTION`` snapshots SPACED across the token
        # range (deepest tip + a geometric ladder toward the root), NOT the
        # deepest N. The deepest-N policy clustered every retained snapshot
        # within a few hundred tokens of the tip on a continuing conversation,
        # so a turn whose prompt diverged further back (reasoning-trace drop,
        # context edit, auto-compaction) found NO snapshot at/below the
        # divergence and cold re-prefilled the whole 100K+ prompt despite ~all
        # of it being resident — a multi-minute stall. The spaced ladder keeps
        # the same COUNT (memory ceiling unchanged; actually cheaper since
        # shallow snapshots are smaller) while covering a divergence at any
        # depth. See _select_spaced_snapshots.
        merged = _with_own_rows(_retained_snapshots(merged), cache)
        if merged:
            try:
                seen: set[int] = set()
                total_b = sum(_snapshot_nbytes(s, seen) for s in merged)
                depths = ",".join(str(s.token_count) for s in merged)
                logger.info(
                    f"[SNAPMEM] leaf {leaf_id}: {len(merged)} snapshots "
                    f"total={total_b / 1024**3:.2f}GB depths=[{depths}]"
                )
            except Exception:
                pass

        old_depth = leaf.node.depth
        new_length = int(prompt_tokens.shape[0])

        if new_length >= old_depth and self._leaf_is_prefix_of(
            leaf, prompt_tokens, old_depth
        ):
            self._extend_leaf_suffix(
                leaf=leaf,
                prompt_tokens=prompt_tokens,
                cache=cache,
                ssm_snapshots=merged or None,
                media_regions=media_regions or [],
                prefill_tps=prefill_tps,
                old_depth=old_depth,
                new_length=new_length,
            )
            logger.info(
                f"KV cache extended (leaf {leaf_id}): +{new_length - old_depth} tokens "
                f"(kept {old_depth} shared, total {new_length})"
            )
        else:
            sliceable_mask = _sliceable_layer_mask(cache)
            self._rebuild_leaf_in_place(
                leaf=leaf,
                prompt_tokens=prompt_tokens,
                cache=cache,
                sliceable_mask=sliceable_mask,
                ssm_snapshots=merged or None,
                media_regions=media_regions or [],
                prefill_tps=prefill_tps,
            )
            logger.info(
                f"KV cache rebuilt (leaf {leaf_id}): {new_length} tokens "
                f"(diverged from old {old_depth})"
            )
        if shares_rows(cache):
            # These chats grow for hours with no new prompt beside them, and only a new one
            # looked at the memory.
            leaf = self._leaves[leaf_id]
            was_pinned, leaf.pinned = leaf.pinned, True
            try:
                self._evict_if_needed(reserve_slot=False)
            finally:
                leaf.pinned = was_pinned

    def takes_slot_of(
        self,
        leaf_id: int,
        prompt_tokens: mx.array,
        restored: int,
        *,
        long_hit: bool,
    ) -> bool:
        """Whether the prompt goes into the slot of the leaf that it started from, at
        ``restored`` tokens.

        ``long_hit``: that is after the system prompt and after half of its tokens. For caches
        that share rows, other things count. If the prompt goes on from the last snapshot of the
        old one, nothing is lost. (The two can still differ in the last two tokens of the old
        one, which no snapshot has.) Otherwise see _MAX_REWRITTEN_TOKENS."""
        leaf = self._leaves.get(leaf_id)
        if leaf is None or not shares_rows(leaf.leaf_layer_caches):
            return long_hit
        length = int(leaf.full_tokens.shape[0])
        shared = _in_common(leaf.full_tokens, prompt_tokens)
        kept = min(restored, shared)
        if kept >= leaf.deepest_snapshot():
            return True
        same_chat = (
            kept >= leaf.first_turn
            or shared >= _OWN_SLOT_TOKENS
            or length - shared <= _ENDING_TOKENS
        )
        return (
            same_chat
            and length - shared <= _MAX_REWRITTEN_TOKENS
            and length - kept <= _MAX_LOST_TOKENS
        )

    @staticmethod
    def _snapshots_for(
        leaf: _Leaf, prompt_tokens: mx.array, restored: int
    ) -> list[CacheSnapshot]:
        """The snapshots of a leaf that also belong to a prompt which started from it, at
        ``restored`` tokens.

        While that prompt was read, another one can have taken the slot. So the tokens that
        are there now decide. By the place alone, a snapshot of the other one was kept, and a
        later prompt that started from it got a wrong answer."""
        depth = min(restored, _in_common(leaf.full_tokens, prompt_tokens))
        return [s for s in leaf.leaf_snapshots or [] if s.token_count <= depth]

    def let_go_of_end(self, leaf_id: int, depth: int) -> None:
        """The prompt that is read now will take the slot of this leaf, and has only the first
        ``depth`` tokens of it.

        With nothing else that uses the rows after these, the new ones are written in their
        place. Otherwise the caches must first copy all rows before them (8 GB for 343K
        tokens), and both copies stay until the new prompt is stored."""
        leaf = self._leaves.get(leaf_id)
        if leaf is None or not shares_rows(leaf.leaf_layer_caches):
            return
        leaf.leaf_snapshots = [
            snap for snap in leaf.leaf_snapshots or [] if snap.token_count <= depth
        ]
        leaf.leaf_layer_caches = [
            _at_depth(layer, min(layer.offset, depth))  # type: ignore[reportOptionalMemberAccess]
            if shares_rows([layer])
            else layer
            for layer in leaf.leaf_layer_caches
        ]

    def _leaf_is_prefix_of(
        self, leaf: _Leaf, new_prompt: mx.array, old_depth: int
    ) -> bool:
        """True iff the leaf's stored tokens are exactly a prefix of `new_prompt`."""
        if old_depth == 0:
            return True
        old_np = _tokens_to_np(leaf.full_tokens)
        new_np = _tokens_to_np(new_prompt)
        if int(old_np.shape[0]) != old_depth:
            return False
        if int(new_np.shape[0]) < old_depth:
            return False
        return bool(np.array_equal(old_np[:old_depth], new_np[:old_depth]))

    def _extend_leaf_suffix(
        self,
        leaf: _Leaf,
        prompt_tokens: mx.array,
        cache: KVCacheType,
        ssm_snapshots: list[CacheSnapshot] | None,
        media_regions: list["MediaRegion"],
        prefill_tps: float,
        old_depth: int,
        new_length: int,
    ) -> None:
        """Attach a new suffix edge under the leaf's anchor node and move the
        leaf there. Slices the cache only at [old_depth, new_length) — the
        shared prefix is NOT re-sliced or re-copied.
        """
        sliceable_mask = _sliceable_layer_mask(cache)
        # Like the snapshots (_with_own_rows). A copy of these costs nothing; for all other
        # caches the notes below hold.
        leaf.leaf_layer_caches = [
            _at_depth(whole, whole.offset) if shares_rows([whole]) else old  # type: ignore[reportAny]
            for old, whole in zip(leaf.leaf_layer_caches, cache, strict=True)
        ]

        # Pure metadata refresh: new prompt length equals the existing leaf.
        if new_length == old_depth:
            self._touch(leaf)
            leaf.full_tokens = prompt_tokens
            leaf.prefill_tps = prefill_tps
            leaf.leaf_snapshots = ssm_snapshots
            # NOTE: do NOT re-deepcopy leaf_layer_caches here. Nothing grew
            # (new_length == old_depth), so the non-sliceable layer caches
            # are unchanged — re-extracting them would deepcopy all 44 DSv4
            # RotatingKVCache layers on EVERY update_kv_cache call, and the
            # old deepcopies accumulate as Metal-allocator garbage, climbing
            # to ~128 GB on long multi-turn sessions (the per-turn deepcopy
            # path the 500K single-prefill test never hit). Keep the existing
            # leaf_layer_caches; it's the same cache, nothing changed.
            return

        old_node = leaf.node
        suffix_tokens_np = _tokens_to_np(prompt_tokens)[old_depth:new_length]
        first_suffix_token = int(suffix_tokens_np[0])

        # Conflict: another leaf already diverged down this token. Safest to
        # rebuild — rare enough that the extra cost doesn't matter.
        if first_suffix_token in old_node.children:
            self._rebuild_leaf_in_place(
                leaf=leaf,
                prompt_tokens=prompt_tokens,
                cache=cache,
                sliceable_mask=sliceable_mask,
                ssm_snapshots=ssm_snapshots,
                media_regions=media_regions,
                prefill_tps=prefill_tps,
            )
            return

        new_edge = self._build_edge_node(
            parent=old_node,
            prompt_tokens=prompt_tokens,
            start=old_depth,
            end=new_length,
            cache=cache,
            sliceable_mask=sliceable_mask,
            ssm_snapshots=ssm_snapshots,
            media_regions=media_regions,
        )
        old_node.children[first_suffix_token] = new_edge

        # Moving the leaf deeper under the same ancestor chain: ancestors
        # already count this leaf in their subtree, so only the new edge's
        # own ref_count needs to go up. Walking the usual increment/decrement
        # helpers on the shared chain would briefly zero old_node and orphan
        # our freshly-attached new_edge before the increment lands.
        new_edge.ref_count += 1
        leaf.node = new_edge
        leaf.full_tokens = prompt_tokens
        leaf.prefill_tps = prefill_tps
        leaf.leaf_snapshots = ssm_snapshots
        # NOTE: do NOT re-deepcopy leaf_layer_caches on the growth path either.
        # The suffix went into the trie edge (sliceable layers) / the live cache
        # object (non-sliceable). The active leaf's leaf_layer_caches is never
        # read back as a donor while it's the in-flight session (donors are
        # *other* parked leaves). Re-deepcopying all 44 DSv4 RotatingKVCache
        # layers here on EVERY growing turn is the second leak site (the first
        # was the metadata-refresh path at line 669, fixed d5f6c421) — a real
        # Hermes session grows every turn, so it hits this path and climbs to
        # ~108GB at 128K tokens. Keep the existing leaf_layer_caches; the
        # creation-time deepcopy (line 509) and _rebuild_leaf_in_place (748)
        # cover parked/donor correctness.
        self._touch(leaf)

    def _rebuild_leaf_in_place(
        self,
        leaf: _Leaf,
        prompt_tokens: mx.array,
        cache: KVCacheType,
        sliceable_mask: list[bool],
        ssm_snapshots: list[CacheSnapshot] | None,
        media_regions: list["MediaRegion"],
        prefill_tps: float,
    ) -> None:
        """Tear down the leaf's old path and re-insert, preserving leaf_id."""
        was_pinned = leaf.pinned
        was_low_priority = leaf.low_priority
        was_high_priority = leaf.high_priority
        leaf_id = leaf.leaf_id
        self._decrement_ref_count(leaf.node)
        del self._leaves[leaf_id]

        node = self._insert_path(
            prompt_tokens=prompt_tokens,
            cache=cache,
            sliceable_mask=sliceable_mask,
            ssm_snapshots=ssm_snapshots,
            media_regions=media_regions,
        )
        leaf_layer_caches = _extract_non_sliceable_layers(cache, sliceable_mask)
        self._access_counter += 1
        new_leaf = _Leaf(
            leaf_id=leaf_id,
            node=node,
            full_tokens=prompt_tokens,
            prefill_tps=prefill_tps,
            last_used=self._access_counter,
            pinned=was_pinned,
            leaf_layer_caches=leaf_layer_caches,
            leaf_snapshots=ssm_snapshots,
            low_priority=was_low_priority,
            high_priority=was_high_priority,
        )
        new_leaf.clock = self._clock
        if _in_common(leaf.full_tokens, prompt_tokens) >= leaf.first_turn:
            new_leaf.first_turn = leaf.first_turn
        self._leaves[leaf_id] = new_leaf
        self._increment_ref_count(node)

    def get_kv_cache(
        self,
        model: Model,
        prompt_tokens: mx.array,
        media_regions: list["MediaRegion"] | None = None,
    ) -> tuple[KVCacheType, mx.array, int | None, bool]:
        """Find the longest shared prefix in the trie and return a cache for it.

        Returns (cache, remaining_tokens, matched_leaf_id, is_exact).
        """
        max_length = int(prompt_tokens.shape[0])
        query_regions = media_regions or []

        # Diagnostic: root-causing why rank 1 (PP mode) never reports a local
        # hit-length while rank 0 does, on an exact-repeat prompt (2026-07-23
        # investigation). Gated on EXO_PREFIX_CACHE_DIAG=1 -- prints exactly
        # once per get_kv_cache call, rank-tagged, cheap (no snapshot copies).
        # Remove once root-caused.
        _diag = os.environ.get("EXO_PREFIX_CACHE_DIAG") == "1"
        _diag_rank = self._group.rank() if self._group is not None else 0
        if _diag:
            logger.info(
                f"[PREFIX_DIAG rank={_diag_rank}] get_kv_cache ENTRY "
                f"leaves={len(self._leaves)} max_length={max_length}"
            )

        # New turn's lookup: drop any stale active marker from the previous
        # turn. It is re-set below on a hit, and re-pointed by the subsequent
        # add/update. Between a turn's add and the next get, the marker still
        # points at the (valuable) continuing session, so clearing only here is
        # safe — the protected leaf is never the wrong one.
        self._active_leaf_id = None

        match_node, match_length = self._longest_prefix_match(
            prompt_tokens, query_regions
        )
        self.last_match_length = match_length
        # A parked leaf (kv_park.py) may cover more of this prompt than the trie does.
        if self._park is not None and match_length < max_length - 1:
            if self._unpark(prompt_tokens, match_length, query_regions):
                match_node, match_length = self._longest_prefix_match(
                    prompt_tokens, query_regions
                )
                self.last_match_length = match_length
        if _diag:
            logger.info(
                f"[PREFIX_DIAG rank={_diag_rank}] match_length={match_length} "
                f"(max_length={max_length})"
            )
        if match_length == 0:
            self._trace(
                f"get_kv_cache MISS leaves={len(self._leaves)} "
                f"access_counter={self._access_counter} "
                f"prompt={self._fingerprint(prompt_tokens)}"
            )
            return (
                make_kv_cache(
                    model,
                    max_kv_size=self._max_kv_tokens,
                    kv_cache_bits=self._kv_cache_bits,
                ),
                prompt_tokens,
                None,
                False,
            )

        # Pick a leaf in/under the matched node for non-sliceable layer recovery.
        # If the match truncated mid-edge (match_node.depth < match_length), any
        # leaf in match_node's subtree whose path passes through the truncation
        # point works — pick the most recent.
        donor_leaf = self._pick_leaf_under(match_node)
        if (
            donor_leaf is not None
            and shares_rows(donor_leaf.leaf_layer_caches)
            and not query_regions
        ):
            donor_leaf, match_length = self._best_restore(
                donor_leaf, match_length, prompt_tokens
            )
        # Round-11 b4 (trie_matched): delta since b3 tokenized. Placed here
        # (not right after _longest_prefix_match) so it also covers
        # _pick_leaf_under's O(leaves x depth) pure-Python scan -- CODE-READ
        # flagged this as a per-hit cost worth its own mark.
        runner_phase_marks.mark("trie_matched_ms")
        if donor_leaf is None:
            # Shouldn't happen: every node has ref_count > 0 ⇒ at least one leaf.
            if _diag:
                logger.info(
                    f"[PREFIX_DIAG rank={_diag_rank}] donor_leaf is None "
                    "(unexpected -- every node should have ref_count > 0)"
                )
            return (
                make_kv_cache(
                    model,
                    max_kv_size=self._max_kv_tokens,
                    kv_cache_bits=self._kv_cache_bits,
                ),
                prompt_tokens,
                None,
                False,
            )

        # LIVE INTEGRITY CHECK (2026-07-28, cross-request contamination
        # investigation round 2): verify the donor leaf's OWN stored tokens
        # actually agree with the query up to match_length. This is the
        # invariant the 2026-07-28 _longest_prefix_match fix (mid-edge donor
        # scope) was supposed to guarantee -- checking it directly, in
        # production, on every hit, instead of trusting the trie logic is
        # airtight. Cheap: one numpy compare over match_length int32s.
        # Left permanently on (not gated behind EXO_PREFIX_CACHE_DIAG) --
        # the contamination bug this catches is a correctness bug, not a
        # perf one, and the cost here is negligible next to a prefill.
        _donor_tokens_np = _tokens_to_np(donor_leaf.full_tokens)
        _query_np = _tokens_to_np(prompt_tokens)
        _donor_len = int(_donor_tokens_np.shape[0])
        if _donor_len < match_length or not np.array_equal(
            _donor_tokens_np[:match_length], _query_np[:match_length]
        ):
            _mismatch_pos = -1
            if _donor_len >= match_length:
                _cmp = _donor_tokens_np[:match_length] == _query_np[:match_length]
                _mismatch_pos = int(np.argmin(_cmp)) if not bool(_cmp.all()) else -1
            logger.error(
                f"[PREFIX_CACHE_INTEGRITY_VIOLATION] donor leaf "
                f"{donor_leaf.leaf_id} does NOT actually share the query's "
                f"prefix up to match_length={match_length}! "
                f"donor_full_tokens_len={_donor_len} query_len={max_length} "
                f"first_mismatch_pos={_mismatch_pos} "
                f"match_node_depth={match_node.depth} "
                f"match_node_is_root={match_node is self._root} "
                f"match_node_num_children={len(match_node.children)} "
                f"donor_node_depth={donor_leaf.node.depth} "
                f"donor_last_used={donor_leaf.last_used} "
                f"access_counter={self._access_counter} "
                f"query_fingerprint={self._fingerprint(prompt_tokens)} "
                f"donor_fingerprint={self._fingerprint(donor_leaf.full_tokens)}"
            )

        is_exact = match_length >= max_length - 1
        # The last token stays out, so that the generator always has one to feed. For
        # non-sliceable layers this is constrained by snapshot availability: a snapshot
        # right at the end of the prompt is no use.
        sliceable_mask = donor_leaf.leaf_layer_caches
        has_non_sliceable = any(c is not None for c in sliceable_mask)
        if _diag:
            _snap_counts = (
                [s.token_count for s in donor_leaf.leaf_snapshots]
                if donor_leaf.leaf_snapshots
                else []
            )
            logger.info(
                f"[PREFIX_DIAG rank={_diag_rank}] donor_leaf={donor_leaf.leaf_id} "
                f"is_exact={is_exact} has_non_sliceable={has_non_sliceable} "
                f"n_snapshots={len(_snap_counts)} snapshot_token_counts={_snap_counts}"
            )
        target = min(match_length, max_length - 1)

        restore_pos, snapshot = self._resolve_restore_position(
            donor_leaf, target, has_non_sliceable
        )

        # Phase 4d: DeepSeek-V4 merges image embeddings ONLY at cache offset 0
        # (see `prefill_chunking`'s module docstring and the model's own
        # `_apply_image_visibility`). A partial hit that stops BEFORE the last
        # image token would restore `restore_pos` tokens and then ask prefill
        # to process the image at offset `restore_pos` != 0, which no chunk
        # schedule can satisfy -- `plan_prefill_chunks` rejects exactly that,
        # and this is where the decision it names ("prefill this request
        # without the prefix cache") actually gets made. Deciding it here, at
        # the point that owns whether the cache is used at all, is what keeps
        # the planner free to be a hard error instead of a soft one.
        #
        # Two accepting cases, everything else falls through to the existing
        # cold-miss return below:
        #   - restore_pos >= last image end: every image is already merged
        #     inside the restored prefix; only text remains to prefill.
        #   - no images in this request: unconstrained.
        # A partial hit landing inside or before an image span is refused.
        #
        # Deliberately NOT clamped to `last_image_end` instead: a restore
        # position must be a real snapshot/trie depth this donor can actually
        # materialize, and rounding one up to satisfy an unrelated constraint
        # would restore state the donor never held.
        #
        # Cross-rank: `query_regions` is a pure function of the prompt tokens,
        # so it is identical on every rank, while `match_length` can genuinely
        # differ. Ranks reconcile downstream through
        # `pipeline_agree_prefix_hit_length`, which takes min() across ranks --
        # and this clamp composes with min() safely in both directions: if any
        # rank refuses (0), min is 0; if none refuses, every local value is
        # already >= last_image_end, so min is too.
        if query_regions and restore_pos > 0:
            last_image_end = max(r.end_pos for r in query_regions)
            if restore_pos < last_image_end:
                logger.info(
                    f"Prefix-cache hit at {restore_pos} lands before the last "
                    f"image token ({last_image_end}); serving this vision "
                    "request cold. DeepSeek-V4 can only merge image embeddings "
                    "at cache offset 0."
                )
                return (
                    make_kv_cache(
                        model,
                        max_kv_size=self._max_kv_tokens,
                        kv_cache_bits=self._kv_cache_bits,
                    ),
                    prompt_tokens,
                    None,
                    False,
                )

        if has_non_sliceable and snapshot is None:
            # No usable snapshot for SSM/rotating layers — force a full prefill.
            return (
                make_kv_cache(
                    model,
                    max_kv_size=self._max_kv_tokens,
                    kv_cache_bits=self._kv_cache_bits,
                ),
                prompt_tokens,
                None,
                False,
            )

        # Materialize a cache up to restore_pos: concat trie slices for
        # sliceable layers, snapshot states for non-sliceable layers. strict:
        # a missing per-layer snapshot state aborts (None) rather than
        # restoring the donor's final-state cache at the wrong position.
        materialized = self._materialize_cache_to_depth(
            donor_leaf=donor_leaf,
            target_depth=restore_pos,
            snapshot=snapshot,
            strict_snapshot=True,
        )
        # Round-11 b5 (kv_restored_lazy_no_eval): delta since b4 trie_matched.
        # NAMED "lazy_no_eval" deliberately -- CODE-READ proved
        # _materialize_cache_to_depth contains NO mx.eval on the sliceable
        # restore path, so this delta measures Python-visible wall only.
        # The real GPU cost of restoring this cache is deferred into the
        # next mx.eval, which happens inside prefill (b6/b7), NOT here. Do
        # not read this mark as "the true restore cost" -- see the module
        # docstring in phase_marks.py and CODE-READ.md section (d).
        runner_phase_marks.mark("kv_restored_lazy_no_eval_ms")
        if materialized is None:
            self._trace(
                f"get_kv_cache STRICT-MISS (non-sliceable layer without "
                f"snapshot state) matched_leaf={donor_leaf.leaf_id} "
                f"restore_pos={restore_pos}"
            )
            return (
                make_kv_cache(
                    model,
                    max_kv_size=self._max_kv_tokens,
                    kv_cache_bits=self._kv_cache_bits,
                ),
                prompt_tokens,
                None,
                False,
            )

        self._touch(donor_leaf)
        # Mark this leaf as the in-flight session so eviction can't drop it
        # while we're prefilling/decoding against it this turn. Cleared by the
        # subsequent add/update for this turn (or by clear()).
        self._active_leaf_id = donor_leaf.leaf_id
        remaining = prompt_tokens[restore_pos:]
        self._trace(
            f"get_kv_cache HIT leaves={len(self._leaves)} "
            f"matched_leaf={donor_leaf.leaf_id} match_length={match_length} "
            f"restore_pos={restore_pos} remaining_len={int(remaining.shape[0])} "
            f"is_exact={is_exact} access_counter={self._access_counter} "
            f"snapshot_count={len(donor_leaf.leaf_snapshots) if donor_leaf.leaf_snapshots else 0} "
            f"prompt={self._fingerprint(prompt_tokens)}"
        )
        return materialized, remaining, donor_leaf.leaf_id, is_exact

    def get_memory_used_percentage(self) -> float:
        timing_on = _CACHE_EVICT_TIMING_LOG
        _t0 = time.perf_counter() if timing_on else 0.0
        local_pressure: float = get_memory_used_percentage()
        if self._freeing is not None:
            # macOS counts the buffers that the GPU gave back as used for up to a second.
            # Without them being subtracted here, the eviction of one prompt changed nothing,
            # so the next one went, until none was left.
            before, freed = self._freeing
            local_pressure = min(local_pressure, before - freed / _total_memory())
        _t_local = time.perf_counter() if timing_on else 0.0

        if self._group is None:
            if timing_on:
                self._record_get_mem_timing(
                    total_s=_t_local - _t0,
                    local_s=_t_local - _t0,
                    allgather_s=0.0,
                )
            return local_pressure

        # Control-plane sync on the coord subgroup: keeps the model group's
        # data QP all_sum-only (required by the jaccl reliable-optimistic
        # standing recv pool) and isolates the call_id counter.
        all_pressure = mx.distributed.all_gather(
            mx.array([local_pressure], dtype=mx.float32),
            group=get_coord_group(self._group),
        )
        # On the CPU before the GPU op below: see PipelineLastLayer
        mx.eval(all_pressure)
        max_pressure = float(mx.max(all_pressure).item())
        if timing_on:
            _t_end = time.perf_counter()
            self._record_get_mem_timing(
                total_s=_t_end - _t0,
                local_s=_t_local - _t0,
                allgather_s=_t_end - _t_local,
            )
        return max_pressure

    def _record_get_mem_timing(
        self, *, total_s: float, local_s: float, allgather_s: float
    ) -> None:
        """Attribute one get_memory_used_percentage call to timing state.

        Called only when EXO_CACHE_EVICT_TIMING_LOG=1. Accumulates into the
        enclosing _evict_if_needed context (if any) AND emits a standalone
        `[CACHE_EVICT_TIMING] get_mem_pct` line when the call itself exceeded
        EXO_CACHE_EVICT_TIMING_MS (default 50ms) so callers OUTSIDE an
        eviction (rare) are still visible.
        """
        ctx = self._evict_timing
        if ctx is not None:
            ctx.get_mem_calls += 1
            ctx.get_mem_total_s += total_s
            ctx.get_mem_local_total_s += local_s
            ctx.get_mem_allgather_total_s += allgather_s
        if total_s * 1000.0 >= _CACHE_EVICT_TIMING_MS:
            logger.info(
                f"[CACHE_EVICT_TIMING] get_mem_pct "
                f"total_ms={total_s * 1000.0:.1f} "
                f"local_psutil_ms={local_s * 1000.0:.1f} "
                f"allgather_ms={allgather_s * 1000.0:.1f} "
                f"in_evict={ctx is not None}"
            )

    @staticmethod
    def _validate_media_match(
        match_length: int,
        cached_regions: list["MediaRegion"],
        query_regions: list["MediaRegion"],
    ) -> int:
        """Truncate a token-level prefix match at the first cached media region
        whose content_hash diverges from the query's region at the same
        position. Kept as a static method so existing unit tests can exercise
        this logic directly without constructing a full trie.
        """
        if not cached_regions:
            return match_length

        query_by_start: dict[int, "MediaRegion"] = {
            r.start_pos: r for r in query_regions
        }
        for cached_r in cached_regions:
            if cached_r.start_pos >= match_length:
                break
            query_r = query_by_start.get(cached_r.start_pos)
            if query_r is None:
                # Fail closed, for the same reason as _longest_prefix_match:
                # a cached image region with no query counterpart is not
                # evidence of equal content, it is absence of evidence.
                return cached_r.start_pos
            if query_r.content_hash != cached_r.content_hash:
                return cached_r.start_pos
        return match_length

    # ── Trie mechanics ─────────────────────────────────────────────────────
    def _insert_path(
        self,
        prompt_tokens: mx.array,
        cache: KVCacheType,
        sliceable_mask: list[bool],
        ssm_snapshots: list[CacheSnapshot] | None,
        media_regions: list["MediaRegion"],
    ) -> _TrieNode:
        """Walk the trie from root, splitting edges at divergence, and attach a
        terminal node at depth == len(prompt_tokens). Returns that terminal.
        """
        prompt_np = _tokens_to_np(prompt_tokens)
        total_length = int(prompt_np.shape[0])
        node = self._root
        pos = 0

        while pos < total_length:
            next_token = int(prompt_np[pos])
            child = node.children.get(next_token)
            if child is None:
                new_node = self._build_edge_node(
                    parent=node,
                    prompt_tokens=prompt_tokens,
                    start=pos,
                    end=total_length,
                    cache=cache,
                    sliceable_mask=sliceable_mask,
                    ssm_snapshots=ssm_snapshots,
                    media_regions=media_regions,
                )
                node.children[next_token] = new_node
                return new_node

            child_edge_np = _tokens_to_np(child.edge_tokens)
            match_in_edge = _np_prefix_length(child_edge_np, prompt_np, pos)

            if match_in_edge == child.edge_length:
                node = child
                pos += match_in_edge
                continue

            split_node = self._split_edge(
                child, match_in_edge, cache, sliceable_mask, ssm_snapshots
            )
            new_depth = node.depth + match_in_edge
            pos = new_depth
            if pos >= total_length:
                return split_node
            new_leaf_node = self._build_edge_node(
                parent=split_node,
                prompt_tokens=prompt_tokens,
                start=pos,
                end=total_length,
                cache=cache,
                sliceable_mask=sliceable_mask,
                ssm_snapshots=ssm_snapshots,
                media_regions=media_regions,
            )
            next_token = int(prompt_np[pos])
            split_node.children[next_token] = new_leaf_node
            return new_leaf_node

        return node

    def _build_edge_node(
        self,
        parent: _TrieNode,
        prompt_tokens: mx.array,
        start: int,
        end: int,
        cache: KVCacheType,
        sliceable_mask: list[bool],
        ssm_snapshots: list[CacheSnapshot] | None,
        media_regions: list["MediaRegion"] | None = None,
    ) -> _TrieNode:
        edge_tokens = prompt_tokens[start:end]
        edge_keys, edge_values = _slice_sliceable_layers(
            cache, sliceable_mask, start, end
        )
        # Do NOT store the per-layer snapshot on the trie node. It is the SECOND
        # multi-turn DSv4 leak site: every continuing turn attaches a new suffix
        # edge, and storing a snapshot here pinned a full per-sparse-layer
        # PoolingCache set (+21 (1,P,512)/(1,P,128) bf16 tensors) on each edge,
        # never pruned while the leaf lives (only cleared on ref_count->0
        # eviction). These node snapshots are write-only: the restore path
        # (_resolve_restore_position -> _materialize_cache_to_depth) reads ONLY
        # `donor_leaf.leaf_snapshots` + `leaf_layer_caches`, never a node's
        # `.snapshot`. The single remaining reader was the `edge_nbytes()`
        # byte-accounting diagnostic. Keeping it None breaks the accumulation
        # with zero effect on cache correctness.
        regions = _media_regions_in_range(media_regions or [], start, end)
        return _TrieNode(
            parent=parent,
            edge_tokens=edge_tokens,
            depth=end,
            edge_keys=edge_keys,
            edge_values=edge_values,
            snapshot=None,
            media_regions=regions,
        )

    def _split_edge(
        self,
        child: _TrieNode,
        split_offset: int,
        cache: KVCacheType,
        sliceable_mask: list[bool],
        ssm_snapshots: list[CacheSnapshot] | None,
    ) -> _TrieNode:
        """Split `child` so that the first `split_offset` tokens of its edge
        become a new internal node, and the original child becomes a grandchild
        carrying the remaining tokens.

        Returns the new internal node.
        """
        assert child.parent is not None
        parent = child.parent
        child_edge_np = _tokens_to_np(child.edge_tokens)
        first_head_token = int(child_edge_np[0])

        head_tokens = child.edge_tokens[:split_offset]
        tail_tokens = child.edge_tokens[split_offset:]

        head_keys, head_values, tail_keys, tail_values = _split_edge_slices(
            child.edge_keys, child.edge_values, split_offset
        )

        split_depth = child.depth - child.edge_length + split_offset
        # See _build_edge_node: node snapshots are write-only dead weight and a
        # per-turn PoolingCache leak site. Never store one on a split node.
        head_regions = [r for r in child.media_regions if r.end_pos <= split_depth]
        tail_regions = [r for r in child.media_regions if r.start_pos >= split_depth]

        new_internal = _TrieNode(
            parent=parent,
            edge_tokens=head_tokens,
            depth=split_depth,
            edge_keys=head_keys,
            edge_values=head_values,
            snapshot=None,
            media_regions=head_regions,
        )
        new_internal.ref_count = child.ref_count

        first_tail_token = int(child_edge_np[split_offset])
        parent.children[first_head_token] = new_internal
        new_internal.children[first_tail_token] = child
        child.parent = new_internal
        child.edge_tokens = tail_tokens
        child.edge_keys = tail_keys
        child.edge_values = tail_values
        child.media_regions = tail_regions
        return new_internal

    def _longest_prefix_match(
        self,
        prompt_tokens: mx.array,
        query_regions: list["MediaRegion"],
    ) -> tuple[_TrieNode, int]:
        """Walk from root, return (deepest matching node, match length). The
        match is truncated by any media-region content-hash mismatch found
        along the way.
        """
        prompt_np = _tokens_to_np(prompt_tokens)
        total_length = int(prompt_np.shape[0])
        if total_length == 0:
            return self._root, 0

        node = self._root
        matched = 0
        query_by_start: dict[int, "MediaRegion"] = {
            r.start_pos: r for r in query_regions
        }

        while matched < total_length:
            next_token = int(prompt_np[matched])
            child = node.children.get(next_token)
            if child is None:
                break

            child_edge_np = _tokens_to_np(child.edge_tokens)
            edge_match = _np_prefix_length(child_edge_np, prompt_np, matched)
            if edge_match == 0:
                break

            new_matched = matched + edge_match

            for cached_r in child.media_regions:
                if cached_r.start_pos >= new_matched:
                    break
                query_r = query_by_start.get(cached_r.start_pos)
                if query_r is None:
                    # FAIL CLOSED (2026-09-09 cache-poisoning review). The
                    # cached node holds KV for an IMAGE at these positions, and
                    # the query supplied no region there to prove it is the
                    # same image. Continuing would reuse that image's KV for a
                    # request that never identified an image -- and under
                    # DeepSeek-V4's sentinel scheme the token ids alone cannot
                    # tell two different images apart (two 448x448 images
                    # expand to byte-identical ids), so the token match that
                    # got us here is NOT evidence of equal content.
                    #
                    # Measured before this change: request B (different image,
                    # same resolution) querying with `media_regions=[]` reused
                    # 278/279 of request A's cached tokens.
                    logger.info(
                        f"Cached media region at pos {cached_r.start_pos} has "
                        "no counterpart in this query's media regions; "
                        f"truncating match to {cached_r.start_pos} rather than "
                        "reusing image KV this request did not identify."
                    )
                    return node, cached_r.start_pos
                if query_r.content_hash != cached_r.content_hash:
                    logger.info(
                        f"Media region mismatch at pos {cached_r.start_pos}: "
                        f"cached={cached_r.content_hash[:12]}... "
                        f"query={query_r.content_hash[:12]}... — "
                        f"truncating match to {cached_r.start_pos}"
                    )
                    return node, cached_r.start_pos

            if edge_match < child.edge_length:
                # CROSS-REQUEST CONTAMINATION FIX (2026-07-28): must anchor the
                # donor search at `child`, not `node` (its parent). `node` is
                # the last FULLY-consumed ancestor and may have MULTIPLE
                # children (e.g. the root, or any branching point where
                # unrelated sessions diverge) — `_pick_leaf_under` walks
                # `_is_ancestor(match_node, leaf.node)` over EVERY leaf in the
                # cache, so returning `node` here made every leaf reachable
                # from that branch point (including totally unrelated leaves
                # sharing zero tokens with this query beyond `node`'s own
                # depth) eligible to be picked as the non-sliceable-layer
                # donor by recency alone. `child`'s subtree is the correct,
                # minimal scope: every leaf under `child` shares the FULL
                # `child.edge_tokens` prefix (a strict superset of the tokens
                # actually matched, since `edge_match < child.edge_length`),
                # so restricting to `child`'s descendants guarantees the
                # donor's own path agrees with the query up to `new_matched`.
                # Reproduced synthetically (two unrelated sessions sharing a
                # long real prefix, one recently-touched unrelated session):
                # the old code picked the wrong, unrelated donor's PoolingCache
                # state 100% of the time once it was the cache's most-recently-
                # used leaf — this matches the observed live symptom (a later
                # eval trial getting a complete, coherent answer to an EARLIER,
                # unrelated task in the same run, worse in later trials as more
                # unrelated leaves accumulate in the trie).
                return child, new_matched

            node = child
            matched = new_matched

        return node, matched

    @staticmethod
    def _restorable(leaf: "_Leaf | _Incoming", query: np.ndarray) -> tuple[int, int]:
        """How much of a prompt can be restored from the snapshots of this leaf, and how much
        the two have in common."""
        shared = _np_prefix_length(_tokens_to_np(leaf.full_tokens), query, 0)
        snap = _find_nearest_snapshot(leaf.leaf_snapshots or [], shared)
        return (0 if snap is None else snap.token_count), shared

    def _best_restore(
        self, donor: _Leaf, match_length: int, prompt_tokens: mx.array
    ) -> tuple[_Leaf, int]:
        """The leaf from which the most of the prompt can be restored, and the length of what
        the two have in common.

        Without rows to slice, that is not always the leaf with the longest match (``donor``):
        a prompt can only start from a snapshot, and another leaf may have a deeper one.
        The last token of the prompt always has to be computed."""
        query = _tokens_to_np(prompt_tokens)[:-1]
        best, best_length, best_rank = donor, match_length, (0, 0)
        for leaf in self._leaves.values():
            depth, shared = self._restorable(leaf, query)
            if depth and (depth, leaf.last_used) > best_rank:
                best, best_length, best_rank = leaf, shared, (depth, leaf.last_used)
        return best, best_length

    def _touch(self, leaf: _Leaf) -> None:
        self._access_counter += 1
        leaf.last_used = self._access_counter
        leaf.clock = self._clock

    def _worth(self, leaf: _Leaf) -> int:
        """What it would cost to lose this prompt, for the choice of the one to evict.

        That is what its next turn would read again: all tokens, less what another leaf has
        too, so an older version of the same chat is worth little. To this comes the clock at
        its last use, which rises to the worth of each prompt that is evicted. So a chat of
        343K tokens outlives many side chats of 45K, but not forever (GreedyDual). By age
        alone, eight new side chats were enough to drop it."""
        tokens = _tokens_to_np(leaf.full_tokens)
        others: list[_Leaf | _Incoming] = [
            other for other in self._leaves.values() if other is not leaf
        ]
        if self._incoming is not None:
            others.append(self._incoming)
        elsewhere = [self._restorable(other, tokens)[0] for other in others]
        return leaf.clock + len(tokens) - max(elsewhere, default=0)

    def _pick_leaf_under(self, node: _TrieNode) -> _Leaf | None:
        """Return the most-recently-used leaf whose node is in node's subtree."""
        best: _Leaf | None = None
        for leaf in self._leaves.values():
            if not _is_ancestor(node, leaf.node):
                continue
            if best is None or leaf.last_used > best.last_used:
                best = leaf
        return best

    def _resolve_restore_position(
        self,
        donor_leaf: _Leaf,
        target: int,
        has_non_sliceable: bool,
    ) -> tuple[int, CacheSnapshot | None]:
        """For models with non-sliceable layers, pick a snapshot at or before
        target and return its depth. For purely sliceable models, return target
        as-is.
        """
        if not has_non_sliceable:
            return target, None
        snaps = donor_leaf.leaf_snapshots
        if not snaps:
            return 0, None
        snap = _find_nearest_snapshot(snaps, target)
        if snap is None:
            return 0, None
        return snap.token_count, snap

    def _materialize_cache_to_depth(
        self,
        donor_leaf: _Leaf,
        target_depth: int,
        snapshot: CacheSnapshot | None,
        strict_snapshot: bool = False,
    ) -> KVCacheType | None:
        """Build a fresh per-layer KV cache whose contents cover tokens
        [0, target_depth) for sliceable layers and match the snapshot (at
        snapshot.token_count <= target_depth) for non-sliceable layers.

        With ``strict_snapshot`` (the prefix-restore path), a non-sliceable
        layer whose snapshot state is missing ABORTS the materialization
        (returns None) instead of falling back to the leaf's FINAL cache.
        The fallback restored a cache whose rotating rings held the donor
        session's final contents/offset while every other layer sat at
        ``target_depth`` — a layer-offset/content mismatch that crashed the
        next prefill ([broadcast_shapes] (63,66) vs (1,64,63,190)) or, when
        the shapes happened to broadcast, silently attended to the donor's
        stale ring and degenerated the generation (' his his his' loops).
        DSv4 hits this on EVERY partial hit: snapshot_ssm_states stores
        None for trimmable CacheLists, which is what DSv4 layers use.
        """
        # Walk root→donor_leaf.node collecting edges up to target_depth.
        path = _collect_path(self._root, donor_leaf.node)
        num_layers = len(donor_leaf.leaf_layer_caches)

        per_layer_keys: list[list[Any]] = [[] for _ in range(num_layers)]
        per_layer_values: list[list[Any]] = [[] for _ in range(num_layers)]

        depth_so_far = 0
        for edge in path:
            if depth_so_far >= target_depth:
                break
            take = min(edge.edge_length, target_depth - depth_so_far)
            if edge.edge_keys is not None and edge.edge_values is not None:
                for layer_idx in range(num_layers):
                    k = edge.edge_keys[layer_idx]
                    v = edge.edge_values[layer_idx]
                    if not _has_tokens(k):
                        continue
                    if take < edge.edge_length:
                        k = _slice_seq_axis(k, 0, take)
                        v = _slice_seq_axis(v, 0, take)
                    per_layer_keys[layer_idx].append(k)
                    per_layer_values[layer_idx].append(v)
            depth_so_far += take

        # Build per-layer caches.
        new_cache: KVCacheType = []
        for layer_idx in range(num_layers):
            leaf_layer = donor_leaf.leaf_layer_caches[layer_idx]
            if leaf_layer is not None:
                snap_state = (
                    snapshot.states[layer_idx] if snapshot is not None else None
                )
                if snap_state is not None:
                    new_cache.append(_clone_snapshot_state(snap_state))
                    continue
                if strict_snapshot:
                    # No usable snapshot state for this non-sliceable layer.
                    # The leaf's final cache is at the WRONG position — abort
                    # so the caller falls back to a full prefill.
                    return None
                # Diagnostics path (_materialize_full_leaf_cache): the leaf's
                # final cache IS the state at target_depth == leaf depth.
                new_cache.append(_clone_snapshot_state(leaf_layer))
                continue

            ks = per_layer_keys[layer_idx]
            vs = per_layer_values[layer_idx]
            cache_entry = KVCache()
            if ks:
                concat_k = _concat_seq_axis(ks)
                concat_v = _concat_seq_axis(vs)
                # Detach to break MLX graph references; keeps the stored slice
                # safe from caller mutation (generation writes in place).
                cache_entry.keys = _detached_copy(concat_k)
                cache_entry.values = _detached_copy(concat_v)
                cache_entry.offset = int(cache_entry.keys.shape[2])
            new_cache.append(cache_entry)

        return new_cache

    def _materialize_full_leaf_cache(self, leaf_id: int) -> KVCacheType:
        """Materialize the full cache for a leaf (depth = leaf.node.depth).

        Used by the .caches proxy (tests + diagnostics).
        """
        leaf = self._leaves[leaf_id]
        target_depth = leaf.node.depth
        materialized = self._materialize_cache_to_depth(
            donor_leaf=leaf, target_depth=target_depth, snapshot=None
        )
        # strict_snapshot is off: the leaf's final cache is valid at its own
        # full depth, so materialization cannot abort here.
        assert materialized is not None
        return materialized

    # ── Ref counting + eviction ────────────────────────────────────────────
    def _increment_ref_count(self, node: _TrieNode) -> None:
        cur: _TrieNode | None = node
        while cur is not None:
            cur.ref_count += 1
            cur = cur.parent

    def _decrement_ref_count(self, node: _TrieNode) -> None:
        cur: _TrieNode | None = node
        while cur is not None:
            cur.ref_count -= 1
            parent = cur.parent
            if cur.ref_count <= 0 and parent is not None:
                if cur.edge_length > 0:
                    first_token = int(_tokens_to_np(cur.edge_tokens)[0])
                    parent.children.pop(first_token, None)
                cur.edge_keys = None
                cur.edge_values = None
                cur.snapshot = None
                cur.children.clear()
            cur = parent

    def _total_bytes(self) -> int:
        total = 0
        stack: list[_TrieNode] = [self._root]
        while stack:
            n = stack.pop()
            total += n.edge_nbytes()
            stack.extend(n.children.values())
        seen: set[int] = set()
        for leaf in self._leaves.values():
            for snapshot in leaf.leaf_snapshots or []:
                for state in snapshot.states:
                    total += _unseen_shared_nbytes(state, seen) or 0
                    total += _unseen_state_nbytes(state, seen)
            for layer in leaf.leaf_layer_caches:
                if layer is None:
                    continue
                shared = _unseen_shared_nbytes(layer, seen)
                if shared is not None:
                    total += shared
                    continue
                for attr in ("keys", "values", "state"):
                    t = getattr(layer, attr, None)
                    if t is None:
                        continue
                    if isinstance(t, list):
                        for a in t:
                            nb = getattr(a, "nbytes", None)
                            if nb is not None:
                                total += int(nb)
                    else:
                        nb = getattr(t, "nbytes", None)
                        if nb is not None:
                            total += int(nb)
        return total

    def _most_valuable(self) -> int | None:
        """The prompt that memory pressure never drops. That would free memory only until the
        next turn of this chat, which reads all of it again: 6 minutes for 346K tokens. (Only
        for caches that share rows: for the others, each snapshot is a full copy.)"""
        chats = [
            leaf
            for leaf in self._leaves.values()
            if not leaf.low_priority and shares_rows(leaf.leaf_layer_caches)
        ]
        if not chats:
            return None
        return max(chats, key=lambda it: (self._worth(it), it.last_used)).leaf_id

    def _next_to_evict(self, keep: int | None) -> _Leaf | None:
        candidates = [
            leaf
            for leaf in self._leaves.values()
            if not leaf.pinned and leaf.leaf_id not in (self._active_leaf_id, keep)
        ]
        if not candidates:
            # Nothing evictable. Either the cache is empty, every leaf is
            # pinned, or the ONLY remaining leaf is the in-flight session —
            # which we never evict (doing so guarantees a re-prefill of the
            # exact context we're serving). The caller's pressure loop breaks
            # cleanly; a genuinely over-budget single active session is handled
            # by graceful degradation, not by self-eviction.
            return None
        # Priority-aware eviction over three classes, reclaimed in this order:
        #   1. low_priority  (best-effort background, e.g. context compression
        #      tagged via a non-default request service_tier like `flex`)
        #   2. normal        (untagged interactive leaves)
        #   3. high_priority (a protected interactive session tagged
        #      `service_tier: priority` — the user's live hot conversation)
        # A background aux call parks a full-size leaf on the shared instance;
        # without (1) plain LRU could evict the user's live conversation to make
        # room for it. high_priority extends that protection across turns and
        # against *any* competitor (untagged co-equal session OR memory
        # pressure), not just tagged background leaves — losing a 100K+ hot cache
        # costs a multi-minute re-prefill. Restrict the candidate pool to the
        # lowest non-empty class; only fall through to a more protected class
        # when nothing cheaper remains (no starvation — a high_priority leaf can
        # still be evicted when it is the only reclaimable leaf). LRU still
        # orders eviction WITHIN the chosen class.
        low_priority_candidates = [leaf for leaf in candidates if leaf.low_priority]
        normal_candidates = [
            leaf
            for leaf in candidates
            if not leaf.low_priority and not leaf.high_priority
        ]
        evictable = low_priority_candidates or normal_candidates or candidates
        if all(shares_rows(leaf.leaf_layer_caches) for leaf in evictable):
            return min(evictable, key=lambda it: (self._worth(it), it.last_used))
        return min(evictable, key=lambda leaf: leaf.last_used)

    # ── Park / unpark (kv_park.py) ─────────────────────────────────────────
    @staticmethod
    def _leaf_has_media(leaf: "_Leaf") -> bool:
        node: _TrieNode | None = leaf.node
        while node is not None:
            if node.media_regions:
                return True
            node = node.parent
        return False

    @staticmethod
    def _park_async_on() -> bool:
        return os.environ.get("EXO_KV_PARK_ASYNC", "1").strip().lower() not in (
            "0",
            "off",
            "false",
            "no",
        )

    def _park_leaf(self, leaf: "_Leaf") -> None:
        """Write an evicted leaf to the SSD park before it is dropped.

        Only a leaf whose every layer is a non-sliceable state object can be parked
        (Qwen4: 10 QSA + 30 linear-attention layers); a sliceable model keeps part of
        its history in trie edges, which are not saved. The state comes from the leaf's
        DEEPEST SNAPSHOT, not from leaf_layer_caches: when a chat grows,
        _extend_leaf_suffix refreshes the QSA entries there but keeps the old objects
        for the recurrent layers (a deliberate no-deepcopy), so for a grown leaf
        leaf_layer_caches holds a mix of depths. Snapshot states are all at their
        snapshot's depth. Small, low-priority and vision leaves are not parked. Never
        raises. With EXO_KV_PARK_ASYNC on (default) only the payload is gathered here
        (share() views are copy-on-write safe) and the encode + file write run in a
        daemon thread, so eviction does not block on the disk.
        """
        payload = self._park_payload(leaf)
        if payload is None:
            return
        if not self._park_async_on():
            self._park_write(*payload)
            return
        threading.Thread(
            target=self._park_thread_entry, args=payload, daemon=True, name="kv-park-write"
        ).start()

    def _park_thread_entry(self, *args: Any) -> None:
        try:
            self._park_write(*args)
        except Exception as ex:
            logger.error(f"KV cache park failed: {ex}")

    def _park_payload(self, leaf: "_Leaf") -> tuple[Any, ...] | None:
        if self._park is None:
            return None
        caches = leaf.leaf_layer_caches
        if not caches or any(c is None for c in caches) or leaf.low_priority:
            return None
        ntok = int(leaf.full_tokens.shape[0])
        if ntok < self._park.min_tokens or self._leaf_has_media(leaf):
            return None
        try:
            snaps = list(leaf.leaf_snapshots or [])
            if snaps:
                deepest = max(snaps, key=lambda s: int(s.token_count))
                base_depth = int(deepest.token_count)
                states = list(deepest.states)
            else:
                # A leaf that was never extended: its creation state is at its depth.
                base_depth = ntok
                states = [
                    _at_depth(c, ntok) if _preserves_auxiliary_kv_state(c) else c
                    for c in caches
                ]
            if (
                base_depth <= 0
                or base_depth < self._park.min_tokens
                or any(st is None for st in states)
            ):
                return None
            tokens_np = np.ascontiguousarray(
                np.asarray(leaf.full_tokens[:base_depth]), dtype=np.int32
            )
            snap_args = [(int(s.token_count), s.states) for s in snaps]
            # Flatten and evaluate here, on the request thread: the worker thread has
            # no mlx stream of its own, and save_safetensors of evaluated arrays is
            # plain file I/O.
            prep = self._park.prepare(tokens_np, states, snap_args)
            if prep is None:
                return None
            mx.eval(list(prep[3].values()))
            return (leaf.leaf_id, prep, base_depth, len(snap_args))
        except Exception as ex:  # a park failure must never break eviction
            logger.error(f"KV cache park failed for leaf {leaf.leaf_id}: {ex}")
            return None

    def _park_write(
        self, leaf_id: int, prep: tuple[Any, ...], base_depth: int, n_snapshots: int
    ) -> None:
        assert self._park is not None
        try:
            entry = self._park.write_prepared(prep)
            if entry is None:
                return
            logger.info(
                f"KV cache parked leaf {leaf_id}: {base_depth} tokens, "
                f"{entry['bytes'] / 2**20:.0f} MB, {n_snapshots} snapshots -> {entry['file']}"
            )
        except Exception as ex:  # a park failure must never break eviction
            logger.error(f"KV cache park failed for leaf {leaf_id}: {ex}")

    def _prepark_cold(self) -> None:
        """While a new prompt is served, write one cold resident leaf to the park in
        the background, so the cap's later eviction finds the file already made (the
        write is off the eviction path; Fable consult). put() dedupes on the token
        hash, so a leaf already parked costs one hash; the same leaf is not spawned
        twice in a row."""
        if self._park is None or not self._park_async_on():
            return
        try:
            cand: _Leaf | None = None
            for leaf in self._leaves.values():
                if (
                    leaf.leaf_id == self._active_leaf_id
                    or leaf.pinned
                    or leaf.low_priority
                    or int(leaf.full_tokens.shape[0]) < self._park.min_tokens
                ):
                    continue
                if cand is None or leaf.last_used < cand.last_used:
                    cand = leaf
            if cand is None:
                return
            key = (cand.leaf_id, int(cand.full_tokens.shape[0]))
            if self._preparked == key:
                return
            payload = self._park_payload(cand)
            if payload is None:
                return
            self._preparked = key
            threading.Thread(
                target=self._park_thread_entry, args=payload, daemon=True, name="kv-park-write"
            ).start()
        except Exception as ex:
            logger.debug(f"KV cache prepark skipped: {ex}")

    def _unpark(
        self,
        prompt_tokens: mx.array,
        match_length: int,
        query_regions: list["MediaRegion"] | None = None,
    ) -> bool:
        """Bring a parked leaf back when this prompt shares more tokens with it than
        ``match_length``: the deepest snapshot at or below the common prefix is added
        as a leaf, and the normal restore path continues from there. True when a leaf
        was added."""
        assert self._park is not None
        if query_regions:
            return False  # the image fail-closed path needs the real regions
        try:
            prompt_np = np.ascontiguousarray(np.asarray(prompt_tokens), dtype=np.int32)
            entry, lcp = self._park.find(prompt_np, match_length)
            if entry is None:
                logger.debug(
                    f"KV cache unpark: no parked prompt shares more than the trie match "
                    f"{match_length} (best parked prefix {lcp}, prompt {int(prompt_np.shape[0])} tok, "
                    f"parked {[(e['ntok'], str(e['tokfile'])[:8]) for e in self._park.entries()]})"
                )
                return False
            target = min(lcp, int(prompt_np.shape[0]) - 1)
            # Decide on the index metadata before loading a multi-GB file.
            wanted = [
                int(d)
                for d in entry.get("depths", [entry["ntok"]])
                if 0 < int(d) <= target
            ]
            if not wanted or max(wanted) <= match_length:
                return False
            want = max(wanted)
            loaded = self._park.load(entry)
            if loaded is None:
                return False
            _, snaps = loaded
            usable = [(d, st) for d, st in snaps if 0 < d <= want]
            if not usable:
                return False
            depth, cache_at = max(usable, key=lambda x: x[0])
            snap_objs = [
                CacheSnapshot(states=st, token_count=d) for d, st in snaps if d <= depth
            ]
            ntok = int(entry["ntok"])
            if depth < ntok:
                # The loaded arrays are ntok long; copies sized to depth so the leaf
                # does not keep the whole history alive while counting as depth.
                cache_at = _slim_aux_states(cache_at, depth)
                snap_objs = [
                    CacheSnapshot(
                        states=_slim_aux_states(s.states, s.token_count),
                        token_count=s.token_count,
                    )
                    for s in snap_objs
                ]
            leaf_id = self.add_kv_cache(
                prompt_tokens[:depth], cache_at, snap_objs, prefill_tps=0.0
            )
            if depth == ntok:
                self._park.consume(entry)  # nothing deeper left in the file
            logger.info(
                f"KV cache unparked leaf {leaf_id}: {depth} of {ntok} tokens restored "
                f"({entry['bytes'] / 2**20:.0f} MB from {entry['file']}, common prefix {lcp})"
            )
            return True
        except Exception as ex:
            logger.warning(f"KV cache unpark failed: {ex}")
            return False

    def _evict_lru_once(self, reason: str, keep: int | None = None) -> bool:
        lru = self._next_to_evict(keep)
        if lru is None:
            return False
        evicted_tokens = int(lru.full_tokens.shape[0])
        if shares_rows(lru.leaf_layer_caches):
            self._clock = max(self._clock, self._worth(lru))
        self._park_leaf(lru)
        self._decrement_ref_count(lru.node)
        del self._leaves[lru.leaf_id]
        logger.info(
            f"KV cache evicted leaf {lru.leaf_id} ({evicted_tokens} tokens, "
            f"low_priority={lru.low_priority} high_priority={lru.high_priority}) — {reason}"
        )
        self._trace(
            f"evict leaf={lru.leaf_id} tokens={evicted_tokens} "
            f"low_priority={lru.low_priority} high_priority={lru.high_priority} "
            f"last_used={lru.last_used} leaves_after={len(self._leaves)} "
            f"reason={reason}"
        )
        return True

    def _is_over_bytes(self, most: int) -> bool:
        """On any rank: a model split by layers has other caches on each, and all have to drop the
        same prompts (adurham fork)"""
        return mx_any(self._total_bytes() > most, get_coord_group(self._group))

    def _evict_if_needed(self, *, reserve_slot: bool = True) -> None:
        """Evict LRU leaves until caps are satisfied.

        `reserve_slot` is True when called at the start of add_kv_cache so
        that a new leaf fits within max_sessions — i.e. we evict down to
        max_sessions - 1 before the caller appends.
        """
        if not self._leaves:
            return
        timing_on = _CACHE_EVICT_TIMING_LOG
        if timing_on:
            ctx = _EvictTimingCtx()
            self._evict_timing = ctx
            _t_evict_start = time.perf_counter()
            leaves_before = len(self._leaves)
            bytes_before = self._total_bytes()
        else:
            ctx = None
            _t_evict_start = 0.0
            leaves_before = 0
            bytes_before = 0
        try:
            evicted_any = False
            # Memory-pressure eviction must reflect RESIDENT memory (model weights +
            # cached KV), not the transient prefill working set. This method runs at
            # the start of add_kv_cache, right after a prefill completed — so MLX's
            # buffer pool is still holding that prefill's scratch (attention scores,
            # index/topk buffers, MTP draft tensors) which is about to be freed.
            # Measuring psutil total memory at that peak made us evict a leaf that
            # fits fine once the scratch releases — the re-prefill loop. Reclaim the
            # pool FIRST so get_memory_used_percentage() sees true resident pressure.
            # (Previously this clear ran only AFTER eviction, i.e. too late.)
            before = get_memory_used_percentage()
            held = mx.get_active_memory() + mx.get_cache_memory()
            if timing_on:
                _t_cc = time.perf_counter()
                mx.clear_cache()
                assert ctx is not None
                ctx.clear_cache_total_s += time.perf_counter() - _t_cc
            else:
                mx.clear_cache()

            def is_full() -> bool:
                if self.get_memory_used_percentage() <= _MEMORY_THRESHOLD:
                    return False
                # The buffers go back to the system only with these two
                gc.collect()
                mx.clear_cache()
                freed = held - mx.get_active_memory() - mx.get_cache_memory()
                self._freeing = (before, max(0, freed))
                return self.get_memory_used_percentage() > _MEMORY_THRESHOLD

            while self._leaves and is_full():
                if not self._evict_lru_once(
                    "memory pressure", keep=self._most_valuable()
                ):
                    break
                if ctx is not None:
                    ctx.evictions += 1
                evicted_any = True
            if self._max_sessions is not None:
                limit = self._max_sessions - (1 if reserve_slot else 0)
                limit = max(limit, 0)
                while len(self._leaves) > limit:
                    if not self._evict_lru_once(f"session cap {self._max_sessions}"):
                        break
                    if ctx is not None:
                        ctx.evictions += 1
                    evicted_any = True
            if self._max_bytes is not None:
                while self._leaves and self._is_over_bytes(self._max_bytes):
                    if not self._evict_lru_once(f"byte cap {self._max_bytes}"):
                        break
                    if ctx is not None:
                        ctx.evictions += 1
                    evicted_any = True
            if evicted_any:
                if timing_on:
                    assert ctx is not None
                    _t_gc = time.perf_counter()
                    gc.collect()
                    ctx.gc_total_s += time.perf_counter() - _t_gc
                    _t_cc = time.perf_counter()
                    mx.clear_cache()
                    ctx.clear_cache_total_s += time.perf_counter() - _t_cc
                else:
                    gc.collect()
                    mx.clear_cache()
        finally:
            self._freeing = None
            if timing_on:
                assert ctx is not None
                total_s = time.perf_counter() - _t_evict_start
                # Emit the summary line only for calls that actually cost
                # something; otherwise noise drowns the interesting stalls.
                if total_s * 1000.0 >= _CACHE_EVICT_TIMING_MS:
                    leaves_after = len(self._leaves)
                    bytes_after = self._total_bytes()
                    logger.info(
                        f"[CACHE_EVICT_TIMING] evict_summary "
                        f"total_ms={total_s * 1000.0:.1f} "
                        f"get_mem_calls={ctx.get_mem_calls} "
                        f"get_mem_total_ms={ctx.get_mem_total_s * 1000.0:.1f} "
                        f"get_mem_local_ms={ctx.get_mem_local_total_s * 1000.0:.1f} "
                        f"get_mem_allgather_ms={ctx.get_mem_allgather_total_s * 1000.0:.1f} "
                        f"clear_cache_ms={ctx.clear_cache_total_s * 1000.0:.1f} "
                        f"gc_collect_ms={ctx.gc_total_s * 1000.0:.1f} "
                        f"evictions={ctx.evictions} "
                        f"leaves_before={leaves_before} leaves_after={leaves_after} "
                        f"bytes_before={bytes_before} bytes_after={bytes_after} "
                        f"reserve_slot={reserve_slot}"
                    )
                self._evict_timing = None


# ── Module-level helpers used by the trie ────────────────────────────────────


def _tokens_to_np(tokens: mx.array) -> np.ndarray:
    """Convert a 1-D mx.array of token ids to a numpy array on the host.

    Single `.item()` calls inside inner loops hammer the MLX evaluator; we
    materialise the whole array once per traversal instead. Stored edge token
    arrays are short and repeated traversal is CPU-only work.
    """
    return np.asarray(tokens)


def _in_common(tokens: mx.array, other: mx.array) -> int:
    """How many tokens two prompts have in common, from the start."""
    return _np_prefix_length(_tokens_to_np(tokens), _tokens_to_np(other), 0)


def _np_prefix_length(
    edge_tokens: np.ndarray, query_tokens: np.ndarray, query_offset: int
) -> int:
    """Length of the common prefix between `edge_tokens` and the query starting
    at `query_offset`, on host-side numpy arrays.
    """
    edge_len = int(edge_tokens.shape[0])
    query_remaining = int(query_tokens.shape[0]) - query_offset
    n = min(edge_len, query_remaining)
    if n <= 0:
        return 0
    equal = edge_tokens[:n] == query_tokens[query_offset : query_offset + n]
    # First False position; if all match, it's n.
    if bool(equal.all()):
        return n
    first_mismatch = int(np.argmin(equal))
    return first_mismatch


def _sliceable_layer_mask(cache: KVCacheType) -> list[bool]:
    """True at index i iff layer i is a positionally-sliceable KV cache type
    whose K/V tensors can be stored as edge slices in the trie.
    """
    mask: list[bool] = []
    for c in cache:
        if _preserves_auxiliary_kv_state(c):
            # K/V may be sliceable in principle, but the layer's auxiliary
            # state (QSA indexer keys/positions/block summaries) is not part of
            # exo's trie edge format. Keep the whole cache on the leaf +
            # snapshot instead of rebuilding a plain KVCache that would lose it.
            mask.append(False)
        elif isinstance(c, (ArraysCache, RotatingKVCache)):
            mask.append(False)
        elif isinstance(c, KVCache):
            mask.append(True)
        elif isinstance(c, QuantizedKVCache):
            # QuantizedKVCache holds group-quantized tensors; safe to slice at
            # token offsets because the sequence axis is independent of the
            # quant groups along the last dim.
            mask.append(True)
        else:
            # Unknown cache type: keep it on the leaf to be safe.
            mask.append(False)
    return mask


_EMPTY_PLACEHOLDER: Any = mx.array([], dtype=mx.float32)


def _has_tokens(value: Any) -> bool:
    """True if this per-layer slice placeholder actually carries any tokens.

    Non-sliceable layers receive an empty mx.array as a sentinel to keep the
    per-layer list aligned with model layer indices.
    """
    if value is None:
        return False
    if isinstance(value, list):
        return bool(value) and _has_tokens(value[0])  # type: ignore[reportUnknownArgumentType]
    shape = getattr(value, "shape", None)
    if shape is None:
        return False
    # Real slices are [B, H, L, D]; placeholder is shape (0,).
    if len(shape) < 3:  # type: ignore[reportUnknownArgumentType]
        return False
    return int(shape[-2]) > 0  # type: ignore[reportAny]


def _slice_seq_axis(value: Any, start: int, end: int) -> Any:
    """Slice either an mx.array [B, H, S, D] or a list of them (QuantizedKVCache)
    along the sequence axis. `end` larger than the actual sequence is clamped
    to the tensor length — MLX requires 32-bit slice bounds.
    """
    if isinstance(value, list):
        return [_slice_seq_axis(a, start, end) for a in value]  # type: ignore[reportUnknownArgumentType]
    shape = getattr(value, "shape", None)
    if shape is not None and len(shape) >= 2:  # type: ignore[reportUnknownArgumentType]
        seq_len = int(shape[-2])  # type: ignore[reportAny]
        end = min(end, seq_len)
    return value[..., start:end, :]


def _concat_seq_axis(values: "list[Any]") -> Any:
    """Concatenate slices along the sequence axis. Scalar-list of length 1 just
    returns the sole entry without an mx.concatenate call.
    """
    if len(values) == 1:
        return values[0]
    if isinstance(values[0], list):
        # QuantizedKVCache: concatenate per (quant, scale, bias) slot.
        num_slots = len(values[0])  # type: ignore[reportUnknownArgumentType]
        out: list[Any] = []
        for slot in range(num_slots):
            out.append(
                mx.concatenate([v[slot] for v in values], axis=-2)  # type: ignore[reportUnknownVariableType,reportUnknownArgumentType]
            )
        return out
    return mx.concatenate(values, axis=2)


def _slice_sliceable_layers(
    cache: KVCacheType,
    sliceable_mask: list[bool],
    start: int,
    end: int,
) -> tuple[list[Any] | None, list[Any] | None]:
    """Extract the [start:end) slice of keys/values per layer for sliceable layers.

    Returns (None, None) if no layers are sliceable (pure SSM model).
    """
    if not any(sliceable_mask):
        return None, None
    keys: list[Any] = []
    values: list[Any] = []
    for i, entry in enumerate(cache):
        if not sliceable_mask[i]:
            keys.append(_EMPTY_PLACEHOLDER)
            values.append(_EMPTY_PLACEHOLDER)
            continue
        k, v = _slice_layer_kv(entry, start, end)
        keys.append(k)
        values.append(v)
    return keys, values


def _slice_layer_kv(cache_entry: Any, start: int, end: int) -> tuple[Any, Any]:
    """Slice a single layer's K/V along the sequence axis to [start:end).

    Returns detached (numpy-round-tripped) copies so mutation of the source
    cache by the generator doesn't corrupt the stored slice.
    """
    k_full = getattr(cache_entry, "keys", None)
    v_full = getattr(cache_entry, "values", None)
    if k_full is None or v_full is None:
        return _EMPTY_PLACEHOLDER, _EMPTY_PLACEHOLDER

    offset = getattr(cache_entry, "offset", None)
    if offset is not None:
        end = min(end, int(offset))  # type: ignore[reportAny]
    start = max(0, min(start, end))

    if isinstance(k_full, list):
        k_slice = [_detached_copy(a[..., start:end, :]) for a in k_full]  # type: ignore[reportUnknownVariableType]
        v_slice = [_detached_copy(a[..., start:end, :]) for a in v_full]  # type: ignore[reportUnknownVariableType]
        return k_slice, v_slice
    k_slice = _detached_copy(k_full[..., start:end, :])
    v_slice = _detached_copy(v_full[..., start:end, :])
    return k_slice, v_slice


def _split_edge_slices(
    edge_keys: list[Any] | None,
    edge_values: list[Any] | None,
    offset: int,
) -> tuple[
    list[Any] | None,
    list[Any] | None,
    list[Any] | None,
    list[Any] | None,
]:
    """Split per-layer K/V edge slices at `offset` along the sequence axis.

    Returns (head_keys, head_values, tail_keys, tail_values). Placeholder
    entries (for non-sliceable layers) are passed through on both sides.
    """
    if edge_keys is None or edge_values is None:
        return None, None, None, None

    head_keys: list[Any] = []
    head_values: list[Any] = []
    tail_keys: list[Any] = []
    tail_values: list[Any] = []
    for k, v in zip(edge_keys, edge_values, strict=True):
        if not _has_tokens(k):
            head_keys.append(k)
            head_values.append(v)
            tail_keys.append(k)
            tail_values.append(v)
            continue
        head_keys.append(_detached_from(_slice_seq_axis(k, 0, offset)))
        head_values.append(_detached_from(_slice_seq_axis(v, 0, offset)))
        tail_keys.append(_detached_from(_slice_seq_axis(k, offset, int(1 << 31))))
        tail_values.append(_detached_from(_slice_seq_axis(v, offset, int(1 << 31))))
    return head_keys, head_values, tail_keys, tail_values


def _detached_from(value: Any) -> Any:
    """Detach either an mx.array or a list of mx.arrays."""
    if isinstance(value, list):
        return [_detached_copy(a) for a in value]  # type: ignore[reportUnknownVariableType]
    return _detached_copy(value)


def _extract_non_sliceable_layers(
    cache: KVCacheType, sliceable_mask: list[bool]
) -> list[object | None]:
    """Deepcopy only the non-sliceable layers onto the leaf; sliceable layers
    return None (their storage lives in the trie).
    """
    out: list[object | None] = []
    for i, c in enumerate(cache):
        if sliceable_mask[i]:
            out.append(None)
        else:
            out.append(_clone_snapshot_state(c))
    return out


def _media_regions_in_range(
    regions: list["MediaRegion"], start: int, end: int
) -> list["MediaRegion"]:
    """Regions entirely within [start, end). Regions that straddle the boundary
    are retained on whichever side holds their start_pos — the split logic
    handles boundary-straddling regions explicitly.
    """
    return [r for r in regions if r.start_pos >= start and r.end_pos <= end]


def _is_ancestor(ancestor: _TrieNode, descendant: _TrieNode) -> bool:
    cur: _TrieNode | None = descendant
    while cur is not None:
        if cur is ancestor:
            return True
        cur = cur.parent
    return False


def _collect_path(root: _TrieNode, node: _TrieNode) -> list[_TrieNode]:
    """Return the chain of edges from root's first child down to `node`,
    excluding the root sentinel itself.
    """
    path: list[_TrieNode] = []
    cur: _TrieNode | None = node
    while cur is not None and cur is not root:
        path.append(cur)
        cur = cur.parent
    path.reverse()
    return path


def _clear_non_trimmable(c: ArraysCache | RotatingKVCache) -> None:
    """Empty a cache that cannot be trimmed, keeping its configuration."""
    if isinstance(c, ArraysCache):
        c.cache = [None] * len(c.cache)
    else:
        c.keys = None
        c.values = None
        c.offset = 0
        c._idx = 0


def trim_cache(
    cache: KVCacheType,
    num_tokens: int,
    snapshot: CacheSnapshot | None = None,
) -> None:
    for i, c in enumerate(cache):
        if isinstance(c, SnapshotCache):
            # It can only go back to a snapshot.
            if snapshot is None or snapshot.states[i] is None:
                raise ValueError(f"Cannot trim {type(c).__name__} without a snapshot")
            restored = copy_snapshot_entry(snapshot.states[i])
            assert restored is not None
            cache[i] = restored  # type: ignore
            continue
        # DeepSeek V4's cache can't trim its compressor state (its trim() is a no-op), so it
        # is restored from the snapshot like the other non-trimmable entries.
        non_trimmable = (
            isinstance(c, (ArraysCache, RotatingKVCache, DeepseekV4Cache))
            or (isinstance(c, CacheList) and not bool(c.is_trimmable()))  # type: ignore[reportUnknownMemberType]
            or _preserves_auxiliary_kv_state(c)
        )
        if non_trimmable:
            if snapshot is not None and snapshot.states[i] is not None:
                restored = copy_snapshot_entry(snapshot.states[i])
                if restored is not None:
                    cache[i] = restored  # type: ignore
            elif _preserves_auxiliary_kv_state(c):
                # QSA/custom caches implement trim() over their auxiliary state
                # (e.g. QSAKVCache.trim truncates index_keys/index_positions and
                # clears block summaries); use it when no snapshot is available.
                c.trim(num_tokens)
            elif isinstance(c, (ArraysCache, RotatingKVCache)):
                _clear_non_trimmable(c)
            elif isinstance(c, DeepseekV4Cache):
                cache[i] = DeepseekV4Cache(c.local.max_size)  # type: ignore
            else:
                # CacheList without a snapshot — zero each inner cache's state
                for inner in c:  # type: ignore[reportUnknownVariableType]
                    if isinstance(inner, (ArraysCache, RotatingKVCache)):
                        _clear_non_trimmable(inner)
        else:
            c.trim(num_tokens)


def encode_prompt(tokenizer: TokenizerWrapper, prompt: str) -> mx.array:
    """Encode a prompt string to token array.

    For chat-templated prompts (which have their own structure markers like
    <|im_user|>, <|im_middle|>, etc.), we should NOT add BOS/EOS tokens as
    that would corrupt the prompt structure.
    """
    # Chat templates define their own structure - don't add BOS/EOS
    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
    return mx.array(prompt_tokens)


def _entry_length(
    c: KVCache
    | RotatingKVCache
    | QuantizedKVCache
    | ArraysCache
    | CacheList
    | DeepseekV4Cache
    | SnapshotCache,
) -> int:
    # Use .offset attribute which KVCache types have (len() not implemented in older QuantizedKVCache).
    if hasattr(c, "offset"):
        return c.offset
    # For CacheList
    if hasattr(c, "size"):
        return int(c.size())  # type: ignore
    return 0


def cache_length(cache: KVCacheType) -> int:
    """Get the number of tokens in a KV cache."""
    return max((_entry_length(c) for c in cache), default=0)


def get_prefix_length(prompt: mx.array, cached_prompt: mx.array) -> int:
    """Find the length of the common prefix between two token arrays.

    Compared on the CPU: the token ids are small and already evaluated, while a comparison
    on the GPU waits for all the work queued ahead of it (the running batch's decode steps),
    once for every cached prompt a new request is checked against.
    """
    n = min(int(prompt.shape[0]), int(cached_prompt.shape[0]))
    if n == 0:
        return 0

    tokens: npt.NDArray[np.int64] = np.asarray(prompt, dtype=np.int64)[:n]
    cached: npt.NDArray[np.int64] = np.asarray(cached_prompt, dtype=np.int64)[:n]
    different: npt.NDArray[np.bool_] = np.not_equal(tokens, cached)
    if different.any():
        return int(np.argmax(different))
    return n


def get_available_memory() -> Memory:
    mem: int = psutil.virtual_memory().available
    return Memory.from_bytes(mem)


def _total_memory() -> int:
    return int(psutil.virtual_memory().total)


def get_memory_used_percentage() -> float:
    mem = psutil.virtual_memory()
    # percent is 0-100
    return float(mem.percent / 100)


def _model_is_pipeline_parallel(model: Model) -> bool:
    """True iff the model has pipeline-parallel layer wrappers installed.

    Historical note: this used to gate QuantizedKVCache to PP-only because
    older mlx-lm lacked ``QuantizedKVCache.merge`` and the BatchGenerator path
    would crash with "does not yet support batching with history". Upstream
    added ``merge`` in ``mlx_lm/models/cache.py`` (it dequantizes into
    ``BatchKVCache`` on merge), so ``make_kv_cache`` now applies quantization
    to TP models too. The helper is kept for any future PP-specific branches.
    """
    try:
        from exo.worker.engines.mlx.sharding.pipeline import (
            PipelineFirstLayer,
            PipelineLastLayer,
        )
    except Exception:
        return False
    layers = getattr(model, "layers", None)
    if layers is None:
        return False
    for layer in layers:  # type: ignore[reportUnknownVariableType]
        if isinstance(layer, (PipelineFirstLayer, PipelineLastLayer)):
            return True
    return False


def _effective_kv_cache_bits(override: int | None) -> int | None:
    """Resolve the KV-quantization setting for a single make_kv_cache call.

    Resolution order:
      1. `override` (per-instance): int ≥ 1 quantizes, 0 explicitly disables,
         None defers to the next step.
      2. Module-level `KV_CACHE_BITS` (read from `EXO_KV_CACHE_BITS` at import):
         int ≥ 1 quantizes, 0 explicitly disables, None defers.
      3. None — no quantization.

    Returns None when quantization should be skipped, else the bits to use.
    """
    if override is not None:
        return override if override > 0 else None
    # Module-level path must honor the SAME 0=disabled sentinel as the override
    # path above and as documented in instances.py (kv_cache_bits field) and
    # start_cluster.sh. EXO_KV_CACHE_BITS=0 means "bf16, no quantization"; without
    # this guard a literal 0 builds QuantizedKVCache(bits=0) -> ZeroDivisionError
    # on the first full-attention layer (e.g. Qwen3.6 hybrid: 10/40 KVCache layers).
    return KV_CACHE_BITS or None


def make_kv_cache(
    model: Model,
    max_kv_size: int | None = None,
    keep: int = 0,
    kv_cache_bits: int | None = None,
) -> KVCacheType:
    assert hasattr(model, "layers")
    bits = _effective_kv_cache_bits(kv_cache_bits)

    if hasattr(model, "make_cache"):
        caches: KVCacheType = model.make_cache()  # type: ignore
        # Per-instance per-request token cap: wrap plain KVCache entries in
        # RotatingKVCache so a single request can't grow KV memory unbounded.
        # Skips quantization/turboquant/step-size paths since they target full
        # KVCache only and we're replacing those entries.
        if max_kv_size is not None:
            replaced = 0
            for i, c in enumerate(caches):
                if _preserves_auxiliary_kv_state(c):
                    # Replacing QSA/custom caches with a bare RotatingKVCache
                    # would drop indexer state; leave them whole/unbounded.
                    continue
                if isinstance(c, KVCache):
                    caches[i] = RotatingKVCache(max_size=max_kv_size, keep=keep)
                    replaced += 1
            if replaced:
                logger.info(
                    f"Capped KV cache at max_kv_size={max_kv_size} for {replaced}/{len(caches)} layers"
                )
            return caches
        if TURBOQUANT_ENABLED:
            from exo.worker.engines.mlx.turboquant_cache import (
                TurboQuantConfig,
                TurboQuantKVCache,
                patch_attention_dispatch,
            )

            patch_attention_dispatch()
            tq_config = TurboQuantConfig(
                bits=TURBOQUANT_BITS,
                group_size=CACHE_GROUP_SIZE,
                sketch_dim=TURBOQUANT_SKETCH_DIM,
                use_residual=TURBOQUANT_RESIDUAL,
            )
            replaced = 0
            for i, c in enumerate(caches):
                if _preserves_auxiliary_kv_state(c):
                    continue
                if isinstance(c, KVCache):
                    caches[i] = TurboQuantKVCache(tq_config)
                    replaced += 1
            logger.info(
                f"Using TurboQuant KV cache (bits={TURBOQUANT_BITS}, sketch_dim={TURBOQUANT_SKETCH_DIM}) "
                f"for {replaced}/{len(caches)} layers"
            )
        elif bits is not None:
            # Replace KVCache entries with QuantizedKVCache. Keep ArraysCache
            # (DeltaNet/SSM), RotatingKVCache, and any other cache types
            # untouched. Works for both Pipeline and Tensor parallelism:
            # upstream mlx-lm added `QuantizedKVCache.merge` (dequantizes into
            # a BatchKVCache) so the BatchGenerator `_merge_caches` path no
            # longer crashes with "does not yet support batching with history".
            quantized = 0
            skipped_types: set[str] = set()
            for i, c in enumerate(caches):
                if _preserves_auxiliary_kv_state(c):
                    # QSA/indexer caches keep their own aux state and merge
                    # contract; exo leaves them (unquantized) rather than
                    # swapping in a plain QuantizedKVCache that loses it.
                    skipped_types.add(type(c).__name__)
                    continue
                if isinstance(c, KVCache):
                    qc = QuantizedKVCache(group_size=CACHE_GROUP_SIZE, bits=bits)
                    qc.step = 16384
                    caches[i] = qc
                    quantized += 1
                else:
                    skipped_types.add(type(c).__name__)
            pp_tp = "PP" if _model_is_pipeline_parallel(model) else "TP"
            logger.info(
                f"Using quantized KV cache (bits={bits}, "
                f"group_size={CACHE_GROUP_SIZE}, mode={pp_tp}) "
                f"for {quantized}/{len(caches)} layers"
                + (
                    f" — skipped layer types: {sorted(skipped_types)}"
                    if skipped_types
                    else ""
                )
            )
        else:
            logger.info("Using MLX LM's make cache")
            # Increase KVCache step size to reduce Metal allocator fragmentation.
            # Default step=256 causes a mx.concatenate expansion every prefill chunk,
            # fragmenting memory (~11 GB overhead at 24k tokens). A larger step lets
            # the cache pre-allocate and write in-place for most of the prefill.
            for c in caches:
                if isinstance(c, KVCache):
                    c.step = 16384
        return caches

    if max_kv_size is None:
        if bits is not None:
            caches: KVCacheType = []
            for _ in model.layers:
                qc = QuantizedKVCache(group_size=CACHE_GROUP_SIZE, bits=bits)
                qc.step = 16384
                caches.append(qc)
            pp_tp = "PP" if _model_is_pipeline_parallel(model) else "TP"
            logger.info(
                f"Using quantized KV cache (bits={bits}, "
                f"group_size={CACHE_GROUP_SIZE}, mode={pp_tp}) "
                f"for {len(caches)}/{len(caches)} layers (default-cache fallback path)"
            )
            return caches
        logger.info("Using default KV cache")
        caches = [KVCache() for _ in model.layers]
        # Match the step size used in the `make_cache` path — default 256 causes
        # a concatenate expansion on every prefill chunk and fragments Metal.
        for c in caches:
            if isinstance(c, KVCache):
                c.step = 16384
        return caches
    logger.info(f"Using rotating KV cache with {max_kv_size=} with {keep=}")
    return [RotatingKVCache(max_size=max_kv_size, keep=keep) for _ in model.layers]
