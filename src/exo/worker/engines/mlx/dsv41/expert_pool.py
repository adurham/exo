"""One layer's routed experts served from a small pool of slots instead of the whole stack (engine step R3a-2, parts 3 and 5).

The all-resident lane builds, per layer, one ``EXL3SwitchGLU`` over the stacked tensors of all 384 experts (``mlx_lm.models.exl3.loader.load_experts``). Every
kernel addresses an expert as ``sel[slot]`` into those stacks, so a stack with only ``S`` expert-sized slots, addressed by SLOT ids, runs the very same kernels
unchanged: decode, the 8-row speculative verify and the segmented prefill GEMM alike. That is the whole trick, and ``test_expert_pool.py`` checks it bit for bit
against the real stack on the real kernels.

DECODE (``rows <= 8``), per forward pass of one layer (``__call__``):
  1. the router's ``indices`` are pulled to the host (a graph break: the one unavoidable sync per layer, +3.3 ms/token measured in R2b);
  2. ``ExpertCache.resolve`` maps the distinct experts to slots and names the misses;
  3. the misses are read from NVMe (``ExpertSource``: one ``pread`` per expert, already cut to this rank) and written into their slots IN PLACE
     (a column-range slice update per expert on the stacked trellis, a row update on the sign vectors; measured on Studio 1: ~31 us for a gate block, no copy
     of the pool);
  4. the unchanged ``EXL3SwitchGLU`` runs on ``indices`` rewritten to slots.

PREFILL (``rows > 8``, with a ``ScratchProvider``): a chunk of tokens touches most of a layer's experts (74% at 256 tokens, ~all at 2K), more than any pool, and it must
not flush the decode working set. So the chunk runs on a SCRATCH stack that holds every expert of ONE layer at a time (``ScratchExperts``, shared by all layers of
the same bit width): the experts the layer's pool already holds are copied slot to slot on the GPU, the rest are read from NVMe in parallel, the same kernels
run on the scratch, and the pool and its cache are not touched. Layers 18-22 of the 1214 checkpoint are 2-bit (32 words per tile) and the other 35 are 3-bit
(48), so there is one scratch per bit width.

One pool per layer (static split): an EXL3 kernel indexes the stacked trellis with 32-bit offsets, which a single pool for all 40 layers (> 4 GiB of words) would
overflow, and a layer's experts must sit in ONE stack because the decode kernels take one buffer. Slot memory per layer is ``slots * ExpertGeometry.rank_bytes``.

MLX is imported lazily, so this module can be imported (and ``ExpertCache``/``ExpertSource`` used) on a machine without it.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .expert_cache import ExpertCache
from .expert_source import ExpertGeometry, ExpertSource, ExpertTensors

__all__ = ["PoolStats", "PooledExperts", "ScratchExperts", "ScratchProvider"]

#: ``EXL3SwitchGLU.__call__`` takes its prefill path above this many rows; the decode kernels (1 row, or 2-8 rows of a speculative verify) stay on the pool.
DECODE_ROWS = 8
#: misses of one decode call at which the writes switch from one slice update per expert to batched array-indexed scatters
BATCH_AT = 12
FIELDS = ("gate", "up", "down", "gu_suh", "gu_svh", "dn_suh", "dn_svh")


@dataclass
class PoolStats:
    calls: int = 0
    resolved: int = 0  # distinct experts looked up
    misses: int = 0
    read_s: float = 0.0  # NVMe reads + the rank cut
    write_s: float = 0.0  # staging + the in-place pool writes (host side; the GPU copies run async until the kernel needs them)
    sync_s: float = 0.0  # waiting for the router's indices (graph break)
    bytes_read: int = 0
    per_call_misses: list[int] = field(default_factory=list)
    prefill_calls: int = 0
    prefill_experts: int = 0  # distinct experts staged into the scratch
    prefill_copied: int = 0  # ... of which came from this layer's pool (GPU copy)
    prefill_read: int = 0  # ... of which were read from NVMe
    prefill_read_s: float = 0.0
    prefill_write_s: float = 0.0


class _SlotStack:
    """An ``EXL3SwitchGLU`` over ``n`` expert slots of one geometry, with in-place writes and slot-to-slot copies."""

    def __init__(
        self,
        geom: ExpertGeometry,
        n: int,
        *,
        activation: str = "silu_clamp",
        mul1: bool = True,
    ) -> None:
        import mlx.core as mx
        from mlx_lm.models.exl3.exl3_moe import EXL3SwitchGLU
        from mlx_lm.models.exl3.loader import packed_to_k
        from mlx_lm.models.exl3.ref.codebook import codebook_mode_from_flags

        self._mx = mx
        self.geom, self.n = geom, n
        z16, zu = mx.float16, mx.uint16
        self.switch = EXL3SwitchGLU(
            gu_trellis=mx.zeros(
                (geom.in_tiles, 2 * n * geom.hpt, geom.packed), dtype=zu
            ),  # [gate of slots 0..n-1 | up of slots 0..n-1], hpt out-tiles each
            gu_suh=mx.zeros((n, 2, geom.hidden), dtype=z16),
            gu_svh=mx.zeros((n, 2 * geom.rank_inter), dtype=z16),
            dn_trellis=mx.zeros((geom.kpt, n * geom.dn_tiles, geom.packed), dtype=zu),
            dn_suh=mx.zeros((n, geom.rank_inter), dtype=z16),
            dn_svh=mx.zeros((n, geom.hidden), dtype=z16),
            k=packed_to_k(geom.packed),
            cb=codebook_mode_from_flags(mcg=False, mul1=mul1),
            activation=activation,
        )
        mx.eval(*self._arrays())

    def _arrays(self) -> tuple[Any, ...]:
        sw = self.switch
        return (
            sw._gu_trellis,
            sw._gu_suh,
            sw._gu_svh,
            sw._dn_trellis,
            sw._dn_suh,
            sw._dn_svh,
        )

    # ---------------------------------------------------------------------------------------------------------------------------------- writes
    def write(self, e: ExpertTensors, slot: int) -> None:
        """One expert into one slot: a column-range slice update per trellis, a row update per sign vector."""
        mx, g, n, sw = self._mx, self.geom, self.n, self.switch
        hpt, dnt = g.hpt, g.dn_tiles
        sw._gu_trellis[:, slot * hpt : (slot + 1) * hpt, :] = mx.array(
            e.gate.view(np.uint16)
        )
        sw._gu_trellis[:, (n + slot) * hpt : (n + slot + 1) * hpt, :] = mx.array(
            e.up.view(np.uint16)
        )
        sw._dn_trellis[:, slot * dnt : (slot + 1) * dnt, :] = mx.array(
            e.down.view(np.uint16)
        )
        sw._gu_suh[slot] = mx.array(e.gu_suh)
        sw._gu_svh[slot] = mx.array(e.gu_svh)
        sw._dn_suh[slot] = mx.array(e.dn_suh)
        sw._dn_svh[slot] = mx.array(e.dn_svh)

    def _columns(self, slots: np.ndarray, per_slot: int, base: int = 0) -> Any:
        """The trellis columns of ``slots`` (each owning ``per_slot`` consecutive ones; ``base`` shifts to the up block), as an index array."""
        cols = ((slots + base)[:, None] * per_slot + np.arange(per_slot)).reshape(-1)
        return self._mx.array(cols)

    def write_many(self, tensors: list[ExpertTensors], slots: np.ndarray) -> None:
        """Many experts in one go: one array-indexed scatter per array instead of seven slice updates per expert."""
        mx, g, sw = self._mx, self.geom, self.switch
        slots = np.asarray(slots, np.int64)

        def cat(name: str) -> Any:
            return mx.array(
                np.concatenate([getattr(t, name) for t in tensors], axis=1).view(
                    np.uint16
                )
            )

        sw._gu_trellis[:, self._columns(slots, g.hpt), :] = cat("gate")
        sw._gu_trellis[:, self._columns(slots, g.hpt, self.n), :] = cat("up")
        sw._dn_trellis[:, self._columns(slots, g.dn_tiles), :] = cat("down")
        idx = mx.array(slots)
        sw._gu_suh[idx] = mx.array(np.stack([t.gu_suh for t in tensors]))
        sw._gu_svh[idx] = mx.array(np.stack([t.gu_svh for t in tensors]))
        sw._dn_suh[idx] = mx.array(np.stack([t.dn_suh for t in tensors]))
        sw._dn_svh[idx] = mx.array(np.stack([t.dn_svh for t in tensors]))

    def copy_many(self, other: _SlotStack, src: np.ndarray, dst: np.ndarray) -> None:
        """Slots ``src`` of ``other`` into slots ``dst`` of this stack, on the GPU (same geometry)."""
        mx, g, sw, ow = self._mx, self.geom, self.switch, other.switch
        src, dst = np.asarray(src, np.int64), np.asarray(dst, np.int64)
        sw._gu_trellis[:, self._columns(dst, g.hpt), :] = ow._gu_trellis[
            :, other._columns(src, g.hpt), :
        ]
        sw._gu_trellis[:, self._columns(dst, g.hpt, self.n), :] = ow._gu_trellis[
            :, other._columns(src, g.hpt, other.n), :
        ]
        sw._dn_trellis[:, self._columns(dst, g.dn_tiles), :] = ow._dn_trellis[
            :, other._columns(src, g.dn_tiles), :
        ]
        s, d = mx.array(src), mx.array(dst)
        sw._gu_suh[d] = ow._gu_suh[s]
        sw._gu_svh[d] = ow._gu_svh[s]
        sw._dn_suh[d] = ow._dn_suh[s]
        sw._dn_svh[d] = ow._dn_svh[s]

    def slot_tensors(self, slot: int) -> dict[str, np.ndarray]:
        """The stack's bytes of one slot as numpy (tests)."""
        g, n, sw = self.geom, self.n, self.switch
        hpt, dnt = g.hpt, g.dn_tiles

        def tr(a: Any) -> np.ndarray:
            return np.array(a).view(np.int16)

        return dict(
            gate=tr(sw._gu_trellis[:, slot * hpt : (slot + 1) * hpt, :]),
            up=tr(sw._gu_trellis[:, (n + slot) * hpt : (n + slot + 1) * hpt, :]),
            down=tr(sw._dn_trellis[:, slot * dnt : (slot + 1) * dnt, :]),
            gu_suh=np.array(sw._gu_suh[slot]),
            gu_svh=np.array(sw._gu_svh[slot]),
            dn_suh=np.array(sw._dn_suh[slot]),
            dn_svh=np.array(sw._dn_svh[slot]),
        )


class ScratchExperts(_SlotStack):
    """Every expert a chunk needs from ONE layer at a time (prefill): from the layer's pool where it is resident, else from NVMe."""

    def fill(
        self, pool: PooledExperts, experts: np.ndarray, *, workers: int = 4
    ) -> tuple[int, int]:
        """Stage ``experts[j]`` into slot ``j``; returns (copied from the pool, read from NVMe). Does not touch the pool's cache or recency."""
        if len(experts) > self.n:
            raise ValueError(
                f"{len(experts)} experts do not fit a scratch of {self.n} slots"
            )
        slot_of = [pool.cache.slot_of(0, int(e)) for e in experts]
        copy_j = [j for j, s in enumerate(slot_of) if s is not None]
        read_j = [j for j, s in enumerate(slot_of) if s is None]
        t0 = time.perf_counter()
        b0 = pool.source.bytes_read
        ids = [int(experts[j]) for j in read_j]
        if workers > 1 and len(ids) > 1:
            with ThreadPoolExecutor(min(workers, len(ids))) as ex:
                tensors = list(ex.map(lambda e: pool.source.read(pool.layer, e), ids))
        else:
            tensors = [pool.source.read(pool.layer, e) for e in ids]
        t1 = time.perf_counter()
        if read_j:
            self.write_many(tensors, np.array(read_j))
        if copy_j:
            self.copy_many(
                pool, np.array([slot_of[j] for j in copy_j]), np.array(copy_j)
            )
        self._mx.eval(*self._arrays())
        t2 = time.perf_counter()
        st = pool.stats
        st.prefill_calls += 1
        st.prefill_experts += len(experts)
        st.prefill_copied += len(copy_j)
        st.prefill_read += len(read_j)
        st.prefill_read_s += t1 - t0
        st.prefill_write_s += t2 - t1
        st.bytes_read += pool.source.bytes_read - b0
        return len(copy_j), len(read_j)


class ScratchProvider:
    """The shared scratch stacks, one per bit width, created on first use (a scratch is 384 slots: 2.4 GiB per rank at 3-bit, 1.6 GiB at 2-bit)."""

    def __init__(self, *, activation: str = "silu_clamp", mul1: bool = True) -> None:
        self._activation, self._mul1 = activation, mul1
        self._by_geometry: dict[tuple[int, ...], ScratchExperts] = {}

    def get(self, geom: ExpertGeometry, n_experts: int) -> ScratchExperts:
        key = (
            geom.in_tiles,
            geom.gu_tiles,
            geom.hid_tiles,
            geom.dn_tiles,
            geom.packed,
            geom.world,
            geom.rank,
        )
        sc = self._by_geometry.get(key)
        if sc is None or sc.n < n_experts:
            self._by_geometry.pop(
                key, None
            )  # a bigger layer replaces a smaller scratch
            sc = self._by_geometry[key] = ScratchExperts(
                geom, n_experts, activation=self._activation, mul1=self._mul1
            )
        return sc


class PooledExperts(_SlotStack):
    """Drop-in for ``EXL3SwitchGLU.__call__(x, indices)`` over a pool of ``slots`` experts of ONE layer."""

    def __init__(
        self,
        source: ExpertSource,
        layer: int,
        slots: int,
        *,
        protected_share: float = 0.7,
        activation: str = "silu_clamp",
        mul1: bool = True,
        keep_per_call: bool = False,
        scratch: ScratchProvider | None = None,
        read_workers: int = 4,
    ) -> None:
        super().__init__(
            source.geometry(layer), slots, activation=activation, mul1=mul1
        )
        self.source, self.layer, self.slots = source, layer, slots
        self.n_experts = source.n_experts(layer)
        # ONE ExpertCache per pool: it sees a single "layer" (0) of n_experts experts
        self.cache = ExpertCache(
            1, self.n_experts, slots, protected_share=protected_share
        )
        self.stats = PoolStats()
        self._keep = keep_per_call
        self._scratch = scratch
        self._workers = read_workers

    # ------------------------------------------------------------------------------------------------------------------------------ staging
    def stage(self, misses: list[tuple[int, int]]) -> None:
        """Read each (expert, slot) from NVMe and write it into the pool. Returns once the writes are queued and evaluated."""
        t0 = time.perf_counter()
        b0 = self.source.bytes_read
        ids = [e for e, _ in misses]
        if self._workers > 1 and len(ids) >= BATCH_AT:
            with ThreadPoolExecutor(min(self._workers, len(ids))) as ex:
                tensors = list(ex.map(lambda e: self.source.read(self.layer, e), ids))
        else:
            tensors = [self.source.read(self.layer, e) for e in ids]
        t1 = time.perf_counter()
        if len(misses) >= BATCH_AT:
            self.write_many(tensors, np.array([s for _, s in misses]))
        else:
            for (_, slot), t in zip(misses, tensors, strict=True):
                self.write(t, slot)
        self._mx.eval(*self._arrays())
        t2 = time.perf_counter()
        self.stats.misses += len(misses)
        self.stats.read_s += t1 - t0
        self.stats.write_s += t2 - t1
        self.stats.bytes_read += self.source.bytes_read - b0

    # -------------------------------------------------------------------------------------------------------------------------------- forward
    def _host(self, indices: Any) -> np.ndarray:
        t0 = time.perf_counter()
        idx = np.asarray(
            indices
        )  # blocks until the router has run: the per-layer graph break
        self.stats.sync_s += time.perf_counter() - t0
        return idx

    def _resolve_host(
        self, idx: np.ndarray
    ) -> tuple[np.ndarray, list[tuple[int, int]]]:
        flat = idx.reshape(-1).astype(np.int64)
        uniq, inv = np.unique(flat, return_inverse=True)
        res = self.cache.resolve(0, uniq)
        if res.misses:
            self.stage(res.misses)
        self.stats.calls += 1
        self.stats.resolved += len(uniq)
        if self._keep:
            self.stats.per_call_misses.append(len(res.misses))
        return res.slots[inv].reshape(idx.shape), res.misses

    def resolve(self, indices: Any) -> tuple[np.ndarray, list[tuple[int, int]]]:
        """Pull the router's indices to the host, map them to slots, stage the misses. Returns (slots shaped like indices, the misses staged)."""
        return self._resolve_host(self._host(indices))

    def _prefill(self, x: Any, idx: np.ndarray) -> Any:
        """A chunk of many rows on the scratch (every expert it needs, this layer only); the pool and its cache stay as they were."""
        assert self._scratch is not None
        uniq, inv = np.unique(idx.reshape(-1).astype(np.int64), return_inverse=True)
        sc = self._scratch.get(self.geom, self.n_experts)
        sc.fill(self, uniq, workers=self._workers)
        return sc.switch(x, self._mx.array(inv.reshape(idx.shape).astype(np.int32)))

    def __call__(self, x: Any, indices: Any) -> Any:
        idx = self._host(indices)
        rows = idx.size // max(1, idx.shape[-1])
        if rows > DECODE_ROWS and self._scratch is not None:
            return self._prefill(x, idx)
        slots, _ = self._resolve_host(idx)
        return self.switch(x, self._mx.array(slots.astype(np.int32)))

    # --------------------------------------------------------------------------------------------------------------------------------- checks
    def resident(self) -> dict[int, int]:
        """expert -> slot for everything the cache currently holds."""
        prob, prot = self.cache.segments()
        out: dict[int, int] = {}
        for key in prob + prot:
            slot = self.cache.slot_of(0, key)
            assert slot is not None
            out[key] = slot
        return out
