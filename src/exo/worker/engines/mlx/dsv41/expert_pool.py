"""One layer's routed experts served from a small pool of slots instead of the whole stack (engine step R3a-2, part 3).

The all-resident lane builds, per layer, one ``EXL3SwitchGLU`` over the stacked tensors of all 384 experts (``mlx_lm.models.exl3.loader.load_experts``). Every
kernel addresses an expert as ``sel[slot]`` into those stacks, so a stack with only ``S`` expert-sized slots, addressed by SLOT ids, runs the very same kernels
unchanged: decode, the 8-row speculative verify and the segmented prefill GEMM alike. That is the whole trick, and ``test_expert_pool.py`` checks it bit for bit
against the real stack on the real kernels.

Per forward pass of one layer (``__call__``):
  1. the router's ``indices`` are pulled to the host (a graph break: the one unavoidable sync per layer, +3.3 ms/token measured in R2b);
  2. ``ExpertCache.resolve`` maps the distinct experts to slots and names the misses;
  3. the misses are read from NVMe (``ExpertSource``: one ``pread`` per expert, already cut to this rank) and written into their slots IN PLACE
     (a column-range slice update per expert on the stacked trellis, a row update on the sign vectors; measured on Studio 1: ~31 us for a gate block, no
     copy of the pool);
  4. the unchanged ``EXL3SwitchGLU`` runs on ``indices`` rewritten to slots.

One pool per layer (static split): an EXL3 kernel indexes the stacked trellis with 32-bit offsets, which a single pool for all 40 layers (> 4 GiB of
words) would overflow, and a layer's experts must sit in ONE stack because the decode kernels take one buffer. Slot memory per layer is ``slots *
ExpertGeometry.rank_bytes``.

MLX is imported lazily, so this module can be imported (and ``ExpertCache``/``ExpertSource`` used) on a machine without it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .expert_cache import ExpertCache
from .expert_source import ExpertSource, ExpertTensors

__all__ = ["PoolStats", "PooledExperts"]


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


class PooledExperts:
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
    ) -> None:
        import mlx.core as mx
        from mlx_lm.models.exl3.exl3_moe import EXL3SwitchGLU
        from mlx_lm.models.exl3.loader import packed_to_k
        from mlx_lm.models.exl3.ref.codebook import codebook_mode_from_flags

        self._mx = mx
        self.source, self.layer, self.slots = source, layer, slots
        self.geom = g = source.geometry(layer)
        self.n_experts = source.n_experts(layer)
        # ONE ExpertCache per pool: it sees a single "layer" (0) of n_experts experts
        self.cache = ExpertCache(
            1, self.n_experts, slots, protected_share=protected_share
        )
        n_slots, hpt = slots, g.hpt
        z16, zu = mx.float16, mx.uint16
        self.switch = EXL3SwitchGLU(
            gu_trellis=mx.zeros(
                (g.in_tiles, 2 * n_slots * hpt, g.packed), dtype=zu
            ),  # [gate of slots 0..S-1 | up of slots 0..S-1], hpt out-tiles each
            gu_suh=mx.zeros((n_slots, 2, g.hidden), dtype=z16),
            gu_svh=mx.zeros((n_slots, 2 * g.rank_inter), dtype=z16),
            dn_trellis=mx.zeros((g.kpt, n_slots * g.dn_tiles, g.packed), dtype=zu),
            dn_suh=mx.zeros((n_slots, g.rank_inter), dtype=z16),
            dn_svh=mx.zeros((n_slots, g.hidden), dtype=z16),
            k=packed_to_k(g.packed),
            cb=codebook_mode_from_flags(mcg=False, mul1=mul1),
            activation=activation,
        )
        self._arrays = lambda: (
            self.switch._gu_trellis,
            self.switch._gu_suh,
            self.switch._gu_svh,
            self.switch._dn_trellis,
            self.switch._dn_suh,
            self.switch._dn_svh,
        )
        mx.eval(*self._arrays())
        self.stats = PoolStats()
        self._keep = keep_per_call

    # ------------------------------------------------------------------------------------------------------------------------------ staging
    def _write(self, e: ExpertTensors, slot: int) -> None:
        mx, g, n, sw = self._mx, self.geom, self.slots, self.switch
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

    def stage(self, misses: list[tuple[int, int]]) -> None:
        """Read each (expert, slot) from NVMe and write it into the pool. Returns once the writes are queued and evaluated."""
        t0 = time.perf_counter()
        b0 = self.source.bytes_read
        tensors = [self.source.read(self.layer, e) for e, _ in misses]
        t1 = time.perf_counter()
        for (_, slot), t in zip(misses, tensors, strict=True):
            self._write(t, slot)
        self._mx.eval(*self._arrays())
        t2 = time.perf_counter()
        self.stats.misses += len(misses)
        self.stats.read_s += t1 - t0
        self.stats.write_s += t2 - t1
        self.stats.bytes_read += self.source.bytes_read - b0

    # -------------------------------------------------------------------------------------------------------------------------------- forward
    def resolve(self, indices: Any) -> tuple[np.ndarray, list[tuple[int, int]]]:
        """Pull the router's indices to the host, map them to slots, stage the misses. Returns (slots shaped like indices, the misses staged)."""
        t0 = time.perf_counter()
        idx = np.asarray(
            indices
        )  # blocks until the router has run: the per-layer graph break
        self.stats.sync_s += time.perf_counter() - t0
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

    def __call__(self, x: Any, indices: Any) -> Any:
        slots, _ = self.resolve(indices)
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

    def slot_tensors(self, slot: int) -> dict[str, np.ndarray]:
        """The pool's bytes of one slot as numpy (tests)."""
        g, n, sw = self.geom, self.slots, self.switch
        hpt, dnt = g.hpt, g.dn_tiles
        tr = lambda a: np.array(a).view(np.int16)  # noqa: E731
        return dict(
            gate=tr(sw._gu_trellis[:, slot * hpt : (slot + 1) * hpt, :]),
            up=tr(sw._gu_trellis[:, (n + slot) * hpt : (n + slot + 1) * hpt, :]),
            down=tr(sw._dn_trellis[:, slot * dnt : (slot + 1) * dnt, :]),
            gu_suh=np.array(sw._gu_suh[slot]),
            gu_svh=np.array(sw._gu_svh[slot]),
            dn_suh=np.array(sw._dn_suh[slot]),
            dn_svh=np.array(sw._dn_svh[slot]),
        )
