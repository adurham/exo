"""Reads ONE routed expert of the DeepSeek-V4.1 EXL3 checkpoint from NVMe, already cut to one tensor-parallel rank's slice (engine step R3a-2, part 2).

The checkpoint (``libertai-exl3-2.9bpw``, 45 shards, one shard holds every expert of one or more layers) stores each expert as twelve tensors that sit in ONE
contiguous byte range of its shard (checked on layer 3: 384 of 384 experts contiguous, 12.70 MiB each at k=3, experts adjacent in file order). So one
expert costs one ``pread``. Per tensor-parallel rank the engine keeps half of every expert's intermediate width: the cut below is exactly
``mlx_lm.models.exl3.loader._slice_intermediate`` applied to a single expert (gate/up sliced on the out-tiles of the intermediate axis, down sliced on the
matching hidden tiles, ``gu_suh`` and ``dn_svh`` replicated), and ``test_expert_pool.py`` compares the two on the real kernels.

Pure Python and numpy: no MLX, no mlx_lm. ``F_NOCACHE`` keeps the reads out of the page cache (the experts are re-read on purpose, the cache is the expert pool's job, and
the Qwen4 lane's memory is not ours to evict); reads are then aligned to 16 KiB as the SSD measurements (R2) did.
"""

from __future__ import annotations

import json
import os
import re
import struct
import threading
from dataclasses import dataclass

import numpy as np

__all__ = ["ExpertGeometry", "ExpertSource", "ExpertTensors"]

_DT = {"F16": np.float16, "I16": np.int16, "I32": np.int32, "U16": np.uint16}
_F_NOCACHE = 48  # fcntl.F_NOCACHE on macOS (the constant is missing from older pythons)
_ALIGN = 16384
_KEY = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.")
_NEEDED = (
    "w1.trellis",
    "w3.trellis",
    "w2.trellis",
    "w1.suh",
    "w3.suh",
    "w2.suh",
    "w1.svh",
    "w3.svh",
    "w2.svh",
)


@dataclass(frozen=True)
class ExpertGeometry:
    """Tile counts of one routed expert (full width) and the rank cut."""

    in_tiles: int  # hidden / 16: rows of gate and up, columns of down
    gu_tiles: int  # intermediate / 16: gate and up out-tiles, full width
    hid_tiles: int  # intermediate / 16: rows of down, full width
    dn_tiles: int  # hidden / 16: down out-tiles
    packed: int  # int16 words per 16x16 tile (16 * k)
    world: int
    rank: int

    def __post_init__(self) -> None:
        if not 0 <= self.rank < self.world:
            raise ValueError(f"rank {self.rank} out of range for world {self.world}")
        if self.gu_tiles % self.world or self.hid_tiles % self.world:
            raise ValueError(
                f"world={self.world} must divide gu_tiles={self.gu_tiles} and hid_tiles={self.hid_tiles}"
            )

    @property
    def hpt(self) -> int:  # gate/up out-tiles this rank holds
        return self.gu_tiles // self.world

    @property
    def kpt(
        self,
    ) -> int:  # down rows (hidden tiles of the intermediate axis) this rank holds
        return self.hid_tiles // self.world

    @property
    def hidden(self) -> int:
        return self.in_tiles * 16

    @property
    def rank_inter(self) -> int:  # this rank's intermediate width
        return self.hpt * 16

    @property
    def rank_bytes(self) -> int:
        """Bytes one expert occupies in a pool slot (this rank's cut)."""
        trellis = (
            2 * self.in_tiles * self.hpt * self.packed * 2
            + self.kpt * self.dn_tiles * self.packed * 2
        )
        signs = (
            2 * self.hidden + 2 * self.rank_inter + self.rank_inter + self.hidden
        ) * 2
        return trellis + signs


@dataclass
class ExpertTensors:
    """One expert, cut to one rank. Layouts match the stacked ``EXL3SwitchGLU`` buffers (``mlx_lm.models.exl3.loader.load_experts``)."""

    gate: np.ndarray  # int16 (in_tiles, hpt, packed)   w1.trellis[:, t0:t1]
    up: np.ndarray  # int16 (in_tiles, hpt, packed)   w3.trellis[:, t0:t1]
    down: np.ndarray  # int16 (kpt, dn_tiles, packed)   w2.trellis[k0:k1]
    gu_suh: np.ndarray  # f16 (2, hidden)                 [w1.suh, w3.suh]
    gu_svh: (
        np.ndarray
    )  # f16 (2 * rank_inter,)           [w1.svh[t0*16:t1*16], w3.svh[t0*16:t1*16]]
    dn_suh: np.ndarray  # f16 (rank_inter,)               w2.suh[k0*16:k1*16]
    dn_svh: np.ndarray  # f16 (hidden,)                   w2.svh


class _Shard:
    def __init__(self, path: str) -> None:
        self.path = path
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            self.header: dict = json.loads(f.read(n))
        self.base = 8 + n
        self.fd: int | None = None


class ExpertSource:
    """Per-expert reads from an EXL3 checkpoint directory, cut to ``rank`` of ``world``."""

    def __init__(
        self,
        model_dir: str,
        *,
        rank: int = 0,
        world: int = 1,
        nocache: bool = True,
        repack_dir: str | None = None,
        repack_strict: bool = False,
    ) -> None:
        self.model_dir = os.path.expanduser(model_dir)
        with open(os.path.join(self.model_dir, "model.safetensors.index.json")) as f:
            self._index: dict[str, str] = json.load(f)["weight_map"]
        self.rank, self.world, self.nocache = rank, world, nocache
        self._shards: dict[str, _Shard] = {}
        self._lock = threading.Lock()
        self._experts: dict[int, int] = {}
        for key in self._index:
            m = _KEY.match(key)
            if m:
                layer, e = int(m.group(1)), int(m.group(2))
                if e + 1 > self._experts.get(layer, 0):
                    self._experts[layer] = e + 1
        if not self._experts:
            raise KeyError(f"no routed expert tensors in {self.model_dir}")
        self._geom: dict[int, ExpertGeometry] = {}
        self.reads = 0
        self.bytes_read = 0
        # optional per-rank repack (``expert_repack``): one aligned read of the rank's half instead of the whole range; what does not match the checkpoint is refused
        self.repack = None
        if repack_dir:
            from .expert_repack import (
                RepackReader,
            )  # lazy: expert_repack imports this module

            self.repack = RepackReader(
                repack_dir,
                self,
                nocache=nocache,
                strict=repack_strict,
                count=self._count,
            )

    # ------------------------------------------------------------------------------------------------------------------------------ queries
    @property
    def layers(self) -> list[int]:
        """Layer ids that have routed experts, ascending."""
        return sorted(self._experts)

    def n_experts(self, layer: int) -> int:
        return self._experts[layer]

    def geometry(self, layer: int) -> ExpertGeometry:
        g = self._geom.get(layer)
        if g is None:
            pre = f"layers.{layer}.ffn.experts.0."
            in_tiles, gu_tiles, packed = self._entry(pre + "w1.trellis")["shape"]
            hid_tiles, dn_tiles, packed2 = self._entry(pre + "w2.trellis")["shape"]
            if packed2 != packed:
                raise ValueError(
                    f"layer {layer}: w1 packed={packed} != w2 packed={packed2}"
                )
            g = self._geom[layer] = ExpertGeometry(
                in_tiles, gu_tiles, hid_tiles, dn_tiles, packed, self.world, self.rank
            )
        return g

    # -------------------------------------------------------------------------------------------------------------------------------- reads
    def _shard(self, name: str) -> _Shard:
        fn = self._index[name]
        with self._lock:
            sh = self._shards.get(fn)
            if sh is None:
                sh = self._shards[fn] = _Shard(os.path.join(self.model_dir, fn))
            if sh.fd is None:
                sh.fd = os.open(sh.path, os.O_RDONLY)
                if self.nocache:
                    try:
                        import fcntl

                        fcntl.fcntl(sh.fd, getattr(fcntl, "F_NOCACHE", _F_NOCACHE), 1)
                    except (ImportError, OSError):  # not macOS: plain reads
                        pass
        return sh

    def _entry(self, name: str) -> dict:
        return self._shard(name).header[name]

    def _pread(self, sh: _Shard, lo: int, hi: int) -> tuple[bytes, int]:
        """Bytes of [lo, hi) of the shard's data area; returns (buffer, offset of lo inside it)."""
        assert sh.fd is not None
        a0, a1 = sh.base + lo, sh.base + hi
        if self.nocache:
            a0 -= a0 % _ALIGN
            a1 += -a1 % _ALIGN
        buf = os.pread(sh.fd, a1 - a0, a0)
        if len(buf) < sh.base + hi - a0:
            raise OSError(
                f"short read from {sh.path}: wanted {sh.base + hi - a0} bytes at {a0}, got {len(buf)}"
            )
        with self._lock:  # reads run on several threads (a prefill stages hundreds of experts at once)
            self.reads += 1
            self.bytes_read += len(buf)
        return buf, sh.base + lo - a0

    def _count(self, nbytes: int) -> None:
        with self._lock:
            self.reads += 1
            self.bytes_read += nbytes

    def repack_summary(self) -> dict | None:
        """What the repack serves (None when none was asked for): layers loaded, layers refused and why, reads and bytes served from it."""
        return None if self.repack is None else self.repack.summary()

    def read(self, layer: int, expert: int) -> ExpertTensors:
        g = self.geometry(layer)
        if not 0 <= expert < self._experts[layer]:
            raise IndexError(
                f"layer {layer}: expert {expert} out of range [0, {self._experts[layer]})"
            )
        if self.repack is not None:
            got = self.repack.read(layer, expert)
            if got is not None:
                return got
        pre = f"layers.{layer}.ffn.experts.{expert}."
        sh = self._shard(pre + "w1.trellis")
        ents = {t: sh.header[pre + t] for t in _NEEDED}
        spans = [e["data_offsets"] for e in ents.values()]
        lo, hi = min(s[0] for s in spans), max(s[1] for s in spans)
        tensors: dict[str, np.ndarray] = {}
        if (
            hi - lo <= sum(s[1] - s[0] for s in spans) + 64
        ):  # one range (the 12 tensors minus the 4-byte mul1 flags in between)
            buf, off = self._pread(sh, lo, hi)
            for t, e in ents.items():
                o0, o1 = e["data_offsets"]
                dt = _DT[e["dtype"]]
                n = (o1 - o0) // np.dtype(dt).itemsize
                tensors[t] = np.frombuffer(buf, dt, n, off + o0 - lo).reshape(
                    e["shape"]
                )
        else:  # a differently packed checkpoint: one read per tensor
            for t, e in ents.items():
                o0, o1 = e["data_offsets"]
                buf, off = self._pread(sh, o0, o1)
                dt = _DT[e["dtype"]]
                tensors[t] = np.frombuffer(
                    buf, dt, (o1 - o0) // np.dtype(dt).itemsize, off
                ).reshape(e["shape"])
        t0, t1 = self.rank * g.hpt, (self.rank + 1) * g.hpt
        k0, k1 = self.rank * g.kpt, (self.rank + 1) * g.kpt
        r16 = slice(t0 * 16, t1 * 16)
        out = ExpertTensors(
            gate=np.ascontiguousarray(tensors["w1.trellis"][:, t0:t1, :]),
            up=np.ascontiguousarray(tensors["w3.trellis"][:, t0:t1, :]),
            down=np.ascontiguousarray(tensors["w2.trellis"][k0:k1]),
            gu_suh=np.stack([tensors["w1.suh"], tensors["w3.suh"]]),
            gu_svh=np.concatenate([tensors["w1.svh"][r16], tensors["w3.svh"][r16]]),
            dn_suh=np.ascontiguousarray(tensors["w2.suh"][k0 * 16 : k1 * 16]),
            dn_svh=np.array(tensors["w2.svh"]),
        )
        for name, want in (
            ("gate", (g.in_tiles, g.hpt, g.packed)),
            ("down", (g.kpt, g.dn_tiles, g.packed)),
            ("gu_suh", (2, g.hidden)),
            ("gu_svh", (2 * g.rank_inter,)),
            ("dn_suh", (g.rank_inter,)),
            ("dn_svh", (g.hidden,)),
        ):
            if getattr(out, name).shape != want:
                raise ValueError(
                    f"layer {layer} expert {expert}: {name} has shape {getattr(out, name).shape}, expected {want}"
                )
        return out

    def close(self) -> None:
        if self.repack is not None:
            self.repack.close()
        with self._lock:
            for sh in self._shards.values():
                if sh.fd is not None:
                    os.close(sh.fd)
                    sh.fd = None
            self._shards.clear()

    def __enter__(self) -> ExpertSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
