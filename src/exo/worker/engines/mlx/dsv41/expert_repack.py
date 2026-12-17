"""Per-rank repack of the routed experts of the DeepSeek-V4.1 EXL3 checkpoint (stream engine step R4).

WHY. The checkpoint stores an expert's twelve tensors as ONE contiguous range (12.7 MiB in a 3-bit layer), but a tensor-parallel rank needs only its half of the
intermediate width, and for the gate/up trellis that half is a column range inside every 12 KiB row (6 KiB pieces at a 12 KiB stride), so no cheaper read exists than the
whole range: every pool miss reads 12.7 MiB and throws half away. Measured on a Studio (F_NOCACHE random reads over the checkpoint): 2.26 ms per miss, and the SSD tops out at
7.1 GB/s however the read is cut up (more threads, stripes, smaller or bigger requests do not help), so reading FEWER BYTES is the only way to read faster. The repack
writes, per layer and rank, one record per expert holding exactly the bytes of a pool slot: a miss becomes ONE aligned pread of ~6.3 MiB that needs no cut and no copy.

FORMAT (little endian; dtypes and shapes exactly those of ``ExpertTensors``)
  <dir>/manifest.json
  <dir>/layer<LL>.rank<r>of<w>.bin     n_experts records of ``stride`` bytes; expert e starts at e * stride; no header (the manifest carries the geometry)
Record = gate | up | down | gu_suh | gu_svh | dn_suh | dn_svh. Every field starts on a 64-byte boundary; the record is padded with zeros to a multiple of 16 KiB.

SAFETY. The files are DERIVED data: the original checkpoint is never touched and stays the source of truth. The manifest pins what the files were cut from (world, rank, the
split convention, the checkpoint's index hash and the size and mtime of every shard that holds experts) and a sha256 of every layer file. ``RepackReader`` refuses
anything that does not match (a layer at a time: a partial repack serves the layers it has and the rest keep reading the checkpoint) and the engine falls back to the original reads.
The build verifies every record it wrote against a fresh read of the checkpoint, from disk, before it records the layer.

  python -m exo.worker.engines.mlx.dsv41.expert_repack build  --model-dir D --out O --rank R --world W [--layers 10-17,20] [--workers 4] [--min-free-gib 15]
  python -m exo.worker.engines.mlx.dsv41.expert_repack verify --model-dir D --out O [--layers ...] [--sha-only]
  python -m exo.worker.engines.mlx.dsv41.expert_repack status --model-dir D --out O --rank R --world W
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .expert_source import _KEY, ExpertSource, ExpertTensors

if TYPE_CHECKING:
    from .expert_source import ExpertGeometry

__all__ = [
    "RepackAbortError",
    "RepackError",
    "RepackReader",
    "build",
    "layout_for",
    "verify",
]

FORMAT = "dsv41-expert-repack-v1"
#: the rank cut: gate/up on the out-tiles of the intermediate axis, down on the matching hidden tiles, gu_suh / dn_svh whole (``mlx_lm.models.exl3.loader._slice_intermediate``)
SPLIT = "intermediate-halves-v1"
ALIGN = 16384
_FIELD_ALIGN = 64
_F_NOCACHE = 48
_F_FULLFSYNC = 51
MANIFEST = "manifest.json"


class RepackError(Exception):
    """A repack that cannot be built or does not match what it was built from."""


class RepackAbortError(RepackError):
    """The build stopped on purpose (free-space floor); the layers finished so far are valid and recorded."""


# ------------------------------------------------------------------------------------------------------------------------------------- layout
@dataclass(frozen=True)
class Field:
    name: str
    dtype: str  # numpy dtype string, e.g. "<i2"
    shape: tuple[int, ...]
    offset: int
    nbytes: int


@dataclass(frozen=True)
class Layout:
    fields: tuple[Field, ...]
    stride: int  # bytes per record, a multiple of ALIGN
    payload: int  # bytes up to the end of the last field


def layout_for(g: ExpertGeometry) -> Layout:
    """Where each field of one expert's rank cut sits inside its record."""
    i16, f16 = np.dtype(np.int16), np.dtype(np.float16)
    specs = (
        ("gate", i16, (g.in_tiles, g.hpt, g.packed)),
        ("up", i16, (g.in_tiles, g.hpt, g.packed)),
        ("down", i16, (g.kpt, g.dn_tiles, g.packed)),
        ("gu_suh", f16, (2, g.hidden)),
        ("gu_svh", f16, (2 * g.rank_inter,)),
        ("dn_suh", f16, (g.rank_inter,)),
        ("dn_svh", f16, (g.hidden,)),
    )
    fields, off = [], 0
    for name, dt, shape in specs:
        off = -(-off // _FIELD_ALIGN) * _FIELD_ALIGN
        nbytes = int(np.prod(shape)) * dt.itemsize
        fields.append(Field(name, dt.str, shape, off, nbytes))
        off += nbytes
    return Layout(tuple(fields), -(-off // ALIGN) * ALIGN, off)


def pack_record(buf: np.ndarray, t: ExpertTensors, lay: Layout) -> None:
    """``t`` into the zeroed byte buffer ``buf`` (``lay.stride`` bytes)."""
    buf[:] = 0  # the padding is deterministic, so a rebuild writes the same bytes
    for f in lay.fields:
        a = getattr(t, f.name)
        if a.shape != f.shape or a.dtype != np.dtype(f.dtype):
            raise RepackError(
                f"{f.name}: got {a.dtype}{a.shape}, the layout wants {f.dtype}{f.shape}"
            )
        buf[f.offset : f.offset + f.nbytes] = (
            np.ascontiguousarray(a).view(np.uint8).reshape(-1)
        )


def unpack_record(buf: bytes | np.ndarray, base: int, lay: Layout) -> ExpertTensors:
    """Read-only numpy views of the fields of the record at ``base`` inside ``buf`` (no copy)."""
    kw = {
        f.name: np.frombuffer(
            buf, np.dtype(f.dtype), int(np.prod(f.shape)), base + f.offset
        ).reshape(f.shape)
        for f in lay.fields
    }
    return ExpertTensors(**kw)


def _geometry_dict(g: ExpertGeometry) -> dict[str, int]:
    return {
        "in_tiles": g.in_tiles,
        "gu_tiles": g.gu_tiles,
        "hid_tiles": g.hid_tiles,
        "dn_tiles": g.dn_tiles,
        "packed": g.packed,
    }


def layer_file(layer: int, rank: int, world: int) -> str:
    return f"layer{layer:02d}.rank{rank}of{world}.bin"


# ----------------------------------------------------------------------------------------------------------------------------- source binding
def source_binding(src: ExpertSource) -> dict:
    """What the repack is cut from: the checkpoint's index hash and the size + mtime of every shard that holds routed experts."""
    index = Path(src.model_dir) / "model.safetensors.index.json"
    shards = sorted({fn for name, fn in src._index.items() if _KEY.match(name)})
    out = {}
    for fn in shards:
        st = os.stat(Path(src.model_dir) / fn)
        out[fn] = [st.st_size, st.st_mtime_ns]
    return {
        "index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
        "shards": out,
    }


def _open_fd(path: str, nocache: bool, flags: int = os.O_RDONLY) -> int:
    fd = os.open(path, flags)
    if nocache:
        with contextlib.suppress(OSError):  # not macOS: plain I/O
            fcntl.fcntl(fd, getattr(fcntl, "F_NOCACHE", _F_NOCACHE), 1)
    return fd


def _read_manifest(directory: str | Path) -> dict | None:
    p = Path(directory) / MANIFEST
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _write_manifest(directory: Path, manifest: dict) -> None:
    tmp = directory / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    os.replace(tmp, directory / MANIFEST)


# ------------------------------------------------------------------------------------------------------------------------------------ reader
@dataclass
class _LayerFile:
    path: str
    n_experts: int
    stride: int
    layout: Layout
    fd: int | None = None


class RepackReader:
    """Serves experts from a repack directory for the layers whose files match the checkpoint; ``read`` returns None for any other layer.

    ``status`` says what was loaded and what was refused and why; nothing refused is ever used. With ``strict`` a mismatch raises ``RepackError`` instead of being skipped.
    """

    def __init__(
        self,
        directory: str,
        source: ExpertSource,
        *,
        nocache: bool = True,
        strict: bool = False,
        count: Callable[[int], None] | None = None,
    ) -> None:
        self.directory = os.path.expanduser(directory)
        self.nocache = nocache
        self._count = count
        self._lock = threading.Lock()
        self._layers: dict[int, _LayerFile] = {}
        self.reads = 0
        self.bytes_read = 0
        self.status: dict = {
            "dir": self.directory,
            "layers": [],
            "refused": {},
            "problem": None,
        }
        try:
            self._load(source)
        except RepackError as e:
            self.status["problem"] = str(e)
            if strict:
                raise
        if strict and self.status["refused"]:
            raise RepackError(f"{self.directory}: {self.status['refused']}")

    def _load(self, src: ExpertSource) -> None:
        m = _read_manifest(self.directory)
        if m is None:
            raise RepackError(f"{self.directory}: no {MANIFEST}")
        if m.get("format") != FORMAT or m.get("split") != SPLIT:
            raise RepackError(
                f"{self.directory}: format {m.get('format')!r} / split {m.get('split')!r}, this reader wants {FORMAT!r} / {SPLIT!r}"
            )
        if (m.get("world"), m.get("rank")) != (src.world, src.rank):
            raise RepackError(
                f"{self.directory}: built for rank {m.get('rank')} of {m.get('world')}, this process is rank {src.rank} of {src.world}"
            )
        have, want = m.get("source"), source_binding(src)
        if have != want:
            raise RepackError(
                f"{self.directory}: not cut from this checkpoint (index hash, shard sizes or mtimes differ)"
            )
        for key, ent in sorted(m.get("layers", {}).items(), key=lambda kv: int(kv[0])):
            layer = int(key)
            try:
                if layer not in src.layers:
                    raise RepackError(
                        "the checkpoint has no routed experts in this layer"
                    )
                g = src.geometry(layer)
                if ent["geometry"] != _geometry_dict(g) or ent[
                    "n_experts"
                ] != src.n_experts(layer):
                    raise RepackError(
                        "geometry or expert count differs from the checkpoint"
                    )
                lay = layout_for(g)
                if ent["stride"] != lay.stride:
                    raise RepackError(f"record stride {ent['stride']} != {lay.stride}")
                path = os.path.join(self.directory, ent["file"])
                size = os.path.getsize(path)
                if size != ent["n_experts"] * lay.stride:
                    raise RepackError(
                        f"file is {size} bytes, expected {ent['n_experts'] * lay.stride}"
                    )
            except (RepackError, OSError, KeyError) as e:
                self.status["refused"][layer] = str(e)
                continue
            self._layers[layer] = _LayerFile(path, ent["n_experts"], lay.stride, lay)
            self.status["layers"].append(layer)

    @property
    def layers(self) -> list[int]:
        return sorted(self._layers)

    def has(self, layer: int) -> bool:
        return layer in self._layers

    def read(self, layer: int, expert: int) -> ExpertTensors | None:
        lf = self._layers.get(layer)
        if lf is None:
            return None
        if not 0 <= expert < lf.n_experts:
            raise IndexError(
                f"layer {layer}: expert {expert} out of range [0, {lf.n_experts})"
            )
        fd = lf.fd
        if fd is None:
            with self._lock:
                if lf.fd is None:
                    lf.fd = _open_fd(lf.path, self.nocache)
                fd = lf.fd
        off = expert * lf.stride
        buf = os.pread(fd, lf.stride, off)
        if len(buf) != lf.stride:
            raise OSError(
                f"short read from {lf.path}: wanted {lf.stride} bytes at {off}, got {len(buf)}"
            )
        with self._lock:
            self.reads += 1
            self.bytes_read += len(buf)
        if self._count is not None:
            self._count(len(buf))
        return unpack_record(buf, 0, lf.layout)

    def summary(self) -> dict:
        return {
            "dir": self.directory,
            "layers": len(self._layers),
            "refused": dict(self.status["refused"]),
            "problem": self.status["problem"],
            "reads": self.reads,
            "bytes_read": self.bytes_read,
        }

    def close(self) -> None:
        with self._lock:
            for lf in self._layers.values():
                if lf.fd is not None:
                    os.close(lf.fd)
                    lf.fd = None


# ------------------------------------------------------------------------------------------------------------------------------------ builder
def parse_layers(spec: str | list[int] | None, available: Iterable[int]) -> list[int]:
    """``"10-17,20"`` or a list of ids -> the sorted layer ids; None or "" -> every layer in ``available`` (those that have routed experts)."""
    have = sorted(available)
    if isinstance(spec, list):
        bad = sorted(set(spec) - set(have))
        if bad:
            raise ValueError(f"layers {bad} have no routed experts in this checkpoint")
        return sorted(set(spec))
    if not spec:
        return have
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            raise ValueError(f"bad layer list {spec!r}")
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        out.update(range(lo, hi + 1))
    bad = sorted(out - set(have))
    if bad:
        raise ValueError(f"layers {bad} have no routed experts in this checkpoint")
    return sorted(out)


def _fullsync(fd: int) -> None:
    try:
        fcntl.fcntl(fd, getattr(fcntl, "F_FULLFSYNC", _F_FULLFSYNC))
    except OSError:
        os.fsync(fd)


def _same(a: ExpertTensors, b: ExpertTensors) -> str | None:
    for name in ("gate", "up", "down", "gu_suh", "gu_svh", "dn_suh", "dn_svh"):
        x, y = getattr(a, name), getattr(b, name)
        if x.shape != y.shape or x.dtype != y.dtype or not np.array_equal(x, y):
            return name
    return None


def _check_layer(
    src: ExpertSource,
    path: str,
    layer: int,
    lay: Layout,
    n: int,
    *,
    workers: int,
    nocache: bool,
    compare: bool,
) -> str:
    """Read the finished layer file back from disk; return its sha256. With ``compare`` every record must equal a fresh read of the checkpoint."""
    fd = _open_fd(path, nocache)
    try:

        def one(e: int) -> bytes:
            raw = os.pread(fd, lay.stride, e * lay.stride)
            if len(raw) != lay.stride:
                raise RepackError(f"{path}: short read at expert {e}")
            if compare:
                bad = _same(unpack_record(raw, 0, lay), src.read(layer, e))
                if bad is not None:
                    raise RepackError(
                        f"{path}: expert {e} field {bad} differs from the checkpoint"
                    )
            return raw

        h = hashlib.sha256()
        with ThreadPoolExecutor(max(1, workers)) as ex:
            for raw in ex.map(
                one, range(n)
            ):  # in order: the hash is over the file as written
                h.update(raw)
        return h.hexdigest()
    finally:
        os.close(fd)


def build(
    model_dir: str,
    out_dir: str,
    *,
    rank: int,
    world: int,
    layers: str | list[int] | None = None,
    workers: int = 4,
    min_free_gib: float = 15.0,
    verify_after: bool = True,
    force: bool = False,
    nocache: bool = True,
    log: Callable[[str], None] = print,
) -> dict:
    """Repack ``layers`` (default: all) of ``model_dir`` for ``rank`` of ``world`` into ``out_dir``; resumable (a layer already recorded with its file intact is kept)."""
    out = Path(os.path.expanduser(out_dir))
    out.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(out / ".lock", os.O_CREAT | os.O_RDWR)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        os.close(lock_fd)
        raise RepackError(f"another build is running in {out}") from e
    try:
        with ExpertSource(model_dir, rank=rank, world=world, nocache=nocache) as src:
            todo = parse_layers(layers, src.layers)
            binding = source_binding(src)
            m = _read_manifest(out)
            fresh = {
                "format": FORMAT,
                "split": SPLIT,
                "world": world,
                "rank": rank,
                "source": binding,
                "layers": {},
            }
            if m is not None and (
                m.get("format"),
                m.get("split"),
                m.get("world"),
                m.get("rank"),
                m.get("source"),
            ) != (FORMAT, SPLIT, world, rank, binding):
                if not force:
                    raise RepackError(
                        f"{out} holds a repack of something else (other rank, world, split or checkpoint); use --force to replace it"
                    )
                for ent in m.get("layers", {}).values():
                    (out / ent["file"]).unlink(missing_ok=True)
                m = None
            manifest = m or fresh
            built, kept, t_all = [], [], time.perf_counter()
            for layer in todo:
                g = src.geometry(layer)
                lay = layout_for(g)
                n = src.n_experts(layer)
                name = layer_file(layer, rank, world)
                path = out / name
                size = n * lay.stride
                ent = manifest["layers"].get(str(layer))
                if (
                    ent is not None
                    and not force
                    and path.exists()
                    and path.stat().st_size == size
                    and ent.get("stride") == lay.stride
                    and ent.get("geometry") == _geometry_dict(g)
                ):
                    kept.append(layer)
                    log(f"layer {layer:2d}: kept (already built)")
                    continue
                free = shutil.disk_usage(out).free
                if free - size < min_free_gib * 2**30:
                    raise RepackAbortError(
                        f"layer {layer} needs {size / 2**30:.2f} GiB and only {free / 2**30:.1f} GiB are free (floor {min_free_gib} GiB); "
                        f"{len(built)} layer(s) built so far are valid"
                    )
                t0 = time.perf_counter()
                tmp = out / (name + ".tmp")
                fd = _open_fd(str(tmp), nocache, os.O_RDWR | os.O_CREAT | os.O_TRUNC)
                try:
                    os.ftruncate(fd, size)

                    def one(
                        e: int, fd: int = fd, layer: int = layer, lay: Layout = lay
                    ) -> None:
                        buf = np.zeros(lay.stride, np.uint8)
                        pack_record(buf, src.read(layer, e), lay)
                        if os.pwrite(fd, buf, e * lay.stride) != lay.stride:
                            raise RepackError(
                                f"short write at expert {e} of layer {layer}"
                            )

                    with ThreadPoolExecutor(max(1, workers)) as ex:
                        list(ex.map(one, range(n)))
                    _fullsync(fd)
                finally:
                    os.close(fd)
                os.replace(tmp, path)
                t1 = time.perf_counter()
                sha = _check_layer(
                    src,
                    str(path),
                    layer,
                    lay,
                    n,
                    workers=workers,
                    nocache=nocache,
                    compare=verify_after,
                )
                t2 = time.perf_counter()
                manifest["layers"][str(layer)] = {
                    "file": name,
                    "n_experts": n,
                    "stride": lay.stride,
                    "bytes": size,
                    "sha256": sha,
                    "geometry": _geometry_dict(g),
                    "verified_against_checkpoint": bool(verify_after),
                    "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                }
                _write_manifest(out, manifest)
                built.append(layer)
                log(
                    f"layer {layer:2d}: {n} x {lay.stride / 2**20:.2f} MiB = {size / 2**30:.2f} GiB written in {t1 - t0:.1f}s, "
                    f"{'compared with the checkpoint and ' if verify_after else ''}hashed in {t2 - t1:.1f}s"
                )
            manifest["source"] = binding
            _write_manifest(out, manifest)
            return {
                "built": built,
                "kept": kept,
                "seconds": time.perf_counter() - t_all,
                "bytes": sum(e["bytes"] for e in manifest["layers"].values()),
            }
    finally:
        os.close(lock_fd)


def verify(
    model_dir: str,
    out_dir: str,
    *,
    layers: str | list[int] | None = None,
    workers: int = 4,
    sha_only: bool = False,
    nocache: bool = True,
    log: Callable[[str], None] = print,
) -> list[str]:
    """Re-read the layer files from disk: sha256 against the manifest and (unless ``sha_only``) every record against the checkpoint. Returns the problems found."""
    m = _read_manifest(out_dir)
    if m is None:
        return [f"{out_dir}: no {MANIFEST}"]
    problems: list[str] = []
    with ExpertSource(
        model_dir, rank=m["rank"], world=m["world"], nocache=nocache
    ) as src:
        if m["source"] != source_binding(src):
            problems.append(
                "the manifest was not cut from this checkpoint (index hash, shard sizes or mtimes differ)"
            )
        want = parse_layers(layers, [int(k) for k in m["layers"]])
        for layer in want:
            ent = m["layers"][str(layer)]
            lay = layout_for(src.geometry(layer))
            path = str(Path(out_dir).expanduser() / ent["file"])
            try:
                sha = _check_layer(
                    src,
                    path,
                    layer,
                    lay,
                    ent["n_experts"],
                    workers=workers,
                    nocache=nocache,
                    compare=not sha_only,
                )
            except (RepackError, OSError) as e:
                problems.append(f"layer {layer}: {e}")
                log(f"layer {layer:2d}: FAILED {e}")
                continue
            if sha != ent["sha256"]:
                problems.append(
                    f"layer {layer}: sha256 {sha[:12]} != manifest {ent['sha256'][:12]}"
                )
                log(f"layer {layer:2d}: FAILED sha256 differs")
            else:
                log(f"layer {layer:2d}: ok")
    return problems


# --------------------------------------------------------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "verify", "status"):
        p = sub.add_parser(name)
        p.add_argument("--model-dir", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--layers", default=None, help="e.g. 10-17,20 (default: all)")
        p.add_argument("--workers", type=int, default=4)
        if name != "verify":
            p.add_argument("--rank", type=int, required=True)
            p.add_argument("--world", type=int, required=True)
        if name == "build":
            p.add_argument("--min-free-gib", type=float, default=15.0)
            p.add_argument("--force", action="store_true")
            p.add_argument(
                "--no-compare",
                action="store_true",
                help="hash only; skip the record-by-record comparison with the checkpoint",
            )
        if name == "verify":
            p.add_argument("--sha-only", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        try:
            r = build(
                a.model_dir,
                a.out,
                rank=a.rank,
                world=a.world,
                layers=a.layers,
                workers=a.workers,
                min_free_gib=a.min_free_gib,
                verify_after=not a.no_compare,
                force=a.force,
            )
        except RepackAbortError as e:
            print(f"STOPPED: {e}", file=sys.stderr)
            return 3
        except RepackError as e:
            print(f"FAILED: {e}", file=sys.stderr)
            return 2
        print(
            f"built {len(r['built'])} layer(s), kept {len(r['kept'])}, {r['bytes'] / 2**30:.1f} GiB in the manifest, {r['seconds']:.0f}s"
        )
        return 0
    if a.cmd == "verify":
        bad = verify(
            a.model_dir, a.out, layers=a.layers, workers=a.workers, sha_only=a.sha_only
        )
        for b in bad:
            print(f"PROBLEM: {b}", file=sys.stderr)
        print("verify: ok" if not bad else f"verify: {len(bad)} problem(s)")
        return 0 if not bad else 1
    with ExpertSource(a.model_dir, rank=a.rank, world=a.world) as src:
        rd = RepackReader(a.out, src)
        print(json.dumps(rd.summary(), indent=1))
        free = shutil.disk_usage(
            os.path.expanduser(a.out)
            if os.path.isdir(os.path.expanduser(a.out))
            else os.path.dirname(os.path.expanduser(a.out)) or "."
        ).free
        print(f"free space: {free / 2**30:.1f} GiB")
        return 0 if rd.status["problem"] is None and not rd.status["refused"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
