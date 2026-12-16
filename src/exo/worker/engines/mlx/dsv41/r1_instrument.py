"""R1 instrumentation for the DSv4.1 runner: router trace + refusal-edit hook.

Both parts are OFF unless their environment variable was set at launch, and
nothing here is imported by the model code. While the flag files are absent the
wrapped modules return exactly what the originals return.

``EXO_ROUTER_TRACE=1``
    Wrap every ``deepseek_v41.moe.Gate`` (instance class swap, no new
    parameters). While ``<dir>/ENABLE`` exists, each call appends one record to
    ``<dir>/trace_rank<R>.bin``. The ids are read back with ``np.asarray``,
    which evaluates the lazy graph on THIS rank, so a trace pass is slower than
    production by design; both TP ranks must therefore trace together (the
    driver flips ENABLE on both Studios between requests).
``EXO_ROUTER_TRACE_DIR=<dir>``
    Default ``~/exo-r1-traces`` (flag files and output live there).
``EXO_UNCENSOR_HOOK=<npz>``
    ``npz`` holds ``Q`` float32 [dim, 2] (orthonormal columns) and ``scales``
    [n_layers, 2]. For layers with ``scales[l, 0] != 0`` the output of
    ``attn.wo_b`` is replaced by ``y - s Q (Q^T y)``; likewise
    ``ffn.shared_experts.w2`` with ``scales[l, 1]``. Both modules produce
    per-rank PARTIAL sums under TP and the projection is linear, so applying it
    before the all-reduce is exact. Active only while ``<dir>/HOOK`` exists
    (or when ``EXO_UNCENSOR_HOOK_ALWAYS=1``).

Record layout (little endian), one per Gate call::

    header, 24 bytes: magic b"RTR1", kind u8 (1 main layer, 2 draft gate),
                      layer u8, pad u16, ntok u32, topk u16, pad u16, seq u64
    payload:          ntok * topk uint16 expert ids, row-major

A forward pass visits layers 0..n_main-1 in order; the stream is flushed after
the last main layer, so a file size read between requests falls on a pass
boundary.
"""
from __future__ import annotations

import json
import os
import struct
import threading
import time
from typing import Any

MAGIC = b"RTR1"
HEADER = struct.Struct("<4sBBHIHHQ")  # 24 bytes
KIND_MAIN = 1
KIND_DRAFT = 2

#: seconds between existence checks of a flag file (tests set 0.0)
_FLAG_EVERY = 0.25


def _log():
    try:
        from exo.worker.runner.bootstrap import logger  # same logger the builder uses

        return logger
    except Exception:  # pragma: no cover - import-light fallback for unit tests
        import logging

        return logging.getLogger("exo.dsv41.r1")


class _Flag:
    """Cheap, throttled ``os.path.exists`` on a flag file."""

    __slots__ = ("path", "_t", "_on")

    def __init__(self, path: str) -> None:
        self.path = path
        self._t = -1e9
        self._on = False

    def __call__(self) -> bool:
        now = time.monotonic()
        if now - self._t >= _FLAG_EVERY:
            self._t = now
            self._on = os.path.exists(self.path)
        return self._on


class Recorder:
    def __init__(self, out_dir: str, rank: int, n_main: int) -> None:
        import numpy as np

        self._np = np
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, f"trace_rank{rank}.bin")
        self._f = open(self.path, "ab", buffering=1 << 20)
        self._lock = threading.Lock()
        self.flag = _Flag(os.path.join(out_dir, "ENABLE"))
        self.n_main = n_main
        self.seq = 0
        self.dead = False

    def write(self, kind: int, layer: int, indices: Any) -> None:
        np = self._np
        a = np.asarray(indices)  # evaluates the lazy graph on this rank
        if a.ndim == 1:
            a = a[None, :]
        a = a.reshape(-1, a.shape[-1]).astype("<u2", copy=False)
        ntok, topk = a.shape
        with self._lock:
            self._f.write(HEADER.pack(MAGIC, kind, layer, 0, ntok, topk, 0, self.seq))
            self._f.write(a.tobytes())
            self.seq += 1
            if kind != KIND_MAIN or layer == self.n_main - 1:
                self._f.flush()


def _traced_class(base: type, rec: Recorder) -> type:
    def __call__(self, *a: Any, **k: Any):
        out = base.__call__(self, *a, **k)
        if not rec.dead and rec.flag():
            try:
                rec.write(self._r1_kind, self._r1_layer, out[1])
            except Exception as e:  # never break the forward for a trace
                rec.dead = True
                _log().warning(f"[R1] router trace disabled after error: {e!r}")
        return out

    return type("R1Traced" + base.__name__, (base,), {"__call__": __call__})


def install_trace(model: Any, group: Any, out_dir: str) -> int:
    from mlx_lm.models.deepseek_v41.moe import Gate

    rank = 0 if group is None else int(group.rank())
    layers = list(getattr(model, "layers", []))
    rec = Recorder(out_dir, rank, n_main=len(layers))
    n = 0
    seen: set[int] = set()
    for blk in layers:
        gate = blk.ffn.gate
        if getattr(gate, "_r1_kind", None) is not None:
            continue  # already wrapped (engine rebuilt in this process)
        gate._r1_kind, gate._r1_layer = KIND_MAIN, int(blk.layer_id)
        gate.__class__ = _traced_class(type(gate), rec)
        seen.add(id(gate))
        n += 1
    draft = 0
    if hasattr(model, "named_modules"):
        for _name, m in model.named_modules():
            if isinstance(m, Gate) and id(m) not in seen and getattr(m, "_r1_kind", None) is None:
                m._r1_kind, m._r1_layer = KIND_DRAFT, draft
                m.__class__ = _traced_class(type(m), rec)
                draft += 1
                n += 1
    meta = {
        "format": "RTR1",
        "rank": rank,
        "world": 1 if group is None else int(group.size()),
        "pid": os.getpid(),
        "n_main_layers": len(layers),
        "draft_gates": draft,
        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(os.path.join(out_dir, f"trace_meta_rank{rank}.json"), "w") as f:
        json.dump(meta, f)
    return n


def _hook_class(base: type, post: Any, flag: Any, count: Any = None) -> type:
    def __call__(self, *a: Any, **k: Any):
        y = base.__call__(self, *a, **k)
        if not flag():
            return y
        if count is not None:
            count()
        return post(y)

    return type(base.__name__ + "R1Hook", (base,), {"__call__": __call__})


def _make_counter(out_dir: str, rank: int):
    """Counts applied hook calls and keeps <dir>/hook_calls_rank<R>.txt current (first call, then every 500th), so a smoke test
    can PROVE the projection ran (a hook that silently never runs would otherwise read as 'free')."""
    state = [0]
    path = os.path.join(out_dir, f"hook_calls_rank{rank}.txt")

    def count() -> None:
        state[0] += 1
        if state[0] == 1 or state[0] % 500 == 0:
            try:
                with open(path, "w") as f:
                    f.write(f"{state[0]} {time.time():.0f}\n")
            except OSError:
                pass

    return count


def install_hook(model: Any, npz_path: str, out_dir: str, rank: int = 0) -> int:
    import mlx.core as mx
    import numpy as np

    os.makedirs(out_dir, exist_ok=True)
    count = _make_counter(out_dir, rank)
    z = np.load(npz_path)
    Q = np.asarray(z["Q"], dtype=np.float32)  # [dim, 2]
    S = np.asarray(z["scales"], dtype=np.float32)  # [n_layers, 2]
    if Q.ndim != 2 or Q.shape[1] != 2 or S.ndim != 2 or S.shape[1] != 2:
        raise ValueError(f"unexpected edit shapes Q{Q.shape} scales{S.shape}")
    always = os.environ.get("EXO_UNCENSOR_HOOK_ALWAYS", "0") == "1"
    flag = (lambda: True) if always else _Flag(os.path.join(out_dir, "HOOK"))
    qt = mx.array(np.ascontiguousarray(Q.T))  # [2, dim]
    n = 0

    def make_post(qs: Any):
        def post(y: Any):
            yf = y.astype(mx.float32)
            return (yf - (yf @ qs) @ qt).astype(y.dtype)

        return post

    for blk in getattr(model, "layers", []):
        l = int(blk.layer_id)
        if l >= S.shape[0]:
            continue
        for col, getter in ((0, lambda b: b.attn.wo_b), (1, lambda b: b.ffn.shared_experts.w2)):
            s = float(S[l, col])
            if s == 0.0:
                continue
            mod = getter(blk)
            if getattr(mod, "_r1_hooked", False):
                continue
            mod._r1_hooked = True
            qs = mx.array(np.ascontiguousarray(s * Q))  # [dim, 2], strength folded in
            mod.__class__ = _hook_class(type(mod), make_post(qs), flag, count)
            n += 1
    return n


def install(model: Any, group: Any) -> dict[str, int]:
    """Called once per runner process from ``Dsv41Builder.build``. No-op unless
    an R1 environment variable is set."""
    out: dict[str, int] = {}
    trace_on = os.environ.get("EXO_ROUTER_TRACE", "0") == "1"
    hook_path = os.environ.get("EXO_UNCENSOR_HOOK", "")
    if not trace_on and not hook_path:
        return out
    out_dir = os.environ.get("EXO_ROUTER_TRACE_DIR") or os.path.expanduser("~/exo-r1-traces")
    if trace_on:
        out["gates_wrapped"] = install_trace(model, group, out_dir)
    if hook_path:
        rank = 0 if group is None else int(group.rank())
        out["hook_sites"] = install_hook(model, hook_path, out_dir, rank)
    _log().info(f"[R1] instrumentation installed: {out} (dir {out_dir})")
    return out
