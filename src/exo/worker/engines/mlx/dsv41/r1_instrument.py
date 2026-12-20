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

``EXO_TAP=1`` (hidden-state tap, for the expert-prefetch predictor study)
    While ``<dir>/TAP`` exists, every MAIN block records, for a sample of the
    rows of each forward pass, what its FFN stage sees: the collapsed gate input
    ``h`` (before ``ffn_norm``), the 4-stream hyper-connection state ``x`` after
    attention (only for ``EXO_TAP_X_LAYERS``, default every 4th layer starting at
    1, ``all`` for every layer), the two collapse-weight vectors ``attn_pre`` and
    ``ffn_pre`` and the layer's routed expert ids. Decode passes (<= 8 rows)
    record every row; prefill chunks record every ``stride``-th row, ``stride``
    being the integer in the TAP file (default ``EXO_TAP_STRIDE``, 16). Both TP
    ranks evaluate the sampled arrays (symmetric, like the trace); only ONE
    process writes ``<dir>/tap_rank<R>.bin``: the one whose hostname contains
    ``EXO_TAP_HOST`` (case-insensitive; use this, because which Studio is rank 0
    changes from one launch to the next) or, without it, the ranks named in
    ``EXO_TAP_RANKS`` (default ``1``). The block's ``_fused_call`` is re-implemented line
    for line with the recording inserted; the install REFUSES (and logs) unless
    the installed ``Block._fused_call`` has exactly the source this copy was
    made from, so a changed model file can never be silently mis-recorded.

Tap record (little endian), one per block call::

    header, 32 bytes: magic b"TAP1", kind u8 (1 decode, 2 prefill), layer u8,
                      flags u8 (bit0: x present), dtype u8 (1 bf16, 2 fp16,
                      3 fp32), nrows u32, dim u16, hc u8, topk u8, pass_id u64,
                      seq u64
    payload:          rows u32[nrows] (position inside the pass), idx
                      u16[nrows, topk], attn_pre f32[nrows, hc], ffn_pre
                      f32[nrows, hc], h <dtype>[nrows, dim], x <dtype>[nrows,
                      hc, dim] (if flags & 1); bf16/fp16 are stored as their
                      16 raw bits (u16)
"""
from __future__ import annotations

import hashlib
import inspect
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

TAP_MAGIC = b"TAP1"
TAP_HEADER = struct.Struct("<4sBBBBIHBBQQ")  # 32 bytes
TAP_DECODE, TAP_PREFILL = 1, 2
TAP_DECODE_MAX_ROWS = 8  # a pass with more rows than this is a prefill chunk (same rule as r1_sim)
_TAP_DTYPES = {"bfloat16": 1, "float16": 2, "float32": 3}
#: sha256 of the whitespace-normalised source of mlx_lm.models.deepseek_v41.model.Block._fused_call that ``_tapped_block_class`` re-implements
_FUSED_CALL_SHA = "077786db35ac8eeabb0f592f95084944dfeed50554047758a6d14bf901ec5557"

#: seconds between existence checks of a flag file (tests set 0.0)
_FLAG_EVERY = 0.25

#: Whether the last ``install_hook`` runs the projection through the single-dispatch kernel (EXO_UNCENSOR_HOOK_KERNEL, validated at install); ``install`` reports it as ``hook_kernel``.
_KERNEL_STATE: dict[str, bool] = {"on": False}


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
    dim = int(Q.shape[0])
    # EXO_UNCENSOR_HOOK_KERNEL=1 (default OFF): the projection of every site as ONE Metal dispatch (dsv41/hook_proj.py) instead of five MLX ops. Validated against the reference chain on this very geometry
    # when the hook is installed; on any failure the reference chain stays in use (and says why in the log), so the flag can never take the lane down or change what the hook does beyond fp32 rounding.
    kernel_on = False
    if os.environ.get("EXO_UNCENSOR_HOOK_KERNEL", "0") == "1":
        try:
            from exo.worker.engines.mlx.dsv41 import hook_proj

            kernel_on, why = hook_proj.selfcheck(mx.array(np.ascontiguousarray(Q)), qt)
        except Exception as e:  # noqa: BLE001
            hook_proj, kernel_on, why = None, False, f"{type(e).__name__}: {e}"
        _log().info(f"[R1] uncensor hook kernel: {'ON (one dispatch per site)' if kernel_on else 'OFF, reference chain kept'} ({why})")
    _KERNEL_STATE["on"] = kernel_on

    def make_post(qs: Any):
        if kernel_on:
            def post(y: Any):
                if hook_proj.supported(y, dim):
                    return hook_proj.project_out(y, qs, qt)
                return hook_proj.reference(y, qs, qt)

            return post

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


# ------------------------------------------------------------------------------------------------------ hidden-state tap
_TAP_LOCK = threading.Lock()


class _TapFlag:
    """Throttled read of the TAP flag file: 0 while absent, else the prefill row stride (the integer in the file, ``default`` when empty/invalid)."""

    __slots__ = ("path", "_t", "_v", "_default")

    def __init__(self, path: str, default: int) -> None:
        self.path = path
        self._default = default
        self._t = -1e9
        self._v = 0

    def __call__(self) -> int:
        now = time.monotonic()
        if now - self._t >= _FLAG_EVERY:
            self._t = now
            try:
                with open(self.path) as f:
                    txt = f.read().strip()
                self._v = int(txt) if txt.isdigit() and int(txt) > 0 else self._default
            except OSError:
                self._v = 0
        return self._v


class TapRecorder:
    def __init__(self, out_dir: str, rank: int, n_main: int, writer: bool, x_layers: set[int] | None, default_stride: int) -> None:
        import numpy as np

        self._np = np
        os.makedirs(out_dir, exist_ok=True)
        self.writer = writer
        self.path = os.path.join(out_dir, f"tap_rank{rank}.bin")
        self._f = open(self.path, "ab", buffering=1 << 22) if writer else None
        self.flag = _TapFlag(os.path.join(out_dir, "TAP"), default_stride)
        self.n_main = n_main
        self.x_layers = x_layers  # None: every layer carries the 4-stream state
        self.seq = 0
        self.pass_id = -1
        self.dead = False
        self._row_cache: dict[tuple[int, int], Any] = {}

    def _rows(self, s: int, stride: int):
        """-> (kind, list[int] | None, mx.array | None): every row of a decode pass, every ``stride``-th row of a prefill chunk."""
        import mlx.core as mx

        if s <= TAP_DECODE_MAX_ROWS:
            return TAP_DECODE, None, None
        key = (s, stride)
        if key not in self._row_cache:
            rows = list(range(0, s, stride))
            self._row_cache[key] = (rows, mx.array(rows, dtype=mx.int32))
        rows, arr = self._row_cache[key]
        return TAP_PREFILL, rows, arr

    def stage(self, layer: int, x: Any, h: Any, attn_pre: Any, ffn_pre: Any) -> tuple:
        """Select the sampled rows (lazy: nothing is evaluated here)."""
        if x.shape[0] != 1:
            raise RuntimeError(f"the tap assumes one sequence per forward, got batch {x.shape[0]}")
        s = x.shape[1]
        kind, rows, arr = self._rows(s, self.flag())
        take = (lambda a: a) if arr is None else (lambda a: a[:, arr])
        has_x = self.x_layers is None or layer in self.x_layers
        return (kind, layer, s, rows, arr, take(x) if has_x else None, take(h), take(attn_pre), take(ffn_pre))

    def commit(self, pending: tuple, idx: Any) -> None:
        """Evaluate the staged arrays on THIS rank (both ranks do, so they stay in step) and, on a writer rank, append one record."""
        import mlx.core as mx

        kind, layer, _s, rows, arr, xs, hs, ap, fp = pending
        if idx is None:
            raise RuntimeError("the gate of this block did not run (no routed ids to record)")
        ids = idx.reshape(-1, idx.shape[-1])
        ids = ids if arr is None else ids[arr]
        arrays = [a for a in (xs, hs, ap, fp, ids) if a is not None]
        mx.eval(*arrays)
        if layer == 0:
            self.pass_id += 1
        if not self.writer:
            return
        np = self._np
        dname = str(hs.dtype).split(".")[-1]
        code = _TAP_DTYPES[dname]

        def raw(a):
            return np.asarray(a.view(mx.uint16)) if code in (1, 2) else np.asarray(a).astype("<f4", copy=False)

        h_np = raw(hs).reshape(hs.shape[1], hs.shape[-1])
        nrows, dim = h_np.shape
        x_np = None
        hc = 0
        if xs is not None:
            x_np = raw(xs).reshape(nrows, xs.shape[-2], xs.shape[-1])
            hc = x_np.shape[1]
        else:
            hc = ap.shape[-1]
        idx_np = np.asarray(ids).astype("<u2", copy=False).reshape(nrows, -1)
        rows_np = np.arange(nrows, dtype="<u4") if rows is None else np.asarray(rows, dtype="<u4")
        f = self._f
        assert f is not None  # writer ranks open the file in __init__
        with _TAP_LOCK:
            f.write(TAP_HEADER.pack(TAP_MAGIC, kind, layer, 1 if x_np is not None else 0, code, nrows, dim, hc, idx_np.shape[1], self.pass_id, self.seq))
            f.write(rows_np.tobytes())
            f.write(idx_np.tobytes())
            f.write(np.asarray(ap).astype("<f4", copy=False).reshape(nrows, -1).tobytes())
            f.write(np.asarray(fp).astype("<f4", copy=False).reshape(nrows, -1).tobytes())
            f.write(h_np.tobytes())
            if x_np is not None:
                f.write(x_np.tobytes())
            self.seq += 1
            if layer == self.n_main - 1:
                f.flush()

    def fail(self, e: Exception) -> None:
        self.dead = True
        _log().warning(f"[R1] hidden-state tap disabled after error: {e!r}")


def _tap_gate_class(base: type) -> type:
    """Keeps the gate's chosen ids reachable for the block that called it (a lazy array, nothing is evaluated)."""

    def __call__(self, *a: Any, **k: Any):
        out = base.__call__(self, *a, **k)
        self._tap_idx = out[1]
        return out

    return type("R1TapGate" + base.__name__, (base,), {"__call__": __call__})


def _tapped_block_class(base: type, tap: TapRecorder) -> type:
    """``_fused_call`` of ``Block`` with the recording inserted; identical in every other respect (guarded by ``_FUSED_CALL_SHA``)."""

    def _fused_call(self, x, pre_mix, start_pos, cache, shared):
        if tap.dead or not tap.flag():
            return base._fused_call(self, x, pre_mix, start_pos, cache, shared)
        from mlx_lm.models.deepseek_v41 import model as M

        h, attn_pre, attn_post, attn_comb = M.mixes_and_collapse(
            x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, pre_mix,
            self.hc_iters, self.norm_eps, self.hc_eps)
        with M.span("attn"):
            h = self.attn(self.attn_norm(h), start_pos, cache, shared)
        x = M.hc_expand(h, x, attn_post, attn_comb)
        h, ffn_pre, ffn_post, ffn_comb = M.mixes_and_collapse(
            x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, attn_pre,
            self.hc_iters, self.norm_eps, self.hc_eps)
        pending = None
        try:
            pending = tap.stage(int(self.layer_id), x, h, attn_pre, ffn_pre)
        except Exception as e:  # never break the forward for a recording
            tap.fail(e)
        with M.span("ffn"):
            h = self.ffn(self.ffn_norm(h), getattr(shared, "image_mask", None))
        if pending is not None:
            try:
                tap.commit(pending, getattr(self.ffn.gate, "_tap_idx", None))
            except Exception as e:
                tap.fail(e)
        x = M.hc_expand(h, x, ffn_post, ffn_comb)
        return x, ffn_pre

    return type(base.__name__ + "R1Tap", (base,), {"_fused_call": _fused_call})


def _fused_call_sha(block_cls: type) -> str:
    src = inspect.getsource(block_cls._fused_call)
    norm = "\n".join(ln.rstrip() for ln in src.strip().splitlines())
    return hashlib.sha256(norm.encode()).hexdigest()


def _tap_x_layers(spec: str, n_layers: int) -> set[int] | None:
    spec = spec.strip()
    if spec == "all":
        return None
    if not spec:
        return set(range(1, n_layers, 4))
    return {int(t) for t in spec.split(",") if t.strip()}


def install_tap(model: Any, group: Any, out_dir: str) -> int:
    """Wrap every main block; returns how many were wrapped (0 when refused, with the reason logged)."""
    from mlx_lm.models.deepseek_v41 import model as M

    rank = 0 if group is None else int(group.rank())
    layers = list(getattr(model, "layers", []))
    if not layers:
        return 0
    if not (M._HC_FUSED and all(getattr(b, "hc_mult", 0) == 4 for b in layers)):
        _log().warning("[R1] tap NOT installed: the fused 4-stream path is not the active block implementation (DSV41_HC_FUSED=0 or hc_mult != 4)")
        return 0
    got = _fused_call_sha(M.Block)
    if got != _FUSED_CALL_SHA:
        _log().warning(f"[R1] tap NOT installed: Block._fused_call changed (sha {got[:12]} != {_FUSED_CALL_SHA[:12]}); re-derive the copy in _tapped_block_class")
        return 0
    import socket

    host_name = socket.gethostname()
    host_pat = os.environ.get("EXO_TAP_HOST", "").strip().lower()
    if host_pat:  # the two TP ranks swap machines between launches, so the machine that has the disk is named, never a rank number
        writer = host_pat in host_name.lower()
    else:
        writer = rank in {int(t) for t in os.environ.get("EXO_TAP_RANKS", "1").split(",") if t.strip()}
    x_layers = _tap_x_layers(os.environ.get("EXO_TAP_X_LAYERS", ""), len(layers))
    stride = int(os.environ.get("EXO_TAP_STRIDE", "16"))
    tap = TapRecorder(out_dir, rank, len(layers), writer, x_layers, stride)
    n = 0
    for blk in layers:
        if getattr(blk, "_r1_tap", False):
            continue
        gate = blk.ffn.gate
        gate.__class__ = _tap_gate_class(type(gate))
        blk._r1_tap = True
        blk.__class__ = _tapped_block_class(type(blk), tap)
        n += 1
    meta = {
        "format": "TAP1", "rank": rank, "writer": writer, "host": host_name, "world": 1 if group is None else int(group.size()), "pid": os.getpid(),
        "n_main_layers": len(layers), "x_layers": "all" if x_layers is None else sorted(x_layers), "default_stride": stride,
        "fused_call_sha": got, "installed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(os.path.join(out_dir, f"tap_meta_rank{rank}.json"), "w") as f:
        json.dump(meta, f)
    return n


def read_tap(path: str):
    """Yield one dict per record of a tap file (numpy only; no MLX needed). bf16/fp16 payloads stay as raw uint16 bits (``bf16_to_f32`` converts)."""
    import numpy as np

    with open(path, "rb") as f:
        while True:
            head = f.read(TAP_HEADER.size)
            if len(head) < TAP_HEADER.size:
                return
            magic, kind, layer, flags, code, nrows, dim, hc, topk, pass_id, seq = TAP_HEADER.unpack(head)
            if magic != TAP_MAGIC:
                raise ValueError(f"bad tap magic at record {seq}")
            esz = 2 if code in (1, 2) else 4
            dt = "<u2" if esz == 2 else "<f4"
            rows = np.frombuffer(f.read(nrows * 4), "<u4")
            ids = np.frombuffer(f.read(nrows * topk * 2), "<u2").reshape(nrows, topk)
            attn_pre = np.frombuffer(f.read(nrows * hc * 4), "<f4").reshape(nrows, hc)
            ffn_pre = np.frombuffer(f.read(nrows * hc * 4), "<f4").reshape(nrows, hc)
            h = np.frombuffer(f.read(nrows * dim * esz), dt).reshape(nrows, dim)
            x = np.frombuffer(f.read(nrows * hc * dim * esz), dt).reshape(nrows, hc, dim) if flags & 1 else None
            yield {"kind": kind, "layer": layer, "dtype": code, "rows": rows, "idx": ids, "attn_pre": attn_pre, "ffn_pre": ffn_pre, "h": h, "x": x,
                   "pass_id": pass_id, "seq": seq}


def bf16_to_f32(bits):
    import numpy as np

    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


def install(model: Any, group: Any) -> dict[str, int]:
    """Called once per runner process from ``Dsv41Builder.build``. No-op unless
    an R1 environment variable is set."""
    out: dict[str, int] = {}
    trace_on = os.environ.get("EXO_ROUTER_TRACE", "0") == "1"
    hook_path = os.environ.get("EXO_UNCENSOR_HOOK", "")
    tap_on = os.environ.get("EXO_TAP", "0") == "1"
    if not trace_on and not hook_path and not tap_on:
        return out
    out_dir = os.environ.get("EXO_ROUTER_TRACE_DIR") or os.path.expanduser("~/exo-r1-traces")
    if trace_on:
        out["gates_wrapped"] = install_trace(model, group, out_dir)
    if hook_path:
        rank = 0 if group is None else int(group.rank())
        out["hook_sites"] = install_hook(model, hook_path, out_dir, rank)
        out["hook_kernel"] = int(_KERNEL_STATE["on"])
    if tap_on:
        out["tap_blocks"] = install_tap(model, group, out_dir)
    _log().info(f"[R1] instrumentation installed: {out} (dir {out_dir})")
    return out
