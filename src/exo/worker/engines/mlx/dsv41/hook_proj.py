"""The uncensor hook's projection as ONE Metal dispatch (``EXO_UNCENSOR_HOOK_KERNEL=1``, default OFF).

``r1_instrument.install_hook`` replaces the output of ``attn.wo_b`` and ``ffn.shared_experts.w2`` (62 sites on the lane) by ``y - (y @ s*Q) @ Q^T`` -- a rank-2 projection with ``Q`` [dim, 2]. As MLX ops that
is five kernels per site (fp32 cast, two tiny GEMMs, subtract, cast back), i.e. ~310 extra dependent dispatches per decode round, which the M0 window measured at 2.3-3.1 ms per decoded position (5-7 % of
decode speed). This kernel does the whole site in one dispatch: one threadgroup per row, each thread accumulates its strided share of the two dot products ``c_k = sum_i y_i * (s*Q)_ik``, ``simd_sum`` and a
threadgroup reduce combine them, and the same threads then write ``y - (c_0 * Q^T_0 + c_1 * Q^T_1)`` in the input dtype.

Only the summation ORDER of the two dot products differs from the MLX chain (fp32 rounding), so a hooked output can differ from the reference by an fp32 ulp of the correction before the final dtype cast: text
may change at rare near-ties, exactly like every other fp32-reordering kernel in this stack -- the quality gate, not bit-identity, is the contract. ``selfcheck`` runs the kernel against the reference on the
real geometry when the hook is installed and the install falls back to the reference chain (with a log line) if the kernel cannot be built, run, or does not match.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
_KERNELS: dict[str, Any] = {}

#: Threads per row. D = 5120 -> 20 strided elements per thread; 8 simdgroups.
THREADS = 256

_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint NSG = TG / 32;
    threadgroup float red[2 * NSG];
    const ulong base = (ulong)row * (ulong)D;

    float a0 = 0.0f;
    float a1 = 0.0f;
    for (uint d = tid; d < (uint)D; d += TG) {
        const float v = float(y[base + d]);
        a0 += v * qs[2 * d];
        a1 += v * qs[2 * d + 1];
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        red[sg] = a0;
        red[NSG + sg] = a1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float c0 = 0.0f;
    float c1 = 0.0f;
    for (uint i = 0; i < NSG; ++i) {
        c0 += red[i];
        c1 += red[NSG + i];
    }
    for (uint d = tid; d < (uint)D; d += TG) {
        const float v = float(y[base + d]);
        const float corr = c0 * qt[d] + c1 * qt[(uint)D + d];
        out[base + d] = T(v - corr);
    }
"""

#: Exactly the dtypes ``selfcheck`` runs at install (the lane is bf16; fp32 is the tight check): a template instantiation that was never compiled at install could first fail mid-forward, so anything else
#: (fp16) takes the reference chain.
_DTYPES = (mx.bfloat16, mx.float32)


def available() -> bool:
    try:
        return bool(mx.metal.is_available())
    except Exception:  # noqa: BLE001
        return False


def supported(y: mx.array, dim: int) -> bool:
    """The kernel handles a floating ``y`` whose last axis is the hooked ``dim`` (any leading shape, at least one row)."""
    return bool(available() and y.dtype in _DTYPES and y.ndim >= 1 and int(y.shape[-1]) == int(dim) and y.size > 0)


def reference(y: mx.array, qs: mx.array, qt: mx.array) -> mx.array:
    """The hook's MLX chain, verbatim from ``r1_instrument.install_hook``: ``y - (y @ qs) @ qt`` in fp32, back to ``y.dtype``."""
    yf = y.astype(mx.float32)
    return (yf - (yf @ qs) @ qt).astype(y.dtype)


def project_out(y: mx.array, qs: mx.array, qt: mx.array) -> mx.array:
    """``reference(y, qs, qt)`` in one dispatch. ``qs`` [dim, 2] fp32 is ``s * Q``, ``qt`` [2, dim] fp32 is ``Q^T`` (unscaled), as the hook holds them."""
    dim = int(qs.shape[0])
    rows = int(y.size) // dim
    ker = _KERNELS.get("proj")
    if ker is None:
        ker = _KERNELS["proj"] = mx.fast.metal_kernel(
            name="dsv41_hook_project_out", input_names=["y", "qs", "qt"], output_names=["out"], source=_SOURCE, header=_HEADER, ensure_row_contiguous=True)
    (out,) = ker(inputs=[y, qs, qt], template=[("T", y.dtype), ("D", dim), ("TG", THREADS)], grid=(rows * THREADS, 1, 1), threadgroup=(THREADS, 1, 1),
                 output_shapes=[tuple(y.shape)], output_dtypes=[y.dtype])
    return out


def selfcheck(qs: mx.array, qt: mx.array) -> tuple[bool, str]:
    """Run the kernel against the reference on this geometry: fp32 tight, bf16 within one bf16 ulp of the largest value. ``(ok, why)``; never raises."""
    try:
        if not available():
            return False, "no Metal device"
        dim = int(qs.shape[0])
        mx.random.seed(20261219)
        for dtype, tol in ((mx.float32, 2e-5), (mx.bfloat16, 1.2e-2)):
            y = (mx.random.normal((5, dim)) * 3.0).astype(dtype)
            want = reference(y, qs, qt)
            got = project_out(y, qs, qt)
            mx.eval(want, got)
            if got.dtype != want.dtype or tuple(got.shape) != tuple(want.shape):
                return False, f"{dtype}: kernel returned {got.dtype} {tuple(got.shape)}, reference {want.dtype} {tuple(want.shape)}"
            scale = float(mx.max(mx.abs(want.astype(mx.float32))).item()) or 1.0
            err = float(mx.max(mx.abs(got.astype(mx.float32) - want.astype(mx.float32))).item()) / scale
            if not err <= tol:
                return False, f"{dtype}: max relative error {err:.3e} > {tol:.1e}"
        # a leading-axes shape and a single row, the shapes the decode / prefill paths use
        y = mx.random.normal((1, 3, dim)).astype(mx.bfloat16)
        mx.eval(project_out(y, qs, qt))
        return True, "ok"
    except Exception as e:  # noqa: BLE001 -- a broken kernel must never take the lane down
        return False, f"{type(e).__name__}: {e}"
