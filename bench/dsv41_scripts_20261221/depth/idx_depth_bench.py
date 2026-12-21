#!/usr/bin/env python3
"""Per-layer cost of the decode/verify indexer at PRODUCTION geometry, plus a prototype fused scoring kernel.

Runs ON a Studio (GPU). Timing mode must run while the exo lane is IDLE (a busy GPU makes every number 2x and noisy); --mode check is a short correctness run that is fine anywhere.

  PYTHONPATH=<mlx-lm checkout> <venv>/bin/python idx_depth_bench.py --mode check
  PYTHONPATH=<mlx-lm checkout> <venv>/bin/python idx_depth_bench.py --mode time [--ctx 250000,371000,500000] [--n 4]

time: for each config (tile budget x candidate-gather) and context L, the median ms of one Indexer.__call__ (one mx.eval) per role at the pool sizes the real layers see
(ratio-2 owners 2/8/14 see L/2 entries; the ratio-1 source 20 and consumers 24/28/32/36 see L), and the per-round indexer total = 3*owner + source + 4*consumer.
Then the sub-steps at the largest pool (key cast, einsum, whole score body, top-k, block selection) and the fused kernel against the reference.
"""
import argparse
import statistics as st
import sys
import time

import mlx.core as mx

HEADER = "#include <metal_simdgroup_matrix>\n#include <metal_stdlib>\nusing namespace metal;\n"


def kernel_src(KT: int, SGS: int) -> str:
    """s[i, t] = sum_h w[i,h] * relu(sum_d q[i,h,d] * k[t,d]) for NB8 keys (a multiple of 8).

    One simdgroup scores 8*KT keys: the K tile is held in registers as 8x8 bf16 matrices, Q^T tiles are loaded once per (row, head-block, d-block) and
    multiplied against all KT key tiles (fp32 accumulate: bf16 x bf16 products are exact in fp32, so only the summation order differs from the reference).
    """
    return f"""
    constexpr int D = 128;
    constexpr int H = 32;
    constexpr int KT = {KT};
    constexpr int SGS = {SGS};
    const uint NB8 = (uint)nbv[0];
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint key0 = (threadgroup_position_in_grid.x * SGS + sg) * (8 * KT);
    if (key0 >= NB8) return;
    simdgroup_matrix<bfloat16_t, 8, 8> A[KT][16];
    #pragma clang loop unroll(full)
    for (int kt = 0; kt < KT; kt++) {{
        if (key0 + kt * 8 < NB8) {{
            #pragma clang loop unroll(full)
            for (int db = 0; db < 16; db++) {{
                simdgroup_load(A[kt][db], k + (ulong)(key0 + kt * 8) * D + db * 8, D);
            }}
        }} else {{
            #pragma clang loop unroll(full)
            for (int db = 0; db < 16; db++) {{
                A[kt][db] = make_filled_simdgroup_matrix<bfloat16_t, 8, 8>(bfloat16_t(0));
            }}
        }}
    }}
    const ushort qid = lane / 4;
    const ushort fm = (qid & 4) + ((lane / 2) % 4);
    const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;
    for (int i = 0; i < N; i++) {{
        float acc[KT];
        #pragma clang loop unroll(full)
        for (int kt = 0; kt < KT; kt++) acc[kt] = 0.0f;
        for (int hb = 0; hb < 4; hb++) {{
            simdgroup_matrix<float, 8, 8> C[KT];
            #pragma clang loop unroll(full)
            for (int kt = 0; kt < KT; kt++) C[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (int db = 0; db < 16; db++) {{
                simdgroup_matrix<bfloat16_t, 8, 8> B;
                simdgroup_load(B, q + ((ulong)i * H + hb * 8) * D + db * 8, D, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (int kt = 0; kt < KT; kt++) simdgroup_multiply_accumulate(C[kt], A[kt][db], B, C[kt]);
            }}
            const float w0 = w[i * H + hb * 8 + fn];
            const float w1 = w[i * H + hb * 8 + fn + 1];
            #pragma clang loop unroll(full)
            for (int kt = 0; kt < KT; kt++) {{
                auto e = C[kt].thread_elements();
                acc[kt] += fmax(e[0], 0.0f) * w0 + fmax(e[1], 0.0f) * w1;
            }}
        }}
        #pragma clang loop unroll(full)
        for (int kt = 0; kt < KT; kt++) {{
            float a = acc[kt];
            a += simd_shuffle_xor(a, (ushort)1);
            a += simd_shuffle_xor(a, (ushort)8);
            if ((lane & 9) == 0 && key0 + kt * 8 + fm < NB8) out[(ulong)i * NB8 + key0 + kt * 8 + fm] = a;
        }}
    }}
    """


_KERNELS: dict = {}


def ref_scores(q_bf, k, w):
    """Reference: q_bf [N,H,D] bf16, k [NB,D] bf16, w [N,H] fp32 -> [N, NB] fp32 (the engine's untiled expression)."""
    s = mx.einsum("nhd,td->nht", q_bf.astype(mx.float32), k.astype(mx.float32))
    s = mx.maximum(s, 0.0) * w[:, :, None]
    return mx.sum(s, axis=1)


def fused_scores(q_bf, k, w, KT=4, SGS=4):
    n, nb = q_bf.shape[0], k.shape[0]
    nb8 = (nb // 8) * 8
    key = (n, KT, SGS)
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"idx_score_n{n}_kt{KT}_sg{SGS}", input_names=["q", "k", "w", "nbv"], output_names=["out"],
            source=kernel_src(KT, SGS), header=HEADER)
    per_tg = 8 * KT * SGS
    ntg = (nb8 + per_tg - 1) // per_tg
    out, = _KERNELS[key](
        inputs=[q_bf, k, w, mx.array([nb8], dtype=mx.uint32)], template=[("N", n)],
        grid=(ntg * 32 * SGS, 1, 1), threadgroup=(32 * SGS, 1, 1),
        output_shapes=[(n, nb8)], output_dtypes=[mx.float32])
    if nb8 == nb:
        return out
    return mx.concatenate([out, ref_scores(q_bf, k[nb8:], w)], axis=1)


def t_ms(fn, iters=12, warm=3):
    for _ in range(warm):
        mx.eval(fn())
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mx.eval(fn())
        ts.append((time.perf_counter() - t0) * 1e3)
    return st.median(ts)


def prod_args():
    from mlx_lm.models.deepseek_v41.config import ModelArgs
    return ModelArgs(
        dim=5120, n_layers=40, n_heads=64, head_dim=512, rope_head_dim=64, q_lora_rank=1280, o_lora_rank=1024, o_groups=8, window_size=128,
        compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20 + (0, 0, 0), kv_source_layers=(2, 8, 14, 20),
        index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36), index_n_heads=32, index_head_dim=128, index_topk=512,
        max_seq_len=1 << 20, candidate_source_layer=20, candidate_topk_blocks=2048, candidate_block_size=8)


def mode_check(n_list):
    for n in n_list:
        for nb in (65531, 65536 + 24):
            mx.random.seed(n * 7 + nb)
            q = mx.random.normal((n, 32, 128)).astype(mx.bfloat16)
            k = (mx.random.normal((nb, 128)) * 0.5).astype(mx.bfloat16)
            w = mx.random.uniform(shape=(n, 32)) * 0.1
            mx.eval(q, k, w)
            ref = ref_scores(q, k, w)
            mx.eval(ref)
            for KT in (1, 4):
                try:
                    got = fused_scores(q, k, w, KT=KT)
                    mx.eval(got)
                    d = mx.abs(got - ref)
                    rel = float(mx.max(d / (mx.abs(ref) + 1e-3)))
                    kk = 512
                    ia = mx.sort(mx.argpartition(-ref, kk - 1, axis=-1)[..., :kk], axis=-1)
                    ib = mx.sort(mx.argpartition(-got, kk - 1, axis=-1)[..., :kk], axis=-1)
                    same = float(mx.sum(ia == ib)) / (n * kk)
                    print(f"check n={n} nb={nb} KT={KT}: max|diff|={float(mx.max(d)):.3e} max rel={rel:.3e} top512 same={same:.4f}", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"check n={n} nb={nb} KT={KT}: FAILED {type(e).__name__}: {str(e)[:900]}", flush=True)


def mode_time(ctxs, n, iters):
    from mlx_lm.models.deepseek_v41 import indexer as IX
    from mlx_lm.models.deepseek_v41.model import SharedState
    args = prod_args()
    mods = {r: IX.Indexer(args, lid) for r, lid in (("owner", 14), ("source", 20), ("consumer", 24))}
    for m in mods.values():
        mx.eval(m.parameters())
    fv = mx.array([1.0 - 0.99 * i / 31 for i in range(32)], dtype=mx.float32)

    def inputs(nb, ratio, seed):
        mx.random.seed(seed)
        x = mx.random.normal((1, n, 5120)).astype(mx.bfloat16)
        qr = mx.random.normal((1, n, 1280)).astype(mx.bfloat16)
        k = (mx.random.normal((1, nb, 128)) * 0.5).astype(mx.bfloat16)
        mx.eval(x, qr, k)
        return x, qr, ratio * nb - n, fv, k

    def call(role, inp, sh):
        x, qr, sp, f, k = inp
        return lambda: mods[role](x, qr, sp, 0, f, k, sh)

    print(f"n={n}  _FENCE_MIN_ROWS={IX._FENCE_MIN_ROWS}  HIER={IX._HIER}  L2_FULL={IX._L2_FULL}  default tile budget={IX._TILE_BUDGET >> 20} MiB", flush=True)
    for tile_mb, gather in ((128, False), (128, True), (512, False), (512, True)):
        IX._TILE_BUDGET = tile_mb << 20
        IX._CAND_GATHER = gather
        print(f"\n== tile budget {tile_mb} MiB, candidate gather {'ON' if gather else 'off'}", flush=True)
        for L in ctxs:
            res = {}
            inp_o = inputs(L // 2, 2, 1)
            res["owner"] = t_ms(call("owner", inp_o, SharedState()), iters)
            inp = inputs(L, 1, 2)
            res["source"] = t_ms(call("source", inp, SharedState()), iters)
            sh = SharedState()
            mx.eval(mods["source"](inp[0], inp[1], inp[2], 0, inp[3], inp[4], sh))          # publish candidates (+ids when the gate is on)
            res["consumer"] = t_ms(call("consumer", inp, sh), iters)
            ids = getattr(sh, "candidate_ids", None)
            tot = 3 * res["owner"] + res["source"] + 4 * res["consumer"]
            print(f"  L={L:>7}: owner(pool {L//2}) {res['owner']:6.2f} | source(pool {L}) {res['source']:6.2f} | consumer {res['consumer']:6.2f}"
                  f"{' [gather path]' if (gather and ids is not None) else ''} | per round = 3*o + s + 4*c = {tot:6.1f} ms", flush=True)

    nb = max(ctxs)
    print(f"\n== sub-steps at a {nb}-entry pool, n={n}", flush=True)
    mx.random.seed(5)
    q32 = mx.random.normal((1, n, 32, 128))
    q_bf = q32[0].astype(mx.bfloat16)
    w32 = mx.random.uniform(shape=(1, n, 32)) * 0.1
    kk = (mx.random.normal((1, nb, 128)) * 0.5).astype(mx.bfloat16)
    row = mx.random.normal((1, n, nb))
    lens = mx.full((n, 1), nb)
    mx.eval(q32, q_bf, w32, kk, row, lens)
    k32 = kk.astype(mx.float32)
    mx.eval(k32)
    subs = [
        ("key cast bf16->fp32", lambda: kk.astype(mx.float32)),
        ("einsum bshd,btd->bsht only (fp32 key given)", lambda: mx.einsum("bshd,btd->bsht", q32, k32)),
        ("whole score body (cast+einsum+relu*w+head sum)", lambda: IX._score_body_eager(q32, kk.astype(mx.float32), w32)),
        ("topk_from_row k=512", lambda: IX.topk_from_row(row, 512)),
        ("select_candidate_blocks 2048x8", lambda: IX.select_candidate_blocks(row, lens, 2048, 8)),
    ]
    for name, fn in subs:
        print(f"  {name:52s} {t_ms(fn, iters):7.2f} ms", flush=True)
    ref = ref_scores(q_bf, kk[0], w32[0])
    mx.eval(ref)
    print(f"  {'reference scores (cast+einsum+relu*w+sum) [n,nb]':52s} {t_ms(lambda: ref_scores(q_bf, kk[0], w32[0]), iters):7.2f} ms", flush=True)
    for KT in (1, 2, 4):
        try:
            f = lambda: fused_scores(q_bf, kk[0], w32[0], KT=KT)
            got = f()
            mx.eval(got)
            print(f"  {'fused kernel KT=%d' % KT:52s} {t_ms(f, iters):7.2f} ms   max|diff| vs reference {float(mx.max(mx.abs(got - ref))):.2e}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  fused kernel KT={KT}: FAILED {type(e).__name__}: {str(e)[:500]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("check", "time"), default="check")
    ap.add_argument("--ctx", default="250000,371000,500000")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.cpu:
        mx.set_default_device(mx.cpu)
    print(f"mlx {mx.__version__} device {mx.default_device()}", flush=True)
    if a.mode == "check":
        mode_check([1, a.n] if a.n != 1 else [1])
    else:
        mode_time([int(x) for x in a.ctx.split(",") if x], a.n, a.iters)


if __name__ == "__main__":
    sys.exit(main())
