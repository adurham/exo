#!/usr/bin/env python3
"""moe_prefill_bench.py [--routing uniform|zipf] [--rows 1826] [--reps 10] -- EXL3SwitchGLU._prefill (the real prefill MoE path: Hadamard prep + sort + block table + segmented simdgroup GEMM) at the LIVE shape.

One layer of the real checkpoint (rank 0 of 2: E=384 experts, D=5120, H=1152), 1826 rows x top-6 = 10,956 (token, expert) pairs. Prints ms per call, real TFLOPS (6*D*H FLOP per pair), and the tile statistics of the routing
(rows per expert, 8-row fragment efficiency). The kernel is built from the env at first use, so compare variants in separate processes:
    EXL3_MM_NODECODE=1   skips the trellis decode (numbers are garbage, TIME is the point): the decode + weight-staging share of the kernel
    EXL3_MM_SEG=v19c|v19d|v19e   kernel variants
Needs a Studio with the lane STOPPED (~4 GB). PYTHONPATH must point at an mlx-lm tree.
"""
import argparse
import json
import os
import time

import numpy as np

import mlx.core as mx

HOME = os.path.expanduser("~")
CK = os.environ.get("MOE_CK", HOME + "/.exo/models/LibertAIDAI--DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routing", default="uniform", choices=["uniform", "zipf"])
    ap.add_argument("--rows", type=int, default=1826)
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--kk", type=int, default=6)
    ap.add_argument("--zipf-s", type=float, default=0.8)
    ap.add_argument("--save", default=None, help="save the fp32 output of one call to this .npy (bit-exactness check between kernel variants)")
    ap.add_argument("--compare", nargs=2, default=None, metavar=("A.npy", "B.npy"))
    a = ap.parse_args()
    if a.compare:
        x1, x2 = np.load(a.compare[0]), np.load(a.compare[1])
        print(json.dumps(dict(compare=a.compare, bit_identical=bool(np.array_equal(x1, x2)), max_abs_diff=float(np.abs(x1 - x2).max()), shape=list(x1.shape))))
        return
    from mlx_lm.models.exl3 import gemv_metal as G
    from mlx_lm.models.exl3.loader import Exl3Checkpoint, load_experts

    ck = Exl3Checkpoint(CK)
    sg = load_experts(ck, a.layer, rank=0, world=2)
    E, D, H = sg.num_experts, sg.input_dims, sg.hidden_dims
    rng = np.random.RandomState(7)
    x = mx.array(rng.randn(1, a.rows, D).astype(np.float16))
    if a.routing == "uniform":
        ids = np.stack([rng.permutation(E)[:a.kk] for _ in range(a.rows)])
    else:
        p = 1.0 / np.arange(1, E + 1) ** a.zipf_s
        p = p[rng.permutation(E)]
        p /= p.sum()
        ids = np.stack([rng.choice(E, size=a.kk, replace=False, p=p) for _ in range(a.rows)])
    idx = mx.array(ids[None].astype(np.uint32))
    mx.eval(x, idx)
    cnt = np.bincount(ids.reshape(-1), minlength=E)
    frag = int(np.sum(-(-cnt // 8)))
    pairs = int(cnt.sum())
    st = dict(seg=G._MM_SEG_VERSION, nodecode=os.environ.get("EXL3_MM_NODECODE", "0"), routing=a.routing, rows=a.rows, pairs=pairs, E=E, D=D, H=H,
              rows_per_expert_mean=float(cnt.mean()), rows_per_expert_p50=float(np.median(cnt)), rows_per_expert_max=int(cnt.max()), experts_unused=int((cnt == 0).sum()),
              fragment_efficiency_8row=pairs / float(8 * frag), blocks64=int(np.sum(-(-cnt // 64))), block64_efficiency=pairs / float(64 * np.sum(-(-cnt // 64))))
    if G._MM_SEG_VERSION == "v26":                      # slab-major trellis (bench-only layout): repack the two stacked tensors of this layer in host memory
        for name in ("_gu_trellis", "_dn_trellis"):
            t = getattr(sg, name)
            host = np.array(t)
            slab = G.slab_repack_np(host, host.shape[0])
            setattr(sg, name, mx.array(slab))
            del host, slab
        mx.eval(sg._gu_trellis, sg._dn_trellis)
    for _ in range(3):
        mx.eval(sg._prefill(x, idx))
    if a.save:
        np.save(a.save, np.array(sg._prefill(x, idx).astype(mx.float32)))
    ts = []
    for _ in range(a.reps):
        t = time.perf_counter()
        mx.eval(sg._prefill(x, idx))
        mx.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    ts.sort()
    ms = ts[len(ts) // 2]
    flop = pairs * 6.0 * D * H
    st.update(ms_median=ms, ms_min=ts[0], real_tflops=flop / (ms * 1e-3) / 1e12, gflop=flop / 1e9)
    print(json.dumps(st))


if __name__ == "__main__":
    main()
