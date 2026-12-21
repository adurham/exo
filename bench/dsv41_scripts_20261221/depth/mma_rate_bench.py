#!/usr/bin/env python3
"""mma_rate_bench.py -- raw simdgroup_matrix 8x8x8 MMA throughput on this GPU for the input / accumulator types the DSv4.1 kernels could use (lane STOPPED).

Each simdgroup runs NCH independent accumulator chains (C[c] += A * B) for ``iters`` iterations with register operands only, so the number is the issue rate of the matrix units,
not memory. Prints TFLOP/s (1 MMA = 8*8*8*2 = 1024 FLOP) per (A/B type, accumulator type). Used to decide whether the indexer's coarse scoring (bf16 in, fp32 accumulate)
and the sparse-attention kernels would run faster on fp16 (or fp16 accumulators) -- see MMA_FP16_WIN in the last line.
"""
import time

import mlx.core as mx

HEADER = "#include <metal_simdgroup_matrix>\n#include <metal_stdlib>\nusing namespace metal;\n"


def source(tin: str, tacc: str, nch: int) -> str:
    return f"""
    const uint iters = n[0];
    simdgroup_matrix<{tin}, 8, 8> A = make_filled_simdgroup_matrix<{tin}, 8, 8>({tin}(1.0f));
    simdgroup_matrix<{tin}, 8, 8> B = make_filled_simdgroup_matrix<{tin}, 8, 8>({tin}(0.001f));
    simdgroup_matrix<{tacc}, 8, 8> C[{nch}];
    #pragma clang loop unroll(full)
    for (int c = 0; c < {nch}; c++) C[c] = make_filled_simdgroup_matrix<{tacc}, 8, 8>({tacc}(0.0f));
    for (uint i = 0; i < iters; i++) {{
        #pragma clang loop unroll(full)
        for (int c = 0; c < {nch}; c++) simdgroup_multiply_accumulate(C[c], A, B, C[c]);
    }}
    float s = 0.0f;
    #pragma clang loop unroll(full)
    for (int c = 0; c < {nch}; c++) {{
        auto e = C[c].thread_elements();
        s += float(e[0]) + float(e[1]);
    }}
    out[thread_position_in_grid.x] = s;
    """


def main():
    tgs, sgs, iters = 640, 8, 4000
    res = {}
    for tin, tacc, nch in [("bfloat", "float", 8), ("half", "float", 8), ("half", "half", 8), ("float", "float", 8), ("bfloat", "float", 4), ("half", "float", 4), ("half", "half", 4), ("bfloat", "float", 16), ("half", "float", 16)]:
        try:
            k = mx.fast.metal_kernel(name=f"mma_{tin}_{tacc}_{nch}", input_names=["n"], output_names=["out"], source=source(tin, tacc, nch), header=HEADER)
            n = mx.array([iters], dtype=mx.uint32)
            threads = tgs * sgs * 32

            def run():
                return k(inputs=[n], grid=(threads, 1, 1), threadgroup=(sgs * 32, 1, 1), output_shapes=[(threads,)], output_dtypes=[mx.float32])[0]

            for _ in range(2):
                mx.eval(run())
            ts = []
            for _ in range(5):
                t = time.perf_counter()
                mx.eval(run())
                mx.synchronize()
                ts.append(time.perf_counter() - t)
            ts.sort()
            mmas = tgs * sgs * nch * iters
            tf = mmas * 1024 / ts[len(ts) // 2] / 1e12
            res[(tin, tacc, nch)] = tf
            print("A/B %-6s acc %-5s chains %2d: %6.2f TFLOP/s (%.1f ms)" % (tin, tacc, nch, tf, ts[len(ts) // 2] * 1e3), flush=True)
        except Exception as e:  # noqa: BLE001
            print("A/B %-6s acc %-5s chains %2d: FAILED %s" % (tin, tacc, nch, str(e)[:120]), flush=True)
    b = res.get(("bfloat", "float", 8))
    h = res.get(("half", "float", 8))
    hh = res.get(("half", "half", 8))
    print("MMA_FP16_WIN: half/float %.2fx  half/half %.2fx over bfloat/float" % ((h or 0) / (b or 1), (hh or 0) / (b or 1)))


if __name__ == "__main__":
    main()
