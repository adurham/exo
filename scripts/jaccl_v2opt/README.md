# JACCL reliable_all_reduce_v2: CPU-path optimizations (`MLX_JACCL_V2_OPT`)

The prefill all_sums (18.2 MB bf16 at 1826 rows, 80 per forward) ran the JACCL v2 loop at 2.9 GB/s per direction with 94 % of CQ polls empty: the loop is CPU-bound, and its biggest single cost was zeroing the
WHOLE 16 KB receive frame on every re-arm (`zero_recv_buffer`) of a DMA-registered buffer.

`MLX_JACCL_V2_OPT` (bitmask, default 0 = the stock behaviour):

| bit | what | effect alone (18.2 MB, donated input, 2 ranks) |
|---|---|---|
| 1 | persistent assembly buffer (no malloc / page faults / zero fill per call) | loop unchanged, `pre` 96 -> 7 us |
| 2 | re-arm a pool slot by zeroing only its 64-byte header | **6.4 -> 3.7 ms** (loop 4.9 -> 2.5 ms) |
| 4 | 4-thread GCD copy (in -> out) and final reduce | reduce 0.66 -> 0.17 ms |
| 8 | add-on-receive (`jaccl_patch_aor.py`): reduce each chunk straight into out | slower (4.2-4.7 ms): not used |

**OPT=7: 3.15 ms per call (5.8 GB/s), bit-identical sums.** Measured with `~/.hermes/scripts/dsv41/depth/jaccl_bench_run.sh` (lane stopped; `BENCH_DONATE=1` = a fresh temporary, the model's collectives are donated).

`jaccl_patch_all.py` also adds per-call phase timers to the `JACCL_TRACE_TIMING` trace line (`pre_us loop_us red_us aor polls empty`).

Install (both Studios, from the Linux box): `scripts/jaccl_v2opt/install.sh`; `install.sh --revert` restores the stock library. Enable per lane: `MLX_JACCL_V2_OPT=7` (start_cluster.sh forwards it).

Never edit `~/repos/exo/mlx` on a Studio: start_cluster.sh rsyncs the canonical checkout over it at every launch.
