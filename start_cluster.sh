#!/bin/bash

# Standardized Exo Cluster Startup Script
# Usage: ./start_cluster.sh
# Detects the current host and sets up the appropriate environment for the 3-node M4 cluster.

# ── Tunable defaults (override via environment before running) ──
# EXO_UV_FROZEN=1 passes --frozen to the launcher's `uv sync` / `uv run`: use uv.lock as it is instead of re-resolving.
# Re-resolution (the default) fetches metadata for every platform's wheels in the lockfile, including ~GB-sized Linux CUDA wheels
# from GitHub releases, which took >10 min per node on a cold uv cache (2026-12-15) although nothing in pyproject.toml had
# changed. Use it whenever the dependency set is known unchanged (e.g. only Python/launcher files differ from the last deploy).
: "${EXO_UV_FROZEN:=0}"
EXO_UV_FROZEN_FLAG=""
[ "$EXO_UV_FROZEN" = "1" ] && EXO_UV_FROZEN_FLAG="--frozen"

: "${EXO_FAST_SYNCH:=1}"
: "${EXO_DISABLE_METAL_TIMEOUT:=1}"
# GPU command buffer queue depth. Lower = more headroom for macOS
# WindowServer to slot 60Hz frames in between our dispatches; saturated
# queue has triggered WindowServer userspace watchdog (40s stuck in
# IOGPUFamily) which kills WindowServer and aborts our runner via the
# Metal completion handler. Default upstream is 10. Forked default 5
# is the first stop on the bisect.
: "${EXO_MAX_ACTIVE_TASKS:=5}"
# DSv4 indexer sliding-window. 0 (the model default when this env var is
# unset) makes the indexer attend over the full cumulative pooled —
# decode rate halves by ~20K tokens, memory grows linearly, and the runner
# eventually silent-SIGABRTs around the 12-minute mark on long generations.
# 8192 was the validated "winning combo" per the dsv4 sliding-indexer plan.
# Unset by default = model default (0, unbounded lookback). W=8192 caps
# the indexer at ~65K raw tokens of lookback — for Think Max territory
# (200K+ context), the original prompt would fall outside that window.
# Decode rate without bounding takes a hit; recover via lower index_topk.
: "${EXO_DSV4_INDEXER_WINDOW:=}"
# index_topk is the sparse top-K width for the DSv4 indexer attention.
# Model documented default = 512. Earlier tuning ran at 192 (validated)
# or 160 (unvalidated speed bet, +7% decode). Reverted to model default
# 2026-05-18 14:20 — user flagged that we'd been comparing perf against
# a quality-compromised config without realizing.
# To override: set EXO_DSV4_INDEX_TOPK in the shell env before launch.
: "${EXO_DSV4_INDEX_TOPK:=512}"
# P08 Item 2 (SHIPPED 2026-08-31): exact fused top-k Metal kernel for PREFILL
# chunks (L>16) too. Live A/B (server 'Prefill complete' line, 3 reps/side)
# measured 1.61% prefill-wall gain at 220K ctx (370.22 vs 364.24 tps) and
# 0.11% at 75K -- the win scales with P as the op-level microbench predicted.
# To override (back to argpartition baseline): unset this before launch or set
# EXO_DSV4_EXACT_TOPK_PREFILL=0.
: "${EXO_DSV4_EXACT_TOPK_PREFILL:=1}"
# P09 Item 1 (SHIPPED 2026-08-31): per-query-block tiled compressed SDPA.
# Replaces the single fused SDPA call over all keys with per-query-block
# calls over (own local window + all pooled keys), concatenated along the
# query axis, so masked-position FLOPs are NOT computed. Live e2e A/B
# measured +7.20% prefill wall at 220K context (739.47s -> 686.23s OFF
# median, 3 reps/side, ranges disjoint). EXO_DSV4_QUERY_TILED_B = query
# block size; 64 measured best. To disable: set EXO_DSV4_QUERY_TILED_SDPA=0.
: "${EXO_DSV4_QUERY_TILED_SDPA:=1}"
: "${EXO_DSV4_QUERY_TILED_B:=64}"
# ── CONTIGUOUS-PERIOD loop escape (SHIPPED 2026-10-17) ────────────────────
# The dsv41 engine is greedy-only (no sampling path), so an argmax attractor like
# the observed "Let me write." family is an ABSORBING state; cloud stacks escape
# it by sampling. This masks, right before each round's argmax, the token that
# would extend a block the model is repeating BACK-TO-BACK (>= MIN_BLOCKS
# identical blocks of period p <= MAX_PERIOD at the history tail). It never fires
# on a phrase reused elsewhere in the window, so legitimate repetition (paths,
# identifiers, JSON keys, boilerplate) is untouched -- the global no-repeat-n-gram
# rule that would have caught those too was rejected on the quality gate
# (multilingual prose went DIRTY; this rule is CLEAN 20/20 + needles 6/6 +
# tools 10/10 + park, and a real Hermes document-write session completes).
: "${EXO_DSV41_CONTIG_REPEAT_MAX_PERIOD:=64}"
: "${EXO_DSV41_CONTIG_REPEAT_MIN_BLOCKS:=4}"
: "${EXO_DSV41_CONTIG_REPEAT_WORD_ONLY:=1}"
: "${EXO_DSV41_CONTIG_REPEAT_SOFT_MULTIPLIER:=2.0}"
: "${EXO_DSV41_CONTIG_REPEAT_SOFT_BASE:=1.75}"
: "${EXO_DSV41_CONTIG_REPEAT_SOFT_ALLOWED:=4}"
# ── ROUND-Q1B-FIX: dense re-quant default (next19-dense production) ────────
# DSv4.1 dense re-quant (native affine q6g64 on the dense slice) with the
# SHARED-EXPERT linears at q8g64. Pure q6 g64 (affine6) regressed the t2
# tool-format battery (the model leaked the tool call as XML inside
# reasoning_content; ROUND-Q1B-STALL §9). shared-experts@q8g64 restores the
# full R8a battery to CLEAN at ~zero perf cost vs pure q6 (ROUND-Q1B-FIX).
# This is NOW THE PRODUCTION DEFAULT on the next19-dense ship (dense affine6
# q6g64 + shared-experts q8g64 policy). Override by exporting
# DSV41_DENSE / DSV41_DENSE_POLICY; DSV41_DENSE=exl3 (the non-dense build)
# leaves the policy unset. The policy is read at mlx-lm import (exl3_build.py).
: "${DSV41_DENSE:=affine6}"
# 2026-12-17 deep-decode fixes, default ON (set =0 to restore the old behaviour). All three keep the selected positions / cache bytes identical (371K prose output bit-identical):
#   DSV41_SNAP_ZERO_LATENTS   the speculative rollback no longer pins the comp_kv/index_k pools with a lazy snapshot (that forced a pool-sized COPY every round, ~ capacity; the 350K+ cliff:
#                             371K round p50 896 -> 125 ms)
#   DSV41_INDEXER_CAND_GATHER consumer index layers 24..36 score only layer 20's candidate blocks at decode (-16 ms/round @500K)
#   DSV41_INDEXER_FUSED_SCORE one Metal kernel for the decode/verify score pass (-3.4 ms per 500K-entry layer; no [rows*heads, pool] fp32 transient)
: "${DSV41_SNAP_ZERO_LATENTS:=1}"
: "${DSV41_INDEXER_CAND_GATHER:=1}"
: "${DSV41_INDEXER_FUSED_SCORE:=1}"
: "${DSV41_INDEXER_QSPLIT:=1}"           # PREFILL: each TP rank scores/top-ks half of the chunk's query rows, one small padded int32 all_sum per index layer rebuilds the selection: 3 probes x 2 shas identical, a 1.8K-row delta at 491K prefills in 8.6 s instead of 11.5
: "${DSV41_INDEXER_QSPLIT_UNEVEN:=1}"    # ... for ODD row counts too (rank 0 takes ceil(n/2)); without it the split depended on the parity of the delta
: "${DSV41_INDEXER_QSPLIT_DECODE:=1}"   # each TP rank indexes ceil(n/2) of the verify rows + one small all_sum per index layer: bit-identical, round p50 -2.7 ms @491K
# EXL3_MOE_DEDUP: gate+up MoE decode shares one trellis decode across the verify rows that chose the same expert. LOSSLESS (bit-identical outputs: 3 GPU tests + the
# 491K code / prose / agent probes hash-identical in the engine); round p50 111.0 -> 107.0 ms at 491K. =0 restores the stock kernels.
: "${EXL3_MOE_DEDUP:=1}"
if [ "${DSV41_DENSE}" != "exl3" ]; then
  : "${DSV41_DENSE_POLICY:=layers.*.ffn.shared_experts.*=q8g64}"
fi
# ===== BEGIN FINAL DEFAULTS (2026-12-19) =====
# The decode / prefill / control-plane settings validated on the two-Studio DSv4.1 lane at 491K (arm numbers: ~/.hermes/skills/devops/mac-studio-llm-serving/references/dsv41-depth-round10.md).
# `: "${VAR=value}"` assigns ONLY when VAR is unset, so `VAR= ./start_cluster.sh` (empty) or `VAR=0` still switches one off for an A/B. Each is forwarded to BOTH ranks by the EXO_ENV lines below.
: "${EXO_WORKER_PLAN_EVENT_WAKE=1}"          # the worker's plan_step wakes on the state change, not a 100 ms tick: state-applied -> observed median 0.2 ms, 0 timeout-driven wakes in 13.2K pairs per node (paired by event_idx)
: "${EXO_FORCE_MASTER_NODE=macstudio-m4-1}"   # the master runs on the API node: POST -> prefill start 214 -> 196 ms
: "${EXO_API_SLIM_INPUT=1}"                   # the command carries the conversation once: 196 -> 147 ms
: "${DSV41_SPARSE_PREFILL_MIN_ROWS=256}"      # prefill kernels only above 256 rows: short prompts keep the kernel-off numerics (30/30 text-identical), a real delta (~1.8K rows) stays on them
: "${DSV41_ENGRAM_WKV_TP=1}"                  # engram wkv tensor-parallel split: decode round -3.0 ms, -0.63 GB per rank, prefill unchanged
: "${EXO_UNCENSOR_HOOK_KERNEL=1}"             # the uncensor hook's projection as ONE Metal dispatch (self-checked at install, the reference chain stays the fallback): decode round -4.3 ms
: "${EXO_DSV41_CONF_GATE=0.4}"                # confidence-gated verify width (product rule, floor 1): texts identical to the ungated arm (23/23), 24-output panel ALL +3.0 %, prose +5.6 %
: "${EXO_DSV41_CONF_GATE_RULE=product}"
: "${EXO_DSV41_CONF_GATE_MIN_G=1}"
: "${EXO_DSV41_GATE_AGREE=main}"           # how the two ranks agree on the gated width: coord = the TCP coord group, main = one tiny all_sum on the model group
: "${DSV41_RMS_SPLIT=1}"                      # RMSNorm in 3 kernels instead of 4: bit-identical (32 tests on CPU + Metal; the arm: texts 21/21 identical), round 73.0 -> 72.4 ms
: "${DSV41_GATE_COMPILE=1}"                  # the MoE router scoring in one kernel: bit-identical, shipped together with the line above
: "${DSV41_AFFINE_FUSE=0}"             # the affine dense launch diet (bit-identical on Metal); 1 only when its lane arm proved identical texts and a shorter round
# ===== END FINAL DEFAULTS =====
# 2026-06-04: libp2p -> zenoh migration (exo #2132) renamed this env var.
# main.py hard-errors if the old EXO_LIBP2P_NAMESPACE is even present.
: "${EXO_ZENOH_NAMESPACE:=MAC_STUDIO_CLUSTER}"
: "${EXO_PP_DRAFT_MODEL=$HOME/.exo/models/mlx-community--Qwen3.5-0.8B-MLX-8bit}"
# To fully disable ALL speculative decoding (PP-mode DSpark/MTP/chained-MTP/
# classic-draft-model, AND Tensor-mode MTP), set EXO_SPECULATIVE=0. This
# used to require a SEPARATE EXO_PP_SPEC_DISABLE=1 flag (which emptied
# EXO_PP_DRAFT_MODEL and set EXO_SPECULATIVE=0 together) because
# EXO_SPECULATIVE=0 alone did NOT actually disable PP-mode speculation --
# it only gated whether DSv4's own native MTP head got loaded ON TOP of an
# already-active PP-spec session; PP_spec_active itself was driven purely
# by EXO_PP_DRAFT_MODEL being non-empty (its default), independent of
# EXO_SPECULATIVE. Removed 2026-07-26: EXO_SPECULATIVE is now a real
# master switch (batch_generate.py's __post_init__ gates _pp_spec_active
# on `use_speculative and draft_path`, not draft_path alone), so the
# separate disable flag was pure redundancy once that bug was fixed.
# DSv4-Flash sweet spot is 256 (251 tok/s vs 152 at 4096) per
# dsv4_prefill_chunk_size_curve memory. Smaller chunks also produce
# more chunk-boundary cache snapshots, which is what the prefix-cache
# uses to serve mid-prompt partial-prefix hits across requests.
# Lowered 256 -> 128 on 2026-05-11: c=1 100K sweep showed -38% wall and
# +65% prefill tok/s vs 256, decode unchanged, quality (needle-in-haystack)
# preserved. See docs/fork-notes.md "DSv4 c=1 100K tuning May 11".
# 2026-06-13: REVERTED to 128. The 256 default was committed off a measurement
# artifact (the prefill harness scraped a stray 'Prefill complete' log line and
# reported a phantom ~317 tok/s). Re-measured with a fixed, wall-cross-checked
# harness: chunk 256 = ~118-172 tok/s (a REGRESSION), chunk 128 + seq-split =
# ~274-288 tok/s (the real, verified win). So 128 stays the default. OPT-4's
# sparse-SDPA tiling code remains (gated, harmless at tile 128) but the 256
# super-chunk is NOT a win on this hardware. Override via env.
# 2026-07-01: RE-RAISED to 256 — the regression above predates PREFILL_
# ARGPARTITION. With argpartition ON (default below), the indexer topk no
# longer argsorts (B,256,P) rows per chunk, which was the L-scaling term that
# made 256 lose. Client-side WALL-CLOCK A/B at 100K ctx (bench/
# ab_probe_tier1.py, time-to-first-token over 76213 real tokens, no log
# scraping): 128 = 289 t/s, 256 = 353 t/s (+22%), 512 = 293 t/s (regression
# — OPT-4 gathered-tensor tiling overhead dominates). Needle + BOS-spam
# gates clean. 512 stays a non-default override.
# Streamed routed experts (EXO_DSV41_STREAM_SLOTS) stage a whole layer of experts per prefill chunk (layer-major scratch fill, ~35-50 s per chunk on 33K prompts at
# 2048, measured 2026-12-17: 884 s TTFT vs 145 s resident), so the staging is amortised over bigger chunks.
if [ -n "${EXO_DSV41_STREAM_SLOTS:-}" ] && [ "${EXO_DSV41_STREAM_SLOTS}" != "0" ]; then : "${EXO_PREFILL_STEP_SIZE:=8192}"; fi
: "${EXO_PREFILL_STEP_SIZE:=4096}" # 2026-12-19 FLIPPED to 4096 (two reps per size at 491K: mean client prefill rate 291 -> 310 tok/s, a ~1.8K-row delta is one chunk either way; peak 110.2 GiB under the 111.3 GiB gc trigger; forced-output prompts give the same text at 3.86 vs 3.85 tok/round; dsv41/session.py::choose_prefill_step still caps the step at EXO_PREFILL_TRANSIENT_BUDGET_MB / offset, so deeper sessions fall back by themselves). Earlier: 2026-10-06 RETESTED, REVERTED: on the M2/sparse stack 4096 measured +2.0% shallow (160K) but -0.9% at 750K and -0.3% at 1M (policy keeps 4096 out to ~600K offset; the big-chunk transient hurts exactly where production lives). The old "4096 breaks quality" claim WAS falsified (battery CLEAN at 350K) -- the reason to keep 2048 is now PERFORMANCE at depth, not quality. =4096 remains a valid shallow-workload override.
# Context-adaptive prefill chunk sizing (2026-06-21). At LOW context, larger
# chunks (256) amortize the ~390ms per-chunk fixed overhead (43 layers x kernel
# launches x RDMA all_sum x eval x clear_cache) — +39% throughput at 100K. But
# at HIGH context the indexer scores transient (B, H=64, L, P) scales with both
# chunk size L and pooled P, so 256-chunk is -30% at 380K vs 128. The adaptive
# logic in mlx_lm stream_generate starts at EXO_PREFILL_STEP_SIZE (low ctx) and
# shrinks to EXO_PREFILL_STEP_SIZE_HIGH_CTX past EXO_PREFILL_STEP_SIZE_CROSSOVER.
# Defaults: high-ctx unset => fixed step (unchanged behavior). Set both to enable.
#
# ENABLED 2026-09-23 to attack the deep-context memory overshoot. Rationale:
#   * The deep-context decode collapse (565-638K: 12.04-13.12 t/s, page-ins
#     39,930-66,003, peak 117.88-123.80 GB against a 115.4 GB wired limit) is
#     driven by total footprint, and the reconciled budget at 638K is
#     ~104 GB fixed + 16.63 GiB retained leaves + ~9 GB prefill transient.
#   * The transient is the only term that is neither fixed nor required, and it
#     is exactly what this mechanism shrinks: the (B, H=64, L, P) indexer score
#     transient scales with chunk size L AND pooled P.
#   * We were running 2048-token chunks at 638K. The comment above already
#     measures 256-chunk as -30% vs 128 past 380K -- i.e. at 8x smaller than
#     what we shipped. The transient scales with L, so this regime is the worst
#     case for both throughput AND peak memory.
#   * 128 is the documented high-ctx default named by the code itself.
# No wedge risk (two env vars); revert by unsetting both.
#
# CROSSOVER REVISED 200000 -> 500000 (2026-09-23, after review). The 200000
# value above is the code's documented default, but it was chosen for a
# throughput/memory-bandwidth concern, NOT for the collapse. Measured transient
# scaling (transient ~ 8 bytes x L x P, cross-checked against this session):
#     depth   2048-chunk transient   128-chunk transient
#    250,000        1.02 GB               0.06 GB
#    500,000        2.05 GB               0.13 GB
# At 250K a 2048-chunk transient is ~1 GB against a 87-107 GB baseline and a
# 115.0 GB limit -- no risk. So shrinking at 200K buys ZERO safety there while
# paying 16x more chunk boundaries (~1950 chunks vs ~122 at 250K) in the exact
# regime the user asked to speed up (250K > 30 t/s). Setting the crossover at
# 500K keeps the shrink where the collapse actually lives (565-640K tonight)
# and leaves 250K on the cheap large chunks.
# (Independent review recommended 450-500K; 500K chosen as the conservative
# end, and it is the round number matching the user's stated target cliff.)
: "${EXO_PREFILL_STEP_SIZE_HIGH_CTX:=128}"
: "${EXO_PREFILL_STEP_SIZE_CROSSOVER:=500000}"
# Clear MLX Metal buffer cache every N prefill chunks (default 1 = every chunk,
# original behavior). Setting N>1 amortizes the allocator release/re-acquire
# overhead across chunks — each clear_cache forces the Metal allocator to drop
# its pooled buffers, which then get re-allocated on the next forward pass.
# At 1024 tokens/chunk across a 500K prefill that's ~500 cycles. N=4 or 8 cuts
# this to ~125 or ~63 cycles. Memory grows by at most (N-1) chunks' worth of
# intermediates between clears (MLX's pool reuses freed buffers). Zero quality
# risk — purely an allocator timing lever.
: "${EXO_PREFILL_CLEAR_CACHE_INTERVAL:=1}"
# Balanced causal seq-split (default 1). Interleaves query row assignment
# across nodes so each node's total causal attention FLOPs are balanced
# (~1.67x ratio vs 3.0x for contiguous bands). Eliminates the straggler that
# stalls all_gather waiting for the node with heavier causal work. Zero
# quality risk — bit-identical math. Kill switch: =0 restores contiguous.
: "${EXO_DSV4_SEQSPLIT_BALANCED:=1}"
# Sparse SDPA tile size (default 128). Tiles the L dimension of sparse
# attention into chunks of this size to keep the gathered tensor small.
# Set to 0 to disable tiling (one SDPA call per layer — bigger GEMMs,
# fewer dispatches). Test: Fable 5 suggested batching may cut dispatch
# overhead with zero custom Metal.
: "${EXO_DSV4_SPARSE_SDPA_TILE:=128}"
# DSv4-Flash seq-split (all_gather batch-safe fix, mlx-lm 8a9cdee).
# Default ON — verified clean quality + throughput at B=2 100K-500K
# (docs/b2-mtp-resolution-2026-06-24.md). Without it, B>1 concurrent
# prefill scrambles streams via the rank-major all_gather reshape.
: "${EXO_DSV4_SEQ_SPLIT:=1}"
# Batched prefill across all queued tasks. Default ON 2026-05-08 after Phase 5
# cluster validation: c=2 100K MTP=0 went from 7.7 → 13.0 tok/s/stream (+69%)
# with both streams symmetric (no serialization tax remaining). c=1 path falls
# through the heterogeneity gate untouched. Memory: c2_batched_prefill_results_2026_05_08.md.
: "${EXO_DSV4_BATCHED_PREFILL:=1}"
# Rendezvous window: how long the runner waits for additional concurrent
# tasks after the first one arrives, before kicking off prefill. Adds the
# same delay to c=1 first-token. 200ms was the original empirically-validated
# default (50ms / 100ms: cross-rank libp2p broadcast jitter caused m4-1 and
# m4-2 to rendezvous on different iterations, so agree_on_tasks gated to the
# intersection and batched never fired).
# 2026-09-04: default changed 200 -> 0 after perf-campaign-2 R7/R9/R10.
# R10's pre-registered residual-latency gate PASSED: pooled short-prompt
# residual gap = 224.4ms, RV=0 lower, inside the pre-registered [150,250]ms
# band (R9 showed raw TTFT was confounded by an arm-independent in-prefill
# compute term; R7 first saw the effect but was inflated by that confound).
# V4 c>=2 rationale: the window only pays off once 2+ requests can batch
# together — at concurrency 1 it is pure added latency, hence 0 by default.
# KEPT (not removed) so multi-request workloads can restore it by setting
# EXO_BATCHED_PREFILL_RENDEZVOUS_MS=200 in the environment.
: "${EXO_BATCHED_PREFILL_RENDEZVOUS_MS:=0}"
# Optional mlx-lm profiler hook. Comma-separated variants:
#   spans         — per-span wall-time accumulator (was EXO_MINIMAX_TRACE)
#   layer_memory  — per-layer Metal memory snapshots (was EXO_PROFILE_LAYERS;
#                   EXO_PROFILER_LEVEL=2 also snapshots before each layer)
# Unset ⇒ all hook calls in mlx-lm short-circuit to no-ops.
#
# SPANS ENABLED 2026-09-23 to profile the 250K decode gap. Rationale: the 250K
# shortfall (28.99/27.70 t/s vs 34.1 at 30K) was isolated to CYCLE COST
# (+22.9% ms/cycle, 56.5 -> 69.5) with acceptance flat (-3.5%). Every candidate
# lever is now closed by measurement: FENCE_ASYNC already live; stale top-k reuse
# falsified (0.42 overlap at depth, docs/target-b-topk-overlap-*); INDEX_TOPK<512
# forbidden (skill #49); FENCE_EVERY_N_LAYERS 4->8 worth only ~+0.7 t/s and costs
# c=2 bistability. So the remaining question is WHICH per-cycle term carries the
# +22.9%, and guessing further is not acceptable -- it needs a span profile.
#
# 'spans' is a per-span wall-time accumulator and emits the breakdown for the
# named sites, which is exactly the granularity required:
#   indexer.score, indexer.topk, attn.indexer, attn.compressor, attn.sdpa,
#   attn.mask, attn.kv_cache, moe.switch_mlp, moe.gate, moe.all_sum, ...
# It answers directly whether the depth-scaling cost sits in indexer scoring
# (the O(context) term) or elsewhere.
#
# CAUTION (documented): span profiling MUST mx.eval at bracket closes or lazy
# eval bills deferred compute to the wrong phase -- that is handled at the
# instrumented sites. Profiling adds wall-time overhead, so DO NOT compare
# throughput numbers measured with this on against the 27-29 t/s baseline;
# use it for ATTRIBUTION only, then unset it for benchmarks.
# Set EXO_PROFILER=spans to enable for an attribution run. LEFT UNSET BY DEFAULT
# on purpose: profiling adds wall-time overhead, so leaving it on would silently
# contaminate every future throughput measurement. Enable it for one run, read
# the attribution, then restore the empty default.
: "${EXO_PROFILER:=}"
: "${EXO_PROFILER_LEVEL:=1}"
: "${EXO_MEMORY_PROFILE_PATH:=}"
: "${EXO_MEMORY_PROFILE_INTERVAL:=256}"
: "${EXO_TRACEMALLOC_PATH:=}"
: "${EXO_TRACEMALLOC_INTERVAL:=2000}"
: "${EXO_TRACEMALLOC_TOP_N:=20}"
: "${EXO_MLX_CLEAR_CACHE_INTERVAL:=64}"
: "${EXO_GC_COLLECT_INTERVAL:=0}"
: "${EXO_MALLOC_RELIEF_INTERVAL:=0}"
: "${EXO_LAYER_EVAL_INTERVAL:=1}"
: "${EXO_DRAFT_KV_WINDOW:=4096}"
: "${EXO_TURBOQUANT:=}"
# KV_CACHE_BITS and TURBOQUANT are mutually exclusive — TurboQuant does its own quantization
# Default 0 (bf16 KV, no quantization) — chosen 2026-05-09 for QUALITY safety:
# 4-bit KV introduces quantization noise into cached K/V values; even though
# SDPA scores are computed in higher precision, cached K/V quant errors
# compound across attention. Per `feedback_kv_cache_quality_risk.md`, prod
# deployments must use bf16 KV; the perf delta vs 4-bit is ~4% at c=2 100K
# DSv4 sparse-attention (4-bit faster on bandwidth pressure but quant
# noise hurts accuracy). Override to a positive N only for memory-
# constrained deploys near the 124 GB wired-limit ceiling.
if [ -n "$EXO_TURBOQUANT" ]; then
  EXO_KV_CACHE_BITS=""
else
  : "${EXO_KV_CACHE_BITS:=0}"
fi
: "${EXO_COMPUTE_DTYPE:=bf16}"
# 2-pass SDPA block count override (MLX PR #3455). Empirical sweet-spot
# 88 on MiniMax (+6.5% decode at 50K), but slight regression on DSv4
# (-0.5% across c=1..8) — DSv4's sparse-index compressor attention
# has a different access pattern than MiniMax's full SDPA. Leave unset
# globally; benchmark and override per-model when needed.
: "${MLX_SDPA_BLOCKS:=}"
: "${EXO_SPECULATIVE_GAMMA:=3}"
# Per-model gamma override for the Qwen3.5-style MTP path (Qwen3.6). Its
# dedicated head is trained with block_size=3, so it sustains a deeper draft
# chain than DSv4's depth-1 head — default γ=3, independent of the DSv4
# EXO_SPECULATIVE_GAMMA above.
# NOTE (2026-08-27): DSv4 default raised 2→3 to match the promoted DSpark MTP
# production baseline (24-run verdict @100K was measured at γ=3; see
# docs/dspark-mtp-production-baseline-2026-08-27.md).
: "${EXO_QWEN_SPECULATIVE_GAMMA:=3}"
# Eagle K (MTP top-K soft-emb mixture, K=1 fast-path / K>1 mixture path).
# Promoted to K=8 default 2026-05-24 after the no-renorm fix at
# mtp_module.py:715-729 (commit 2d8d5efc) lifted c=1 100K decode from
# 28.80 ± 0.10 t/s to 29.04 ± 0.07 t/s (+0.83%, Welch t=6.19, p<0.001).
# Quality preserved (needle ✓, BOS=0, bistability=0). See
# .hermes/plans/2026-05-24_w3_K8_norenorm_results.md.
#
# DORMANT IN PRODUCTION (confirmed 2026-08-22, see
# docs/roofline-sanity-check-inputs-confirmed-2026-08-22.md): this tunes
# the classic single-MTP-head chained draft path, which is separate from
# DSpark (see EXO_DSV4_DSPARK above). Live production config runs
# EXO_DSV4_MTP=0 (classic MTP disabled -- DSpark was meant to fully
# replace it, per the comment above EXO_DSV4_DSPARK), so this K value has
# no effect on current decode. Left at its tuned default in case classic
# MTP is ever re-enabled as a DSpark fallback.
: "${EXO_DSV4_MTP_EAGLE_K:=8}"
# MTP tie-break losslessness fix: DEFAULT OFF (2026-06-09). This was a BAND-AID
# for an upstream bug that is now fixed at the root, and on the canonical affine
# DeepSeek-V4-Flash checkpoint it CORRUPTS output.
#
# History: the batched L>1 spec-VERIFY forward used to be numerically inaccurate
# (hand-rolled bf16 split-softmax), so its argmax flipped vs a sequential decode
# at tied logits → spurious </think> / degeneration. The tie-break (deterministic
# lowest-id-within-eps on the bonus token, eps=0.5) papered over that on the OLD
# bundled-MTP checkpoint, whose logits were sharp enough (top-2 gap > 0.5) that
# the eps window only ever caught genuine ~1ulp ties.
#
# Two things changed: (1) upstream mlx-lm 491f6fe/5b00004 routes the L>1 verify
# through the accurate fp32 fused sparse SDPA — verify argmax is now bit-faithful
# to a clean reference forward (confirmed cycle-by-cycle via EXO_DSV4_MTP_REFCHECK:
# verify_argmax == reference_argmax every cycle). The flip the tie-break existed
# to fix no longer happens. (2) The canonical affine checkpoint has FLATTER logits
# (observed top-2 gaps 0.375–0.5), so eps=0.5 now captures the true argmax PLUS
# lower-id distractor tokens and the "pick lowest id" rule emits the WRONG token
# every cycle (e.g. true argmax 111467 → emitted 68599), cascading into total
# garbage ("petabits", Burmese unicode) at 0% draft acceptance.
#
# Root-cause fix = trust the now-accurate verify argmax; leave the tie-break off.
# (If a genuine ~1ulp tie cascade ever resurfaces, re-enable with an eps on the
# order of a bf16 ulp at logit scale, ~1e-2 — NOT 0.5.)
: "${EXO_DSV4_MTP_TIEBREAK_FIX:=0}"
: "${EXO_DSV4_MTP_TIEBREAK_EPS:=0.5}"
# Greedy accept-rule alignment (2026-07-10): argmax over logsumexp-normalized
# logprobs (the MTP-off generator's rule) instead of raw verify_logits for the
# temp=0 accept/bonus decisions — removes the near-tie trajectory divergence
# between MTP-on and MTP-off (the mismatch the retired tie-break fix papered
# over). Default OFF until the byte-equality gate + DSML battery pass.
: "${EXO_DSV4_MTP_ACCEPT_LOGPROBS:=1}"
# Regime-b double-rollback fix (2026-07-10): in the pool-flush rollback path,
# restore snapshotted pools AFTER the blanket trim (the legacy order let
# CacheList.trim re-trim the just-restored pools, corrupting the compressed
# pool by a row on every flush-straddling rejection). Default OFF until the
# byte-equality gate + battery pass.
: "${EXO_DSV4_POOL_RESTORE_AFTER_TRIM:=1}"
: "${EXO_DSV4_POOL_SNAPSHOT_BATCH:=1}"
# Rowseq per-row decode masks + unified spec-state rollback (2026-07-10):
# with these + POOL_SNAPSHOT_BATCH + ACCEPT_LOGPROBS, the MTP verify cycle
# is bitwise-faithful to sequential decode on the REAL batch cache classes
# (ldiff_cycles 9/9 CLEAN incl. wrapped rings). Default OFF until the
# serving byte-equality gate + battery pass.
: "${EXO_DSV4_ROWSEQ_ROWMASK:=1}"
: "${EXO_DSV4_SPEC_STATE_RESTORE:=1}"
: "${EXO_DSV4_SPEC_CACHE_ROLLBACK:=1}"
: "${EXO_DSV4_SPEC_CACHE_ROLLBACK_C2:=1}"
: "${MLX_GEMV_BATCH_INVARIANT:=1}"
# Steel-level batch invariance (generalized collapse, M*N tiles, split-K
# off): required before re-enabling spec at c>=2 (kernel layer is proven
# bitexact with it, mlx ac73d0c9) but costs ~5% c=1 decode and the c>=2
# spec corruption ALSO has an unresolved serving-logic component
# (2026-07-11 probe: degens persist on the bitexact build), so keep off
# until that lands. Flip together with EXO_DSV4_MTP_C2_MAX_CTX=0.
# 2026-07-12: default ON — the vec+ROWSDPA=3 champion's identity legs
# (gold gate vs loop and vs MTP-off) were validated with steel-BI=1.
# The ~5% c=1 decode cost noted above is absorbed by the vec win
# (33.7 vs 29.5 net). Set =0 only with EXO_DSV4_VERIFY_ROWSEQ_VEC=0.
# NOTE 2026-09-04 (campaign 2 round 7): the c>=2-only framing above is
# INCOMPLETE. The knob's actual mechanism is GEMM batch-invariance /
# bit-exactness, not a c>=2-specific feature -- it is potentially
# load-bearing for c=1 correctness too, since the M=4 batched
# speculative-verify rows must remain bitwise equivalent to sequential
# decode. Do NOT flip this to 0 on the strength of the c>=2 framing
# alone; any change requires a byte-identity gate (verify batched-vs-
# sequential decode bitwise equivalence) before it ships. Value
# unchanged by this note -- stays 1.
: "${MLX_STEEL_BATCH_INVARIANT:=1}"
# EXO_DSV4_ROWSEQ_FULLBLOCK / _MOE_PARTS_ROWSEQ: DEFAULT RE-ENABLED
# 2026-08-02 -- CONFIRMED FIX for the DSpark self-doubt-loop bug (see the
# EXO_SPECULATIVE comment below for the full root-cause writeup). Together
# with the already-default EXO_DSV4_VERIFY_ROWSEQ, these make DSpark's (and
# MTP's) L>1 verify forward bitwise-equivalent to L sequential decode
# steps, closing the numerics drift that was letting the model see a
# subtly different view of its own context at self-verification decision
# points. Confirmed live: 2x identical temp=0 reruns of the failing
# math_digit_sum repro converged cleanly (finish_reason=stop, correct
# answer) at both attempts, vs the prior 18-24x repetition that never
# terminated.
#
# 2026-08-04 UPDATE: EXO_DSV4_ROWSEQ_FULLBLOCK_MOE=1 (per-rowing the ENTIRE
# MoE ffn -- gate+switch+shared+combine) was the original fix but its cost
# is real: forcing the expensive expert-gather (switch_mlp) per-row instead
# of batched scales verify-step cost with block_size, capping DSpark's
# throughput at parity with plain sequential decode regardless of draft
# quality (confirmed: raising draft acceptance from ~64% to 85-97% via the
# DSpark native-head fix produced ZERO throughput gain under FULLBLOCK_MOE
# -- see exo-perf-tuning skill). An offline bisect (4300 real captured
# verify-block activations across both nodes, EXO_DSV4_MOE_ISOLATION_DUMP)
# found the numerics divergence lives ONLY in shared_experts -- gate and
# combine are innocent (same ~15.6% divergence rate as fully-batched), and
# critically switch_mlp (the expensive expert-gather) is ALSO innocent (same
# divergence rate batched or not). EXO_DSV4_MOE_PARTS_ROWSEQ=shared alone
# reduces the divergence rate to 0.023% (1/4300, noise-floor) vs 0% for the
# full per-row fix -- confirmed correctness-clean live (math_digit_sum
# repro: finish_reason=stop, correct answer, 0 repetitions; tool-calling
# smoke test: clean). NOTE: this is NOT literally bitwise-lossless like
# FULLBLOCK_MOE=1 was (a 1-in-4300 residual divergence remains, vs 0) --
# if the self-doubt loop or any other verify-drift symptom EVER reappears
# in production, that residual is the first thing to re-audit (bisect
# further within shared_experts' own sub-ops, or fall back to
# FULLBLOCK_MOE=1). Throughput: 27.48 tok/s mean vs FULLBLOCK_MOE's 24.54
# (+12%) and vs DSpark-off's 24.68 baseline (+11%) -- DSpark now beats
# sequential decode for the first time on this fork. shared_experts is a
# small dense MLP (no expert-weight bandwidth cost per row), so per-rowing
# it is nearly free while switch_mlp stays batched at its full efficiency.
# NEW DEFAULT: FULLBLOCK_MOE=0 + MOE_PARTS_ROWSEQ=shared. Set
# MOE_PARTS_ROWSEQ=gate,switch,shared,combine (or FULLBLOCK_MOE=1) to
# revert to the fully-lossless-but-slower prior default if ever needed.
: "${EXO_DSV4_ROWSEQ_FULLBLOCK:=1}"
: "${EXO_DSV4_ROWSEQ_FULLBLOCK_MOE:=0}"
: "${EXO_DSV4_MOE_PARTS_ROWSEQ:=shared}"
# Long-ctx verify losslessness (2026-07-10, supersedes the 07-09 MTP_MAX_CTX
# =65536 + TIE_REVERIFY stopgap). Root cause of the DSML tool-call corruption
# (</｜DSML｜inv> class): an L>1 batched verify forward is NOT equivalent to
# L sequential steps — rotating-KV in-place writes truncate earlier rows'
# windows, pool flushes become visible to all rows at once, and the indexer
# score GEMM's M=L reduction order flips near-cutoff top-k membership;
# cumulative drift reached ~1.7 logits @115K and flipped near-tied structural
# tokens. REAL FIX: EXO_DSV4_VERIFY_ROWSEQ (deepseek_v4.py) runs verify
# attention per row with per-row cache updates — bitwise-sequential (ldiff
# harness: 0.0 divergence @4K/32K/131K). Row-seq costs ~1.6x vs classic
# batched verify at short ctx (extra dispatches + TP all_reduces), so it
# arms only at ROWSEQ_MIN_CTX+, where the drift demonstrably corrupts and
# where attention compute dominates the dispatch overhead.
# TIE_REVERIFY stays default-OFF: its trim+refeed primitive is unsound at
# pool-flush cycles (see dsv4_mtp.py step-5 warning); superseded by row-seq.
: "${EXO_DSV4_MTP_MAX_CTX:=0}"
: "${EXO_DSV4_MTP_TIE_REVERIFY:=0}"
: "${EXO_DSV4_VERIFY_ROWSEQ:=1}"
: "${EXO_DSV4_VERIFY_ROWSEQ_MIN_CTX:=0}"
# EXO_DSV4_VERIFY_BATCH (default ON, 2026-08-27 PROMOTED to production):
# depth-gated batched verify. When 1 (and ctx >= EXO_DSV4_VERIFY_BATCH_MIN_CTX),
# the verify forward runs the corrected batched M=4 path (the pre-rowseq
# batched forward, reintroduced 2026-08-27) — all 4 verify rows through one
# batched call per layer. Below the depth gate, rowseq runs unchanged
# (byte-identity at short ctx). Rationale: the base decode is nondeterministic
# at depth (MLX Metal dispatch drift, ~0.6-logit run-to-run), so the batched
# path's small drift is within the base's own envelope (G0'' bar: 74.7% drift
# <= base-vs-base 99.3%). 24-run paired verdict @100K: +36.7% median tok/s
# (CI +28.3..+51.0), 12/12 paired wins, acceptance 2.250 parity, verify
# 83.8->60.6ms, C_s 3.20->2.14. See docs/dspark-mtp-production-baseline-2026-08-27.md.
: "${EXO_DSV4_VERIFY_BATCH:=1}"
# EXO_DSV4_VERIFY_BATCH_MIN_CTX (default 8192, 2026-08-27 depth gate): the
# verify-batch path only activates when ctx length >= this threshold. Below
# it rowseq runs unchanged (byte-identity at short ctx). At/above it the
# batched path activates — the base decode is nondeterministic at depth so
# the batched path's small drift is acceptable (G0'' bar, not bitwise).
: "${EXO_DSV4_VERIFY_BATCH_MIN_CTX:=8192}"
# EXO_SPECULATIVE default is set after DSV4_ENABLED is known — see below.
# Runner QoS pin — disabled by default. Benchmarking showed that pinning
# all runners to user_initiated causes Metal command-queue contention at
# c>=6, producing a 16% per-request regression and 25% bad-run rate.
# macOS dynamically adjusts priorities better than a static pin.
: "${EXO_RUNNER_QOS:=off}"
: "${LOG_LEVEL:=INFO}" # DEBUG measurably slows serving (session 3)

# DeepSeek V4 Flash (~100 GB/rank at 6-bit): 158B total / 13B activated, hybrid
# Compressed Sparse Attention + sliding-window=128, 1 KV head, 1M context via
# YARN. The cluster's primary model. Set DSV4_ENABLED=0 to skip.
# PRODUCTION checkpoint, not the preview. Was
# mlx-community/DeepSeek-V4-Flash (a stale PREVIEW checkpoint) until
# 2026-08-15, which forced every real invocation to override
# DSV4_MODEL_ID by hand and silently ran the preview whenever someone
# forgot. That is not cosmetic: preview and production produce
# DIFFERENT PP layer splits and therefore different cross-rank parity --
# exactly what hid the Section 45 advance-budget deadlock from Section
# 40's investigation (Section 49's "still open" item 2).
# 2026-10-01: default is DeepSeek-V4.1-Flash (EXL3 2.9bpw, dedicated dsv41
# engine; measured 27.4 tok/s through exo). Previous default, still supported:
# DSV4_MODEL_ID=deepseek-ai/DeepSeek-V4-Flash-Vision-Exp
: "${DSV4_MODEL_ID:=dealignai/DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw}"
: "${DSV4_ENABLED:=1}"
# DEFAULT ON 2026-07-23: Pipeline sharding + PP DSpark speculative decode is
# now the validated production config (see refs/pp-dspark-required-flags-
# and-poolingcache-fix-2026-07-20.md, FIFTEENTH-SIXTEENTH UPDATE) — clean
# 5-level context stress sweep (2K-250K tokens, 11 requests back-to-back),
# zero stalls/crashes/OOM, 100% needle-recall, 27-33 tok/s decode. This
# was the launch default until 2026-08-16. Trade-off: Pipeline mode is
# SINGLE-REQUEST-ONLY (no concurrent requests, no mid-decode
# cancellation) — start_cluster.sh force-sets
# EXO_MAX_CONCURRENT_REQUESTS=1 whenever DSV4_SHARDING=Pipeline, so that
# is enforced automatically, not just documented.
#
# DEFAULT FLIPPED BACK TO Tensor 2026-08-16 (design doc Sections 107-108).
# TP is the only layout that satisfies concurrency + cancellation +
# MTP/DSpark + decode throughput at once, and those are stated
# requirements. The PP-prefill/TP-decode hybrid was evaluated and
# dropped: the two weight layouts cannot be co-resident on 128GB nodes
# (~125.4GB of 128GB), so it would need a per-request sequential weight
# swap costing ~18.7s/rank plus ALL cross-phase concurrency, to buy ~11%
# on a cold 500K request and nothing at all on follow-up turns.
# Set DSV4_SHARDING=Pipeline explicitly for single-request PP work.
: "${DSV4_SHARDING:=Tensor}"
# The classic small-draft-model speculation path (EXO_PP_DRAFT_MODEL,
# Qwen3.5 0.8B) has an incompatible tokenizer with DSv4 -- drafted tokens
# come back as gibberish when verified through DSv4 logits, so it's never
# used as DSv4's speculation mechanism (see pp_speculation.py's
# _has_dspark gate). DSpark (below) is DSv4's own native draft head and
# is unaffected by this -- it's the mechanism EXO_SPECULATIVE=1 actually
# enables for DSv4.
if [ "${DSV4_ENABLED}" = "1" ]; then
  # DEFAULT RE-ENABLED 2026-08-02: DSpark's self-doubt-loop bug (found
  # 2026-07-26, disabled since) is FIXED and re-validated. Root cause
  # confirmed via a systematic elimination sweep (2026-07-31/08-02
  # session): NOT the documented BOS-spam/cache-wraparound bug (ruled
  # out -- zero wrap events across a full failing run), NOT numerics-
  # divergence/near-tie (ruled out -- live logit-margin capture showed
  # a confident mean ~9 logits at every self-doubt transition point,
  # nowhere close to a tie), NOT unique to DSpark specifically (the
  # SAME loop reproduced under classic draft-model spec AND plain
  # chained-MTP, both without DSpark's context-conditioning side
  # channel) -- it was DeepseekV4's well-known "L>1 batched verify !=
  # L sequential decode steps" numerics-drift class (see
  # EXO_DSV4_VERIFY_ROWSEQ's comment in deepseek_v4.py -- the SAME
  # mechanism previously root-caused for MTP's tool-call-corruption
  # bug at long context). EXO_DSV4_VERIFY_ROWSEQ alone (already
  # default-on) fixes the attention-layer piece but is insufficient on
  # its own for the self-doubt loop; EXO_DSV4_ROWSEQ_FULLBLOCK +
  # EXO_DSV4_ROWSEQ_FULLBLOCK_MOE (below, now also default-on) close
  # the remaining hc-adjacent-ops and MoE divergence, making DSpark's
  # verify forward bitwise-equivalent to sequential decode. Confirmed
  # live via 2x identical temp=0 reruns of the original failing prompt
  # (math_digit_sum, 8000-token budget): clean convergence both times
  # (finish_reason=stop, correct boxed answer, vs the prior 18-24x
  # "sum is X?" repetition that never terminated), ~24 tok/s (within
  # the documented 27-33 tok/s DSpark range -- FULLBLOCK's per-row
  # overhead is real but modest, not a regression to plain decode
  # speed). Set to 0 to fall back to sequential-only decode.
  : "${EXO_SPECULATIVE:=1}"
  # DSv4 FUSION/COMPILE PATHS — DISABLED 2026-06-18 (correctness > ~3-4% perf).
  # All three batch-mis-specialize at batch_size>1: with any of them ON, a
  # concurrent (BS>1) MTP verify forward produces repetition-biased logits,
  # collapsing one stream into a deterministic period-6 prompt-echo loop that
  # trips the degeneration kill-switch (HTTP 500 on every concurrent request).
  # Proven (historical, pre-removal): with all three =0, BS=2 MTP-on is CLEAN
  # (0 errors, 0 degeneration); with them ON, BS=2 degenerates every
  # iteration. Combined perf they bought (historical) was only ~3-4%
  # (FUSED_MOE +1.2%/+1.1%, COMPILE_FFN +1.3% c=2, COMPILE_LAYER incremental)
  # — not worth breaking concurrent serving.
  # NOTE 2026-09-04 (campaign 2 round 7): these three are now NO-OPS. The
  # wiring was REMOVED ENTIRELY (not just defaulted off) on 2026-06-18 --
  # see src/exo/worker/engines/mlx/auto_parallel.py ~L110-119 -- and the
  # fused/compiled method bodies in mlx-lm's deepseek_v4.py were likewise
  # removed. There are zero os.environ/getenv reads of EXO_DSV4_FUSED_MOE,
  # EXO_DSV4_COMPILE_FFN, or EXO_DSV4_COMPILE_LAYER anywhere in live
  # src/exo/ or mlx-lm/mlx_lm/ code. Setting any of these =1 re-enables
  # nothing; the knobs are retained here only because the campaign record
  # references them. Do not read the "set any of these =1 to re-enable"
  # framing below as still true -- it describes intent as of the original
  # 2026-06-18 disable, before the wiring itself was deleted.
  # Full diagnosis: skills/.../references/dsv4-mtp-batch-degeneration-and-
  # diagnosis-2026-06-17.md (UPDATE9). Also fixed two real sampling bugs this
  # session (per-request temp 1b443098, residual correction 6cd30df9).
  : "${EXO_DSV4_FUSED_MOE:=0}"
  : "${EXO_DSV4_COMPILE_FFN:=0}"
  : "${EXO_DSV4_COMPILE_LAYER:=0}"
  # Cross-rank fence cadence during decode.
  #
  # 2026-05-17 update — REQUIRED for gamma>=2 MTP stability:
  #   fence=43 (one fence per forward) on gamma>=2 builds up an 86-deep
  #   chained-collective dependency in the GPU/comm-stream command buffer
  #   (43 layers x 2 all_sums per layer). Each chained all_sum is gated
  #   on the previous one peer CQE; tail-stall probability accumulates per
  #   cycle and collapses gamma=2 decode into ~30-50% bistability at iter 2+.
  #   fence=8 (~5 fences per 43-layer forward) breaks the chain into shorter
  #   independent segments. Verified 2026-05-17 by 5-iter gamma=2 c=1 100K
  #   bench: mean=31.5 t/s sigma=0.15, bad_rate=0/5. Beats gamma=1 champion
  #   (30.4 mean) by +1.1 t/s while maintaining stability.
  #
  # Throughput vs stability tradeoff sweep (2026-05-11 historical, gamma=1):
  #   fence=1  -> 15.4 tok/s   fence=4  -> 16.9   fence=8  -> 17.0
  #   fence=16 -> 17.3         fence=43 -> 17.4 (asymptote)
  # Note: those numbers predate the current decode champion (30.5).
  #
  # gamma=2 stability sweep (2026-05-17):
  #   fence=1  -> 28.2 stable    (high fence overhead)
  #   fence=8  -> 31.5 stable    (c=1 best stable throughput)
  #   fence=43 -> bistable (10.9-31.6 t/s, ~30% stall rate)
  #
  # gamma=2 c=2 100K stability sweep (2026-05-22):
  #   fence=2  -> bistable (iter 1: 22.90)        (over-fenced)
  #   fence=4  -> 34.18 mean sigma=0.05 (4/5 clean)  <-- SELECTED for c=2
  #   fence=8  -> bistable (2-3/5 iters at 22 agg)
  # The c=2 stable-decode regime needs SHORTER fence segments than c=1
  # because B=2 doubles per-collective payload size, raising peer-CQE
  # tail probability per call. fence=4 keeps the 43-layer chain in
  # ~11 fence segments (vs ~6 at fence=8), enough to push per-cycle
  # stall probability below threshold. Cost: ~0.7 t/s on c=1 (29.7 ->
  # ~29.0) from extra GPU syncs — acceptable to unlock c=2 stability.
  #
  # Set to 1 to revert to per-layer fences (slower but maximally stable).
  # Set to 8 to recover c=1 ceiling at the cost of c=2 bistability.
  # Set to 43 only when running gamma=1 (where the chain depth is harmless).
  # DEAD IN THE DSv4.1 DECODE PATH (verified 2026-10-22): the value is
  # threaded to the runners, but nothing reads it there. The v41 package has
  # no per-layer decode fence at all (model.py fenced multi-row PREFILL only,
  # and moe/attention reach the collective through deepseek_v41.collective),
  # and deepseek_v4.py's own assignment was never used to gate anything after
  # OPT-7 was reverted. Setting it to 1 therefore changes nothing -- which is
  # why the 8r.9 "fence every layer" A/B measured identical numbers. Keep it
  # exported (v4-era benches still read it), but never take a run on it.
  : "${EXO_DSV4_FENCE_EVERY_N_LAYERS:=4}"
  # Metal command buffer size limit. M4 Max defaults to 50MB, but the
  # DSv4 43-layer B=2 batched prefill forward produces >50MB of intermediate
  # results. The 50MB limit causes mid-forward command buffer flushes that
  # create bimodal stalls (fast chunks 0.77s, slow chunks 2.3s, 3x ratio).
  # Setting 200MB lets the full B=2 forward fit in one command buffer,
  # eliminating the stalls. Measured: B=2 aggregate 317 t/s (was 144 t/s).
  : "${MLX_MAX_MB_PER_BUFFER:=200}"
  # Ops per Metal command buffer. Was 200 (a pre-2026-10 override; the upstream
  # arch default for an M-series GPU is 40-50). Lowered to 50 on 2026-10-23
  # because at deep context the 200-op batching is what makes the slow-decode
  # state expensive: the GPU reaches the CPU-stream collective's wait with more
  # of the same buffer already queued behind it.
  #   - 350K cold prefill: 4.66-5.04 tok/s at 200 -> 6.6-6.9 at 50 (+41-48%),
  #     reproduced both across boots and within one cold session (200 -> 50 ->
  #     8 -> 1 -> 50 -> 200 = 4.70 / 6.61 / 3.17 / 8.48 / 6.94 / 4.78).
  #   - 1K: 41.4-42.7 at 50 vs 41.1-41.3 production (parity).
  #   - 100K within-session guard: 29.46/29.68 at 50 vs 29.39/29.70 at 200.
  #   - Prefill TTFT unaffected (1658 s at 50 vs 1650-1663 s at 200).
  # NOT a monotone knob: 8 is worse than 200 (-33% at 350K, -6.5% at 100K), and
  # 1 is best at 350K (+80%) but halves 1K. Do not "optimise" this value by
  # interpolating; re-measure within one session if it is ever changed.
  # See docs/dsv41-1017-vs-sept-ab-2026-10-20.md 8r.12-8r.15.
  : "${MLX_MAX_OPS_PER_BUFFER:=50}"
  # MTP self-spec gate. DEFAULT FLIPPED TO OFF 2026-07-26 alongside
  # EXO_SPECULATIVE above -- with speculation itself off by default,
  # there is no reason to spend load time/memory attaching heads that
  # will never be used at decode time. Activates when (a) the
  # checkpoint contains mtp.* weights (mlx-community variants strip
  # them; use scripts/patch_dsv4_mtp.py to add them back from
  # upstream) AND (b) EXO_DSV4_MTP is non-zero. Set to 1 (with
  # EXO_SPECULATIVE=1) to re-enable plain single-token MTP -- though
  # per the plan for this cluster, DSpark below is the ONLY intended
  # MTP mechanism; there's no real reason to run plain MTP instead of
  # DSpark once DSpark's bug (see EXO_SPECULATIVE comment above) is
  # fixed, so this existing separately in the first place is itself
  # legacy redundancy worth revisiting.
  : "${EXO_DSV4_MTP:=1}"
  # Use the dedicated mlx-community/DeepSeek-V4-Flash-MTP-bf16 head instead of
  # the checkpoint-bundled MTP weights. Only matters if EXO_DSV4_MTP=1
  # (see above -- default OFF alongside it 2026-07-26). Measured
  # ~68% single-stream speedup (18.8 → 31.6 t/s) from better draft acceptance
  # (the dedicated repo's quant/packing suits the draft path) when MTP
  # IS in use. Overlaid onto mtp[0] before sharding in
  # utils_mlx._overlay_dsv4_dedicated_mtp. Set =0 to fall back to the
  # native checkpoint-bundled MTP head instead.
  # NOTE (2026-08-27): DEDICATED flipped 1→0 to match the promoted DSpark MTP
  # production baseline — the 24-run +36.7% verdict used the NATIVE
  # checkpoint-bundled head (EXO_DSV4_DSPARK_NATIVE=1); see
  # docs/dspark-mtp-production-baseline-2026-08-27.md.
  : "${EXO_DSV4_MTP_DEDICATED:=0}"
else
  : "${EXO_SPECULATIVE:=1}"
fi
# Prefix cache: DSv4's sliding-window-128 means the prefix-cache slicing
# benefit is limited (RotatingKVCache becomes non-sliceable after rotation).
# DSv4 only serves real multi-turn conversations (aux/background tasks route to
# Qwen3.6, not here), so the realistic working set is ~2 live conversations.
#
# History: was 8, dropped to 1 on 2026-06-15 to fight memory pressure while the
# DSv4 multi-turn snapshot leak was still unfixed (each retained session crept
# +0.2-0.4 GB/turn forever, so holding several was dangerous). But 1 means ANY
# second DSv4 caller (a new tab, a delegated child, a concurrent conversation)
# evicts the live session — forcing a full multi-10K-token re-prefill on its
# very next turn (observed 2026-06-29: a 76,551-tok live session evicted under
# "session cap 1", then re-prefilled at 78,137 tok from scratch). The leak is
# now fixed (947d7e50: leaf_snapshots bounded, node snapshots dropped), so each
# retained session is memory-bounded again.
#
# Sized to 2 (NOT 4): this box CO-HOSTS Qwen3.6 (~20 GB), which the naive
# DSv4-only headroom math ignored. Full budget: DSv4 weights ~77 + Qwen ~20 +
# OS overhead leaves ~25-30 GB for DSv4 KV under the 124 GB wired limit. At
# ~2-3 GB/session (100K ctx), 4 sessions (~12 GB) plus a couple concurrent
# in-flight prefills got uncomfortably tight (free dropped toward the floor
# 2026-06-29). 2 keeps the live session safe from a single concurrent caller —
# the actual bug — while worst-casing at only ~6 GB of retained KV.
# 2026-07-11: 2 → 4. Live hermes traffic runs 2+ conversations plus consult
# calls through DSv4 concurrently; at 2 the LRU thrashes and a 22-44K-context
# turn pays a full re-prefill (observed: 24,759 tok / 72.9 s stall, 5 full
# misses in one evening session). Observed session KV at 24-44K ctx is
# ~0.5-0.6 GB (MEMPROF), so 4 sessions retain ~2.5 GB typical; the 100K-ctx
# worst case (~12 GB) remains the documented risk if long-context sessions
# return.
: "${DSV4_MAX_PREFIX_SESSIONS:=4}"
: "${DSV4_MAX_KV_TOKENS:=}"
# DSv4.1's cache is now bf16 grid-exact AND grow-on-demand (fix/dsv41-1m-context):
# the three quantized-grid buffers (window ring, compressed-KV, index keys) are
# stored in bf16 (lossless for their <=6-significant-bit values, half the bytes)
# and the latent buffers/engram history start small and grow geometrically only
# when a session actually approaches the cap. So a 1M cap no longer costs 1M
# tokens of allocation up front: at full context a session is ~3.2 GiB bf16
# (~6.4 GiB in the old fp32 preallocation), and an IDLE session costs only the
# initial 65536-token allocation (well under 0.5 GiB). Was 16384 (initial
# integration default) -- but a real Hermes turn carries a ~25K-token base
# prompt, so the 16K cap refused EVERY conversation ("prompt 25451 +
# max_output_tokens ... needs more than the 16384-token cache"). 2026-10-03:
# raised to 131072 (128K). 2026-10-04: raised to the checkpoint's full 1M
# context, now that preallocation no longer makes a big cap impossible. Peak
# cost is only reached if a session truly approaches 1M: 2 resident sessions
# (Dsv41Engine.max_sessions=2) at full context ~6.4 GiB total, but the common
# case is far below (a 25K turn's latent rows are ~a few hundred MB). Under the
# 115 GB wired limit the measured runner footprint was 103 GB steady / 110 GB
# peak (2026-10-03); verify footprint per node after a real >25K request before
# ever raising further (the wired limit itself is NOT raised here).
if [ -z "$DSV4_MAX_KV_TOKENS" ] && [[ "$DSV4_MODEL_ID" == *DeepSeek-V4.1* ]]; then
  DSV4_MAX_KV_TOKENS=1048576
fi
# DSV4_MAX_PREFIX_BYTES (set 2026-09-23): TOTAL retained prefix-cache bytes.
#
# STATUS: EFFECTIVE. This cap was previously STRUCTURALLY UNREACHABLE, not
# merely unset -- see the bug fixed in the same session below.
#
# WHAT IT DOES. Wires the "byte cap" eviction loop in
# KVPrefixCache._evict_if_needed (instance field -> builder.py:157 ->
# KVPrefixCache(max_bytes=...) -> while _total_bytes() > _max_bytes: evict).
#
# THE BUG THAT MADE IT DEAD (root-caused + fixed 2026-09-23, commit 89ebdbff0).
# That loop tests _total_bytes(), which sizes each leaf via
# _cache_object_nbytes(). That function hand-rolled an attribute walk over
# ("keys", "values", "state"), and for DSv4 EVERY sparse layer is a CacheList:
#   * CacheList exposes no .keys/.values -> skipped
#   * CacheList.state returns a LIST OF TUPLES [(sub.state, type_name), ...], and
#     _array_like_nbytes reads .nbytes off each ITEM -- tuples have none -> 0
# So every DSv4 layer contributed ZERO. Measured on the real structure at
# 273,626 tokens: old accounting 786,432 B vs actual 2,807,939,072 B (~3570x
# undercount). The cap could therefore never fire no matter how much KV was
# retained -- which is exactly what the eviction log showed: over a whole boot
# with four resident deep leaves, the ONLY evictions logged were
# "session cap 4". Setting this env var alone (my first attempt) changed
# nothing, because the quantity it tests was ~3570x too small.
# FIX: _cache_object_nbytes now prefers the standard .nbytes property that every
# mlx-lm cache class implements (CacheList.nbytes recurses over sub-caches).
#
# SIZING (now that accounting is correct). Measured leaf KV (real DSv4 shapes,
# post-fix, agreeing exactly with .nbytes): 30K=0.29 GiB, 100K=0.96, 250K=2.39,
# 273K=2.62, 361K=3.45, 565K=5.41 GiB. 12 GiB is chosen so the cap is SILENT
# below ~420K and binds only in the deep regime:
#     depth   3 leaves   byte cap
#    250,000    7.17G      silent     <- the 250K target: untouched
#    361,000   10.37G      silent     <- VERIFIED SILENT ON LIVE HW 2026-09-23
#    420,000   12.06G      FIRES
#    565,000   16.23G      FIRES -> keeps 2, frees ~5.4 GiB
# NOTE the eviction ORDER matters: _evict_if_needed runs (1) memory pressure,
# (2) session cap, (3) byte cap -- and it runs BEFORE the new leaf is inserted.
# The session cap already reduces to 3 leaves (reserve_slot), so the byte cap
# only ever removes the 3rd leaf, freeing ONE deep leaf (~5.4 GiB at 565K), not
# the whole excess. That is a real but bounded headroom win in the 500K regime.
# This preserves the anti-thrash property from b56cd9351 (which raised the COUNT
# cap 2->4 because live multi-conversation traffic at 2 caused "5 full
# re-prefills in one evening, 24,759 tok / 72.9 s stall") for every depth the
# user normally works at, and trades the oldest deep leaf for headroom only
# above ~420K -- the regime where the 565K decode collapse lives (peak 117.24 GB
# against the 115.4 GB wired limit; 6,599 page-ins in one deep request vs 400 at
# 128K; pageouts=0 so not swap).
#
# SCOPE / HONEST LIMITS: this addresses the 500K-collapse target. It does NOT
# address the 250K>30 t/s target -- that gap is CYCLE COST (+22.9% ms/cycle from
# 30K to 273K), not memory, and retention at 250K is 7.2 GiB of a ~104 GB
# footprint. The collapse is also STOCHASTIC and NOT eliminated: with the fix
# live, a 5x361K sweep still produced two slow runs (16.43 and 16.83 t/s against
# ~25.5 for the others) at 370-384K. Expect reduced frequency, not a cure.
: "${DSV4_MAX_PREFIX_BYTES:=12884901888}"
# Per-leaf KV snapshot retention for DSv4's non-sliceable (PoolingCache /
# RotatingKVCache) layers. Snapshots are now retained EVENLY SPACED across the
# leaf's token range (commit 3c7b700f) so a below-tip divergence restores from a
# nearby snapshot instead of cold re-prefilling the whole prompt. Each snapshot
# deep-copies pooled-attention state (~0.72 GB at ~108K ctx, measured), so the
# count is the per-leaf memory knob: 4 -> ~3 GB/leaf, 3 -> ~2.2 GB/leaf. Lowered
# 4->3 (2026-06-30) to reclaim ~0.7-1.5 GB/leaf of headroom on the co-hosted
# 128 GB box where DSv4 active hits ~85 GB/node at 140K ctx; 3 still gives
# endpoints + one interior rung (worst-case re-prefill ~= range/2).
: "${EXO_LEAF_SNAPSHOT_RETENTION:=3}"
# DSv4 sparse-index attention materializes a (B, n_heads, L, L×k) score buffer
# at prefill — cubic in L until k saturates at index_topk=512, so any single
# chunk above ~1.2K tokens crashes Metal allocation. Cap at 512 for safety
# margin until upstream PR #1192 lands the query-grouped sparse-SDPA fix.
# See dsv4_prefill_blowup memory + docs/upstream-prs.md.
# Lowered 256 -> 128 on 2026-05-11; re-raised to 256 on 2026-07-01 with
# argpartition ON — see EXO_PREFILL_STEP_SIZE note above.
: "${DSV4_PREFILL_STEP_SIZE:=}" # empty = inherit EXO_PREFILL_STEP_SIZE env (single source of truth)
# Prefill indexer top-k via argpartition O(P) instead of argsort O(P log P)
# (2026-07-01, quality-equivalent: top-k SET identical, downstream gathered-KV
# softmax is order-invariant). MIN_P=8192 keeps argsort at small pools where
# argpartition's launch overhead loses (measured 295->163 t/s at P=500).
# Wall-clock A/B at 100K: baseline 255 t/s -> 289 t/s (+13%). Set
# EXO_DSV4_PREFILL_ARGPARTITION=0 to disable.
: "${EXO_DSV4_PREFILL_ARGPARTITION:=1}"
: "${EXO_DSV4_ARGPARTITION_MIN_P:=8192}"
# lm_head last-row-only during prefill chunks (2026-07-01). Prefill discards
# the logits; projecting 129K-vocab x chunk rows is pure waste. Gated to
# L > EXO_DSV4_LMHEAD_LASTROW_MIN_L (default 32) inside deepseek_v4.py so the
# MTP verify forward (L=gamma+1, consumes ALL rows) keeps full projection —
# the bare L>1 gate caused verify-slicing degeneration (mlx-lm 7c721d9).
# Decode probes: 29.0 t/s mean, quality gates clean.
: "${EXO_DSV4_LMHEAD_LASTROW:=1}"
# lm_head mxfp8 quantization (P05 Phase A, 2026-08-30). lm_head ships as
# UNQUANTIZED BF16 (1.059 GB/rank, replicated on every rank) and the P03
# per-kernel capture measured it at 92.6% of spec bandwidth -- purely
# byte-limited, so halving its bytes converts directly into time. Quantized
# in place at load (group=32, bits=8, mxfp8) in mlx-lm's load_model.
#
# SHIP DECISION (2026-08-30): ON by default. Live 100K A/B, 3 reps/arm,
# 1200-token generations (short ~90-token probes are startup noise and were
# NOT used): decode 34.28 vs 32.35 tok/s median = +6.0%, with ZERO overlap
# between arms (ON worst 34.12 > OFF best 33.09). Prefill unchanged
# (378.3 vs 378.0). Quality gate: a 15-task mechanically-scored eval
# (arithmetic, exact factual recall, and 5 executed-and-asserted code tasks)
# scored 15/15 on BOTH arms with all 15 answers BYTE-IDENTICAL.
#
# The ~11.5% top-1 flip-rate estimate (tmp/p05-lmhead-mxfp8-20260830/
# real_margins/) is real but is a DIAGNOSTIC, not a quality metric: flips
# concentrate in low-margin near-ties between near-equivalent tokens. Free
# prose does visibly diverge (0/5 byte-identical on long-form prompts --
# bullet style and phrasing differ) while the substance stays correct. If a
# workload needs byte-reproducible prose rather than correct answers, set
# EXO_DSV4_LMHEAD_MXFP8=0 to restore the BF16 head.
#
# REVERSED TO OFF 2026-09-13: the mxfp8 head causes the glued
# cross-lingual-fragment defect (e.g. "angleсь", "camerauden") at
# low-margin decode positions -- confirmed via raw logprobs capture
# (flat cross-lingual top-10 at the defect token, correct token
# demoted to rank 2). This CONTRADICTS the "substance stays correct"
# claim in the comment above -- low-margin flips are not benign
# rewording, they are genuine wrong-token selection. The 15-task
# ship-decision eval above was high-margin exact-match/code tasks and
# never exercised free-form prose (vision descriptions), so it never
# saw this. The ~11.5% figure above is an ESTIMATE combining a
# synthetic-input flip rate with a real-generation margin distribution,
# not a directly observed all-token flip rate -- see mlx-lm's loader
# comment (mlx_lm/utils.py) for the derivation.
#
# Cost of OFF: two independent 100K-context measurements came back at
# 37.05 and 37.65 tok/s decode vs a 38.62 tok/s mxfp8-on baseline --
# roughly 2.5-4% decode cost (the spread between the two OFF runs is
# normal noise, not a discrepancy).
#
# A follow-up investigation (2026-09-13) looked for a smarter fix that
# would keep more of the mxfp8 speedup: affine int8 g32 still flips
# 1.66% vs BF16 (not zero); a per-token low-margin BF16 fallback needs
# ~40.6% of tokens to catch every observed flip, collapsing the net
# speedup to ~1.06x; a top-K logit re-rank looked near-lossless on
# synthetic data but reproduces the same cross-script defect at a
# nonzero rate on real residual-decode testing. None beat this blunt
# disable on both defect-rate and throughput, so none were adopted.
# DO NOT re-enable this flag, or ship any alternative lm_head
# quantization scheme, without a LOW-MARGIN FREE-FORM PROSE eval
# (raw-logprobs argmax-flip rate on open-ended/vision-description
# generation, not just high-margin task pass/fail) -- the 15-task
# battery above is not sufficient on its own.
#
# Scope: this is a launcher-level default, not model-specific --
# deepseek-ai/DeepSeek-V4-Flash-0731 inherits this fix automatically
# on its next relaunch, no separate change needed.
#
# UPDATE 2026-09-14: the "follow-up investigation" mentioned above was
# extended to a real implementation (a per-row conditional mxfp8/BF16
# fallback, live-tested on production) plus one more negative-result
# round checking whether extending it further could work. Both failed
# for durable, structural reasons (not tuning) -- full detail, numbers,
# and a summary table: docs/lmhead-mxfp8-defect-and-fallback-
# investigations-2026-09-14.md. Also see mlx-lm/mlx_lm/models/
# deepseek_v4.py's own marker comment near _LMHEAD_LASTROW_MIN_L for the
# same pointer from the code side. Full incident background/repro:
# docs/incidents/lmhead-mxfp8-cross-lingual-glue-defect-2026-09-13.md.
: "${EXO_DSV4_LMHEAD_MXFP8:=0}"
# KV cache quantization (bits). With 1 KV head + head_dim=512, KV per token
# per layer is 2 × 1 × 512 × 2 B = 2 KiB at bf16. 4-bit halves that for tight
# 1M-context budgets; bf16 is fine at typical 50-200K usage.
# 0 = explicitly disable. rlt's V4Cache wraps a sliding-window RotatingKVCache
# whose interaction with fork's QuantizedKVCache wrapper hasn't been validated;
# leaving it bf16 until we confirm the quant path round-trips cleanly through
# the compressor branches.
#
# 2026-05-20: This default was accidentally 4 (commit history unclear). Per
# the skill canonical constraint (`feedback_kv_cache_quality_risk.md`) AND
# the comment block immediately above, prod is bf16. Reverting to 0 also
# unlocks the fast SDPA "causal" string path at c>1 (4-bit forces the
# dequantize+array-mask slow path, which made BS=2 verify 168ms vs 43ms
# at bf16). Override to a positive int only for memory-pressed deploys.
: "${DSV4_KV_CACHE_BITS:=0}"
# Sampling defaults. DeepSeek's official card recommends temperature=1.0,
# top_p=1.0 for local deployment, but the model card
# (mlx-community--DeepSeek-V4-Flash.toml) has since tightened top_p to 0.95
# (commit 283a0fed) + added min_p=0.05 (commit 736ab04e) as guardrails against
# DSv4 corrupting long tool-call bodies at the fully-open top_p=1.0 tail.
# DSV4_TOP_P is left UNSET (like DSV4_TOP_K/DSV4_MIN_P below) so the card's
# value is authoritative — resolve_sampling() resolves request > instance >
# card > cluster-env > hardcoded, and an instance-level default here would
# silently override the card and defeat any future card-level sampling fix,
# exactly as happened 2026-06-16 to 2026-07-24: this var was pinned to 1.0,
# so the card's 0.95 fix was never actually live despite being "deployed".
# DSV4_TEMPERATURE joined the unset list 2026-07-27 for the same reason: the
# card moved to Ollama-parity sampling (temp 0.8 / top_p 0.9 / top_k 40 /
# min_p 0 — matching what Ollama Cloud actually serves this model with, per
# the 2026-07-26 hermes hard_eval A/B where Ollama scored 100% vs exo 78.8%
# on the same weights), and a pinned 1.0 here would have silently kept the
# old temperature live. Override via env only for experiments.
: "${DSV4_TEMPERATURE:=}"
: "${DSV4_TOP_P:=}"
: "${DSV4_TOP_K:=}"
: "${DSV4_MIN_P:=}"
: "${DSV4_PRESENCE_PENALTY:=}"
# DSv4 at spec (temp=1.0/top_p=1.0, no top_k/min_p/penalty) occasionally
# degenerates into repetition loops on structured/repetitive content — observed
# 2026-06-15: "8-bit-8-bit-8-bit…" in a markdown table, "Do NOT reach…", and an
# "exo → exo → … → hermes → hermes …" infinite loop that ran for minutes.
# repetition_penalty=1.05 was tried and EMPIRICALLY FAILED (the exo→hermes loop
# happened after it deployed, confirmed live): mlx-lm's repetition_penalty is
# PRESENCE-based (penalizes a repeated token's logit ONCE regardless of how many
# times it repeats — `logits[:, tokens] = …` overwrites, doesn't accumulate), so
# in a tight loop the whole window is the same few tokens each getting only a
# trivial ÷1.05 nudge. Reverted to no penalty (1.0 = no-op anyway). The real
# guarantee is the DEGENERATION KILL-SWITCH in batch_generate.py
# (EXO_LOOP_DETECT_ACTION="stop", default on): a detected token cycle
# (period<=8, repeated>=6x) force-terminates the generation with
# finish_reason="stop" — a hard stop a sampling penalty can't provide.
#
# UPDATE 2026-07-01: the presence-based limitation was fixed at the source.
# mlx-lm's make_repetition_penalty (adurham fork b6b7434) is now COUNT-AWARE:
# it applies penalty**count over the window (via scatter-add occurrence
# counts) instead of a single ÷penalty write, so a token dominating a loop is
# penalized geometrically per step while a token appearing once is unchanged
# (count==1 -> factor==penalty, bit-identical to the old behaviour). This makes
# a modest repetition_penalty actually able to break the loops that 1.05
# previously could not. Set to 1.1 at the time ("Ollama's proven universal
# default" -- turned out to be WRONG: Ollama's newer Go-native sampler
# (ollamarunner path, used for larger/newer models) silently ignores
# repeat_penalty/frequency_penalty/presence_penalty entirely -- confirmed
# live 2026-07-24 by sending repeat_penalty=1.0 vs 1.9 to Ollama Cloud's
# DeepSeek-V4-Flash and getting byte-identical output both times. So "1.1
# matches Ollama" was never actually true).
#
# UPDATE 2026-07-24: reverted to 1.0 (no-op). count==1 collateral from a
# nonzero penalty was directly implicated in a NEW real bug: DSv4 silently
# dropping/mangling whole words from moderately-long strings it must copy
# verbatim into tool-call arguments (e.g. writing a file path built from its
# own system prompt's "Current working directory: ..." line) -- because
# repetition_penalty punishes ANY token that already appeared in context,
# including the exact tokens a verbatim-copy task needs to reproduce. Verified
# via a controlled n=30-per-condition test on the real production request
# payload with realistic project-style paths: 1.1 -> 23.3% silent-wrong-path
# failure rate, 1.0 -> 6.7% (roughly a 3.5x reduction). Re-verified the
# ORIGINAL degeneration-loop repro (long repetitive markdown table, the
# 2026-06-15 "8-bit-8-bit-8-bit" pattern) does NOT recur at 1.0 x5 clean
# trials -- the top_p 1.0->0.95 + min_p=0.05 card fix (finally made live
# 2026-07-24, see DSV4_TOP_P above) is what actually prevents that class now,
# not this penalty. The kill-switch (EXO_LOOP_DETECT_ACTION, default "error")
# remains the deterministic backstop regardless of this value.
: "${DSV4_REPETITION_PENALTY:=1.0}"

# Qwen3.6-35B-A3B (MoE, ~17.5GB/rank at 8-bit across a 2-node TP shard). Small
# enough to run ALONGSIDE DeepSeek-V4-Flash (~74GB/rank): 74 + 17.5 = ~91.5GB
# of weights/rank, leaving ~32GB under the 124GB wired limit for KV + activations
# across both models. That headroom is TIGHT, so Qwen3.6's prefix/KV cache is
# hard-capped (see QWEN36_MAX_PREFIX_SESSIONS / _BYTES / KV_CACHE_BITS below) —
# without those caps its prefix cache grew unbounded and ate into the shared
# budget, pushing the box into swap. Served as a 2-node Tensor + MlxJaccl
# instance (same RDMA path as DSv4). DISABLED by default (2026-06-20): co-hosting
# alongside DSv4 left only ~21GB/node headroom and pushed the box into sustained
# memory compression. DSv4 runs solo by default; load Qwen on-demand via UI/API,
# or set QWEN36_ENABLED=1 to co-host at launch.
# Sampling: Qwen3.6 is thinking-mode by default — upstream thinking
# recommendation (temp 0.6 / top_p 0.95 / top_k 20 / min_p 0).
: "${QWEN36_MODEL_ID:=mlx-community/Qwen3.6-35B-A3B-8bit}"
# DISABLED 2026-07-01: Qwen3.6 no longer launched at cluster start — JIT
# (EXO_JIT_ENABLED path) loads/unloads it on demand, so co-hosting it eagerly
# just wastes ~17.5 GB/node of DSv4 headroom. Set QWEN36_ENABLED=1 to restore
# eager co-hosting at launch.
: "${QWEN36_ENABLED:=0}"
: "${QWEN36_TEMPERATURE:=0.6}"
: "${QWEN36_TOP_P:=0.95}"
: "${QWEN36_TOP_K:=20}"
: "${QWEN36_MIN_P:=0.0}"
: "${QWEN36_PRESENCE_PENALTY:=0.0}"
: "${QWEN36_REPETITION_PENALTY:=1.0}"
# KV / prefix-cache caps. Qwen3.6 is the AUX + image model: it only serves
# one-shot, independent calls (title-gen, skill review, lightweight background
# tasks, image gen) — never long multi-turn DSv4-style conversations. Those
# calls share no prompt prefix with each other, so a persistent prefix cache
# earns nothing and previously grew UNBOUNDED (maxPrefixSessions defaulted to
# None = no eviction; confirmed live 2026-06-15 holding sessions that never
# freed). That floor is pure waste under the tight ~32GB headroom we have
# co-hosting alongside DSv4. Cap it hard:
#   - 1 prefix session: aux calls share the SAME system-prompt prefix, so one
#     retained session still gives a prefill hit on the common prefix; anything
#     beyond that is unreusable. (0 would disable prefix reuse entirely.)
#   - 1 GiB byte ceiling: belt-and-suspenders so it can never balloon.
#   - 8-bit KV quant: halves Qwen's active KV vs bf16. Aux/image output quality
#     is non-critical, so trading a little precision for footprint is the right
#     call here. (DSv4 stays at 0/bf16: it's the quality-critical main model.)
: "${QWEN36_MAX_PREFIX_SESSIONS:=1}"
: "${QWEN36_MAX_PREFIX_BYTES:=1073741824}"
: "${QWEN36_KV_CACHE_BITS:=8}"
# Per-stream KV-token cap and prefill step left at instance defaults (empty);
# set these if a single aux/image call ever needs bounding.
: "${QWEN36_MAX_KV_TOKENS:=}"
: "${QWEN36_PREFILL_STEP_SIZE:=}"

# --- JIT model lifecycle (LM-Studio-style auto load/unload, in exo) ----------
# When EXO_JIT_ENABLED=1, a chat request for a model with no resident instance
# causes exo to auto-place it (transparent to the client), serve it, and unload
# it after an idle window. Default OFF (kill-switch) until proven on this box.
# The motivating use: keep DSv4-Flash interactive while Qwen3.6 (aux) loads on
# demand and frees its ~17.5 GB/node when idle. Set QWEN36_ENABLED=0 to NOT
# co-host Qwen at launch and let JIT bring it up only when an aux task needs it.
# ENABLED 2026-07-01: eager Qwen3.6 placement was disabled (see QWEN36 block)
# on the assumption JIT would load aux models on demand, but this switch was
# left at 0 — so every Qwen-targeted aux task (curator/memory_extraction/
# title_generation) 404'd with "No instance found". Turning JIT on closes that
# gap: aux tasks auto-place Qwen when needed and it unloads after idle.
: "${EXO_JIT_ENABLED:=1}"
# Per-node free-memory reserve (GB) an auto-load must leave on EVERY node, on
# top of its own weight share. Protects the resident interactive model whose
# KV/working-set GROWS with context (storage_size is weights-only). 18 GB ≈
# DSv4-Flash measured growth headroom. 0 disables the reserve (pre-JIT behavior).
: "${EXO_JIT_MEMORY_RESERVE_GB:=18.0}"
# Max seconds an auto-load may take to reach RunnerReady before the request
# gets a clean 503 (NOT a hang). ~30-60s is typical for Qwen3.6.
: "${EXO_JIT_LOAD_TIMEOUT_SECONDS:=120}"
# Idle seconds after which a JIT-placed instance is auto-unloaded. Only JIT
# instances with zero in-flight requests are reaped; the interactive model
# (placed explicitly, jit=False) is immune.
: "${EXO_JIT_IDLE_UNLOAD_SECONDS:=300}"
# Window (seconds) the API polls node memory when a JIT placement is blocked
# ONLY by ram_available before 503ing. Covers the post-kill reclaim window:
# relaunch exo, first JIT request used to fail instantly with "no admissible
# placement" while macOS reclaimed the previous runners' wired pages.
# Non-memory blockers still hard-fail immediately.
# VALIDATED 2026-07-10 (kill/relaunch cycling, model resident): the graceful
# SIGTERM path now releases the full ~85 GB in ~1 s (bootstrap pre-exit
# release), so this wait rarely engages — it remains as the guard for the
# pathological stuck-memory mode and slow-reclaim edge cases. Gate result:
# 5 cycles, zero placement 503s, kill→served 54 s (incl. 38 s model load).
: "${EXO_JIT_PLACEMENT_WAIT_SECONDS:=120}"

# --- Post-kill memory reclaim check (item 1b of the same plan) ---------------
# After killing exo, macOS normally returns the runners' ~60-80 GB of wired
# Metal pages within ~1 min. If (wired + compressor) has not recovered by
# EXO_RECLAIM_DEADLINE_SECONDS after the kill, the node is in the pathological
# stuck state (AGX pages orphaned by a SIGKILL mid-GPU-op; m4-2 2026-07-09:
# 61 GB stuck in the compressor with no owning process) — alert EXPLICITLY
# before launch instead of letting the session die in mysterious placement
# 503s. Warn-only: the launch proceeds so the operator decides. Escape hatch
# for the stuck state is a reboot; userspace cannot reclaim those pages.
: "${EXO_RECLAIM_CHECK:=1}"
: "${EXO_RECLAIM_RESIDUAL_MAX_GB:=25}"
: "${EXO_RECLAIM_DEADLINE_SECONDS:=180}"

# Cluster-wide sampling defaults (apply when neither request nor instance specifies).
# Unset by default — instance and hardcoded fallbacks take over.
: "${EXO_DEFAULT_TEMPERATURE:=}"
: "${EXO_DEFAULT_TOP_P:=}"
: "${EXO_DEFAULT_TOP_K:=}"
: "${EXO_DEFAULT_MIN_P:=}"

export IBV_FORK_SAFE=1
export PYTHONUNBUFFERED=1

# Define Node Constants
# zenoh's TCP listen port (exo --zenoh-port default). Used to build the static
# EXO_ZENOH_CONNECT peer targets below.
EXO_ZENOH_PORT="${EXO_ZENOH_PORT:-52414}"
# UDP port the discovery beacon binds (exo --discovery-port default).
EXO_DISCOVERY_PORT="${EXO_DISCOVERY_PORT:-52413}"
M4_1_IP="192.168.86.48"
M4_1_PEER_ID="12D3KooWDGQKAJUYpqTHzBhVpGzYxQagWRwFqJPzkEYzHxt3SSUg"
M4_2_IP="192.168.86.47"
M4_2_PEER_ID="12D3KooWQDzFqvjsgFRfheeV7uvtVUP1gruphpgoVELP9pkHBses"

# --- Tailscale addresses used for peer DISCOVERY only -------------------------
# macOS 27 TCC "LocalNetwork" blocks every local-subnet packet (LAN *and* both
# Thunderbolt subnets) from a process launched in a DETACHED context -- which is
# precisely how this script launches exo (screen -dmS ... zsh -l -c). Verified
# 2026-09-10 on both nodes: an identical binary run from an interactive ssh
# session reaches 192.168.86.x fine, while the same binary under `screen -dmS`
# gets EHOSTUNREACH (errno 65) on LAN, en3 and en4 -- but still reaches
# loopback, the WAN and Tailscale. The console user is `root` (login window),
# so no GUI Local-Network grant can be issued, and there is no sudo password
# available to reset the TCC database.
#
# The Tailscale interface (utun0) is NOT a local subnet from TCC's perspective
# and is therefore exempt. tailscale ping confirms a DIRECT path (1 ms, no DERP
# relay), so this costs nothing measurable for a 1/s discovery datagram.
#
# ONLY discovery moves to Tailscale. Model tensors continue to ride RDMA/JACCL
# over Thunderbolt: the topology's connections still resolve rdma_en3/rdma_en4
# after this change (verified).
#
# Resolved at runtime from each node so a tailnet re-address cannot silently
# reintroduce the split-brain. Override with EXO_DISCOVERY_UNICAST_OVERRIDE.
resolve_tailscale_ip() {
  local node="$1"
  ssh -o ConnectTimeout=8 -o BatchMode=yes "$node" \
    '/opt/homebrew/opt/tailscale/bin/tailscale ip -4 2>/dev/null | head -1' 2>/dev/null | tr -d "\r\n"
}
M4_1_TS_IP="$(resolve_tailscale_ip macstudio-m4-1)"
M4_2_TS_IP="$(resolve_tailscale_ip macstudio-m4-2)"
if [ -z "$M4_1_TS_IP" ] || [ -z "$M4_2_TS_IP" ]; then
  echo "WARNING: could not resolve Tailscale IPs (m4-1='$M4_1_TS_IP' m4-2='$M4_2_TS_IP')." >&2
  echo "         Falling back to LAN IPs for discovery -- expect split-brain under" >&2
  echo "         macOS 27 unless exo is launched from an interactive session." >&2
  M4_1_TS_IP="$M4_1_IP"
  M4_2_TS_IP="$M4_2_IP"
else
  echo "Discovery over Tailscale: m4-1=$M4_1_TS_IP  m4-2=$M4_2_TS_IP"
fi
MBP_IP="192.168.86.203"
MBP_PEER_ID="12D3KooWGtRYJcQpFLQBc3AFbES1A3BrFy55GyNLMNLNm64bHv16"

# Get current IPs (check all interfaces to correctly identify the node)
CURRENT_IPS=$(ifconfig | grep "inet " | grep -v 127.0.0.1 | awk '{print $2}')

IS_M4_1=false
IS_M4_2=false
IS_MBP=false

for IP in $CURRENT_IPS; do
  if [ "$IP" == "$M4_1_IP" ]; then
    IS_M4_1=true
    break
  fi
  if [ "$IP" == "$M4_2_IP" ]; then
    IS_M4_2=true
    break
  fi
  if [ "$IP" == "$MBP_IP" ]; then
    IS_MBP=true
    break
  fi
done

if [ "$IS_M4_1" = true ]; then
  echo "Detected M4-1 ($M4_1_IP)"
  # Peer with M4-2
  export EXO_DISCOVERY_PEERS="/ip4/$M4_2_IP/tcp/52415/p2p/$M4_2_PEER_ID"
elif [ "$IS_M4_2" = true ]; then
  echo "Detected M4-2 ($M4_2_IP)"
  # Peer with M4-1
  export EXO_DISCOVERY_PEERS="/ip4/$M4_1_IP/tcp/52415/p2p/$M4_1_PEER_ID"
elif [ "$IS_MBP" = true ]; then
  echo "Detected MacBook Pro ($MBP_IP)"
  # Peer with M4-1
  export EXO_DISCOVERY_PEERS="/ip4/$M4_1_IP/tcp/52415/p2p/$M4_1_PEER_ID"
else
  echo "Unknown host IPs: $CURRENT_IPS. Running as remote controller."
fi

# Full cluster setup — always runs regardless of which machine launches the script
echo "Starting cluster setup..."
echo "-----------------------------------------------------"

# Define nodes to start (using SSH config aliases)
NODES=("macstudio-m4-1" "macstudio-m4-2")
# NODES=("macstudio-m4-1" "macstudio-m4-2" "macbook-m4")

# Self-match-immune graceful shutdown helper, resolved relative to THIS
# script so the deploy works from any cwd and from any node. Shipped to each
# node over ssh STDIN (never as a command argument) — see the "Killing
# existing Exo processes" block and the helper's own header for why that
# matters (docs/incidents/pkill-self-match-forces-sigkill-2026-09-10.md).
EXO_SHUTDOWN_HELPER="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/exo_graceful_shutdown.sh"

# Thunderbolt Connectivity Check
echo "Discovering active Thunderbolt IPs..."

get_node_tb_ips() {
  local node=$1
  # 1. Ask the node for its Thunderbolt device names (e.g., en1, en2)
  local devices=$(ssh "$node" "networksetup -listallhardwareports" | awk '/Hardware Port: Thunderbolt/{getline; print $2}')

  # 2. Iterate through them locally, asking the node about each one individually
  for dev in $devices; do
    if ssh "$node" "ifconfig $dev" 2>/dev/null | grep -q "status: active"; then
      ssh "$node" "ifconfig $dev" | awk '/inet / && !/127\.0\.0\.1/{print $2}'
    fi
  done
}

find_shared_ip() {
  local target_ips=$1
  local peer_ips=$2
  for tip in $target_ips; do
    local t_subnet=$(echo "$tip" | awk -F. '{print $1"."$2"."$3}')
    for pip in $peer_ips; do
      local p_subnet=$(echo "$pip" | awk -F. '{print $1"."$2"."$3}')
      if [ "$t_subnet" == "$p_subnet" ]; then
        echo "$tip"
        return 0
      fi
    done
  done
  return 1
}

echo "Fetching active Thunderbolt IPs from all nodes..."
TB_M4_1_IPS=$(get_node_tb_ips "macstudio-m4-1")
TB_M4_2_IPS=$(get_node_tb_ips "macstudio-m4-2")
# TB_MBP_IPS=$(get_node_tb_ips "macbook-m4")

# Match IPs by their shared broadcast domains
M4_1_TO_M4_2=$(find_shared_ip "$TB_M4_1_IPS" "$TB_M4_2_IPS")
# M4_1_TO_MBP=$(find_shared_ip "$TB_M4_1_IPS" "$TB_MBP_IPS")

M4_2_TO_M4_1=$(find_shared_ip "$TB_M4_2_IPS" "$TB_M4_1_IPS")
# M4_2_TO_MBP=$(find_shared_ip "$TB_M4_2_IPS" "$TB_MBP_IPS")

# MBP_TO_M4_1=$(find_shared_ip "$TB_MBP_IPS" "$TB_M4_1_IPS")
# MBP_TO_M4_2=$(find_shared_ip "$TB_MBP_IPS" "$TB_M4_2_IPS")

echo "macstudio-m4-1 routes: -> M4-2 ($M4_1_TO_M4_2)"
echo "macstudio-m4-2 routes: -> M4-1 ($M4_2_TO_M4_1)"

# Verify Studio-to-Studio connection was discovered
if [ -z "$M4_1_TO_M4_2" ] || [ -z "$M4_2_TO_M4_1" ]; then
  echo "CRITICAL ERROR: Could not map Studio-to-Studio Thunderbolt topology!"
  exit 1
fi

# Validate each Studio has at least 1 active Thunderbolt interface
echo "Verifying direct Thunderbolt links..."
for node in macstudio-m4-1 macstudio-m4-2; do
  active_count=$(echo "$(get_node_tb_ips "$node")" | grep -c '.')
  if [ "$active_count" -lt 1 ]; then
    echo "CRITICAL ERROR: $node has no active Thunderbolt interfaces."
    echo "Check physical Thunderbolt cable connections!"
    exit 1
  fi
  echo "  $node: $active_count active TB interfaces ✓"
done

# Direct-link pings — clear any stale cross-subnet routes from previous runs first,
# then ping. Without routes, pings can only succeed over direct physical links — no relay.
#
# sudo -n (non-interactive): fail fast instead of hanging on a password prompt
# that can never arrive over a non-interactive SSH session -- same pattern as
# the xcode-select -n call below. Discovered 2026-08-31: without -n, a missing
# passwordless-sudo grant for `route delete` here silently hung the whole
# launch indefinitely (no error, no timeout) instead of failing visibly.
echo "Testing direct-link connectivity (clearing stale routes first)..."
for node in macstudio-m4-1 macstudio-m4-2; do
  ssh "$node" "for r in \$(netstat -rn | awk '/192\.168\.(200|201|202)\./{print \$1}' | sort -u); do sudo -n route delete -net \$r 2>/dev/null; done" &>/dev/null
done

# Direct-link TB MTU. The KNOWN-GOOD BASELINE is 9000 — verified 2026-06-08
# from the macOS network config (preferences.plist on both Studios: en3
# Ethernet MTU=9000, Manual IP, full-duplex/autoselect). The cluster ran
# stably across hundreds of restarts at MTU 9000. The "8000 required / 9000
# corrupts weights" conclusion from 2026-06-07 was a MISDIAGNOSIS: the actual
# fault was (a) a macOS migration that wiped m4-2's Thunderbolt network
# services, and (b) forcing en3 to a non-default MTU (8000), which breaks
# Thunderbolt XDomain link RE-ENUMERATION after an RDMA queue teardown — the
# link then can't recover without a reboot. MTU is configured out-of-band via
# networksetup (NOT here); this script must NEVER run `ifconfig <tbiface> mtu`.
# If you ever need to restore the baseline:
#   sudo networksetup -setMTU 'Thunderbolt 2' 9000   (en3 on both Studios)
# EXO_TB_MTU is reference-only — it is NOT applied by this script.
: "${EXO_TB_MTU:=9000}"

# Repair the DIRECT-LINK connected route + set the desired MTU. Observed
# 2026-06-07: after some reboots/crashes macOS leaves the TB interface UP with
# the right /24 IP but WITHOUT a working connected route — m4-2 had no
# 192.168.204 route at all and m4-1's route carried the `!` (reject) flag. The
# cable was physically present (ARP resolved) but IP traffic black-holed → the
# ping below failed with a misleading "Check cable!". A warm reboot does NOT
# fix it (macOS recreates the same broken route at boot); reinstalling the
# connected route does. So before pinging, force a clean connected route (and
# the desired MTU) on the interface that owns the link IP.
#   $1 = node, $2 = the LOCAL link IP on that node (e.g. 192.168.204.1)
repair_direct_route() {
  local node="$1" local_ip="$2"
  [ -z "$local_ip" ] && return 0
  local subnet="${local_ip%.*}.0/24"
  # NOTE (2026-06-07): do NOT touch the interface MTU here. Running
  # `ifconfig <tbiface> mtu N` forces the Thunderbolt PHY to renegotiate,
  # and on this hardware that renegotiation intermittently lands in a
  # "No device connected" / link-dead state that survives until reboot.
  # We were the cause of the repeated TB drops this session. Only the
  # connected ROUTE is repaired here (passive — does not reset the PHY).
  # If a specific MTU is genuinely required, set it ONCE by hand when the
  # link is known-healthy; never bounce it on every boot.
  ssh "$node" "
        iface=\$(ifconfig 2>/dev/null | awk -v ip='$local_ip' '/^[a-z0-9]+: /{i=substr(\$1,1,length(\$1)-1)} \$1==\"inet\" && \$2==ip {print i; exit}')
        [ -z \"\$iface\" ] && exit 0
        sudo route -n delete -net $subnet 2>/dev/null
        sudo route -n add -net $subnet -interface \$iface 2>/dev/null
    " &>/dev/null
}
# $M4_*_TO_M4_* are the PEER IPs; the local IP on each node is the other one.
# Do NOT preemptively repair on every boot — a healthy link must be left
# untouched (route churn is passive but we keep the boot path minimal). The
# conditional repair below only fires when a ping actually fails.

# M4-1 ↔ M4-2 (direct link). Retry once after a fresh route repair before
# declaring a real cable fault, so a transient missing-route doesn't abort boot.
direct_link_ok() {
  local from="$1" to_ip="$2"
  ssh "$from" "ping -c 1 -W 1 $to_ip" &>/dev/null
}
if ! direct_link_ok macstudio-m4-1 "$M4_2_TO_M4_1"; then
  echo "  Direct link m4-1→m4-2 down; repairing route and retrying..."
  repair_direct_route macstudio-m4-1 "$M4_1_TO_M4_2"
  repair_direct_route macstudio-m4-2 "$M4_2_TO_M4_1"
  sleep 1
  if ! direct_link_ok macstudio-m4-1 "$M4_2_TO_M4_1"; then
    echo "ERROR: macstudio-m4-1 cannot directly reach M4-2 ($M4_2_TO_M4_1) even after route repair. Check cable!"
    exit 1
  fi
fi
if ! direct_link_ok macstudio-m4-2 "$M4_1_TO_M4_2"; then
  echo "  Direct link m4-2→m4-1 down; repairing route and retrying..."
  repair_direct_route macstudio-m4-2 "$M4_2_TO_M4_1"
  repair_direct_route macstudio-m4-1 "$M4_1_TO_M4_2"
  sleep 1
  if ! direct_link_ok macstudio-m4-2 "$M4_1_TO_M4_2"; then
    echo "ERROR: macstudio-m4-2 cannot directly reach M4-1 ($M4_1_TO_M4_2) even after route repair. Check cable!"
    exit 1
  fi
fi

echo "All direct Thunderbolt links verified ✓"

# RoCEv2 (RDMA) Per-Device Port State Check
# Only checks RDMA ports corresponding to TB interfaces that have active IPs (in use).
# PORT_DOWN on unconnected TB ports is expected and harmless.
echo "Checking per-device RDMA port states (active TB interfaces only)..."
RDMA_HEALTHY=true
for NODE in macstudio-m4-1 macstudio-m4-2; do
  echo -n "  $NODE: "
  # Get only the RDMA devices whose underlying interface has an active IP
  PORT_STATUS=$(ssh "$NODE" 'for dev in rdma_en1 rdma_en2 rdma_en3 rdma_en4 rdma_en5; do
        iface=${dev#rdma_}
        # Only check if this interface has a 192.168.x.x IP (active TB link)
        ip=$(ifconfig "$iface" 2>/dev/null | awk "/inet / && /192\.168\./{print \$2}")
        if [ -n "$ip" ]; then
            state=$(ibv_devinfo -d $dev 2>/dev/null | grep "state:" | head -1 | awk "{print \$2}")
            if [ -n "$state" ]; then
                echo -n "$dev($iface=$ip)=$state "
            fi
        fi
    done' 2>/dev/null)

  if [ -z "$PORT_STATUS" ]; then
    echo "no active RDMA devices found"
    RDMA_HEALTHY=false
  else
    echo "$PORT_STATUS"
    if echo "$PORT_STATUS" | grep -q "PORT_DOWN"; then
      echo "    ERROR: PORT_DOWN on an active TB interface on $NODE! Check cable."
      RDMA_HEALTHY=false
    fi
  fi
done

if [ "$RDMA_HEALTHY" = false ]; then
  echo ""
  if [ "${SKIP_RDMA_PORT_CHECK:-0}" = "1" ]; then
    echo "WARNING: RDMA ports are DOWN but SKIP_RDMA_PORT_CHECK=1 is set. Continuing (fresh boot assumed)."
  else
    echo "ERROR: One or more active-link RDMA ports are DOWN. Fix cables and retry."
    exit 1
  fi
else
  echo "  All active-link RDMA ports active \u2713"
fi

# RoCEv2 (RDMA) support is already verified by the per-device PORT_ACTIVE
# check above (ibv_devinfo), which queries the RoCE port state WITHOUT
# allocating anything. The previous "PD allocation" probe here did
# `timeout 2 ... mx.distributed.init(jaccl)` — but jaccl's Mesh ctor opens the
# ibv device + allocates a PD + creates/activates QPs (RTR/RTS) BEFORE the
# bootstrap barrier it then hangs on. `timeout` SIGTERMs the hung process, so
# Connection::~Connection() (destroy_qp/dealloc_pd/close_device) NEVER runs —
# leaking an active QP/PD on the Thunderbolt RoCE NIC EVERY boot. Accumulated
# orphaned RDMA state wedges the Apple TB stack to "No device connected"
# (needs a full OS reboot to clear). Root-caused 2026-06-07; the leaking probe
# is removed — PORT_ACTIVE from ibv_devinfo is the non-destructive RDMA-layer
# health signal. (warm-mem fact 524)

# Cross-subnet IP forwarding + routes are only needed for the 3-node mesh
# (m4-1 + m4-2 + MacBook): there each node has 2 direct links and must relay
# traffic to the subnet it is NOT directly on, so it has to act as a router.
# With 2 nodes on a single direct Thunderbolt link (both on the same /24) there
# is nothing to forward and no 3rd subnet to route to — the direct connected
# route (see repair_direct_route above) is all that's required. Enabling
# net.inet.ip.forwarding here would just turn the Macs into routers for traffic
# that never needs relaying, so it's left off for the 2-node topology.
echo "Skipping IP forwarding (not needed for 2-node direct Thunderbolt link)..."

SUBNET_M4_1_M4_2=$(echo "$M4_1_TO_M4_2" | awk -F. '{print $1"."$2"."$3".0/24"}')
# SUBNET_M4_1_MBP=$(echo "$M4_1_TO_MBP" | awk -F. '{print $1"."$2"."$3".0/24"}')
# SUBNET_M4_2_MBP=$(echo "$M4_2_TO_MBP" | awk -F. '{print $1"."$2"."$3".0/24"}')

# 3-node mesh only — enable IP forwarding so each node can relay to the subnet
# it isn't on. Disabled for the 2-node direct-link topology (nothing to relay).
# for NODE in macstudio-m4-1 macstudio-m4-2; do
#     ssh "$NODE" "sudo sysctl -w net.inet.ip.forwarding=1" &> /dev/null
# done

# Cross-subnet routes only needed for 3-node mesh (MacBook disconnected)
# ssh macstudio-m4-1 "sudo route delete -net $SUBNET_M4_2_MBP 2>/dev/null; sudo route add -net $SUBNET_M4_2_MBP $M4_2_TO_M4_1" &> /dev/null
# ssh macstudio-m4-2 "sudo route delete -net $SUBNET_M4_1_MBP 2>/dev/null; sudo route add -net $SUBNET_M4_1_MBP $M4_1_TO_M4_2" &> /dev/null
# ssh macbook-m4 "sudo route delete -net $SUBNET_M4_1_M4_2 2>/dev/null; sudo route add -net $SUBNET_M4_1_M4_2 $M4_1_TO_MBP" &> /dev/null

echo "Cross-subnet routes skipped (2-node direct link)."

# 0. Pre-deploy push check — verify local HEAD is on origin/$TARGET_BRANCH
PUSH_CHECK_BRANCH="${EXO_TARGET_BRANCH:-main}"
echo "Verifying local commits are pushed to origin/$PUSH_CHECK_BRANCH..."
LOCAL_HEAD=$(git rev-parse HEAD 2>/dev/null || echo "none")
git fetch origin --quiet 2>/dev/null || true
ORIGIN_TARGET=$(git rev-parse "origin/$PUSH_CHECK_BRANCH" 2>/dev/null || echo "none")
if [ "$LOCAL_HEAD" = "none" ]; then
  echo "WARNING: Not in a git repo on controller. Skipping push check."
elif [ "$ORIGIN_TARGET" = "none" ]; then
  echo "WARNING: Could not fetch origin/$PUSH_CHECK_BRANCH. Skipping push check."
elif ! git merge-base --is-ancestor "$LOCAL_HEAD" "origin/$PUSH_CHECK_BRANCH" 2>/dev/null; then
  echo ""
  echo "╔═══════════════════════════════════════════════════════════════╗"
  echo "║  WARNING: Local HEAD is NOT on origin/$PUSH_CHECK_BRANCH!"
  echo "╠═══════════════════════════════════════════════════════════════╣"
  echo "║  Local HEAD:               $LOCAL_HEAD"
  echo "║  origin/$PUSH_CHECK_BRANCH: $(git rev-parse --short origin/$PUSH_CHECK_BRANCH)"
  echo "║                                                              ║"
  echo "║  Cluster nodes will reset to origin/$PUSH_CHECK_BRANCH, so your local"
  echo "║  commits will NOT be deployed. Push first:                   ║"
  echo "║    git push origin $PUSH_CHECK_BRANCH                       "
  echo "╚═══════════════════════════════════════════════════════════════╝"
  echo ""
  if [ -t 0 ]; then
    read -p "Continue anyway? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
      echo "Aborted."
      exit 1
    fi
  else
    # No TTY (background/subagent/cron invocation) — `read -p` would block
    # forever with no one to answer it, silently wedging the caller instead
    # of failing. Fail loudly and immediately instead. An unattended caller
    # that genuinely wants to proceed despite the mismatch must pass
    # EXO_ALLOW_UNPUSHED=1 explicitly (an affirmative opt-in, not a default).
    if [ "${EXO_ALLOW_UNPUSHED:-0}" = "1" ]; then
      echo "  EXO_ALLOW_UNPUSHED=1 set — continuing without a TTY prompt."
    else
      echo "ERROR: no TTY to prompt (non-interactive/background invocation)."
      echo "Refusing to guess. Push local HEAD to origin/$PUSH_CHECK_BRANCH first,"
      echo "or re-run with EXO_ALLOW_UNPUSHED=1 to proceed deliberately."
      exit 1
    fi
  fi
else
  echo "  Local HEAD ($LOCAL_HEAD) is on origin/$PUSH_CHECK_BRANCH ✓"
fi

# Residual (wired + compressor) GB on a node — the memory classes exo's dead
# runners leave behind. Healthy idle macOS sits well under the threshold;
# freshly-killed exo takes ~1 min to drain back under it.
node_residual_gb() {
  ssh "$1" "vm_stat" | awk '
        /page size of/                 { page_size = $8 }
        /Pages wired down:/            { wired = $4 }
        /Pages occupied by compressor:/ { compressor = $5 }
        END { printf "%d", (wired + compressor) * page_size / 1e9 }
    '
}

# Reclaim-curve check: poll a node's residual memory from its kill timestamp
# until it recovers or EXO_RECLAIM_DEADLINE_SECONDS pass, then alert
# explicitly (warn-only). See the EXO_RECLAIM_* block up top.
wait_for_memory_reclaim() {
  local NODE=$1 KILL_EPOCH=$2
  [ "$EXO_RECLAIM_CHECK" == "1" ] || return 0
  [ -n "$KILL_EPOCH" ] || return 0
  local DEADLINE=$((KILL_EPOCH + EXO_RECLAIM_DEADLINE_SECONDS))
  local RESIDUAL
  while :; do
    RESIDUAL=$(node_residual_gb "$NODE")
    if [ -n "$RESIDUAL" ] && [ "$RESIDUAL" -le "$EXO_RECLAIM_RESIDUAL_MAX_GB" ]; then
      echo "  Memory reclaim on $NODE complete (wired+compressor ${RESIDUAL} GB <= ${EXO_RECLAIM_RESIDUAL_MAX_GB} GB)."
      return 0
    fi
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then
      echo ""
      echo "  ============================ STUCK MEMORY ============================"
      echo "  WARNING: $NODE wired+compressor is still ${RESIDUAL:-?} GB"
      echo "  (> ${EXO_RECLAIM_RESIDUAL_MAX_GB} GB) ${EXO_RECLAIM_DEADLINE_SECONDS}s after the exo kill."
      echo "  This is the pathological post-SIGKILL state: AGX/Metal wired pages"
      echo "  orphaned mid-GPU-op (m4-2 2026-07-09: 61 GB stuck in the compressor"
      echo "  with no owning process). Model placement on this node will refuse /"
      echo "  JIT requests will 503 until it clears."
      echo "  ESCAPE HATCH: reboot $NODE — userspace cannot reclaim these pages."
      echo "  ======================================================================"
      echo ""
      return 1
    fi
    echo "  Waiting for memory reclaim on $NODE (wired+compressor ${RESIDUAL:-?} GB > ${EXO_RECLAIM_RESIDUAL_MAX_GB} GB)..."
    sleep 5
  done
}

# 1. Cleanup, Update, and Build
for NODE in "${NODES[@]}"; do
  echo "Preparing $NODE..."
  echo "Setting Metal memory limit on $NODE..."
  if [[ $NODE == *"macbook"* ]]; then
    ssh "$NODE" "sudo sysctl iogpu.wired_limit_mb=32000"
  else
    # 115000 (was 124000), lowered 2026-06-29 to PREVENT the Metal-allocator
    # wedge root-caused this session. Mechanism: under a memory-pressure event
    # (compressed memory spiking — observed 16 GB) the MLX Metal allocator
    # falls off its fast pooled-reuse path into a stuck wired-malloc state;
    # prefill then drops ~5x (256→58 tok/s, GPU ~9W/idle, CPU pegged in
    # mlx::core::Fence::wait + MetalAllocator::malloc) and does NOT recover
    # without a full reboot (wired memory is pinned; relaunch can't reclaim
    # it). Trigger condition: 124000 on a 137 GB node co-hosting DSv4 (~79 GB
    # wired steady) + Qwen3.6 left only ~13 GB for OS + transient prefill
    # scratch, so a deep-context prefill's scratch spike pushed the system
    # into compression pressure. 115000 gives ~22 GB non-wired headroom —
    # DSv4+Qwen+worst-case retained KV still fit, but a transient spike can no
    # longer drive the OS into the pressure state that degrades the allocator.
    # Override via DSV4_WIRED_LIMIT_MB if a future footprint needs more.
    # 2026-10-04: default 115000 -> 120000 for the 1M-context work (deep-context
    # delta prefills observed spiking to ~123-127 GB phys_footprint under the old
    # cap; compression engaged and recovered — 120000 leaves ~10 GB non-wired for
    # OS + compressor). The node NOPASSWD sudoers rule pins the exact old value, so
    # a refused set WARNS below but does not abort the launch; extend the node rule
    # (one-shot /tmp/exo_set_wired_limit.sh) before relying on the new value.
    _want_wl="${DSV4_WIRED_LIMIT_MB:-120000}"
    if ! ssh "$NODE" "sudo -n sysctl iogpu.wired_limit_mb=$_want_wl"; then
      echo "WARNING: $NODE refused iogpu.wired_limit_mb=$_want_wl via sudo (NOPASSWD rule for this value?)." >&2
    fi
    _wl=$(ssh "$NODE" "sysctl -n iogpu.wired_limit_mb" 2>/dev/null | tr -d '\r\n' || true)
    if [ "$_wl" != "$_want_wl" ]; then
      echo "WARNING: $NODE iogpu.wired_limit_mb=$_wl (wanted $_want_wl)." >&2
    fi
    # Keep GPU-wired model memory wired across idle gaps. With the collector on,
    # macOS unwires any Metal buffer idle ~1-2 s; a ~100 GiB model then re-wires
    # on every round (DSv4.1 spec rounds 110 ms -> ~2 s, self-sustaining;
    # measured 2026-09-30, p122-p126 + rs_tworate probe). Not persistent
    # across reboot, hence set here. Override: DSV4_DISABLE_WIRED_COLLECTOR=0.
    ssh "$NODE" "sudo sysctl iogpu.disable_wired_collector=${DSV4_DISABLE_WIRED_COLLECTOR:-1}"
    _wc=$(ssh "$NODE" "sysctl -n iogpu.disable_wired_collector" 2>/dev/null)
    if [[ "$_wc" != "${DSV4_DISABLE_WIRED_COLLECTOR:-1}" ]]; then
      echo "WARNING: $NODE iogpu.disable_wired_collector=$_wc (wanted ${DSV4_DISABLE_WIRED_COLLECTOR:-1})." >&2
      echo "         Needs a NOPASSWD sudoers rule for '/usr/sbin/sysctl iogpu.disable_wired_collector=*'." >&2
    fi
  fi

  echo "Killing existing Exo processes on $NODE..."
  # GRACEFUL FIRST. Exo runners hold live RoCE/RDMA queue pairs (jaccl TP).
  # SIGKILL (-9) skips the C++ static-duration destructors that call
  # destroy_qp/dealloc_pd/close_device — leaking active QPs on the
  # Thunderbolt NIC, which accumulates and wedges the Apple TB stack to
  # "No device connected" (needs an OS reboot). So SIGTERM and WAIT for a
  # clean exit (static destructors run on normal interpreter exit → QPs
  # freed), and only escalate to -9 as a last resort. (root cause: warm-mem
  # fact 526; 2026-06-08)
  #
  # 2026-09-10: this block used to inline the kill/probe as
  #   ssh "$NODE" "pkill -TERM -f 'python.*exo' ..."
  #   ssh "$NODE" "pgrep -f 'python.*exo'"          # liveness probe
  # which SELF-MATCHED whenever $NODE was the node the deploy was driven
  # FROM. The ssh client's own argv carries the literal text `python.*exo`,
  # and the ERE `python.*exo` matches that text, so the probe saw itself and
  # reported exo alive even when exo was already dead. The 15s graceful wait
  # could therefore NEVER succeed on the coordinator, so every deploy driven
  # from a Studio escalated to `pkill -9` — the exact SIGKILL this block
  # exists to avoid — silently spending the RDMA-cleanup guarantee on every
  # single run. Reproduced 4/4 on the coordinator, 0/4 on the secondary.
  # Full writeup + reproduction: 29160a880,
  # docs/incidents/pkill-self-match-forces-sigkill-2026-09-10.md.
  #
  # The shutdown now lives in scripts/exo_graceful_shutdown.sh and is
  # delivered over ssh STDIN (`bash -s`), so no pattern text appears in ANY
  # argv on either end and pgrep physically cannot see it. That script also
  # uses the bracket trick, excludes its own pids, and is PATTERN-COMPLETE
  # (python.*exo AND exo.main AND the 52415/52416 port holders — the old
  # probe checked only the first of the three things the kill sweep
  # targeted, so "gone" was never actually proven). Same technique as the
  # hand-run gate that produced CLEAN_EXIT on both nodes for the 2026-09-10
  # deploy. See that script's header for the full rationale.
  if [ ! -r "$EXO_SHUTDOWN_HELPER" ]; then
    echo "  FATAL: shutdown helper not found at $EXO_SHUTDOWN_HELPER" >&2
    echo "  Refusing to fall back to the inline pkill/pgrep form: it self-matches" >&2
    echo "  on the coordinator and force-SIGKILLs exo, leaking RDMA queue pairs." >&2
    echo "  See docs/incidents/pkill-self-match-forces-sigkill-2026-09-10.md." >&2
    exit 1
  fi
  # `bash -s 15` => grace period as a bare integer positional arg. Bare
  # integers carry no pattern text, so this stays argv-clean.
  _shutdown_out=$(ssh "$NODE" "bash -s ${EXO_SHUTDOWN_GRACE_SECONDS:-15}" <"$EXO_SHUTDOWN_HELPER" 2>&1)
  echo "$_shutdown_out"
  case "$_shutdown_out" in
    *EXO_SHUTDOWN_VERDICT=CLEAN_EXIT* | *EXO_SHUTDOWN_VERDICT=ALREADY_DEAD*)
      : # graceful — destructors ran, RDMA queue pairs released
      ;;
    *EXO_SHUTDOWN_VERDICT=SIGKILLED*)
      echo "  WARNING: Exo on $NODE needed SIGKILL (may leak RDMA QPs; reboot if TB wedges)."
      ;;
    *EXO_SHUTDOWN_VERDICT=SURVIVED_SIGKILL*)
      echo "  ERROR: Exo on $NODE survived SIGKILL — node is wedged, reboot required." >&2
      ;;
    *)
      echo "  WARNING: shutdown helper on $NODE returned no verdict (ssh failure?)." >&2
      ;;
  esac

  ssh "$NODE" "screen -wipe || true"

  # Timestamp the kill for the reclaim-curve check before launch (bash 3.2:
  # no associative arrays, so one dynamically-named scalar per node).
  printf -v "KILL_EPOCH_${NODE//-/_}" '%s' "$(date +%s)"

  echo "Ensuring Xcode developer directory on $NODE..."
  # -n (non-interactive): fail fast instead of hanging on a password
  # prompt that can never arrive over a non-interactive SSH session --
  # discovered 2026-08-08 when this line silently blocked launches for
  # 10+ minutes each on both studios (no cached sudo credential over
  # SSH, no TTY to type a password into). xcode-select -p already
  # confirmed correct on both nodes at the time, so this call was a
  # no-op in effect anyway -- the fix is purely about failing fast
  # rather than hanging, not about actually needing sudo to succeed.
  #
  # 2026-08-25: only point xcode-select at Xcode.app if the node actually
  # HAS it. Xcode.app was removed from both studios, leaving only
  # CommandLineTools; unconditionally -s'ing a nonexistent path would
  # break the node's default toolchain outright the moment a sudo
  # credential happened to be cached.
  ssh "$NODE" "if [ -d /Applications/Xcode.app/Contents/Developer ]; then sudo -n xcode-select -s /Applications/Xcode.app/Contents/Developer 2>/dev/null || true; fi"

  # Per-node developer-toolchain prelude, resolved ON THE NODE.
  #
  # 2026-08-25: the build steps below used to hardcode
  #   export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
  # which is fatal on a node where Xcode.app is absent: every cc/clang
  # invocation dies with "xcrun: error: missing DEVELOPER_DIR path:
  # /Applications/Xcode.app/Contents/Developer". Observed live on
  # macstudio-m4-1 inside uv sync's isolated maturin build of exo_rs
  # (maturin pep517 build-wheel -> cargo -> cc -> xcrun), which aborted
  # the whole deploy before a single line of exo ran.
  #
  # Resolution MUST happen remotely (this string is single-quoted so the
  # laptop does not expand any of it) -- the laptop still has Xcode, so
  # deciding here would reintroduce exactly the bug being fixed.
  #
  # CommandLineTools is a valid DEVELOPER_DIR for cc/clang/ld, so Rust
  # links fine under the fallback. It has NO metal compiler, so the
  # `dirname $(xcrun -f metal)` PATH segment is added only when metal is
  # actually resolvable; a missing metal simply omits that segment
  # instead of poisoning PATH with dirname's "." fallback.
  REMOTE_DEV_ENV='if [ -d /Applications/Xcode.app/Contents/Developer ]; then export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer; else export DEVELOPER_DIR=/Library/Developer/CommandLineTools; fi; _metal_bin=$(xcrun -f metal 2>/dev/null); if [ -n "$_metal_bin" ]; then export PATH="/opt/homebrew/bin:$(dirname "$_metal_bin"):$PATH"; else export PATH="/opt/homebrew/bin:$PATH"; fi'

  # Update and Build Logic
  #
  # Branch selection lives at the pre-deploy push check above
  # (PUSH_CHECK_BRANCH / EXO_TARGET_BRANCH, ~line 997): that gate verifies
  # this laptop's HEAD is pushed to the intended branch BEFORE anything is
  # deployed. Since the rsync below copies this checkout's working tree
  # verbatim, whatever branch is checked out HERE is what the studios run
  # -- there is no separate per-node branch decision to make anymore, so
  # the old local TARGET_BRANCH variable would be dead weight.
  #
  # 2026-08-15: this used to be a per-node
  #   `git fetch origin && git reset --hard origin/$TARGET_BRANCH
  #    && git submodule update --init --recursive`
  # i.e. every studio independently pulled from github.com over the
  # internet. That step failed FIVE times in a single session with
  # "fatal: unable to access 'https://github.com/adurham/exo.git/':
  # Could not resolve host: github.com" -- brief DNS blips on the LAN's
  # single resolver (192.168.86.2, no fallback). Direct testing showed
  # the resolver healthy 10/10 immediately afterwards, so these are
  # transient, not an outage.
  #
  # Worse than the lost time: a failure here is PER-NODE, so a blip on
  # one studio left the two nodes on DIFFERENT commits while the launch
  # continued -- observed live (m4-1 on 8862ec00, m4-2 stranded on
  # 247f3db9). That is a real correctness hazard for a 2-rank cluster
  # where both ranks must run identical code.
  #
  # This laptop's checkout is already the canonical source of truth (the
  # studios never commit -- they were `git reset --hard`ed every launch
  # anyway), so rsync from it directly instead: no github dependency, one
  # source for both nodes, and much faster (incremental ~instant vs a
  # cold 2m14s).
  #
  # --delete keeps the old reset --hard semantics (remote-only files are
  # removed). .git IS synced so existing git-based sanity checks (the
  # commit-consistency verification below, `git rev-parse` health checks)
  # keep working unchanged.
  #
  # CRITICAL: mlx/ and especially mlx/build (~1.0G) MUST be included.
  # mlx is a submodule and its C++ build cache lives there -- excluding
  # it turns every relaunch into a full MLX rebuild (~8min instead of
  # ~3min). Only genuinely regenerable/host-specific dirs are excluded.
  echo "Syncing repo to $NODE via rsync (canonical source: $(hostname -s))..."
  rsync -a --delete \
    --exclude '.venv/' \
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    --exclude 'dashboard/node_modules/' \
    --exclude '.pytest_cache/' \
    --exclude 'tmp/' \
    "$HOME/repos/exo/" "$NODE:~/repos/exo/" ||
    {
      echo "Failed to rsync repo to $NODE"
      exit 1
    }

  echo "Ensuring build dependencies on $NODE..."
  ssh "$NODE" "/opt/homebrew/bin/brew install cmake 2>/dev/null || true"

  # Sync dependencies (mlx and mlx-lm are pulled from git via uv sources).
  # mlx + mlx-lm + mlx-vlm + torch live in the `mlx` extra (upstream's
  # 2026-05-25 restructure moved them from base deps to optional-dependencies),
  # so we need `--extra mlx` to actually install them on darwin. Otherwise the
  # runner crashes at import-time with `ModuleNotFoundError: No module named 'mlx.nn'`.
  # --all-packages installs workspace members too (exo-tools used by bench scripts).
  #
  # --inexact --no-install-package mlx: mlx is EXCLUDED from this sync.
  #
  # pyproject.toml's [tool.uv.sources] resolves mlx on darwin from
  # `git+https://github.com/adurham/mlx.git?branch=main`, so `uv sync` builds
  # and installs mlx from uv's OWN internal clone of that repo, into uv's own
  # cache -- a completely separate artifact from the ./mlx submodule checkout
  # on disk that the block below compiles. Two competing installers, one
  # package:
  #   - uv sync (git clone, uv cache, NO CMAKE_ARGS/FETCHCONTENT pin)
  #   - `uv pip install ./mlx` below (local submodule, authoritative)
  #
  # This is not theoretical. `uv sync --extra mlx --all-packages --dry-run`
  # on macstudio-m4-1 (2026-08-20) reports, every single run:
  #   - mlx==0.32.1.dev20260820+f8b77fe5a (from file:///.../repos/exo/mlx)
  #   + mlx==0.32.1.dev20260820+f8b77fe5  (from git+.../mlx.git@f8b77fe5a...)
  # i.e. uv sync UNINSTALLS the local-checkout build and installs its own
  # git-cache build in its place, on every deploy.
  #
  # That alone is survivable while the block below always rebuilds. The real
  # hazard is the interaction with that block's skip-check: the git-sourced
  # build satisfies BOTH skip conditions (`git rev-parse HEAD` matches the
  # stamp, and `import mlx` succeeds), so the skip fires and the authoritative
  # local rebuild never runs -- leaving a correctly-labelled but
  # differently-compiled binary in the venv. Same commit is NOT the same
  # binary here: the git build gets no CMAKE_ARGS and no FETCHCONTENT_BASE_DIR
  # pin, so it is a different compile of the same source.
  #
  # --no-install-package mlx alone is NOT enough: it makes uv sync *uninstall*
  # mlx (leaving the venv with no mlx at all until the block below runs).
  # --inexact is what stops uv from removing packages it wasn't asked to
  # manage, so together they make uv sync leave mlx completely alone --
  # neither installed nor uninstalled. The local submodule checkout is then
  # the ONLY thing that ever installs mlx: exactly one source of truth.
  # (--inexact also stops uv sync from clobbering the `maturin` install that
  # the Rust-bindings step below depends on.)
  #
  # mlx-lm is still swapped to the git source by this sync, which is fine and
  # intentional -- the unconditional force-reinstall from ./mlx-lm below
  # always overwrites it (see that step's comment for why).
  echo "Syncing dependencies on $NODE..."
  ssh "$NODE" "$REMOTE_DEV_ENV; zsh -l -c 'cd ~/repos/exo && uv sync $EXO_UV_FROZEN_FLAG --extra mlx --all-packages --inexact --no-install-package mlx'" || {
    echo "Failed to sync on $NODE"
    exit 1
  }

  # FETCHCONTENT_BASE_DIR pins CMake's FetchContent cache to a PERSISTENT
  # directory instead of uv's per-build temp dir. Without it every MLX
  # rebuild re-clones fmt, nanobind, gguflib, doctest, json and metal_cpp
  # from github.com, and a single transient DNS hiccup on any one of them
  # aborts the whole deploy ("Could not resolve host: github.com", after
  # CMake's own 3 retries). That failure mode killed three separate timed
  # measurement runs on 2026-08-15 -- nanobind twice, fmt once -- despite
  # DNS resolving fine on both nodes before and after each failure. The
  # deps were already sitting in ~/repos/exo/mlx/build/_deps; they were
  # simply invisible to the temp-dir build. Reusing them makes rebuilds
  # both faster and network-independent.
  #
  # 2026-08-19: skip the (multi-minute, ~28-parallel-clang) rebuild when
  # nothing that could change the compiled extension has changed since
  # the last successful build on THIS node. Consulted + safety-checked
  # before landing (see docs/start-cluster-mlx-rebuild-skip-2026-08-19.md):
  #   - stamp lives INSIDE the venv (.venv/.mlx-installed-sha) so it dies
  #     with the venv on a `uv sync --reinstall` / fresh clone -- can't go
  #     stale relative to what's actually installed.
  #   - dirty-tree check is on TRACKED files only (git diff --quiet +
  #     --cached --quiet), so build/ and other untracked artifacts in the
  #     mlx submodule don't force a rebuild every time.
  #   - condition ALSO verifies `import mlx` succeeds in the current venv,
  #     not just "SHA matches" -- catches a venv that lost the package
  #     without the stamp knowing.
  #   - stamp is written ONLY after a successful install (never on a
  #     failed/interrupted build).
  #   - MLX_FORCE_REINSTALL=1 escape hatch bypasses the skip entirely.
  #   - 2026-08-20: the skip ALSO asserts PROVENANCE. Version/SHA stamps
  #     cannot distinguish a local-checkout build from a uv-git-cache build
  #     of the same commit, but they are not the same binary. The installed
  #     dist-info's direct_url.json must point at THIS node's ./mlx checkout
  #     (a `file://` dir_info install); anything else -- notably a vcs_info
  #     entry, meaning uv installed its own git-cloned build -- forces a
  #     rebuild from the local checkout regardless of a matching stamp.
  #   - 2026-08-20: both probe commands use `uv run --no-SYNC`. A bare
  #     `uv run` implicitly runs `uv sync` first, so the very act of ASKING
  #     "is the right mlx installed?" would re-trigger the git-source swap
  #     this step exists to prevent -- the check would corrupt the state it
  #     is checking. Observed live: a bare `uv run python3 -c ...` probe on
  #     macstudio-m4-1 printed "Uninstalled 1 package / Installed 1 package".
  ssh "$NODE" "$REMOTE_DEV_ENV; zsh -l -c '
      cd ~/repos/exo
      MLX_SHA=\$(git -C mlx rev-parse HEAD)
      STAMP=.venv/.mlx-installed-sha
      MLX_LOCAL_SRC=\$(cd mlx && pwd -P)
      NEED_BUILD=1
      if [ -z \"\${MLX_FORCE_REINSTALL:-}\" ] \\
         && git -C mlx diff --quiet \\
         && git -C mlx diff --cached --quiet \\
         && [ -f \"\$STAMP\" ] && [ \"\$(cat \"\$STAMP\")\" = \"\$MLX_SHA\" ] \\
         && uv run --no-sync python3 -c \"import mlx\" >/dev/null 2>&1 \\
         && uv run --no-sync python3 -c \"
import json, sys, pathlib, urllib.parse
from importlib.metadata import Distribution
raw = Distribution.from_name(\\\"mlx\\\").read_text(\\\"direct_url.json\\\") or \\\"\\\"
info = json.loads(raw) if raw else {}
url = info.get(\\\"url\\\", \\\"\\\")
if \\\"dir_info\\\" not in info or not url.startswith(\\\"file://\\\"):
    sys.exit(1)
got = pathlib.Path(urllib.parse.unquote(urllib.parse.urlparse(url).path)).resolve()
sys.exit(0 if got == pathlib.Path(sys.argv[1]).resolve() else 1)
\" \"\$MLX_LOCAL_SRC\" >/dev/null 2>&1; then
        echo \"  mlx unchanged (sha \${MLX_SHA:0:8}, clean, importable, local-checkout provenance) -- skipping rebuild\"
        NEED_BUILD=0
      fi
      if [ \"\$NEED_BUILD\" = 1 ]; then
        if ! xcrun -f metal >/dev/null 2>&1; then
          echo \"\"
          echo \"  ==================================================================\"
          echo \"  ERROR: mlx rebuild required but no Metal toolchain on $NODE\"
          echo \"  ------------------------------------------------------------------\"
          echo \"  DEVELOPER_DIR=\$DEVELOPER_DIR has no metal compiler.\"
          echo \"  CommandLineTools does NOT ship one -- only a full Xcode.app does.\"
          echo \"  Reinstall Xcode on $NODE (and re-run xcode-select -s), then retry.\"
          echo \"  Failing now instead of dying mid-build with a confusing\"
          echo \"  cmake/clang metal-command-not-found error.\"
          echo \"  ==================================================================\"
          echo \"\"
          exit 1
        fi
        export CMAKE_ARGS=\"-DFETCHCONTENT_BASE_DIR=\$HOME/repos/exo/mlx/build/_deps\"
        CMAKE_ARGS=\"\$CMAKE_ARGS\" uv pip install --no-deps --force-reinstall ./mlx \\
          && echo \"\$MLX_SHA\" > \"\$STAMP\"
      fi
    '" || {
    echo "Failed to rebuild MLX from source on $NODE"
    exit 1
  }

  # Pin mlx-lm to the vendored ./mlx-lm submodule (uv sync installs a stale copy).
  #
  # uv sync resolves mlx-lm from uv.lock, which pins an EXACT commit SHA
  # (the `git = ".../mlx-lm.git?branch=main#<sha>"` entry). When an exo
  # commit bumps the ./mlx-lm submodule gitlink WITHOUT also running
  # `uv lock --upgrade-package mlx-lm` + committing the new uv.lock, the
  # lockfile lags the vendored source. Worse, the package version string
  # doesn't change between mlx-lm commits, so uv reports "already satisfied"
  # and never reinstalls — the runner then imports OLD mlx_lm code while the
  # checked-out submodule has the fix. This bit us with the affine-DSv4
  # warmup crash: "[quantized_matmul] Scale type must be uint8 but received
  # type bfloat16" (make_quantization_config forced mode=mxfp8 onto affine
  # attention weights; the fix that gates the override on on-disk scale dtype
  # was in the submodule but not in the lock-pinned venv copy).
  #
  # The submodule gitlink is the source of truth for which mlx-lm THIS exo
  # commit was reviewed against, so force the venv to match it exactly. This
  # is deterministic and offline (no re-resolution against remote branch HEAD,
  # which line ~721's `git reset --hard` would clobber every run anyway).
  # Same idiom as the Rust-bindings rebuild below.
  # SKIP_NODE_INSTALLS=1: the three steps below (vendored-mlx-lm pin, Rust bindings
  # rebuild, dashboard build) all need outbound network on the node (uv/pypi, maturin,
  # npm). When ONLY Python sources changed, they are unnecessary -- the venv copies
  # already match the unchanged gitlinks -- and a node whose egress is broken must
  # still be able to start serving. Set it when the gitlinks/JS are unchanged.
  if [ "${SKIP_NODE_INSTALLS:-0}" = "1" ]; then
    echo "Skipping node installs on $NODE (SKIP_NODE_INSTALLS=1): mlx-lm pin, Rust bindings, dashboard."
  else
  echo "Pinning mlx-lm to vendored submodule on $NODE..."
  ssh "$NODE" "$REMOTE_DEV_ENV; zsh -l -c 'cd ~/repos/exo && uv pip install --no-deps --force-reinstall ./mlx-lm'" || {
    echo "Failed to pin vendored mlx-lm on $NODE"
    exit 1
  }

  # Rebuild Rust pyo3 bindings from source (uv sync installs a stale pre-compiled version)
  echo "Rebuilding Rust pyo3 bindings on $NODE..."
  ssh "$NODE" "zsh -l -c 'cd ~/repos/exo && uv pip install maturin 2>/dev/null && uv run $EXO_UV_FROZEN_FLAG maturin develop --release -m rust/exo_rs/Cargo.toml'" || {
    echo "Failed to rebuild Rust bindings on $NODE"
    exit 1
  }

  echo "Building dashboard on $NODE..."
  ssh "$NODE" "zsh -l -c 'source ~/.zshrc; cd ~/repos/exo/dashboard && npm install && npm run build'" || {
    echo "Failed to build dashboard on $NODE"
    exit 1
  }
  fi

done

# 2. Inter-Node Git Sync Check (M4-1 vs M4-2 vs MBP)
echo "Verifying commit consistency between nodes..."
COMMIT_M4_1=$(ssh macstudio-m4-1 "cd ~/repos/exo && git rev-parse --short HEAD")
COMMIT_M4_2=$(ssh macstudio-m4-2 "cd ~/repos/exo && git rev-parse --short HEAD")
# COMMIT_MBP=$(ssh macbook-m4 "cd ~/repos/exo && git rev-parse --short HEAD")

if [ "$COMMIT_M4_1" != "$COMMIT_M4_2" ]; then
  echo "CRITICAL ERROR: Cluster out of sync!"
  echo "macstudio-m4-1: $COMMIT_M4_1"
  echo "macstudio-m4-2: $COMMIT_M4_2"
  exit 1
fi
echo "Nodes synchronized on commit $COMMIT_M4_1."

# 3. Start Exo on each node
for NODE in "${NODES[@]}"; do
  echo "Starting Exo on $NODE..."


  # Reclaim-curve check (item 1b): make stuck post-kill memory an explicit,
  # named alert at launch time instead of a mysterious placement 503 later.
  # Warn-only — a failed check does not abort the launch.
  _kill_epoch_var="KILL_EPOCH_${NODE//-/_}"
  wait_for_memory_reclaim "$NODE" "${!_kill_epoch_var}" || true

  # Build the node environment string
  # AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1: Apple GPU driver env var that relaxes
  # the command buffer context store timeout. Without it, macOS's IOGPU
  # watchdog kills our process with kIOGPUCommandBufferCallbackErrorImpacting-
  # Interactivity when long ML workloads block WindowServer compositing —
  # silent SIGABRT that MLX's check_error never gets to log because the
  # kernel kills us first. Recommended by MLX maintainer in mlx#3267 and
  # confirmed working by reporter.
  # IOGPU silent SIGABRT root-caused (ResidencySet::insert calling
  # IOGPUMetalResidencySet::addAllocation which unconditionally aborts on
  # certain conditions). Fixed in fork mlx/backend/metal/resident.cpp by
  # routing all allocations through unwired_set_. The DYLD interposer that
  # caught it is no longer needed.
  EXO_ENV="PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 IBV_FORK_SAFE=1 AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1"
  EXO_ENV="$EXO_ENV EXO_ZENOH_NAMESPACE=$EXO_ZENOH_NAMESPACE"
  EXO_ENV="$EXO_ENV EXO_FAST_SYNCH=$EXO_FAST_SYNCH"
  EXO_ENV="$EXO_ENV EXO_MAX_ACTIVE_TASKS=$EXO_MAX_ACTIVE_TASKS"
  # EXO_PYSAMPLER=1 (2026-08-22): activates an in-process Python-level
  # stack sampler (~1kHz, sys._current_frames()-based) via a
  # sitecustomize.py placed on PYTHONPATH, for the decode idle-gap
  # investigation (see docs/decode-idle-time-investigation-interim-
  # synthesis-2026-08-22.md). Zero-privilege alternative to py-spy,
  # which requires root/sudo on macOS. NOT wired to a repo file --
  # points at a diagnostic-only script placed manually in /tmp on each
  # Studio (never committed; consistent with the exo deploy hard rule
  # of never live-editing the deployed repo/mlx code, since this file
  # lives entirely outside the repo). PYTHONPATH forwarding is
  # otherwise unused by production, so this is safe to leave wired
  # unconditionally -- with EXO_PYSAMPLER unset, sitecustomize.py's own
  # top-level `if _ENABLED:` guard means the import is a no-op.
  [ -n "${EXO_PYTHONPATH_DIAG:-}" ] && EXO_ENV="$EXO_ENV PYTHONPATH=$EXO_PYTHONPATH_DIAG"
  [ -n "${EXO_PYSAMPLER:-}" ] && EXO_ENV="$EXO_ENV EXO_PYSAMPLER=$EXO_PYSAMPLER"
  [ -n "${EXO_PYSAMPLER_INTERVAL_MS:-}" ] && EXO_ENV="$EXO_ENV EXO_PYSAMPLER_INTERVAL_MS=$EXO_PYSAMPLER_INTERVAL_MS"
  # PP-only: the classic small-draft-model speculation path. Was
  # previously exported unconditionally regardless of sharding mode;
  # gated here (2026-08-16, TP-only pivot) since it has no effect
  # under Tensor sharding (pp_speculation.get_pipeline_info() finds no
  # PipelineLastLayer and the whole PP-spec loop never engages) but
  # was cluttering the live env of every TP launch.
  if [ "${DSV4_SHARDING:-Tensor}" = "Pipeline" ]; then
    : "${EXO_PP_DRAFT_MODEL:=$HOME/.exo/models/mlx-community--Qwen3.5-0.8B-MLX-8bit}"
    EXO_ENV="$EXO_ENV EXO_PP_DRAFT_MODEL=$EXO_PP_DRAFT_MODEL"
  fi
  # Tracing default OFF in prod (session-3 A/B); export EXO_TRACING_ENABLED=true to enable.
  [ "${EXO_TRACING_ENABLED:-false}" = "true" ] && EXO_ENV="$EXO_ENV EXO_TRACING_ENABLED=true"
  [ "${EXO_TRACING_ENABLED:-false}" != "true" ] && EXO_ENV="$EXO_ENV EXO_TRACING_ENABLED=false"
  # Round-11 c=1 phase-boundary marks (exo.worker.engines.mlx.phase_marks +
  # exo.api.phase_marks). Default OFF; export EXO_PHASE_MARKS=1 to enable.
  # G4 (round11 hard rule): MUST be in this allow-list or the runner/API
  # processes never see it and the whole boot measures nothing (R4/Ask-A
  # lesson).
  [ -n "${EXO_PHASE_MARKS:-}" ] && EXO_ENV="$EXO_ENV EXO_PHASE_MARKS=$EXO_PHASE_MARKS"
  # Round-12 I16: event-triggered wake for the worker's plan_step loop
  # (exo.worker.main._PLAN_EVENT_WAKE_ENABLED), replacing the 100ms poll tick
  # with an Event signalled at the state-apply point; the 100ms sleep stays as
  # a fallback timeout. Default OFF; export EXO_WORKER_PLAN_EVENT_WAKE=1 to
  # enable. Same allow-list rule as EXO_PHASE_MARKS above: without this line
  # the runner PIDs never see the var and the gate silently stays OFF.
  [ -n "${EXO_WORKER_PLAN_EVENT_WAKE:-}" ] && EXO_ENV="$EXO_ENV EXO_WORKER_PLAN_EVENT_WAKE=$EXO_WORKER_PLAN_EVENT_WAKE"
  [ "${MLX_DISABLE_COMPILE:-}" = "1" ] && EXO_ENV="$EXO_ENV MLX_DISABLE_COMPILE=1"
  [ "${MALLOC_STACK_LOGGING:-}" = "1" ] && EXO_ENV="$EXO_ENV MallocStackLogging=1 MallocStackLoggingNoCompact=1"
  [ -n "${MLX_LOG_NEW_BUFFER_PATH:-}" ] && EXO_ENV="$EXO_ENV MLX_LOG_NEW_BUFFER_PATH=$MLX_LOG_NEW_BUFFER_PATH"
  # EXO_PP_LAYER_SPLIT: manual override for placement_utils.py's proportional
  # (memory-fraction-based) layer allocation across PP ranks. Format "A,B"
  # for a 2-node split (e.g. "21,22"). Used to A/B test whether the
  # rank-to-layer-count assignment (which drifts run-to-run based on each
  # node's free RAM at placement time) affects prefill throughput decay.
  # The master (elected on either node) reads this from its own env, so it
  # must be in the shared EXO_ENV applied to both nodes, not runner-only.
  # PP-only concept (there is no per-rank "layer split" under Tensor
  # sharding, every rank holds every layer) -- gated 2026-08-16.
  if [ "${DSV4_SHARDING:-Tensor}" = "Pipeline" ]; then
    [ -n "${EXO_PP_LAYER_SPLIT:-}" ] && EXO_ENV="$EXO_ENV EXO_PP_LAYER_SPLIT=$EXO_PP_LAYER_SPLIT"
  fi
  # MLX_JACCL_STALL_TIMEOUT_US: jaccl's collective-poll-loop stall watchdog
  # (mesh_impl.h StallWatch), default 8s. Calibrated for TP-style frequent
  # short collectives ("well under a second" per the source comment) — PP's
  # long individual p2p send/recv (model forward on the peer rank between
  # handoffs) can legitimately exceed 8s at high context, same class of
  # issue as the MLX_EVENT_WAIT_TIMEOUT_MS / EXO_RUNNER_HANG_TIMEOUT_SECONDS
  # fixes already applied for MlxRing PP mode. Raise for PP+MlxJaccl testing.
  [ -n "${MLX_JACCL_STALL_TIMEOUT_US:-}" ] && EXO_ENV="$EXO_ENV MLX_JACCL_STALL_TIMEOUT_US=$MLX_JACCL_STALL_TIMEOUT_US"
  # EXO_RUNNER_HANG_TIMEOUT_SECONDS: raise for the reliable ARQ path — large
  # prefill all_reduces are slow (4KB stop-and-wait; UC can't do fast large or
  # concurrent sends) and can legitimately run past the default 45s.
  # PP mode: must be >= MLX_EVENT_WAIT_TIMEOUT_MS (1800s) so the supervisor
  # doesn't SIGKILL the runner during a legitimate long first-decode drain.
  # Default 45s is incoherent with the 1800s Event::wait — the supervisor
  # kills at 45s before the GPU wait can resolve.
  if [ "${DSV4_SHARDING:-Tensor}" = "Pipeline" ] && [ -z "${EXO_RUNNER_HANG_TIMEOUT_SECONDS:-}" ]; then
    EXO_RUNNER_HANG_TIMEOUT_SECONDS=1800
  fi
  [ -n "${EXO_RUNNER_HANG_TIMEOUT_SECONDS:-}" ] && EXO_ENV="$EXO_ENV EXO_RUNNER_HANG_TIMEOUT_SECONDS=$EXO_RUNNER_HANG_TIMEOUT_SECONDS"
  # Stack-class hang guard (design doc "Fix B", 2026-10-05; supervisor.py).
  # EXO_RUNNER_HANG_STACK_MODE=off|shadow|arm, read at runner-module import;
  # default shadow (classifier runs on plateau ticks and logs verdict+inputs,
  # kill path unchanged). Arm only after a soak's shadow logs validate the
  # classifier. Audited before adding: no stale value exists anywhere, these
  # are new. Threaded here because the runner env is an ALLOWLIST — without
  # these lines the mode silently stays at its in-code default (same rule as
  # EXO_PHASE_MARKS / EXO_WORKER_PLAN_EVENT_WAKE).
  [ -n "${EXO_RUNNER_HANG_STACK_MODE:-}" ] && EXO_ENV="$EXO_ENV EXO_RUNNER_HANG_STACK_MODE=$EXO_RUNNER_HANG_STACK_MODE"
  # EXO_RUNNER_HANG_SPIN_FRACTION: CPU-time delta between probe ticks / wall
  # interval vs this fraction (default 0.5) — separates the 100%-CPU
  # jaccl-spin wedge (kill fast) from healthy at-ceiling prefill (blocked).
  [ -n "${EXO_RUNNER_HANG_SPIN_FRACTION:-}" ] && EXO_ENV="$EXO_ENV EXO_RUNNER_HANG_SPIN_FRACTION=$EXO_RUNNER_HANG_SPIN_FRACTION"
  # EXO_RUNNER_HANG_CEILING_MARGIN_GB: "at ceiling" = footprint within this
  # many GB of hw.memsize (default 2.0). gpu-class extension requires it.
  [ -n "${EXO_RUNNER_HANG_CEILING_MARGIN_GB:-}" ] && EXO_ENV="$EXO_ENV EXO_RUNNER_HANG_CEILING_MARGIN_GB=$EXO_RUNNER_HANG_CEILING_MARGIN_GB"
  # R1 instrumentation (2026-12-15), default off. Read by
  # dsv41/r1_instrument.py at engine build. The runner env is an ALLOWLIST, so
  # without these lines the variables never reach the runner. Values are paths
  # or 0/1 (no spaces), so they ride in EXO_ENV unquoted.
  # EXO_DSV41_STREAM_* (2026-12-17): streamed routed experts (dsv41/expert_stream.py): SLOTS = expert slots per layer (unset/0 = the stock all-resident
  # lane), PROTECTED_SHARE, NOCACHE, READ_WORKERS, PREFILL (scratch for prefill chunks), STATS_DIR (a JSON of pool counters is written there every few seconds).
  # EXO_DSV41_STREAM_REPACK_DIR / _STRICT (2026-12-17): a per-rank expert repack (dsv41/expert_repack.py) read instead of the checkpoint's 12.7 MiB range; the directory is
  # per Studio (each holds its own rank's files). EXO_STABLE_RANK_ORDER=1 (read by the MASTER, placement.py) keeps Studio 1 (smallest friendly name) tensor-parallel rank 0 on every launch.
  # EXO_DSV41_PARK=0 (2026-12-17): no parking of idle sessions to SSD (an evicted conversation is discarded), so a comparison run re-prefills like the resident reference does
  # instead of restoring KV that an earlier decode produced.
  # EXO_TAP* (2026-12-16): hidden-state tap (r1_instrument.install_tap); X_LAYERS is a comma list or "all"; the writer is the process whose hostname
  # contains EXO_TAP_HOST (rank numbers swap machines between launches), or without it the ranks in EXO_TAP_RANKS.
  # EXO_UNCENSOR_HOOK_KERNEL=1 (default OFF): the hook's projection of every site as ONE Metal dispatch (dsv41/hook_proj.py), validated against the reference chain at install, which it falls back to on any failure.
  for _r1v in EXO_ROUTER_TRACE EXO_ROUTER_TRACE_DIR EXO_UNCENSOR_HOOK EXO_UNCENSOR_HOOK_ALWAYS EXO_UNCENSOR_HOOK_KERNEL EXO_JACCL_COORD_IP_PREFIX EXO_JACCL_COORD_FROM_IFACES EXO_TAP EXO_TAP_HOST EXO_TAP_RANKS EXO_TAP_X_LAYERS EXO_TAP_STRIDE EXO_DSV41_STREAM_SLOTS EXO_DSV41_STREAM_PROTECTED_SHARE EXO_DSV41_STREAM_NOCACHE EXO_DSV41_STREAM_READ_WORKERS EXO_DSV41_STREAM_PREFILL EXO_DSV41_STREAM_STATS_DIR EXO_DSV41_STREAM_REPACK_DIR EXO_DSV41_STREAM_REPACK_STRICT EXO_STABLE_RANK_ORDER EXO_DSV41_PARK EXO_DSV41_LAYERS; do
    if [ -n "${!_r1v:-}" ]; then EXO_ENV="$EXO_ENV $_r1v=${!_r1v}"; fi
  done
  # MLX_JACCL_RELIABLE_INFLIGHT: reliable-path pipeline depth. Depth 8 is
  # validated for sz<=2 chunks (<=16KB concurrent UC sends are clean; the old
  # MUST-be-1 note predates the 2026-07-06 pipelining patch, mlx 452fbebf).
  : "${MLX_JACCL_RELIABLE_INFLIGHT:=8}"
  [ -n "${MLX_JACCL_RELIABLE_INFLIGHT:-}" ] && EXO_ENV="$EXO_ENV MLX_JACCL_RELIABLE_INFLIGHT=$MLX_JACCL_RELIABLE_INFLIGHT"
  # MLX_JACCL_V2_OPT: bitmask (default 0 = unchanged) of the reliable_all_reduce_v2 CPU-traffic optimizations of the rebuilt libjaccl: 1 persistent assembly buffer, 2 header-only re-arm zeroing, 4 multi-threaded bulk copy / reduce.
  # With the delta-prefill bundle on, the patched libjaccl (scripts/jaccl_v2opt/install.sh) runs with MLX_JACCL_V2_OPT=7 (the stock library ignores the variable).
  if [ "${EXO_DSV41_PREFILL_FAST:-1}" = "1" ]; then : "${MLX_JACCL_V2_OPT:=7}"; fi
  [ -n "${MLX_JACCL_V2_OPT:-}" ] && EXO_ENV="$EXO_ENV MLX_JACCL_V2_OPT=$MLX_JACCL_V2_OPT"
  # MLX_JACCL_DATA_RECV_POOL: gates the standing pre-posted recv pool on the
  # data QP (Sections 52/64). The C++ reads it via std::getenv and its own
  # comment advertises "=0 to A/B against the old behaviour" -- but it was
  # never threaded here, and the runner environment is an ALLOWLIST, so that
  # A/B was not actually runnable through the deploy path. Section 52's
  # 1403->0 result came from comparing rebuilds, not from toggling this gate.
  # Threaded 2026-08-16 so the gate is genuinely testable.
  [ -n "${MLX_JACCL_DATA_RECV_POOL:-}" ] && EXO_ENV="$EXO_ENV MLX_JACCL_DATA_RECV_POOL=$MLX_JACCL_DATA_RECV_POOL"
  # MLX_JACCL_P2P_DRAIN_QUIET_US: quiet period for the p2p send()/recv()
  # drain loops only (Section 71), split out from the collective ack
  # retransmit timer. Default 25ms in the C++. Threaded here from the
  # start -- Section 66's lesson was that a gate nobody can toggle is a
  # gate nobody can A/B, and MLX_JACCL_DATA_RECV_POOL sat untestable for
  # a fortnight because of exactly that. Set to 500000 to restore the
  # old shared-timer behaviour for comparison.
  [ -n "${MLX_JACCL_P2P_DRAIN_QUIET_US:-}" ] && EXO_ENV="$EXO_ENV MLX_JACCL_P2P_DRAIN_QUIET_US=$MLX_JACCL_P2P_DRAIN_QUIET_US"
  [ -n "${MLX_LOG_ARRAY_DESC_COUNT_INTERVAL:-}" ] && EXO_ENV="$EXO_ENV MLX_LOG_ARRAY_DESC_COUNT_INTERVAL=$MLX_LOG_ARRAY_DESC_COUNT_INTERVAL"
  [ -n "${MLX_PER_TYPE_DUMP_INTERVAL:-}" ] && EXO_ENV="$EXO_ENV MLX_PER_TYPE_DUMP_INTERVAL=$MLX_PER_TYPE_DUMP_INTERVAL"
  [ -n "${MLX_PER_TYPE_TRACK:-}" ] && EXO_ENV="$EXO_ENV MLX_PER_TYPE_TRACK=$MLX_PER_TYPE_TRACK"
  [ -n "${MLX_LM_EAGER_EVAL_CACHES:-}" ] && EXO_ENV="$EXO_ENV MLX_LM_EAGER_EVAL_CACHES=$MLX_LM_EAGER_EVAL_CACHES"
  [ -n "${MLX_LM_CLEAR_COMPILE_CACHE_INTERVAL:-}" ] && EXO_ENV="$EXO_ENV MLX_LM_CLEAR_COMPILE_CACHE_INTERVAL=$MLX_LM_CLEAR_COMPILE_CACHE_INTERVAL"
  [ -n "${MLX_LM_SYNC_AFTER_STEP:-}" ] && EXO_ENV="$EXO_ENV MLX_LM_SYNC_AFTER_STEP=$MLX_LM_SYNC_AFTER_STEP"
  [ -n "${MLX_GPU_TIME:-}" ] && EXO_ENV="$EXO_ENV MLX_GPU_TIME=$MLX_GPU_TIME"
  [ -n "${EXO_DECODE_PROBE:-}" ] && EXO_ENV="$EXO_ENV EXO_DECODE_PROBE=$EXO_DECODE_PROBE"
  [ -n "${EXO_DECODE_PROBE_EVERY:-}" ] && EXO_ENV="$EXO_ENV EXO_DECODE_PROBE_EVERY=$EXO_DECODE_PROBE_EVERY"
  [ -n "${EXO_DSV4_DEGEN_PROBE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_DEGEN_PROBE=$EXO_DSV4_DEGEN_PROBE"
  [ -n "${MLX_GPU_TIME_LOG_EVERY:-}" ] && EXO_ENV="$EXO_ENV MLX_GPU_TIME_LOG_EVERY=$MLX_GPU_TIME_LOG_EVERY"
  [ -n "${MLX_SDPA_BLOCKS:-}" ] && EXO_ENV="$EXO_ENV MLX_SDPA_BLOCKS=$MLX_SDPA_BLOCKS"
  [ -n "${MLX_LM_SDPA_ROWSPLIT:-}" ] && EXO_ENV="$EXO_ENV MLX_LM_SDPA_ROWSPLIT=$MLX_LM_SDPA_ROWSPLIT"
  [ -n "${MLX_BUILD_PROBE:-}" ] && EXO_ENV="$EXO_ENV MLX_BUILD_PROBE=$MLX_BUILD_PROBE"
  [ -n "${MLX_BUILD_PROBE_LOG_EVERY:-}" ] && EXO_ENV="$EXO_ENV MLX_BUILD_PROBE_LOG_EVERY=$MLX_BUILD_PROBE_LOG_EVERY"
  [ -n "${MLX_OP_PROBE:-}" ] && EXO_ENV="$EXO_ENV MLX_OP_PROBE=$MLX_OP_PROBE"
  [ -n "${MLX_MAX_OPS_PER_BUFFER:-}" ] && EXO_ENV="$EXO_ENV MLX_MAX_OPS_PER_BUFFER=$MLX_MAX_OPS_PER_BUFFER"
  [ -n "${MLX_CMDBUF_COMMIT_LOG:-}" ] && EXO_ENV="$EXO_ENV MLX_CMDBUF_COMMIT_LOG=$MLX_CMDBUF_COMMIT_LOG"
  [ -n "${MLX_MAX_MB_PER_BUFFER:-}" ] && EXO_ENV="$EXO_ENV MLX_MAX_MB_PER_BUFFER=$MLX_MAX_MB_PER_BUFFER"
  # M-batched sorted-run gather qmv kill switch / tuning (mlx cb539cda).
  [ -n "${MLX_GATHER_QMV_RHS:-}" ] && EXO_ENV="$EXO_ENV MLX_GATHER_QMV_RHS=$MLX_GATHER_QMV_RHS"
  [ -n "${MLX_GATHER_QMV_RHS_TILE:-}" ] && EXO_ENV="$EXO_ENV MLX_GATHER_QMV_RHS_TILE=$MLX_GATHER_QMV_RHS_TILE"
  [ -n "${EXO_PP_DEBUG:-}" ] && EXO_ENV="$EXO_ENV EXO_PP_DEBUG=$EXO_PP_DEBUG"
  [ -n "${MLX_GATHER_QMV_RHS_RPS:-}" ] && EXO_ENV="$EXO_ENV MLX_GATHER_QMV_RHS_RPS=$MLX_GATHER_QMV_RHS_RPS"
  EXO_ENV="$EXO_ENV EXO_PREFILL_STEP_SIZE=$EXO_PREFILL_STEP_SIZE"
  [ -n "${EXO_PREFILL_STEP_SIZE_HIGH_CTX:-}" ] && EXO_ENV="$EXO_ENV EXO_PREFILL_STEP_SIZE_HIGH_CTX=$EXO_PREFILL_STEP_SIZE_HIGH_CTX"
  [ -n "${EXO_PREFILL_STEP_SIZE_CROSSOVER:-}" ] && EXO_ENV="$EXO_ENV EXO_PREFILL_STEP_SIZE_CROSSOVER=$EXO_PREFILL_STEP_SIZE_CROSSOVER"
  EXO_ENV="$EXO_ENV EXO_PREFILL_CLEAR_CACHE_INTERVAL=$EXO_PREFILL_CLEAR_CACHE_INTERVAL"
  EXO_ENV="$EXO_ENV EXO_DSV4_SEQSPLIT_BALANCED=$EXO_DSV4_SEQSPLIT_BALANCED"
  [ -n "${EXO_DSV4_SPARSE_SDPA_TILE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SPARSE_SDPA_TILE=$EXO_DSV4_SPARSE_SDPA_TILE"
  [ -n "${EXO_DSV4_SINGLE_GATHER:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SINGLE_GATHER=$EXO_DSV4_SINGLE_GATHER"
  [ -n "${EXO_DSV4_FUSED_SOFTMAX:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_FUSED_SOFTMAX=$EXO_DSV4_FUSED_SOFTMAX"
  # MLX gather_qmm_rhs_lhs tile override (opt/gqmm-tile-env branch)
  [ -n "${MLX_GQMM_RHS_LHS_BM:-}" ] && EXO_ENV="$EXO_ENV MLX_GQMM_RHS_LHS_BM=$MLX_GQMM_RHS_LHS_BM"
  [ -n "${MLX_GQMM_RHS_LHS_BN:-}" ] && EXO_ENV="$EXO_ENV MLX_GQMM_RHS_LHS_BN=$MLX_GQMM_RHS_LHS_BN"
  [ -n "${MLX_GQMM_RHS_LHS_BK:-}" ] && EXO_ENV="$EXO_ENV MLX_GQMM_RHS_LHS_BK=$MLX_GQMM_RHS_LHS_BK"
  [ -n "${MLX_GQMM_RHS_LHS_WM:-}" ] && EXO_ENV="$EXO_ENV MLX_GQMM_RHS_LHS_WM=$MLX_GQMM_RHS_LHS_WM"
  [ -n "${MLX_GQMM_RHS_LHS_WN:-}" ] && EXO_ENV="$EXO_ENV MLX_GQMM_RHS_LHS_WN=$MLX_GQMM_RHS_LHS_WN"
  # SDPA D=512 fused kernel (gated, default off)
  [ -n "${MLX_SDPA_D512_FUSED:-}" ] && EXO_ENV="$EXO_ENV MLX_SDPA_D512_FUSED=$MLX_SDPA_D512_FUSED"
  [ -n "${MLX_SDPA_D512_BQ16:-}" ] && EXO_ENV="$EXO_ENV MLX_SDPA_D512_BQ16=$MLX_SDPA_D512_BQ16"
  [ -n "${EXO_PREFILL_GPU_TRACE:-}" ] && EXO_ENV="$EXO_ENV EXO_PREFILL_GPU_TRACE=$EXO_PREFILL_GPU_TRACE"
  [ -n "${EXO_PREFILL_GPU_TIME:-}" ] && EXO_ENV="$EXO_ENV EXO_PREFILL_GPU_TIME=$EXO_PREFILL_GPU_TIME"
  [ -n "${EXO_PREFILL_ASYNC_EVAL:-}" ] && EXO_ENV="$EXO_ENV EXO_PREFILL_ASYNC_EVAL=$EXO_PREFILL_ASYNC_EVAL"
  [ -n "${EXO_PREFILL_EVAL_INTERVAL:-}" ] && EXO_ENV="$EXO_ENV EXO_PREFILL_EVAL_INTERVAL=$EXO_PREFILL_EVAL_INTERVAL"
  EXO_ENV="$EXO_ENV EXO_DSV4_BATCHED_PREFILL=$EXO_DSV4_BATCHED_PREFILL"
  EXO_ENV="$EXO_ENV EXO_BATCHED_PREFILL_RENDEZVOUS_MS=$EXO_BATCHED_PREFILL_RENDEZVOUS_MS"
  [ -n "$EXO_PROFILER" ] && EXO_ENV="$EXO_ENV EXO_PROFILER=$EXO_PROFILER"
  [ -n "$EXO_PROFILER_SYNC_SPANS" ] && EXO_ENV="$EXO_ENV EXO_PROFILER_SYNC_SPANS=$EXO_PROFILER_SYNC_SPANS"
  # EXO_PROFILER_DECODE_EVERY=N (engine default 32): dump + reset the decode span table every N rounds; EXO_PROFILER_PREFILL_DUMP=1: dump the span table accumulated by the turn's prefill at round 1 (attribution runs only).
  [ -n "${EXO_PROFILER_DECODE_EVERY:-}" ] && EXO_ENV="$EXO_ENV EXO_PROFILER_DECODE_EVERY=$EXO_PROFILER_DECODE_EVERY"
  [ -n "${EXO_PROFILER_PREFILL_DUMP:-}" ] && EXO_ENV="$EXO_ENV EXO_PROFILER_PREFILL_DUMP=$EXO_PROFILER_PREFILL_DUMP"
  [ -n "${EXO_DSV41_CACHE_PROFILE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CACHE_PROFILE=$EXO_DSV41_CACHE_PROFILE"
  [ -n "${EXO_DSV41_PREFILL_TAPS_LIST:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_PREFILL_TAPS_LIST=$EXO_DSV41_PREFILL_TAPS_LIST"
  [ -n "${EXO_DSV41_BALLAST_GB:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_BALLAST_GB=$EXO_DSV41_BALLAST_GB"
  [ -n "${DSV41_DECODE_PRIME:-}" ] && EXO_ENV="$EXO_ENV DSV41_DECODE_PRIME=$DSV41_DECODE_PRIME"
  [ -n "${EXO_DSV41_IDLE_CLEAR_CACHE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_IDLE_CLEAR_CACHE=$EXO_DSV41_IDLE_CLEAR_CACHE"
  [ -n "${EXO_DSV41_ROUND_MEM:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_ROUND_MEM=$EXO_DSV41_ROUND_MEM"
  [ -n "${EXO_DSV41_PREFILL_MEM:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_PREFILL_MEM=$EXO_DSV41_PREFILL_MEM"
  [ -n "${EXO_DSV41_VISION:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_VISION=$EXO_DSV41_VISION"
  [ -n "${EXO_DSV41_ALLSUM_WAIT:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_ALLSUM_WAIT=$EXO_DSV41_ALLSUM_WAIT"
  [ -n "${EXO_DSV41_ALLSUM_WAIT_EVERY:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_ALLSUM_WAIT_EVERY=$EXO_DSV41_ALLSUM_WAIT_EVERY"
  [ -n "${EXO_DSV41_DECODE_CLEAR_CACHE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_DECODE_CLEAR_CACHE=$EXO_DSV41_DECODE_CLEAR_CACHE"
  [ -n "${EXO_DSV41_PREFILL_KV_TOUCH:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_PREFILL_KV_TOUCH=$EXO_DSV41_PREFILL_KV_TOUCH"
  [ -n "${EXO_DSV41_REWIRE_AT_DECODE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_REWIRE_AT_DECODE=$EXO_DSV41_REWIRE_AT_DECODE"
  [ -n "${EXO_DSV41_KV_REMAT:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_KV_REMAT=$EXO_DSV41_KV_REMAT"
  [ -n "${DSV41_SYNC_EVERY_N:-}" ] && EXO_ENV="$EXO_ENV DSV41_SYNC_EVERY_N=$DSV41_SYNC_EVERY_N"
  [ -n "${EXO_DSV41_LEVERS_FILE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_LEVERS_FILE=$EXO_DSV41_LEVERS_FILE"
  # Cold-turn ops-per-buffer policy (default off): a conversation that was
  # cold-filled at depth runs at T_COLD, everything else at T_WARM. Threaded
  # because the runner env is an allow-list -- an unthreaded var reads exactly
  # like a lever with no effect.
  [ -n "${EXO_DSV41_OPS_POLICY:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_OPS_POLICY=$EXO_DSV41_OPS_POLICY"
  [ -n "${EXO_DSV41_OPS_COLD_MIN:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_OPS_COLD_MIN=$EXO_DSV41_OPS_COLD_MIN"
  [ -n "${EXO_DSV41_OPS_T_COLD:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_OPS_T_COLD=$EXO_DSV41_OPS_T_COLD"
  [ -n "${EXO_DSV41_OPS_T_WARM:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_OPS_T_WARM=$EXO_DSV41_OPS_T_WARM"
  [ -n "$EXO_DSV4_SECTION_TIME" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SECTION_TIME=$EXO_DSV4_SECTION_TIME"
  [ -n "$EXO_DSV4_SECTION_TIME_LOG_EVERY" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SECTION_TIME_LOG_EVERY=$EXO_DSV4_SECTION_TIME_LOG_EVERY"
  [ -n "$EXO_DSV4_PREFILL_ARGPARTITION" ] && EXO_ENV="$EXO_ENV EXO_DSV4_PREFILL_ARGPARTITION=$EXO_DSV4_PREFILL_ARGPARTITION"
  [ -n "${EXO_DSV4_ARGPARTITION_MIN_P:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_ARGPARTITION_MIN_P=$EXO_DSV4_ARGPARTITION_MIN_P"
  [ -n "$EXO_DSV4_LMHEAD_LASTROW" ] && EXO_ENV="$EXO_ENV EXO_DSV4_LMHEAD_LASTROW=$EXO_DSV4_LMHEAD_LASTROW"
  [ -n "${EXO_DSV4_LMHEAD_MXFP8:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_LMHEAD_MXFP8=$EXO_DSV4_LMHEAD_MXFP8"
  [ -n "$EXO_DSV4_SEQ_SPLIT" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SEQ_SPLIT=$EXO_DSV4_SEQ_SPLIT"
  # Seq-split output reconstruction path: default (unset/1) uses a
  # zero-padded all_sum on the TOP-LEVEL group (2x wire bytes) to work
  # around a subgroup all_gather wedge (no TCP coordinator on subgroups
  # -> reliable ARQ couldn't arm there, observed 2026-07-06). Tonight's
  # 2026-08-21 jaccl fix (commit f8b77fe5a, "give subgroups their own
  # TCP coordinator") may have retired that precondition -- set to 0 to
  # test the real (cheaper) subgroup all_gather path. See deepseek_v4.py
  # docstring at _SEQ_SPLIT_GATHER_VIA_ALLSUM for full context.
  [ -n "$EXO_DSV4_SEQSPLIT_GATHER_VIA_ALLSUM" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SEQSPLIT_GATHER_VIA_ALLSUM=$EXO_DSV4_SEQSPLIT_GATHER_VIA_ALLSUM"
  # JIT model lifecycle (master + API read these; always forwarded so the
  # kill-switch and reserve are explicit in the runner env).
  EXO_ENV="$EXO_ENV EXO_JIT_ENABLED=$EXO_JIT_ENABLED"
  EXO_ENV="$EXO_ENV EXO_JIT_MEMORY_RESERVE_GB=$EXO_JIT_MEMORY_RESERVE_GB"
  EXO_ENV="$EXO_ENV EXO_JIT_LOAD_TIMEOUT_SECONDS=$EXO_JIT_LOAD_TIMEOUT_SECONDS"
  EXO_ENV="$EXO_ENV EXO_JIT_IDLE_UNLOAD_SECONDS=$EXO_JIT_IDLE_UNLOAD_SECONDS"
  EXO_ENV="$EXO_ENV EXO_JIT_PLACEMENT_WAIT_SECONDS=$EXO_JIT_PLACEMENT_WAIT_SECONDS"
  [ -n "${EXO_DSV4_HEAPCENSUS:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_HEAPCENSUS=$EXO_DSV4_HEAPCENSUS"
  [ -n "$EXO_DSV4_SEQ_SPLIT_MIN_L" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SEQ_SPLIT_MIN_L=$EXO_DSV4_SEQ_SPLIT_MIN_L"
  [ -n "$EXO_PREFIX_CACHE_TRACE" ] && EXO_ENV="$EXO_ENV EXO_PREFIX_CACHE_TRACE=$EXO_PREFIX_CACHE_TRACE"
  # Per-chunk active/cache-memory trace on the TP prefill path (2026-09-14,
  # docs/PERFORMANCE_HISTORY.md §3.2). Off by default -- diagnostic only, for
  # investigating the 340K prefill-cliff mechanism's residual uncertainties
  # (k_eff, bimodal stall amplitude). See generate.py's prefill() for detail.
  [ -n "${EXO_PREFILL_MEM_TRACE:-}" ] && EXO_ENV="$EXO_ENV EXO_PREFILL_MEM_TRACE=$EXO_PREFILL_MEM_TRACE"
  [ -n "${EXO_PREFILL_MEM_TRACE_INTERVAL:-}" ] && EXO_ENV="$EXO_ENV EXO_PREFILL_MEM_TRACE_INTERVAL=$EXO_PREFILL_MEM_TRACE_INTERVAL"
  [ -n "$EXO_RUNNER_COREDUMP" ] && EXO_ENV="$EXO_ENV EXO_RUNNER_COREDUMP=$EXO_RUNNER_COREDUMP"
  [ -n "$EXO_MEMORY_PROFILE_PATH" ] && EXO_ENV="$EXO_ENV EXO_MEMORY_PROFILE_PATH=$EXO_MEMORY_PROFILE_PATH EXO_MEMORY_PROFILE_INTERVAL=$EXO_MEMORY_PROFILE_INTERVAL"
  [ -n "$EXO_TRACEMALLOC_PATH" ] && EXO_ENV="$EXO_ENV EXO_TRACEMALLOC_PATH=$EXO_TRACEMALLOC_PATH EXO_TRACEMALLOC_INTERVAL=$EXO_TRACEMALLOC_INTERVAL EXO_TRACEMALLOC_TOP_N=$EXO_TRACEMALLOC_TOP_N"
  [ "$EXO_MLX_CLEAR_CACHE_INTERVAL" != "0" ] && EXO_ENV="$EXO_ENV EXO_MLX_CLEAR_CACHE_INTERVAL=$EXO_MLX_CLEAR_CACHE_INTERVAL"
  EXO_ENV="$EXO_ENV EXO_GC_COLLECT_INTERVAL=$EXO_GC_COLLECT_INTERVAL"
  [ "$EXO_MALLOC_RELIEF_INTERVAL" != "0" ] && EXO_ENV="$EXO_ENV EXO_MALLOC_RELIEF_INTERVAL=$EXO_MALLOC_RELIEF_INTERVAL"
  [ -n "$EXO_PROFILER_LEVEL" ] && EXO_ENV="$EXO_ENV EXO_PROFILER_LEVEL=$EXO_PROFILER_LEVEL"
  EXO_ENV="$EXO_ENV EXO_LAYER_EVAL_INTERVAL=$EXO_LAYER_EVAL_INTERVAL"
  EXO_ENV="$EXO_ENV EXO_DRAFT_KV_WINDOW=$EXO_DRAFT_KV_WINDOW"
  EXO_ENV="$EXO_ENV EXO_KV_CACHE_BITS=$EXO_KV_CACHE_BITS"
  if [ -n "$EXO_TURBOQUANT" ]; then
    EXO_ENV="$EXO_ENV EXO_TURBOQUANT=$EXO_TURBOQUANT"
  fi
  EXO_ENV="$EXO_ENV EXO_SPECULATIVE=$EXO_SPECULATIVE"
  EXO_ENV="$EXO_ENV EXO_SPECULATIVE_GAMMA=$EXO_SPECULATIVE_GAMMA"
  [ -n "${EXO_QWEN_SPECULATIVE_GAMMA:-}" ] && EXO_ENV="$EXO_ENV EXO_QWEN_SPECULATIVE_GAMMA=$EXO_QWEN_SPECULATIVE_GAMMA"
  EXO_ENV="$EXO_ENV EXO_COMPUTE_DTYPE=$EXO_COMPUTE_DTYPE"
  EXO_ENV="$EXO_ENV EXO_RUNNER_QOS=$EXO_RUNNER_QOS"
  EXO_ENV="$EXO_ENV LOG_LEVEL=$LOG_LEVEL"

  # Cluster-wide sampling defaults (only export if explicitly set).
  [ -n "$EXO_DEFAULT_TEMPERATURE" ] && EXO_ENV="$EXO_ENV EXO_DEFAULT_TEMPERATURE=$EXO_DEFAULT_TEMPERATURE"
  [ -n "$EXO_DEFAULT_TOP_P" ] && EXO_ENV="$EXO_ENV EXO_DEFAULT_TOP_P=$EXO_DEFAULT_TOP_P"
  [ -n "$EXO_DEFAULT_TOP_K" ] && EXO_ENV="$EXO_ENV EXO_DEFAULT_TOP_K=$EXO_DEFAULT_TOP_K"
  [ -n "$EXO_DEFAULT_MIN_P" ] && EXO_ENV="$EXO_ENV EXO_DEFAULT_MIN_P=$EXO_DEFAULT_MIN_P"

  # DSv4 fused MoE gate+up (single gather_qmm dispatch, separate flag from
  # the EXO_DSV4_FUSED_MOE knob below). Off by default while we validate
  # decode quality vs unfused.
  [ -n "$EXO_DSV4_FUSED_MOE" ] && EXO_ENV="$EXO_ENV EXO_DSV4_FUSED_MOE=$EXO_DSV4_FUSED_MOE"
  # DEFAULT ON 2026-09-12: this is HALF of the locked 2026-08-22 known-good
  # decode baseline (EXO_DSV4_MOE_FUSED_GATE_UP=1 + EXO_DSV4_FENCE_ASYNC=1,
  # docs/PERFORMANCE_HISTORY.md section 1) -- 26.91-31.1 tok/s decode.
  # FENCE_ASYNC already defaults on elsewhere in this file; this one never
  # had a `:=` default and silently regressed decode to ~11 tok/s on every
  # launch that didn't export it by hand (confirmed via live A/B on
  # 2026-09-12: DSPARK_TP_SHARD on/off made no difference, this flag did).
  : "${EXO_DSV4_MOE_FUSED_GATE_UP:=1}"
  [ -n "${EXO_DSV4_MOE_FUSED_GATE_UP:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MOE_FUSED_GATE_UP=$EXO_DSV4_MOE_FUSED_GATE_UP"
  # wq_a+wkv fusion (2026-08-21, c=1-only -- see deepseek_v4.py header near
  # _try_fuse_two_quantized_linears for the B>1-unvalidated caveat).
  [ -n "${EXO_DSV4_QA_KV_FUSED:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_QA_KV_FUSED=$EXO_DSV4_QA_KV_FUSED"
  [ -n "${EXO_DSV4_COMPILE_FFN:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_COMPILE_FFN=$EXO_DSV4_COMPILE_FFN"
  [ -n "${EXO_DSV4_COMPILE_LAYER:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_COMPILE_LAYER=$EXO_DSV4_COMPILE_LAYER"
  [ -n "${EXO_DSV4_FENCE_EVERY_N_LAYERS:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_FENCE_EVERY_N_LAYERS=$EXO_DSV4_FENCE_EVERY_N_LAYERS"  # no reader in the v41 decode path (see the default's note)
  [ -n "${EXO_DSV4_ALLSUM_PROBE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_ALLSUM_PROBE=$EXO_DSV4_ALLSUM_PROBE"
  [ -n "${EXO_DSV4_ALLSUM_PROBE_LOG_EVERY:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_ALLSUM_PROBE_LOG_EVERY=$EXO_DSV4_ALLSUM_PROBE_LOG_EVERY"
  # Decode fence overlap (2026-07-02): non-blocking per-layer fence
  # (mx.async_eval) at the DSv4 MoE all_sum site, armed ONLY at c=1
  # steady state via a two-key side channel (batch_generate "engine" key:
  # exactly one active request; dsv4_mtp "cache" key: single-uid steady,
  # disarm+synchronize around cache transitions). Measured: c=1 decode
  # 28.9 -> 37.0 t/s (+28%), outputs byte-identical (blocking-fence
  # parity), needle/BOS clean. At c>=2 the fence stays blocking (keys
  # disarmed).
  # NOTE (history): the 2026-07-02 c=2 JOIN corruption was the per-stream
  # ring bootstrap (fixed, mlx-lm 8b7b5f9) — unrelated to this c=1 fence.
  # The 2026-07-03 c=2 DEEP-generation corruption is a different bug,
  # implicated on FENCE_ASYNC_C2 (see below); this B==1-gated arming is
  # not affected.
  : "${EXO_DSV4_FENCE_ASYNC:=1}"
  [ -n "${EXO_DSV4_FENCE_ASYNC:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_FENCE_ASYNC=$EXO_DSV4_FENCE_ASYNC"
  # TEMP DIAGNOSTIC (2026-08-22, EXO_DSV4_FENCE_GATE_DIAG=1): rate-limited
  # real-value log of the async-fence gate's four conditions on every
  # blocking-branch fallthrough, plus every _set_fence_async_ok() setter
  # call. For the decode idle-gap investigation -- a real in-process
  # Python sampler found ~95% of real decode-time compute-thread wall
  # time blocked in the SYNCHRONOUS mx.eval(y) branch, not the intended
  # async mx.async_eval(y) branch, despite EXO_DSV4_FENCE_ASYNC=1 being
  # live -- this traces WHY the gate fails to arm. See
  # docs/pysampler-blocking-eval-root-cause-2026-08-22.md. Remove once
  # understood; not meant to be a permanent flag.
  [ -n "${EXO_DSV4_FENCE_GATE_DIAG:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_FENCE_GATE_DIAG=$EXO_DSV4_FENCE_GATE_DIAG"
  # TEMP ROUND-4 PROBE (2026-09-03, EXO_DSV4_ALLSUM_IDENTITY_PROBE=1):
  # pass-through ONLY for the perf-campaign-2 round-4 timing probes
  # (tmp/perf-campaign-2/round4/). NO default above — this must never be
  # set by default; output is NUMERICALLY WRONG when on (skips the per-layer
  # MoE TP all_sum). Never ship enabled.
  [ -n "${EXO_DSV4_ALLSUM_IDENTITY_PROBE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_ALLSUM_IDENTITY_PROBE=$EXO_DSV4_ALLSUM_IDENTITY_PROBE"
  # c=2 decode levers.
  #
  # BS_MIN_ACCEPT DEFAULT 1 (2026-07-12, was 0). Per-stream acceptance
  # (=0) was kept from the 2026-07-02 A/B (+24% vs min-clamp) and
  # believed "exonerated" by the 2026-07-03 deep battery — but that whole
  # era ran spec-OFF at c>=2 (MTP_C2_MAX_CTX=1), so the lever was DORMANT
  # and the battery could never see it. When the 2026-07-11 campaign
  # re-enabled c>=2 spec, =0 turned out to be THE c>=2 temp>0 repetition
  # attractor: per-stream yields (n_acc[n]+1 tokens) vs batch-UNIFORM
  # pool rollback arithmetic (keep = n_min+1 / trim = gamma-n_min) bleed
  # committed tokens out of every higher-accepting stream's PoolingCache
  # on each acceptance-spread cycle -> pooled positions desync ->
  # repetition within ~300 tok at temp=1.0 (probe: 3 degens + runner
  # hang in 4 rounds at =0; 8/8 clean at =1, kernels identical). The
  # dsv4_mtp.py code default has said "known-corrupt at c=2" since
  # 2026-07-02 — this file was overriding it. Perf at c=2 spec-on with
  # =1 is ~14.3 t/s/stream (parity with spec-off). Second instance of
  # the "flipping a gate awakens a latent env" lesson (cf. the
  # 2026-07-10 pool-gate crash) — A/B "exoneration" is void if the
  # lever was dormant when tested.
  #
  # FENCE_ASYNC_C2 DEFAULT 0 (2026-07-03): async fencing at c=2 is
  # IMPLICATED in the deep-generation corruption. 4000-token divergent
  # c=2 pairs with FENCE_ASYNC_C2=2 degenerate at ~27%/pair (repetition
  # loops at tokens 1400-3900, kill-switch fires, then the mid-batch
  # kill rank-desyncs a collective -> 100% CPU spin wedge needing
  # kill -9). Same battery with FENCE_ASYNC_C2=0: 12/12 clean.
  # Exonerated by direct A/B: MLX_LM_SDPA_ROWSPLIT, BS_MIN_ACCEPT,
  # MTP-off (clean -> spec path), preceded-by-c1, xctrace attach.
  # Part 6's 800-token validation was too shallow to catch this.
  # Cost: c=2 drops ~24.5 -> ~19 t/s/stream; c=1 keeps its +28% async
  # win (FENCE_ASYNC=1 arming is B==1-gated and validated deep).
  # Re-enable only with a fix for the steady-state batched-cycle race
  # (per-stream ring trims vs in-flight deferred async graphs) plus a
  # 4000-token c=2 battery. See MOE_KERNEL_HANDOFF.md 2026-07-03.
  : "${EXO_DSV4_FENCE_ASYNC_C2:=0}"
  : "${EXO_DSV4_BS_MIN_ACCEPT:=1}"
  [ -n "${EXO_DSV4_FENCE_ASYNC_C2:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_FENCE_ASYNC_C2=$EXO_DSV4_FENCE_ASYNC_C2"
  [ -n "${EXO_DSV4_BS_MIN_ACCEPT:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_BS_MIN_ACCEPT=$EXO_DSV4_BS_MIN_ACCEPT"
  [ -n "${EXO_DSV4_ROUTE_HIST:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_ROUTE_HIST=$EXO_DSV4_ROUTE_HIST"
  [ -n "${EXO_DSV4_ROUTE_HIST_DECODE_ONLY:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_ROUTE_HIST_DECODE_ONLY=$EXO_DSV4_ROUTE_HIST_DECODE_ONLY"
  [ -n "${EXO_DSV4_TOPK_FUSED:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_TOPK_FUSED=$EXO_DSV4_TOPK_FUSED"
  [ -n "$EXO_DSV4_INDEX_TOPK" ] && EXO_ENV="$EXO_ENV EXO_DSV4_INDEX_TOPK=$EXO_DSV4_INDEX_TOPK"
  # One-shot decode-step top-k overlap diagnostic (Indexer, deepseek_v4.py)
  # -- opt-in, off by default, no effect on production decode.
  # TOP-K OVERLAP DIAGNOSTIC (enabled 2026-09-23). Read-only; serves the user's
  # OPEN target "get 250K above 30 t/s".
  #
  # WHY: decode at 250K is 27-29 t/s vs 34.1 at 30K, and the gap was decomposed
  # to CYCLE COST, not acceptance (acc/cycle only -3.5% from 30K to 273K, while
  # ms/cycle rose +22.9%: 56.5 -> 69.5). The one per-cycle term that grows with
  # depth is the indexer scoring over pooled entries (~234 pooled entries at 30K
  # vs ~2135 at 273K, 9x). If consecutive decode steps select nearly the same
  # top-k set (high Jaccard), then the full O(context) rescoring every step is
  # largely redundant and "stale top-k reuse" (rescore every N steps + cheap
  # incremental scoring between) becomes viable -- the highest-value remaining
  # lever for this target.
  #
  # This env var only MEASURES the overlap (it prints
  # "[TOPK OVERLAP] step=.. ratio=.. jaccard=.. inter=../.. pool_size=.." on
  # true single-token decode steps, L==1/B==1). It changes no computation, so it
  # is safe to leave on. EXO_DSV4_INDEX_TOPK<512 is FORBIDDEN (skill #49).
  #
  # Disable by setting EXO_DSV4_TOPK_OVERLAP_LOG=0.
  : "${EXO_DSV4_TOPK_OVERLAP_LOG:=1}"
  [ -n "${EXO_DSV4_TOPK_OVERLAP_LOG:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_TOPK_OVERLAP_LOG=$EXO_DSV4_TOPK_OVERLAP_LOG"
  # P08 Item 2 live A/B gate (mlx-lm a248d0a7): take the exact top-k Metal
  # kernel for PREFILL chunks (L>16) too. Default OFF -> absent unless set,
  # so production behaviour is unchanged.
  [ -n "${EXO_DSV4_EXACT_TOPK_PREFILL:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_EXACT_TOPK_PREFILL=$EXO_DSV4_EXACT_TOPK_PREFILL"
  # P09 Item 1 (mlx-lm query-tiled compressed SDPA): default OFF -> absent
  # unless set, so the OFF arm of the A/B is a genuine unset env.
  [ -n "${EXO_DSV4_QUERY_TILED_SDPA:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_QUERY_TILED_SDPA=$EXO_DSV4_QUERY_TILED_SDPA"
  [ -n "${EXO_DSV4_QUERY_TILED_B:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_QUERY_TILED_B=$EXO_DSV4_QUERY_TILED_B"
  # Phase 3b image-span attention visibility (deepseek_v4.py). Default OFF ->
  # absent unless set, so Stage B's proven vision config (flag off) is
  # unchanged; this only wires the plumbing to flip it on as an isolated
  # follow-up without editing this launcher again.
  [ -n "${EXO_DSV4_IMAGE_VISIBILITY:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_IMAGE_VISIBILITY=$EXO_DSV4_IMAGE_VISIBILITY"
  [ -n "${EXO_DSV4_MTP:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP=$EXO_DSV4_MTP"
  # DSpark 3-stage draft head (task #19, arXiv:2607.05147): replaces the
  # MTP-1 chained draft at c=1. DEFAULT RE-ENABLED 2026-08-02: the
  # self-doubt-loop bug (found 2026-07-26) is FIXED and re-validated --
  # see the EXO_SPECULATIVE comment near the top of this file for the
  # full root-cause/fix writeup (EXO_DSV4_ROWSEQ_FULLBLOCK +
  # EXO_DSV4_ROWSEQ_FULLBLOCK_MOE, both also default-on now, close the
  # L>1-batched-verify-vs-sequential-decode numerics drift that was
  # causing it). DSpark is this cluster's intended sole MTP mechanism
  # (no reason to keep plain single-token MTP as a separate fallback
  # once DSpark exists). Confidence pruning via EXO_DSV4_DSPARK_CONF_TAU
  # (default 0.5; 0 disables). Requires the converted local head dir on
  # every node (~/.exo/models/local--DeepSeek-V4-Flash-DSpark-MTP); a
  # missing dir fails rank-consistently back to MTP-1.
  # EXO_DSV4_DSPARK_DIR overrides.
  #
  # DORMANT UNDER TP (confirmed 2026-08-22, see
  # docs/roofline-sanity-check-inputs-confirmed-2026-08-22.md): DSpark's
  # actual decode loop (pp_dspark_decode_loop) is PP-only -- auto-selected
  # in Pipeline sharding mode when DSpark is attached (see ~line 2346),
  # but this cluster runs Tensor sharding (MLX_JACCL_SHARDING_MODE=Tensor)
  # for decode, which has no DSpark decode path at all. The module still
  # loads and warms its context ("DSpark ctx warmed" in the log) but its
  # speculative decode loop never fires -- confirmed via a live log grep
  # finding zero "PP speculation using DSpark" lines across a full
  # session. Left ON (not disabled) because it's genuinely load-bearing
  # for PP deployments and costs nothing extra to warm under TP; this
  # comment exists so a future investigation doesn't re-waste time
  # assuming DSpark is providing a decode-time speedup under TP that it
  # is not.
  #
  # SHIPPED DEFAULT RECONCILED 2026-08-24 (P4v2 milestone M0). The block
  # above was written when DSpark was believed to be load-bearing-but-
  # free under TP. Two of its claims are now known wrong:
  #
  #   * "costs nothing extra to warm under TP" — it costs ~10 GB of
  #     RESIDENT unified memory per node for the whole process lifetime
  #     (the local head's model.safetensors is 10,876,789,654 B). The
  #     comment accounted for compute, not residency, on nodes documented
  #     at ~125 GB of 128 GB co-resident weights.
  #   * the DSpark decode path is not merely "PP-only": under TP there IS
  #     a first-class DSpark draft branch in _speculative_next
  #     (dsv4_mtp.py), it is simply unreachable in the shipped config
  #     because reaching it needs EXO_DSV4_MTP=1 as well (that flag is
  #     what makes inner.mtp exist, which is what is_dsv4_with_mtp tests,
  #     which is what constructs the generator).
  #
  # So DSPARK=1 with MTP=0 under Tensor sharding buys a ~10 GB head that
  # can never draft. Rather than flip this default (DSpark IS this
  # cluster's intended sole speculation mechanism and the flag should
  # stay expressing that intent), utils_mlx now GATES THE LOAD on a
  # consumer actually being reachable: TP needs SPECULATIVE=1 AND MTP=1,
  # PP needs SPECULATIVE=1 + EXO_PP_DRAFT_MODEL + Pipeline sharding.
  # EXO_DSV4_DSPARK_FORCE_LOAD=1 overrides. Configurations that really
  # speculate are byte-identical to before; the dead ones reclaim ~10 GB.
  : "${EXO_DSV4_DSPARK:=1}"
  [ -n "${EXO_DSV4_DSPARK:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_DSPARK=$EXO_DSV4_DSPARK"
  # EXO_DSV4_DSPARK_TP_SHARD=1 (2026-08-27, commit 2d85ccdcb): TP-shard the
  # DSpark draft-head FFN weights (shared_experts + switch_mlp gate/up/down)
  # across the TP group instead of loading them fully replicated on every
  # rank. Validated in docs/dspark-352k-memory-regression-2026-08-27.md:
  # 0/8 collapses at 352.6K depth (vs 4/16 pre-fix), +17.57% median decode,
  # ~3-3.5 GB/node wired recovery. PROMOTED TO PRODUCTION CONFIG 2026-08-28
  # (docs/dspark-mtp-master-history-2026-08-28.md). Default ON for spec-ON
  # serving; set EXO_DSV4_DSPARK_TP_SHARD=0 to disable.
  : "${EXO_DSV4_DSPARK_TP_SHARD:=1}"
  [ -n "${EXO_DSV4_DSPARK_TP_SHARD:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_DSPARK_TP_SHARD=$EXO_DSV4_DSPARK_TP_SHARD"
  # Force the head to attach even when no consumer is reachable (the M0
  # gate above). Opt-in; used to measure the head's own memory/load cost.
  [ -n "${EXO_DSV4_DSPARK_FORCE_LOAD:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_DSPARK_FORCE_LOAD=$EXO_DSV4_DSPARK_FORCE_LOAD"
  # ── DSPARK SHADOW MEASUREMENT (P4v2 milestone M1, 2026-08-24) ───────
  # EXO_DSV4_SPEC_SHADOW=1 runs the DSpark draft + the batched verify
  # every cycle, logs what WOULD have been accepted plus the measured
  # draft and verify walls, then forces n_accepted=0 so the EMITTED
  # stream still comes from the sequential path. Requires all three
  # speculation flags to be on (EXO_SPECULATIVE=1 EXO_DSV4_MTP=1
  # EXO_DSV4_DSPARK=1) or there is no DSpark cycle to shadow.
  #
  # This is a MEASUREMENT BUILD, never a serving config: it pays the
  # draft + the (k+1)-row verify + the rollback to commit ONE token, so
  # it is strictly slower than plain decode. Default off; with the flag
  # unset the code is dead and behaviour is unchanged.
  #
  # Structured output in the runner log:
  #   [DSPARK-SHADOW]        aggregate every _INTERVAL cycles
  #   [DSPARK-SHADOW-GUARD]  one-shot non-degeneracy + ctx-tap verdict
  #   [DSPARK-GUARD]         one-shot load-time provenance/param-tree
  [ -n "${EXO_DSV4_SPEC_SHADOW:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SPEC_SHADOW=$EXO_DSV4_SPEC_SHADOW"
  [ -n "${EXO_DSV4_SPEC_SHADOW_INTERVAL:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SPEC_SHADOW_INTERVAL=$EXO_DSV4_SPEC_SHADOW_INTERVAL"
  [ -n "${EXO_DSV4_SPEC_SHADOW_LOG:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SPEC_SHADOW_LOG=$EXO_DSV4_SPEC_SHADOW_LOG"
  [ -n "${EXO_DSV4_SPEC_SHADOW_GUARD_CYCLES:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SPEC_SHADOW_GUARD_CYCLES=$EXO_DSV4_SPEC_SHADOW_GUARD_CYCLES"
  [ -n "${EXO_DSV4_DSPARK_DIR:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_DSPARK_DIR=$EXO_DSV4_DSPARK_DIR"
  # EXO_DSV4_DSPARK_NATIVE=1 (2026-08-04): use the checkpoint's OWN
  # bundled mtp.0/1/2.* DSpark head (trained alongside these exact target
  # weights) instead of the separately-converted local head above. Use
  # for checkpoints like deepseek-ai/DeepSeek-V4-Flash-0731 whose draft
  # head wasn't trained on the SAME checkpoint as EXO_DSV4_DSPARK_DIR's
  # local conversion (that dir was converted from the PREVIEW checkpoint's
  # mtp shards). See docs/dsv4-0731-dspark-native-head-plan-2026-08-03.md
  # for the full background/validation writeup.
  #
  # DEFAULT FLIPPED ON 2026-09-12: the local head dir is a PREVIEW
  # (text-only) conversion whose decoder.N.ffn.gate keys carry no bias_vl
  # variant, while the vision checkpoint's DSparkStage allocates
  # e_score_correction_bias_vl params (vision_n_layers>0) -- strict load
  # fails with "Missing 3 parameters: stages.{0,1,2}.ffn.gate.
  # e_score_correction_bias_vl" and the runtime silently falls back to
  # MTP-1 drafting (~11 tok/s vs the 26-31 tok/s DSpark baseline). The
  # native path reads mtp.* from the serving checkpoint itself, which
  # carries BOTH bias and bias_vl keys, and was validated end-to-end
  # against Vision-Exp (strict load 0 missing, draft forward OK).
  # Set =0 to force the local converted head (e.g. text-only checkpoints
  # whose mtp.* shards lack the DSpark head).
  : "${EXO_DSV4_DSPARK_NATIVE:=1}"
  [ -n "${EXO_DSV4_DSPARK_NATIVE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_DSPARK_NATIVE=$EXO_DSV4_DSPARK_NATIVE"
  # Confidence-pruning threshold (0 = full-gamma verifies; pair tau=0
  # with EXO_DSV4_VERIFY_ROWSEQ_VEC=1 + MLX_STEEL_BATCH_INVARIANT=1 —
  # the vec+tau0 config from the task #23/#24 campaigns).
  [ -n "${EXO_DSV4_DSPARK_CONF_TAU:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_DSPARK_CONF_TAU=$EXO_DSV4_DSPARK_CONF_TAU"
  # Vectorized rowseq verify (task #23) — CHAMPION since 2026-07-12:
  # vec + ROWSDPA=3 (hoisted batched projections over the REAL per-row
  # loop attention body: real update_and_fetch / row masks / buffer
  # reads, + the sharding_group all_sum fix, mlx-lm 095c98c).
  # Byte-lossless: gold gate 3/3 vs the loop AND vs MTP-off; 33.7 t/s
  # short-ctx (vs 29.5 loop champion), 36.9 t/s + 10/10 needle recall
  # at 100K. Set EXO_DSV4_VERIFY_ROWSEQ_VEC=0 to fall back to the loop.
  : "${EXO_DSV4_VERIFY_ROWSEQ_VEC:=1}"
  [ -n "${EXO_DSV4_VERIFY_ROWSEQ_VEC:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_VERIFY_ROWSEQ_VEC=$EXO_DSV4_VERIFY_ROWSEQ_VEC"
  # ROWSDPA levels: 1 = per-row sdpa over gathered views + manual ring
  # write (35.5 t/s), 2 = +per-row projections (diagnostic), 3 = real
  # loop attention body + hoisted projections (lossless champion).
  : "${EXO_DSV4_VERIFY_ROWSEQ_VEC_ROWSDPA:=3}"
  [ -n "${EXO_DSV4_VERIFY_ROWSEQ_VEC_ROWSDPA:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_VERIFY_ROWSEQ_VEC_ROWSDPA=$EXO_DSV4_VERIFY_ROWSEQ_VEC_ROWSDPA"
  # Attention-tail all_sum on replicated attention — DEFAULT 0 since
  # 2026-07-12: the probe proved it an EXACT 2.000000 doubling of
  # bitwise rank-identical replicas (a latent 2-node numerics bug, not
  # a resync; single-node semantics are the reference). With it off:
  # vec == loop == MTP-off 3/3, 36.1-36.3 t/s short-ctx, 39.1 t/s +
  # 10/10 recall at 100K, and one fewer network round trip per
  # compressed/sparse layer. Set =1 to reproduce the historical
  # (doubled) 2-node numerics. EXO_DSV4_ALLSUM_PROBE=<path> dumps
  # pre/post norms + prehash for the first 200 sums.
  : "${EXO_DSV4_ATTN_ALLSUM:=0}"
  [ -n "${EXO_DSV4_ATTN_ALLSUM:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_ATTN_ALLSUM=$EXO_DSV4_ATTN_ALLSUM"
  [ -n "${EXO_DSV4_ALLSUM_PROBE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_ALLSUM_PROBE=$EXO_DSV4_ALLSUM_PROBE"
  # 2026-08-19: quantized moe.all_sum diagnostic (feat/moe-allsum-quant
  # branch, not yet merged to mlx-lm main). Default OFF; unset ->
  # byte-identical to the un-quantized path. See
  # docs/moe-allsum-quant-compute-overhead-analysis-2026-08-19.md.
  [ -n "${EXO_DSV4_MOE_ALLSUM_QUANT:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MOE_ALLSUM_QUANT=$EXO_DSV4_MOE_ALLSUM_QUANT"
  [ -n "${EXO_DSV4_MOE_ALLSUM_QUANT_BITS:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MOE_ALLSUM_QUANT_BITS=$EXO_DSV4_MOE_ALLSUM_QUANT_BITS"
  [ -n "${EXO_DSV4_MOE_ALLSUM_QUANT_GROUP:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MOE_ALLSUM_QUANT_GROUP=$EXO_DSV4_MOE_ALLSUM_QUANT_GROUP"
  # 2026-08-19: shared-scale int8 all_sum (100% on jaccl's reliable
  # all_sum path, no all_gather -- see
  # docs/moe-allsum-quant-root-cause-and-closure-2026-08-19.md for why
  # the EARLIER all_gather-based EXO_DSV4_MOE_ALLSUM_QUANT above was
  # abandoned). Default OFF; unset -> byte-identical to plain all_sum.
  [ -n "${EXO_DSV4_MOE_ALLSUM_SHAREDSCALE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MOE_ALLSUM_SHAREDSCALE=$EXO_DSV4_MOE_ALLSUM_SHAREDSCALE"
  [ -n "${EXO_DSV4_MOE_ALLSUM_SHAREDSCALE_BITS:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MOE_ALLSUM_SHAREDSCALE_BITS=$EXO_DSV4_MOE_ALLSUM_SHAREDSCALE_BITS"
  [ -n "${EXO_DSV4_MOE_ALLSUM_SHAREDSCALE_PROBE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MOE_ALLSUM_SHAREDSCALE_PROBE=$EXO_DSV4_MOE_ALLSUM_SHAREDSCALE_PROBE"
  [ -n "${EXO_DSV4_MOE_ALLSUM_SHAREDSCALE_PROBE_LOG_EVERY:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MOE_ALLSUM_SHAREDSCALE_PROBE_LOG_EVERY=$EXO_DSV4_MOE_ALLSUM_SHAREDSCALE_PROBE_LOG_EVERY"
  # 2026-08-20: TP-native chunk-loop compute/comm overlap for
  # prefill_batched() (docs/dsv4-220k-prefill-span-profile... family).
  # Default OFF; unset -> byte-identical to today's eager-eval path.
  # MUST be set identically on both ranks -- flag skew is the primary
  # hazard (see the code-site comment in generate.py).
  [ -n "${EXO_PREFILL_CHUNK_OVERLAP:-}" ] && EXO_ENV="$EXO_ENV EXO_PREFILL_CHUNK_OVERLAP=$EXO_PREFILL_CHUNK_OVERLAP"
  # c>=2 MTP spec gate (historical): =1 => spec-off at c>=2 (clean, non-spec
  # batched decode). INTERIM as of 2026-07-04 pending the batch-invariant
  # bf16 kernel fix. The residual c>=2 corruption is NOT the ring-bootstrap
  # bug (that's fixed, mlx-lm 8b7b5f9); it is batch-dependent bf16 rounding
  # DRIFT in the decode: on-cluster spec-trace showed a c=2 stream match
  # its canonical c=1 trajectory BITWISE for 75 tokens then flip a near-tie,
  # which cascades into a repetition attractor (~23% of deep temp-1.0 c=2
  # pairs). fp32 activations fix it (batch-invariant, proven: 0 server degen)
  # but reliably crash this cluster's jaccl/RDMA transport at ~2 c=2 pairs
  # (EXO_DSV4_FP32_ACT, off by default). The real fix is batch-invariant
  # bf16 kernels (fixed reduction order). Until then (historical): spec-off
  # at c>=2. Set =0 to re-enable c>=2 spec (fast but ~23% corrupt).
  # 2026-07-11: RE-ARMED =1 after live degens (4 kill-switch events on
  # ragged c=2 hermes pairs at temp=1.0).
  # 2026-07-12 ROOT CAUSE FOUND — it was never kernel drift: the degens
  # were EXO_DSV4_BS_MIN_ACCEPT=0 (see the c=2 decode levers block below)
  # desyncing the batch-uniform pool rollback. With BS_MIN_ACCEPT=1,
  # spec-on c=2 is CLEAN (probe 8/8 ragged temp-1.0 pairs, zero degens)
  # but only perf-PARITY with spec-off (~14.3 vs ~15 t/s/stream — the
  # min-clamp wastes drafts), so spec stays OFF at c>=2 for the smaller
  # code surface. Safe to set =0 for experiments ONLY with
  # BS_MIN_ACCEPT=1; gate any default flip on bench/c2_temp1_degen_probe.py
  # (temp=0 batteries are blind to acceptance-spread bugs). Making c>=2
  # spec actually PROFITABLE needs per-stream pool rollback (pools track
  # per-stream keeps like PerStreamBatchRotatingKVCache.trim_per_stream).
  # NOTE 2026-09-04 (campaign 2 round 7): the "1 = spec-off at c>=2;
  # 0 = spec on" binary framing above is STALE AS PROSE -- the original
  # high-context degeneration gate really was removed 2026-06-24 (see
  # src/exo/worker/engines/mlx/speculative/dsv4_mtp.py ~L2366-2400: the
  # true root cause was a _bootstrap_per_stream_ring positioning bug,
  # self._offset vs self.offset, fixed in mlx-lm 48a4a3c).
  #
  # !! CORRECTION 2026-09-16 — THIS NOTE'S LAST PARAGRAPH WAS WRONG, AND
  # !! ITS ERROR WAS DANGEROUS. It claimed "setting it to 0 is a no-op
  # !! (no gate exists to disable)". That is FALSE for the DEPLOYED code.
  # !! dsv4_mtp.py:2377-2400 still implements a THRESHOLD gate: it reads
  # !! the var, and if it is NONZERO and the max cache offset exceeds it,
  # !! it forces spec_eligible=False at c>=2. So:
  # !!   * the CODE default is 0 ("no gate"), BUT
  # !!   * THIS LAUNCHER exports 1 (the := below), and with 1 as the
  # !!     threshold every real generation (offset > 1) has c>=2 spec
  # !!     DISABLED.
  # !! Therefore setting it to 0 is NOT a no-op — it ARMES c>=2
  # !! speculation. Do not flip it believing nothing changes.
  #
  # The gate is doing real safety work, not sitting there as a stale
  # leftover: on the 2026-09-16 EXO_DSV4_BOOKKEEP_FAST BK0 control boot
  # (c>=2, C2_MAX_CTX=0, LMHEAD_MXFP8=0 so the already-fixed mxfp8 defect
  # was OUT of the picture) 2 of 12 measured streams emitted genuine
  # cross-script glued fragments -- "redundancyфа." / "purposeфабрика."
  # (Cyrillic; real vocab tokens, e.g. id 37244 = "фа"). Needle 12/12, so
  # only text FORM was damaged. That is the "unresolved serving-logic
  # component" referred to above (the MLX_STEEL_BATCH_INVARIANT bitexact
  # build was probed 2026-07-11 and did NOT clear it).
  #
  # 2026-09-16 ROOT-CAUSE LOCALIZATION (structural, not kernel rounding):
  # the c>=2 spec VERIFY forward cannot run the structurally-sequential
  # path at all. The B==1 "losslessness stack" -- which makes an L>1
  # verify bitwise-equal to L sequential decode steps by fixing WINDOW
  # OVERWRITE ORDER, POOL-FLUSH VISIBILITY TIMING and INDEXER top-k
  # SELECTION (mlx-lm deepseek_v4.py ~L2160-2178) -- is gated to B==1 by
  # construction at FOUR independent sites: block FULLBLOCK per-row (~5944),
  # model-level hc_head per-row (~7985), EXO_DSV4_VERIFY_BATCH (~7918), and
  # _rowseq_min_ctx(), which returns max(MIN_CTX, 32768) for B>=2 so even
  # per-row ATTENTION is skipped below 32768 ctx. Net: at c>=2 the verify
  # forward is structurally batched at every context. Kernel-level batch
  # invariance cannot repair that class of divergence, which is why the
  # 2026-07-11 bitexact probe did not clear it. Full writeup:
  # docs/incidents/c2-spec-verify-structural-drift-2026-09-16.md.
  # Do NOT lift this gate on the strength of the BS_MIN_ACCEPT=1 result
  # alone; the c>=2 verify path has never had a structural losslessness
  # gate, and the 2026-09-16 defect above is the live evidence.
  : "${EXO_DSV4_MTP_C2_MAX_CTX:=1}" # 1 = spec-off at c>=2 (default); 0 = spec on (needs BS_MIN_ACCEPT=1)
  [ -n "${EXO_DSV4_MTP_C2_MAX_CTX:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_C2_MAX_CTX=$EXO_DSV4_MTP_C2_MAX_CTX"
  [ -n "${EXO_DSV4_MTP_C2_GATE_DEBUG:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_C2_GATE_DEBUG=$EXO_DSV4_MTP_C2_GATE_DEBUG"
  # jaccl start-of-collective ACK barrier (mesh_impl.h ack_sync_pre). Keeps
  # the two TP ranks in lockstep at each collective boundary so a leading
  # rank's data/ack SEND never arrives before the peer posts its RECV WR —
  # the UC-silent-drop that wedges drain_acks/the data loop under c>=2. The
  # dedicated ACK QP (mesh.cpp 2026-05-17) fixes ack_sync_POST; this closes
  # the remaining PRE-side data-path race. Gated OFF upstream for A/B.
  [ -n "${MLX_JACCL_ACK_SYNC_PRE:-}" ] && EXO_ENV="$EXO_ENV MLX_JACCL_ACK_SYNC_PRE=$MLX_JACCL_ACK_SYNC_PRE"
  [ -n "${JACCL_POLL_INSTRUMENT:-}" ] && EXO_ENV="$EXO_ENV JACCL_POLL_INSTRUMENT=$JACCL_POLL_INSTRUMENT"
  [ -n "${JACCL_POLL_INSTRUMENT_THRESHOLD_US:-}" ] && EXO_ENV="$EXO_ENV JACCL_POLL_INSTRUMENT_THRESHOLD_US=$JACCL_POLL_INSTRUMENT_THRESHOLD_US"
  [ -n "${JACCL_TRACE_PROGRESS:-}" ] && EXO_ENV="$EXO_ENV JACCL_TRACE_PROGRESS=$JACCL_TRACE_PROGRESS"
  # Runner hang watchdog (supervisor _check_hang). Default 45s SIGKILLs a
  # runner wedged in a native jaccl collective under c>=2 load (self-heal).
  # Raise it for diagnostics to widen the sampling window before the kill.
  [ -n "${EXO_RUNNER_HANG_TIMEOUT_SECONDS:-}" ] && EXO_ENV="$EXO_ENV EXO_RUNNER_HANG_TIMEOUT_SECONDS=$EXO_RUNNER_HANG_TIMEOUT_SECONDS"
  # Runner PRE-SERVING watchdog (supervisor _check_stuck_init, default 180s).
  # This one has its own documented override, but until 2026-09-09 it was NOT
  # forwarded into the runner env here, so setting it on the controller had no
  # effect and the only reachable knob was the 45s _check_hang timeout.
  #
  # That gap is not academic. A cold-start bring-up of DSv4-Flash-0731 on these
  # nodes measured 283s of warmup (17:32:27 "warming up inference" ->
  # 17:37:10 "warmed up by generating 50 tokens"), which is past BOTH defaults:
  # _check_hang SIGKILLed at 48s of silence, and once that was raised,
  # _check_stuck_init SIGKILLed at 180s. Each kill fed the instance's retry
  # budget until "exceeded 5 retries, requesting deletion" tore the instance
  # down entirely -- so the cluster could not bring the model up AT ALL from a
  # cold box without both knobs raised. Forwarding this one makes the
  # documented override actually reachable from start_cluster.sh.
  [ -n "${EXO_RUNNER_CONNECT_TIMEOUT_SECONDS:-}" ] && EXO_ENV="$EXO_ENV EXO_RUNNER_CONNECT_TIMEOUT_SECONDS=$EXO_RUNNER_CONNECT_TIMEOUT_SECONDS"
  [ -n "${EXO_DSV4_BATCH_INVARIANT_MM:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_BATCH_INVARIANT_MM=$EXO_DSV4_BATCH_INVARIANT_MM"
  [ -n "${EXO_DSV4_BATCH_INVARIANT_MM_MAX_M:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_BATCH_INVARIANT_MM_MAX_M=$EXO_DSV4_BATCH_INVARIANT_MM_MAX_M"
  [ -n "${EXO_DSV4_BATCHED_PREFILL_DEBUG:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_BATCHED_PREFILL_DEBUG=$EXO_DSV4_BATCHED_PREFILL_DEBUG"
  [ -n "${EXO_HC_USE_OPS:-}" ] && EXO_ENV="$EXO_ENV EXO_HC_USE_OPS=$EXO_HC_USE_OPS"
  [ -n "${EXO_DSV4_ACT_PROBE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_ACT_PROBE=$EXO_DSV4_ACT_PROBE"
  [ -n "${EXO_DSV4_MTP_DEDICATED:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_DEDICATED=$EXO_DSV4_MTP_DEDICATED"
  [ -n "${EXO_LEAF_SNAPSHOT_RETENTION:-}" ] && EXO_ENV="$EXO_ENV EXO_LEAF_SNAPSHOT_RETENTION=$EXO_LEAF_SNAPSHOT_RETENTION"
  [ -n "${EXO_ARRAYSCACHE_DIAG:-}" ] && EXO_ENV="$EXO_ENV EXO_ARRAYSCACHE_DIAG=$EXO_ARRAYSCACHE_DIAG"
  # Diagnostic-only (2026-07-23): root-causing rank 1's always-cold
  # KV-prefix-cache lookup under PP mode. See cache.py's get_kv_cache
  # for the log points. Remove once root-caused.
  [ -n "${EXO_PREFIX_CACHE_DIAG:-}" ] && EXO_ENV="$EXO_ENV EXO_PREFIX_CACHE_DIAG=$EXO_PREFIX_CACHE_DIAG"
  # Eagle soft-embedding for chained MTP draft (Phase 14 Plan B.2).
  # Default OFF (0): mlx-lm's DeepseekV4MTPModule.__call__ uses the
  # hard-argmax embed_tokens() lookup — bit-exact with prior behavior.
  # When > 0: at every chained draft step beyond the first, the input
  # embedding is replaced with a probability-weighted top-K mixture
  # built from the previous step's logits. Targets step-1 P(top-1)
  # acceptance lift. Requires the _EAGLE_CTX side channel, which is on
  # adurham/mlx-lm@main (cluster's pin since 2026-05-29; formerly the
  # eagle-soft-emb branch, now merged into main). Recommended K=8.
  [ -n "${EXO_DSV4_MTP_EAGLE_K:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_EAGLE_K=$EXO_DSV4_MTP_EAGLE_K"
  [ -n "${EXO_DSV4_MTP_EAGLE_T:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_EAGLE_T=$EXO_DSV4_MTP_EAGLE_T"
  [ -n "${EXO_DSV4_MTP_LOG_INTERVAL:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_LOG_INTERVAL=$EXO_DSV4_MTP_LOG_INTERVAL"
  [ -n "${EXO_DSV4_MTP_PROFILE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_PROFILE=$EXO_DSV4_MTP_PROFILE"
  # Rollback sub-phase attribution (rb_snap/rb_gate/rb_drain/rb_ring/
  # rb_pool/rb_commitfwd/rb_tail lines in the MTP-PROF dump). Diagnostic:
  # inserts mx.synchronize sub-boundaries; pair with EXO_DSV4_MTP_PROFILE.
  [ -n "${EXO_DSV4_RB_PROFILE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_RB_PROFILE=$EXO_DSV4_RB_PROFILE"
  [ -n "${EXO_DSV4_MTP_REFCHECK_BATCH:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_REFCHECK_BATCH=$EXO_DSV4_MTP_REFCHECK_BATCH"
  [ -n "${EXO_DSV4_MTP_NO_BROADCAST:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_NO_BROADCAST=$EXO_DSV4_MTP_NO_BROADCAST"
  # W3 diagnostic: per-draft-step top-8 softmax dump. NOT a production
  # knob — diagnostic only. Cost when off: zero (single env.get hit).
  # Cost when on: ~1 sync per draft step (microseconds). See
  # mtp_module.py:740 dump block and /tmp/w3_eagle_audit.md.
  [ -n "${EXO_DSV4_MTP_DUMP_TOPK:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_DUMP_TOPK=$EXO_DSV4_MTP_DUMP_TOPK"
  # MTP verify-audit JSONL path (diagnostic: special-token draft/accept dumps).
  [ -n "${EXO_DSV4_MTP_VERIFY_AUDIT:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_VERIFY_AUDIT=$EXO_DSV4_MTP_VERIFY_AUDIT"
  # MTP verify-audit ALL-cycles mode (diagnostic: dump every cycle, not just
  # special-token ones). Pairs with EXO_DSV4_MTP_VERIFY_AUDIT.
  [ -n "${EXO_DSV4_MTP_VERIFY_AUDIT_ALL:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_VERIFY_AUDIT_ALL=$EXO_DSV4_MTP_VERIFY_AUDIT_ALL"
  # Spec-path EOS ban gate (default "0" OFF in code; "1" opts IN for the
  # ban experiment only — the ban breaks losslessness at natural-end
  # positions, confirmed 2026-08-26). Mirrors the code default so an unset
  # env leaves production behavior unchanged.
  [ -n "${EXO_DSV4_SPEC_EOS_BAN:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SPEC_EOS_BAN=$EXO_DSV4_SPEC_EOS_BAN"
  # MTP reference-forward refcheck JSONL path (diagnostic: verify vs clean greedy).
  [ -n "${EXO_DSV4_MTP_REFCHECK:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_REFCHECK=$EXO_DSV4_MTP_REFCHECK"
  # MTP refcheck EVERY-CYCLE mode (1 = run ref forward every cycle, log divergences).
  [ -n "${EXO_DSV4_MTP_REFCHECK_ALL:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_REFCHECK_ALL=$EXO_DSV4_MTP_REFCHECK_ALL"
  # MTP tie-break losslessness fix (1 = recompute near-tie bonus via single-token forward).
  [ -n "${EXO_DSV4_MTP_TIEBREAK_FIX:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_TIEBREAK_FIX=$EXO_DSV4_MTP_TIEBREAK_FIX"
  [ -n "${EXO_DSV4_MTP_TIEBREAK_EPS:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_TIEBREAK_EPS=$EXO_DSV4_MTP_TIEBREAK_EPS"
  # Post-verify bookkeeping trim (dsv4_mtp.py _BOOKKEEP_FAST: lazy+fused
  # pre_norm eval, fused fence, lm-head row-gamma-only argmax fusion).
  # Default OFF. NOTE (2026-09-16): all three sub-features gate inside
  # _speculative_next_batch, which the dispatcher only reaches at c>=2
  # (len(uids)==1 routes to _speculative_next instead). With production's
  # EXO_DSV4_MTP_C2_MAX_CTX=1 there is no c>=2 spec cycle at all, so the
  # flag is currently UNREACHABLE in production. A real A/B must also set
  # EXO_DSV4_MTP_C2_MAX_CTX=0 in both arms. Inert when unset.
  [ -n "${EXO_DSV4_BOOKKEEP_FAST:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_BOOKKEEP_FAST=$EXO_DSV4_BOOKKEEP_FAST"
  # Greedy accept-rule alignment (see defaults block above).
  [ -n "${EXO_DSV4_MTP_ACCEPT_LOGPROBS:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_ACCEPT_LOGPROBS=$EXO_DSV4_MTP_ACCEPT_LOGPROBS"
  [ -n "${EXO_DSV4_POOL_SNAPSHOT_BATCH:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_POOL_SNAPSHOT_BATCH=$EXO_DSV4_POOL_SNAPSHOT_BATCH"
  # Regime-b double-rollback fix (see defaults block above).
  [ -n "${EXO_DSV4_POOL_RESTORE_AFTER_TRIM:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_POOL_RESTORE_AFTER_TRIM=$EXO_DSV4_POOL_RESTORE_AFTER_TRIM"
  # Per-request MTP cycle statistics (diagnostic; one log line per stream).
  [ -n "${EXO_DSV4_MTP_CYCLE_STATS:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_CYCLE_STATS=$EXO_DSV4_MTP_CYCLE_STATS"
  # Rowseq per-row REAL decode masks (batch-cache SDPA parity).
  [ -n "${EXO_DSV4_ROWSEQ_ROWMASK:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_ROWSEQ_ROWMASK=$EXO_DSV4_ROWSEQ_ROWMASK"
  # Unified bitwise-faithful spec rollback (ring+pool wholesale restore).
  [ -n "${EXO_DSV4_SPEC_STATE_RESTORE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SPEC_STATE_RESTORE=$EXO_DSV4_SPEC_STATE_RESTORE"
  [ -n "${EXO_DSV4_SPEC_CACHE_ROLLBACK:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SPEC_CACHE_ROLLBACK=$EXO_DSV4_SPEC_CACHE_ROLLBACK"
  [ -n "${EXO_DSV4_SPEC_CACHE_ROLLBACK_C2:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SPEC_CACHE_ROLLBACK_C2=$EXO_DSV4_SPEC_CACHE_ROLLBACK_C2"
  [ -n "${MLX_GEMV_BATCH_INVARIANT:-}" ] && EXO_ENV="$EXO_ENV MLX_GEMV_BATCH_INVARIANT=$MLX_GEMV_BATCH_INVARIANT"
  [ -n "${MLX_STEEL_BATCH_INVARIANT:-}" ] && EXO_ENV="$EXO_ENV MLX_STEEL_BATCH_INVARIANT=$MLX_STEEL_BATCH_INVARIANT"
  [ -n "${EXO_DSV4_ROWSEQ_FULLBLOCK:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_ROWSEQ_FULLBLOCK=$EXO_DSV4_ROWSEQ_FULLBLOCK"
  [ -n "${EXO_DSV4_ROWSEQ_FULLBLOCK_MOE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_ROWSEQ_FULLBLOCK_MOE=$EXO_DSV4_ROWSEQ_FULLBLOCK_MOE"
  [ -n "${EXO_DSV4_MOE_PARTS_ROWSEQ:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MOE_PARTS_ROWSEQ=$EXO_DSV4_MOE_PARTS_ROWSEQ"
  [ -n "${EXO_DSV4_MOE_ISOLATION_DUMP:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MOE_ISOLATION_DUMP=$EXO_DSV4_MOE_ISOLATION_DUMP"
  [ -n "${EXO_DSV4_LAYER_HASH_DUMP:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_LAYER_HASH_DUMP=$EXO_DSV4_LAYER_HASH_DUMP"
  [ -n "${EXO_DSV4_LAYER_HASH_MAX_POS:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_LAYER_HASH_MAX_POS=$EXO_DSV4_LAYER_HASH_MAX_POS"
  [ -n "${EXO_DSV4_LAYER_HASH_SUBOPS:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_LAYER_HASH_SUBOPS=$EXO_DSV4_LAYER_HASH_SUBOPS"
  [ -n "${EXO_DSV4_SPEC_RB_LOG:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SPEC_RB_LOG=$EXO_DSV4_SPEC_RB_LOG"
  # Long-ctx MTP gate + near-tie re-verify (see defaults block above).
  [ -n "${EXO_DSV4_MTP_MAX_CTX:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_MAX_CTX=$EXO_DSV4_MTP_MAX_CTX"
  [ -n "${EXO_DSV4_MTP_TIE_REVERIFY:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_TIE_REVERIFY=$EXO_DSV4_MTP_TIE_REVERIFY"
  [ -n "${EXO_DSV4_MTP_TIE_REVERIFY_EPS:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_TIE_REVERIFY_EPS=$EXO_DSV4_MTP_TIE_REVERIFY_EPS"
  [ -n "${EXO_DSV4_MTP_TIE_REVERIFY_LOG:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_TIE_REVERIFY_LOG=$EXO_DSV4_MTP_TIE_REVERIFY_LOG"
  # Row-sequential verify attention (the losslessness root fix).
  [ -n "${EXO_DSV4_VERIFY_ROWSEQ:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_VERIFY_ROWSEQ=$EXO_DSV4_VERIFY_ROWSEQ"
  [ -n "${EXO_DSV4_VERIFY_ROWSEQ_MIN_CTX:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_VERIFY_ROWSEQ_MIN_CTX=$EXO_DSV4_VERIFY_ROWSEQ_MIN_CTX"
  [ -n "${EXO_DSV4_VERIFY_ROWSEQ_MAX_L:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_VERIFY_ROWSEQ_MAX_L=$EXO_DSV4_VERIFY_ROWSEQ_MAX_L"
  # Verify-path batching (indexer-stream-sharing, default OFF). Must be
  # exported explicitly when set — a silently-dropped flag has burned us
  # before (the env allowlist gate drops anything not listed here).
  [ -n "${EXO_DSV4_VERIFY_BATCH:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_VERIFY_BATCH=$EXO_DSV4_VERIFY_BATCH"
  # Depth gate: the ctx threshold below which verify-batch stays OFF.
  [ -n "${EXO_DSV4_VERIFY_BATCH_MIN_CTX:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_VERIFY_BATCH_MIN_CTX=$EXO_DSV4_VERIFY_BATCH_MIN_CTX"
  # min_p tail-clip for the temp>0 MTP correction/bonus sampling (default 0.05
  # in code = the DSv4 card value; set 0 to disable for A/B). Stops MTP
  # committing extreme-tail tokens that seed structured-output degeneration.
  [ -n "${EXO_DSV4_MTP_MIN_P:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_MIN_P=$EXO_DSV4_MTP_MIN_P"
  # γ=3 c=2 bistability tracer (see dsv4_mtp.py::_draft_tokens_batched).
  # When 1, writes /tmp/dsv4_c2_trace_pid<PID>.jsonl with per-step
  # timestamps + per-stream tokens. NOT a production knob — diagnostic
  # only. Inserts mx.eval() at every chain-step boundary, which acts
  # like a per-step fence, so do NOT validate fixes with this on.
  [ -n "${EXO_DSV4_C2_TRACE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_C2_TRACE=$EXO_DSV4_C2_TRACE"
  # Degeneration-hunt per-cycle spec trace (2026-05-29). When 1,
  # _speculative_next dumps committed tokens + cache offsets + n_accepted
  # per cycle to /tmp/dsv4_spec_trace_pid<PID>.jsonl on rank 0. Diagnostic
  # only — pairs with a plain-greedy capture to find first divergence.
  [ -n "${EXO_DSV4_SPEC_TRACE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SPEC_TRACE=$EXO_DSV4_SPEC_TRACE"
  [ -n "${EXO_DSV4_SDPA_CALL_PROFILE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_SDPA_CALL_PROFILE=$EXO_DSV4_SDPA_CALL_PROFILE"
  [ -n "${EXO_DSV4_DECODE_COLLECTIVE_PROFILING:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_DECODE_COLLECTIVE_PROFILING=$EXO_DSV4_DECODE_COLLECTIVE_PROFILING"
  # c>=2 degen-kill WEDGE tracer (2026-07-03). When 1, batch_generate.step
  # logs per-rank batch size + every generator eviction so a cross-rank diff
  # shows whether a mid-batch degen eviction (and its B-transition) is
  # symmetric. Diagnostic only.
  [ -n "${EXO_DSV4_WEDGE_TRACE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_WEDGE_TRACE=$EXO_DSV4_WEDGE_TRACE"
  [ -n "${EXO_DSV4_WEDGE_INJECT:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_WEDGE_INJECT=$EXO_DSV4_WEDGE_INJECT"
  # Runner hang-watchdog timeout (supervisor.py). Default 45s in-code; lower
  # only to validate the watchdog (a short value risks false kills under
  # legitimately slow steps).
  [ -n "${EXO_RUNNER_HANG_TIMEOUT_SECONDS:-}" ] && EXO_ENV="$EXO_ENV EXO_RUNNER_HANG_TIMEOUT_SECONDS=$EXO_RUNNER_HANG_TIMEOUT_SECONDS"
  # c=2 corruption ROOT-CAUSE fix (2026-07-03): fp32 activations make the
  # DSv4 forward batch-invariant (bf16's batch-size-dependent rounding flips
  # ~17% of argmaxes at B=2 vs B=1 -> temp>0 repetition degeneration). Weights
  # stay bf16/quantized so the weight-bandwidth-bound cost is ~unchanged.
  [ -n "${EXO_DSV4_FP32_ACT:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_FP32_ACT=$EXO_DSV4_FP32_ACT"
  [ -n "${EXO_DSV4_FP32_COLL_LOG:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_FP32_COLL_LOG=$EXO_DSV4_FP32_COLL_LOG"
  [ -n "${EXO_DSV4_VERIFY_TRACE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_VERIFY_TRACE=$EXO_DSV4_VERIFY_TRACE"
  [ -n "${EXO_DSV4_VERIFY_DIAG:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_VERIFY_DIAG=$EXO_DSV4_VERIFY_DIAG"
  # Phase 1.2 token-tree alpha distribution probe. When 1, draft_tokens
  # logs MTP top-5 IDs and _speculative_next joins them with verify-target
  # argmax to /tmp/dsv4_tree_alpha_probe_pid<PID>.jsonl on rank 0 only.
  [ -n "${EXO_DSV4_TREE_ALPHA_PROBE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_TREE_ALPHA_PROBE=$EXO_DSV4_TREE_ALPHA_PROBE"
  # Token-tree drafting (Phases 2-7 of the May-19 plan). When 1,
  # _speculative_next routes to _speculative_next_tree which uses K^gamma
  # top-K MTP expansion + tree-attention verify instead of the linear
  # gamma chain. K is set by EXO_DSV4_TREE_K (default 2). Greedy temp=0
  # only; temp>0 falls back to the linear path.
  [ -n "${EXO_DSV4_TREE_DRAFT:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_TREE_DRAFT=$EXO_DSV4_TREE_DRAFT"
  [ -n "${EXO_DSV4_TREE_K:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_TREE_K=$EXO_DSV4_TREE_K"
  # Greedy tree: only top-1 d1 expands d2 children. Cuts L_q=7 -> L_q=5
  # for K=2 gamma=2. Trades worse-case acceptance for cheaper verify.
  [ -n "${EXO_DSV4_TREE_GREEDY:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_TREE_GREEDY=$EXO_DSV4_TREE_GREEDY"
  # One-shot first-cycle diagnostic for the tree-verify side channel.
  # When 1, dsv4_mtp.py logs n_nodes/parent_idx/depth/mask.shape/positions
  # on the first cycle to ~/exo.log. Default off; off-state is bit-exact.
  [ -n "${EXO_DSV4_TREE_DEBUG:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_TREE_DEBUG=$EXO_DSV4_TREE_DEBUG"
  [ -n "${EXO_DSV4_PSCACHE_DEBUG:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_PSCACHE_DEBUG=$EXO_DSV4_PSCACHE_DEBUG"
  [ -n "$EXO_DSV4_INDEXER_WINDOW" ] && EXO_ENV="$EXO_ENV EXO_DSV4_INDEXER_WINDOW=$EXO_DSV4_INDEXER_WINDOW"
  [ -n "$EXO_DSV4_INDEXER_WINDOW_LATE" ] && EXO_ENV="$EXO_ENV EXO_DSV4_INDEXER_WINDOW_LATE=$EXO_DSV4_INDEXER_WINDOW_LATE"
  # Tiled-P indexer score block size (mlx-lm deepseek_v4 _indexer_score_tiled).
  # >0 caps the (B,64,L,P) indexer transient by processing pooled-P in blocks —
  # bounds the high-context prefill alloc spikes. Default OFF in the model.
  [ -n "${EXO_DSV4_INDEXER_PBLOCK:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_INDEXER_PBLOCK=$EXO_DSV4_INDEXER_PBLOCK"
  # mlx-lm DSv4.1 indexer score-row dtype (deepseek_v41/indexer.py,
  # DSV41_INDEXER_ROW_BF16). bf16 halved the deep-context prefill score-row
  # transient + score-GEMM width; NOT bit-exact (near-tie top-k flips), gated
  # per-model quality battery. Unset = the module default (bf16 since the
  # perf/dsv41-bf16-score-row merge); =0 forces the fp32 row for A/B.
  [ -n "${DSV41_INDEXER_ROW_BF16:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_ROW_BF16=$DSV41_INDEXER_ROW_BF16"
  # DSV41_INDEXER_HIER: hierarchical/streamed indexer exact pass (M2, default
  # OFF in the engine). Forwarded so the promotion A/B can flip it.
  # Audited: no stale value.
  [ -n "${DSV41_INDEXER_HIER:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_HIER=$DSV41_INDEXER_HIER"
  # DSV41_INDEXER_HIER_EXACT_MB / _EXACT_STRIP / _STRIP / _OVERFETCH /
  # _HIER_BLOCK: the M2 exact-pass strip geometry (mlx_lm .../indexer.py +
  # indexer_hierarchical.py, read at import). The exact pass runs 2 blocking
  # mx.eval per strip (~53 strips/indexer layer at the 128 MB default), so the
  # strip width is the dominant host-sync count per chunk. Forwarded so the
  # exact-pass A/B can flip it. Audited: no stale values in repo/shell.
  [ -n "${DSV41_INDEXER_HIER_EXACT_MB:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_HIER_EXACT_MB=$DSV41_INDEXER_HIER_EXACT_MB"
  [ -n "${DSV41_INDEXER_HIER_EXACT_STRIP:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_HIER_EXACT_STRIP=$DSV41_INDEXER_HIER_EXACT_STRIP"
  [ -n "${DSV41_INDEXER_HIER_STRIP:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_HIER_STRIP=$DSV41_INDEXER_HIER_STRIP"
  [ -n "${DSV41_INDEXER_HIER_OVERFETCH:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_HIER_OVERFETCH=$DSV41_INDEXER_HIER_OVERFETCH"
  # DSV41_INDEXER_CONSUMER_SKIP: consumer index layers (24/28/32/36) score only
  # their candidate blocks in the M2 coarse pass (mlx_lm .../indexer.py,
  # default ON, bit-exact: block maxima provably identical; local function
  # 2.3x @131K / 3.7x @262K). =0 restores the full-width coarse pass for A/B.
  [ -n "${DSV41_INDEXER_CONSUMER_SKIP:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_CONSUMER_SKIP=$DSV41_INDEXER_CONSUMER_SKIP"
  # DSV41_INDEXER_L2_FULL / DSV41_INDEXER_SMALLN_ROW_BF16: the lever-2 ship design
  # and its mechanism control (mlx_lm deepseek_v41/indexer.py, read at import).
  # L2_FULL default ON = the small-n fallback stores its score row in fp32 so it
  # is bitwise-identical to the hierarchical exact re-score; SMALLN_ROW_BF16=1 is
  # the diagnostic that re-creates the bf16-row ties. Forwarded so a promotion A/B
  # can flip the control from the launcher (same allow-list foot-gun as above).
  # Audited: no stale values.
  [ -n "${DSV41_INDEXER_L2_FULL:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_L2_FULL=$DSV41_INDEXER_L2_FULL"
  [ -n "${DSV41_INDEXER_SMALLN_ROW_BF16:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_SMALLN_ROW_BF16=$DSV41_INDEXER_SMALLN_ROW_BF16"
  # DSV41_INDEXER_SMALLN_WIDE_TILE: the small-n wide-tile fix for the 128MiB
  # route cliff (mlx_lm deepseek_v41/indexer.py, read at import; idxprof5/6).
  # Verify rounds at L>254.2K ran fence-bound: 628 ms/round at 300K live vs
  # 103.5 ms below the crossing; the fix (aligned budget-cap width at
  # n_full<=16) measures 17-23x on the affected calls. Default ON in the
  # engine; =0 restores the old min(512,cap) rule byte-for-byte (67/67),
  # so a rollback is an env flip at relaunch.
  [ -n "${DSV41_INDEXER_SMALLN_WIDE_TILE:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_SMALLN_WIDE_TILE=$DSV41_INDEXER_SMALLN_WIDE_TILE"
  # DSV41_INDEXER_TILE_MB (default 128) / _TILE / _TILE_MIN_NB: the untiled-vs-tiled ROUTE of the decode/verify indexer. A verify round (4 rows) is untiled while its fp32
  # [rows, 32 heads, pool] transient fits the budget, i.e. pool <= ~254K entries (L <= 254K tokens on the ratio-1 layers 20/24/28/32/36); above it the call is tiled with a
  # blocking host mx.eval per tile. NOTE the hierarchical (prefill) exact-pass budget DEFAULTS to this variable: pin DSV41_INDEXER_HIER_EXACT_MB=128 when raising it.
  # DSV41_SNAP_ZERO_LATENTS=1: the speculative rollback saves ZEROS (not a lazy view of the pre-verify pool) for the comp_kv/index_k rows a verify overwrites, so the verify's
  # in-place pool write donates the pool buffer instead of copying the whole pool (capacity rows) every round. DSV41_CACHE_INITIAL_CAPACITY=N: start the pools at N rows
  # (measurement knob: a 30K context with the pools at the size a 500K one has).
  [ -n "${DSV41_SNAP_ZERO_LATENTS:-}" ] && EXO_ENV="$EXO_ENV DSV41_SNAP_ZERO_LATENTS=$DSV41_SNAP_ZERO_LATENTS"
  # DSV41_INDEXER_CAND_GATHER=1: at decode/verify (n <= 16) the consumer index layers 24/28/32/36 score ONLY the candidate blocks layer 20 selected (2048 blocks of 8 = 16,384 positions)
  # instead of the whole pool and masking afterwards (~60% of the indexer's depth-proportional cost at 500K). _MIN_NB (default 65536) = the smallest pool that gathers.
  [ -n "${DSV41_INDEXER_CAND_GATHER:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_CAND_GATHER=$DSV41_INDEXER_CAND_GATHER"
  [ -n "${DSV41_INDEXER_CAND_GATHER_MIN_NB:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_CAND_GATHER_MIN_NB=$DSV41_INDEXER_CAND_GATHER_MIN_NB"
  # DSV41_INDEXER_FUSED_SCORE=1: ONE Metal kernel for the decode/verify score pass (bf16 keys read once, simdgroup MMA, fp32 accumulate) instead of key-cast + einsum + relu*w + head
  # sum with an fp32 [rows*heads, pool] intermediate (~1.7 GB of traffic per 500K-entry layer); also bypasses the tiled route and its host fences. _MIN_NB (default 32768) = smallest pool,
  # _KT (default 4) = key tiles per simdgroup.
  [ -n "${DSV41_INDEXER_FUSED_SCORE:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_FUSED_SCORE=$DSV41_INDEXER_FUSED_SCORE"
  [ -n "${DSV41_INDEXER_FUSED_MIN_NB:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_FUSED_MIN_NB=$DSV41_INDEXER_FUSED_MIN_NB"
  [ -n "${DSV41_INDEXER_FUSED_KT:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_FUSED_KT=$DSV41_INDEXER_FUSED_KT"
  # Verify-row routing control (dsv41/verify_route.py, ALL default OFF; both TP ranks must see identical values):
  #   DSV41_ROUTE_LOG=1            record per-layer expert ids / weights of the decode+verify MoE calls (mlx-lm moe.py)
  #   EXO_DSV41_ROUTE_STATS=N      log the routing statistics (distinct experts per layer, weight mass of the lowest ranks) every N verify rounds
  #   EXO_DSV41_VERIFY_SHADOW=a+b  diagnostic ('+' separates variants, shell-safe; e.g. k=4+k=4,norenorm+rows=6/4/3/3): score reduced-expert variants on the real verify rows each round (full-reject rollback after each; ~1+n extra forwards per round)
  #   DSV41_VERIFY_CUT=<spec>      the REAL cut (e.g. k=4): the speculative verify forward evaluates fewer experts per row. QUALITY-GATED, lossy.
  [ -n "${DSV41_ROUTE_LOG:-}" ] && EXO_ENV="$EXO_ENV DSV41_ROUTE_LOG=$DSV41_ROUTE_LOG"
  [ -n "${EXO_DSV41_ROUTE_STATS:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_ROUTE_STATS=$EXO_DSV41_ROUTE_STATS"
  [ -n "${EXO_DSV41_VERIFY_SHADOW:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_VERIFY_SHADOW=$EXO_DSV41_VERIFY_SHADOW"
  # EXO_DSV41_GAMMA_FIXED=N pins the draft length; EXO_DSV41_GAMMA_AB="3,4:16" rotates it in blocks of 16 rounds inside one run (profiling; default: the adaptive policy).
  [ -n "${EXO_DSV41_GAMMA_FIXED:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_GAMMA_FIXED=$EXO_DSV41_GAMMA_FIXED"
  [ -n "${EXO_DSV41_GAMMA_AB:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_GAMMA_AB=$EXO_DSV41_GAMMA_AB"
  # EXO_DSV41_PLD_SHADOW=1: host-only prompt-lookup shadow (logs [PLDSHADOW] per round: copy-draft acceptance paired with the DSpark acceptance of the same round); EXO_DSV41_PLD_K=3.
  [ -n "${EXO_DSV41_PLD_SHADOW:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_PLD_SHADOW=$EXO_DSV41_PLD_SHADOW"
  [ -n "${EXO_DSV41_PLD_K:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_PLD_K=$EXO_DSV41_PLD_K"
  # EXO_DSV41_GAP_PROFILE=N (diagnostic): log every N rounds the host time between rounds (loop top / after the round until the yield / inside the consumer).
  [ -n "${EXO_DSV41_GAP_PROFILE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_GAP_PROFILE=$EXO_DSV41_GAP_PROFILE"
  # EXO_DSV41_DOT_AT=N (diagnostic): on the Nth decode round write the lazy draft / verify graphs to /tmp/dsv41_{draft,verify}_rank<R>.dot (kernel-launch census).
  [ -n "${EXO_DSV41_DOT_AT:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_DOT_AT=$EXO_DSV41_DOT_AT"
  [ -n "${EXO_DSV41_DOT_LAYER_AT:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_DOT_LAYER_AT=$EXO_DSV41_DOT_LAYER_AT"
  [ -n "${EXO_DSV41_DOT_LAYERS:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_DOT_LAYERS=$EXO_DSV41_DOT_LAYERS"
  [ -n "${DSV41_DUMMY_LAUNCH:-}" ] && EXO_ENV="$EXO_ENV DSV41_DUMMY_LAUNCH=$DSV41_DUMMY_LAUNCH"   # PROFILING ONLY: K dependent no-op adds per layer (marginal cost of one small launch)
  [ -n "${DSV41_VERIFY_CUT:-}" ] && EXO_ENV="$EXO_ENV DSV41_VERIFY_CUT=$DSV41_VERIFY_CUT"
  # EXL3_MOE_DEDUP=1 (LOSSLESS, default OFF): the gate+up MoE decode kernel decodes each expert trellis once for all verify rows that chose it (bit-identical outputs;
  # ~3 ms/round at 491K where 24 slots/layer hit ~16.7 distinct experts). _PARTS a|b|ab (default a; b is slower), _ROWS = max rows sharing one decode (default 4).
  [ -n "${EXL3_MOE_DEDUP:-}" ] && EXO_ENV="$EXO_ENV EXL3_MOE_DEDUP=$EXL3_MOE_DEDUP"
  [ -n "${EXL3_MOE_DEDUP_PARTS:-}" ] && EXO_ENV="$EXO_ENV EXL3_MOE_DEDUP_PARTS=$EXL3_MOE_DEDUP_PARTS"
  [ -n "${EXL3_MOE_DEDUP_ROWS:-}" ] && EXO_ENV="$EXO_ENV EXL3_MOE_DEDUP_ROWS=$EXL3_MOE_DEDUP_ROWS"
  # EXO_DSV41_PREFILL_FAST (default ON since the 120K quality battery A/B passed 2026-12-19: needles 6/6, tools 10/10, identical single pre-existing prose DIRTY in both arms; set 0 for the old baseline): the delta-prefill bundle measured on the two-Studio lane at 491K (1773-1876 row deltas: 8.74 s -> ~7.1 s, 209 -> ~257 tok/s):
  # the fused indexer coarse score + the two one-dispatch indexer kernels (-1.2 s; selections equal the exact fp32 oracle on real dumps but the output text is NOT bit-identical), the 64-deep MoE GEMM stage
  # (EXL3_MM_SEG=v27, bit-identical, -4.7% of the expert GEMMs), the C engram row gather with 128 pool workers (bit-identical, removes the layer-1 engram stall) and the radix top-k kernel.
  # Since the sparse-attention work (2026-12-19): the fused prefill sparse-attention kernels (DSV41_SPARSE_PREFILL_KERNEL, fp32 summation order differs: 120K battery REVIEW, no hard failure), the fused MoE
  # top-k combine (bit-identical), the fused coarse-score block-max epilogue (bit-identical) and MLX_JACCL_V2_OPT=7 (bit-identical, needs the patched libjaccl).
  # Every knob stays overridable (set it before the launch to win over the bundle).
  if [ "${EXO_DSV41_PREFILL_FAST:-1}" = "1" ]; then
    : "${DSV41_HIER_FUSED_COARSE:=1}"
    : "${DSV41_HIER_EXACT_KERNEL:=1}"
    : "${DSV41_HIER_CAND_KERNEL:=1}"
    : "${EXL3_MM_SEG:=v27}"
    : "${DSV41_ENGRAM_CGATHER:=1}"
    : "${DSV41_ENGRAM_POOL_WORKERS:=128}"
    : "${DSV41_ENGRAM_SLICES:=128}"
    : "${DSV41_TOPK_KERNEL:=1}"
    : "${DSV41_SPARSE_PREFILL_KERNEL:=1}"
    : "${DSV41_MOE_COMBINE_KERNEL:=1}"
    : "${DSV41_HIER_FUSED_BM:=1}"
  fi
  # EXL3 PREFILL kernels (A/B knobs, engine defaults unchanged): EXL3_MM_SEG=v19c|v19d|v19e picks the segmented MoE GEMM variant (v19e hoists the A-fragment loads ahead of the mma chain),
  # EXL3_MM_MAX_ROWS the gather_mm crossover, EXL3_FUSED_ROW_LIMIT the row count up to which a dense EXL3Linear runs the fused trellis GEMM instead of decode_full + matmul.
  [ -n "${EXL3_MM_SEG:-}" ] && EXO_ENV="$EXO_ENV EXL3_MM_SEG=$EXL3_MM_SEG"
  [ -n "${EXL3_MM_MAX_ROWS:-}" ] && EXO_ENV="$EXO_ENV EXL3_MM_MAX_ROWS=$EXL3_MM_MAX_ROWS"
  [ -n "${EXL3_FUSED_ROW_LIMIT:-}" ] && EXO_ENV="$EXO_ENV EXL3_FUSED_ROW_LIMIT=$EXL3_FUSED_ROW_LIMIT"
  # DSV41_ENGRAM_STATS=N (diagnostic, default off): log every N engram lookups per table how long the layer waited for the prefetched row read.
  [ -n "${DSV41_ENGRAM_STATS:-}" ] && EXO_ENV="$EXO_ENV DSV41_ENGRAM_STATS=$DSV41_ENGRAM_STATS"
  [ -n "${DSV41_ENGRAM_AB:-}" ] && EXO_ENV="$EXO_ENV DSV41_ENGRAM_AB=$DSV41_ENGRAM_AB"
  [ -n "${DSV41_SWITCH_US:-}" ] && EXO_ENV="$EXO_ENV DSV41_SWITCH_US=$DSV41_SWITCH_US"
  [ -n "${DSV41_CACHE_INITIAL_CAPACITY:-}" ] && EXO_ENV="$EXO_ENV DSV41_CACHE_INITIAL_CAPACITY=$DSV41_CACHE_INITIAL_CAPACITY"
  [ -n "${DSV41_INDEXER_TILE_MB:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_TILE_MB=$DSV41_INDEXER_TILE_MB"
  [ -n "${DSV41_INDEXER_TILE:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_TILE=$DSV41_INDEXER_TILE"
  [ -n "${DSV41_INDEXER_TILE_MIN_NB:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_TILE_MIN_NB=$DSV41_INDEXER_TILE_MIN_NB"
  # EXO_LOOP_DETECT*: the degeneration loop-guard ported into the dsv41 engine
  # (batch_generate.py detectors imported verbatim; knobs read at import).
  # Context: a turn that falls into an exact token-cycle repeats forever under
  # greedy decode -- no sampling randomness, no penalty, and (before this port)
  # no detector in the dsv41 path at all (2026-10-13 live incident: 3m41s of
  # unbroken repetition, killed only by the client). ACTION is the rollout
  # knob: "warn" logs + dumps WITHOUT terminating, "error" (engine default)
  # terminates the turn, "stop" ends it cleanly. Forwarded as a FAMILY so the
  # staged flip (warn -> error) and any post-observation tuning are env flips
  # at relaunch, not rebuilds. Verify live via 'ps eww' + the runner's
  # startup guard-env banner.
  [ -n "${EXO_LOOP_DETECT:-}" ] && EXO_ENV="$EXO_ENV EXO_LOOP_DETECT=$EXO_LOOP_DETECT"
  [ -n "${EXO_LOOP_DETECT_WINDOW:-}" ] && EXO_ENV="$EXO_ENV EXO_LOOP_DETECT_WINDOW=$EXO_LOOP_DETECT_WINDOW"
  [ -n "${EXO_LOOP_DETECT_MAX_PERIOD:-}" ] && EXO_ENV="$EXO_ENV EXO_LOOP_DETECT_MAX_PERIOD=$EXO_LOOP_DETECT_MAX_PERIOD"
  [ -n "${EXO_LOOP_DETECT_MIN_REPEATS:-}" ] && EXO_ENV="$EXO_ENV EXO_LOOP_DETECT_MIN_REPEATS=$EXO_LOOP_DETECT_MIN_REPEATS"
  [ -n "${EXO_LOOP_DETECT_ACTION:-}" ] && EXO_ENV="$EXO_ENV EXO_LOOP_DETECT_ACTION=$EXO_LOOP_DETECT_ACTION"
  [ -n "${EXO_LOOP_DETECT_LONG:-}" ] && EXO_ENV="$EXO_ENV EXO_LOOP_DETECT_LONG=$EXO_LOOP_DETECT_LONG"
  [ -n "${EXO_LOOP_DETECT_LONG_BLOCK:-}" ] && EXO_ENV="$EXO_ENV EXO_LOOP_DETECT_LONG_BLOCK=$EXO_LOOP_DETECT_LONG_BLOCK"
  [ -n "${EXO_LOOP_DETECT_LONG_MAX_PERIOD:-}" ] && EXO_ENV="$EXO_ENV EXO_LOOP_DETECT_LONG_MAX_PERIOD=$EXO_LOOP_DETECT_LONG_MAX_PERIOD"
  [ -n "${EXO_LOOP_DETECT_LONG_MIN_REPEATS:-}" ] && EXO_ENV="$EXO_ENV EXO_LOOP_DETECT_LONG_MIN_REPEATS=$EXO_LOOP_DETECT_LONG_MIN_REPEATS"
  # EXO_DSV41_DEFAULT_MAX_OUTPUT_TOKENS / EXO_DSV41_MAX_OUTPUT_TOKENS_CEILING:
  # output-length defaults for the dsv41 engine (engine.py
  # resolve_max_output_tokens, read per request). A request with no
  # max_output_tokens (or <=0) used to resolve to MAX_TOKENS (32168), so one
  # runaway generation could hold the single served slot -- and both TP ranks,
  # locked in the same collectives -- for 32K tokens with the client gone.
  # DEFAULT (8192) caps the un-asked-for case; CEILING (32768) clamps ANY
  # resolved value, including an explicit client maximum. 0 disables either
  # (DEFAULT=0 restores the old MAX_TOKENS behaviour byte-for-byte). Forwarded
  # because the runner env is an allow-list: an unlisted var is silently
  # absent (the read-at-code/dead-in-deployment bug class).
  [ -n "${EXO_DSV41_DEFAULT_MAX_OUTPUT_TOKENS:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_DEFAULT_MAX_OUTPUT_TOKENS=$EXO_DSV41_DEFAULT_MAX_OUTPUT_TOKENS"
  [ -n "${EXO_DSV41_MAX_OUTPUT_TOKENS_CEILING:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_MAX_OUTPUT_TOKENS_CEILING=$EXO_DSV41_MAX_OUTPUT_TOKENS_CEILING"
  # EXO_DSV41_NO_REPEAT_NGRAM / _WINDOW: the no-repeat n-gram ban for the dsv41
  # engine (no_repeat.py, read per turn). Greedy-only engine, no sampler and no
  # repetition-penalty pipeline, so an argmax attractor ("Let me write." family)
  # is an ABSORBING state -- cloud stacks escape it by sampling, and this masks
  # (-inf) the token that would close a repeated n-gram right before each
  # round's argmax. NGRAM is the n-gram length: unset/0 = DISABLED = byte-
  # identical behaviour, only n >= 3 has any effect, n=6 (no_repeat.SUGGESTED_N)
  # is the suggested value when enabled. WINDOW (2048) bounds how far back an
  # earlier occurrence may sit, in produced tokens. EXEMPT_IDS (optional,
  # comma-separated) EXTENDS the control-token exemption: the EOS and think
  # start/end ids are never banned by default, and this adds more. Forwarded as
  # a FAMILY because the runner env is an allow-list: an unlisted var is silently
  # absent (the read-at-code / dead-in-deployment bug class). DEFAULT OFF -- do
  # not enable without a live A/B; this block only makes the flip possible at
  # relaunch.
  [ -n "${EXO_DSV41_NO_REPEAT_NGRAM:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_NO_REPEAT_NGRAM=$EXO_DSV41_NO_REPEAT_NGRAM"
  [ -n "${EXO_DSV41_NO_REPEAT_NGRAM_WINDOW:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_NO_REPEAT_NGRAM_WINDOW=$EXO_DSV41_NO_REPEAT_NGRAM_WINDOW"
  [ -n "${EXO_DSV41_NO_REPEAT_NGRAM_EXEMPT_IDS:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_NO_REPEAT_NGRAM_EXEMPT_IDS=$EXO_DSV41_NO_REPEAT_NGRAM_EXEMPT_IDS"
  # EXO_DSV41_CONTIG_REPEAT_MAX_PERIOD / _MIN_BLOCKS: the CONTIGUOUS-PERIOD loop
  # escape (the shipped rule). Fires only while the model repeats a block
  # back-to-back; legitimate repetition elsewhere is untouched. 0/unset = off.
  [ -n "${EXO_DSV41_CONTIG_REPEAT_MAX_PERIOD:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CONTIG_REPEAT_MAX_PERIOD=$EXO_DSV41_CONTIG_REPEAT_MAX_PERIOD"
  [ -n "${EXO_DSV41_CONTIG_REPEAT_MIN_BLOCKS:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CONTIG_REPEAT_MIN_BLOCKS=$EXO_DSV41_CONTIG_REPEAT_MIN_BLOCKS"
  [ -n "${EXO_DSV41_CONTIG_REPEAT_WORD_ONLY:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CONTIG_REPEAT_WORD_ONLY=$EXO_DSV41_CONTIG_REPEAT_WORD_ONLY"
  [ -n "${EXO_DSV41_CONTIG_REPEAT_SOFT_MULTIPLIER:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CONTIG_REPEAT_SOFT_MULTIPLIER=$EXO_DSV41_CONTIG_REPEAT_SOFT_MULTIPLIER"
  [ -n "${EXO_DSV41_CONTIG_REPEAT_SOFT_BASE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CONTIG_REPEAT_SOFT_BASE=$EXO_DSV41_CONTIG_REPEAT_SOFT_BASE"
  [ -n "${EXO_DSV41_CONTIG_REPEAT_SOFT_ALLOWED:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CONTIG_REPEAT_SOFT_ALLOWED=$EXO_DSV41_CONTIG_REPEAT_SOFT_ALLOWED"
  # EXO_CMD_TRACE: opt-in command-delivery tracing (src/exo/shared/command_trace.py).
  # The API logs [CMDX] publish begin/done and the master logs [CMDXR] received, each
  # carrying command id, byte size and digest -- the only way to separate "the publish
  # call never completed" from "the command was lost before the master's subscription"
  # when a request is reported as never accepted. Default off.
  [ -n "${EXO_CMD_TRACE:-}" ] && EXO_ENV="$EXO_ENV EXO_CMD_TRACE=$EXO_CMD_TRACE"
  # EXO_API_SLIM_INPUT=1 (API node): the chat-completions adapter ships the conversation once (chat_template_messages) instead of twice (+ input): the 491K-token command shrinks 2.7 -> ~1.4 MB and every
  # control-plane hop (serialise, zstd, validate) gets ~2x cheaper. Default unset = both copies, as before.
  [ -n "${EXO_API_SLIM_INPUT:-}" ] && EXO_ENV="$EXO_ENV EXO_API_SLIM_INPUT=$EXO_API_SLIM_INPUT"
  # EXO_DSV41_CONF_GATE=<tau> (+ EXO_DSV41_CONF_GATE_MIN_G, default 2): confidence-gated verify width (dsv41/rounds.py). The DSpark head drafts 3 tokens; only the leading rows whose confidence is >= tau are verified,
  # never fewer than MIN_G (2 = the product contract). One extra host sync + a cross-rank agreement per round; the ROUNDMEM line carries gate=<ms>. Default unset = always verify all 3 (as before).
  [ -n "${EXO_DSV41_CONF_GATE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CONF_GATE=$EXO_DSV41_CONF_GATE"
  [ -n "${EXO_DSV41_CONF_GATE_MIN_G:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CONF_GATE_MIN_G=$EXO_DSV41_CONF_GATE_MIN_G"
  # EXO_DSV41_CONF_GATE_RULE=position|product (default position): product = verify row k while the cumulative product of the confidences is >= tau (tau ~0.4), the expected-value form.
  [ -n "${EXO_DSV41_CONF_GATE_RULE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CONF_GATE_RULE=$EXO_DSV41_CONF_GATE_RULE"
  # EXO_DSV41_GATE_AGREE=coord|main (default coord): how the two ranks agree on the gated verify width -- the TCP coord subgroup (mx_min_int) or one tiny all_sum on the model group (RDMA). Must reach BOTH ranks.
  [ -n "${EXO_DSV41_GATE_AGREE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_GATE_AGREE=$EXO_DSV41_GATE_AGREE"
  # EXO_DSV41_DRAFT_WIDTH=W (default off, max 5 = the head's trained block): the DSpark head drafts a block of W positions, only the first 2-3 are verified (the draft block attends bidirectionally, so the trained width matters).
  [ -n "${EXO_DSV41_DRAFT_WIDTH:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_DRAFT_WIDTH=$EXO_DSV41_DRAFT_WIDTH"
  # EXO_REASONING_BUDGET*: the reasoning-budget limiter ported into the dsv41
  # engine (degeneration-guard PHASE 2; docs/dsv41-reasoning-budget-limiter-
  # 2026-10-13.md). Once a still-open reasoning block has run
  # fraction x max_tokens (capped at the max), the round after the cut is
  # forced to the think-END delimiter, so a self-doubt/paraphrase-drift loop
  # cannot consume the whole generation and leave the answer channel empty.
  # Knobs are read at import; a fraction <= 0 (or cap <= 0) disables the
  # limiter. Forwarded as a FAMILY so tuning/disable stay env flips at
  # relaunch, not rebuilds (the runner env is an allow-list — unforwarded
  # knobs are silently absent).
  [ -n "${EXO_REASONING_BUDGET_FRACTION:-}" ] && EXO_ENV="$EXO_ENV EXO_REASONING_BUDGET_FRACTION=$EXO_REASONING_BUDGET_FRACTION"
  [ -n "${EXO_REASONING_BUDGET_MAX_TOKENS:-}" ] && EXO_ENV="$EXO_ENV EXO_REASONING_BUDGET_MAX_TOKENS=$EXO_REASONING_BUDGET_MAX_TOKENS"
  # DSV41_INDEXER_QSPLIT: split the indexer's QUERY side across the 2 TP ranks
  # (mlx_lm deepseek_v41/indexer.py + attention.py, default OFF in the engine).
  # Each rank scores / top-ks / emits half the chunk's query rows; the KEY side
  # (index_k + compressor/wkv/wq_a) stays FULL on every rank and a small
  # cidx [b,n,index_topk] int32 all_sum reconstructs the full selection, so
  # sparse_attn and the candidate-mask consumer are unchanged. Prefill-only
  # (decode/verify, n <= FENCE_MIN_ROWS, stay replicated). Forwarded because the
  # runner env is an ALLOW-LIST: an unlisted knob is silently dropped, which
  # would make both A/B arms run the default. Audited: no stale value in
  # repo/shell.
  [ -n "${DSV41_INDEXER_QSPLIT:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_QSPLIT=$DSV41_INDEXER_QSPLIT"
  # DSV41_INDEXER_QSPLIT_UNEVEN=1: the prefill query split also engages for ODD row counts (rank 0 takes ceil(n/2)); without it a delta of 1773 rows runs the indexer replicated while 1826 is split.
  [ -n "${DSV41_INDEXER_QSPLIT_UNEVEN:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_QSPLIT_UNEVEN=$DSV41_INDEXER_QSPLIT_UNEVEN"
  # EXO_PREFILL_LAYER_PROF=1 (profiling only; pair with EXO_PREFILL_FENCE_EVERY=1 and MLX_GPU_TIME=1): one [LAYERPROF] row per layer for every prefill (wall, GPU-busy, gap), see session.py _LayerProf.
  [ -n "${EXO_PREFILL_LAYER_PROF:-}" ] && EXO_ENV="$EXO_ENV EXO_PREFILL_LAYER_PROF=$EXO_PREFILL_LAYER_PROF"
  # DSV41_INDEXER_QSPLIT_DECODE=1: the same query-row split for decode / verify forwards (2..16 rows): each TP rank projects, scores and top-ks ceil(n/2) of the verify rows and one
  # small int32 all_sum per index layer rebuilds the full selection (both ranks used to run the identical indexer for every row). Bit-identical rows (tests/test_dsv41_indexer_decode_split.py).
  [ -n "${DSV41_INDEXER_QSPLIT_DECODE:-}" ] && EXO_ENV="$EXO_ENV DSV41_INDEXER_QSPLIT_DECODE=$DSV41_INDEXER_QSPLIT_DECODE"
  # DSV41_SPARSE_FUSED_DECODE=1: decode / verify sparse attention as two fused Metal kernels (logits; softmax+PV) instead of gather + where + 2 tiny GEMMs + ~8 softmax kernels
  # (89 vs 145 us per layer chained on the Studio; 99.86 % of output elements bit-identical, rest 1 bf16 ulp). DSV41_SPARSE_DECODE_COLSPLIT / DSV41_POS_MEMO: bit-identical, default on.
  [ -n "${DSV41_SPARSE_FUSED_DECODE:-}" ] && EXO_ENV="$EXO_ENV DSV41_SPARSE_FUSED_DECODE=$DSV41_SPARSE_FUSED_DECODE"
  [ -n "${DSV41_SPARSE_DECODE_COLSPLIT:-}" ] && EXO_ENV="$EXO_ENV DSV41_SPARSE_DECODE_COLSPLIT=$DSV41_SPARSE_DECODE_COLSPLIT"
  [ -n "${DSV41_POS_MEMO:-}" ] && EXO_ENV="$EXO_ENV DSV41_POS_MEMO=$DSV41_POS_MEMO"
  # DSV41_DONATION_PROBE=1 (diagnostic): force every comp_kv / index_k pool write to evaluate and log whether it donated the pool buffer or copied the whole pool ([DONATION] lines on the runner's stderr).
  [ -n "${DSV41_DONATION_PROBE:-}" ] && EXO_ENV="$EXO_ENV DSV41_DONATION_PROBE=$DSV41_DONATION_PROBE"
  # DSV41_ROLLBACK_LATENTS=skip: the speculative rollback does not write the rejected rows back into the comp_kv / index_k pools (unobservable: rows above compress_len are rewritten before any read).
  [ -n "${DSV41_ROLLBACK_LATENTS:-}" ] && EXO_ENV="$EXO_ENV DSV41_ROLLBACK_LATENTS=$DSV41_ROLLBACK_LATENTS"
  # EXO_DSV41_PRE_ROUND_CLEAR (default ON, =0 disables): timed mx.clear_cache() right before round 1 -- releases the post-prefill allocator cache with the GPU idle (7-8 ms) instead of
  # piecemeal inside the first decode round (613-1290 ms -> 160-390 ms at 491K). EXO_DSV41_CACHE_LIMIT_MB=<n>: mx.set_cache_limit at load (default off).
  [ -n "${EXO_DSV41_PRE_ROUND_CLEAR:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_PRE_ROUND_CLEAR=$EXO_DSV41_PRE_ROUND_CLEAR"
  # EXO_PREFILL_FENCE_EVERY=<K> (engine default 2): eval fence every K layers of a multi-row (prefill) forward; fences are bit-identical, they only trade peak memory against pipeline bubbles.
  [ -n "${EXO_PREFILL_FENCE_EVERY:-}" ] && EXO_ENV="$EXO_ENV EXO_PREFILL_FENCE_EVERY=$EXO_PREFILL_FENCE_EVERY"
  # EXO_DSV41_RESIDENCY_PIN=1 (default OFF): pin the model weights in ONE Metal residency set and freeze it after warmup. Measured at 491K: the first decode round after a delta prefill drops from
  # ~315 ms to ~40 ms over steady (the weights' GPU residency otherwise lapses across the prefill and is re-established layer by layer in round 1) at zero steady-state cost, output shas identical.
  # It turns on three things, each still overridable: MLX_RESIDENCY_SETS=1, MLX_RESIDENCY_SET_MAX_PCT=100 (one set; 20 sets cost +3.5 ms per round in per-commit work) and
  # EXO_DSV41_RESIDENCY_FREEZE=1 (memory_levers.py). See docs/iogpu-residency-set-abort.md for why sets are off by default: Apple's IOGPUMetalResidencySet aborts inside addAllocation near capacity
  # under dense allocation; the freeze means nothing is added after load.
  if [ "${EXO_DSV41_RESIDENCY_PIN:-0}" = "1" ]; then
    : "${MLX_RESIDENCY_SETS:=1}"
    : "${MLX_RESIDENCY_SET_MAX_PCT:=100}"
    : "${EXO_DSV41_RESIDENCY_FREEZE:=1}"
  fi
  # Metal residency sets are DISABLED in this MLX fork unless MLX_RESIDENCY_SETS=1 (Apple's IOGPUMetalResidencySet aborted inside add/removeAllocation in long decodes, 2026-06). Pass the knobs
  # through for A/B (diagnostic, default off): MLX_RESIDENCY_SET_MAX_PCT (per-set size, % of the recommended working set, default 5), MLX_RESIDENCY_DEBUG, MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS.
  [ -n "${EXO_DSV41_RESIDENCY_FREEZE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_RESIDENCY_FREEZE=$EXO_DSV41_RESIDENCY_FREEZE"    # with MLX_RESIDENCY_SETS=1: after warmup lower the wired limit to the active bytes (freezes the sets)
  [ -n "${EXO_DSV41_RESIDENCY_FREEZE_AT:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_RESIDENCY_FREEZE_AT=$EXO_DSV41_RESIDENCY_FREEZE_AT"    # load (default: pin only the weights) | warmup
  [ -n "${EXO_DSV41_RESIDENCY_FREEZE_MARGIN_MB:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_RESIDENCY_FREEZE_MARGIN_MB=$EXO_DSV41_RESIDENCY_FREEZE_MARGIN_MB"
  [ -n "${MLX_RESIDENCY_SETS:-}" ] && EXO_ENV="$EXO_ENV MLX_RESIDENCY_SETS=$MLX_RESIDENCY_SETS"
  [ -n "${MLX_RESIDENCY_SET_MAX_PCT:-}" ] && EXO_ENV="$EXO_ENV MLX_RESIDENCY_SET_MAX_PCT=$MLX_RESIDENCY_SET_MAX_PCT"
  [ -n "${MLX_RESIDENCY_DEBUG:-}" ] && EXO_ENV="$EXO_ENV MLX_RESIDENCY_DEBUG=$MLX_RESIDENCY_DEBUG"
  [ -n "${MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS:-}" ] && EXO_ENV="$EXO_ENV MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS=$MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS"
  # JACCL transport traces (diagnostic, default off): JACCL_TRACE_CALLS=1 [+ JACCL_TRACE_TIMING=1] writes /tmp/jaccl_trace_rank_<r>_color0_pid<pid>.log on each Studio (call_id, op, bytes,
  # in-transport us per collective); JACCL_POLL_INSTRUMENT=1 prints one stderr line per all_reduce poll loop slower than JACCL_POLL_INSTRUMENT_THRESHOLD_US (default 100000).
  [ -n "${JACCL_TRACE_CALLS:-}" ] && EXO_ENV="$EXO_ENV JACCL_TRACE_CALLS=$JACCL_TRACE_CALLS"
  [ -n "${JACCL_TRACE_TIMING:-}" ] && EXO_ENV="$EXO_ENV JACCL_TRACE_TIMING=$JACCL_TRACE_TIMING"
  [ -n "${JACCL_POLL_INSTRUMENT:-}" ] && EXO_ENV="$EXO_ENV JACCL_POLL_INSTRUMENT=$JACCL_POLL_INSTRUMENT"
  [ -n "${JACCL_POLL_INSTRUMENT_THRESHOLD_US:-}" ] && EXO_ENV="$EXO_ENV JACCL_POLL_INSTRUMENT_THRESHOLD_US=$JACCL_POLL_INSTRUMENT_THRESHOLD_US"
  [ -n "${EXO_DSV41_PRE_ROUND_SYNC:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_PRE_ROUND_SYNC=$EXO_DSV41_PRE_ROUND_SYNC"    # diagnostic: mx.synchronize() before round 1
  [ -n "${EXO_DSV41_CACHE_LIMIT_MB:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CACHE_LIMIT_MB=$EXO_DSV41_CACHE_LIMIT_MB"
  [ -n "${DSV41_SEG_MB:-}" ] && EXO_ENV="$EXO_ENV DSV41_SEG_MB=$DSV41_SEG_MB"      # DSV41_DONATION_PROBE=layers: report segments whose evaluation needed at least this many MB of transient
  # EXO_PROFILER_PREFILL_DUMP=1 (with EXO_PROFILER=spans): print the span breakdown of each turn's prefill at decode start instead of discarding it.
  [ -n "${EXO_PROFILER_PREFILL_DUMP:-}" ] && EXO_ENV="$EXO_ENV EXO_PROFILER_PREFILL_DUMP=$EXO_PROFILER_PREFILL_DUMP"
  # DSV41_NEXT18_CAPTURE*: the next18 real-tensor capture hook (R1 ship precondition
  # A2 / R2 hard gate). bench/next18_capture.py auto-installs its Indexer.__call__
  # wrapper only when DSV41_NEXT18_CAPTURE names an output path; the three vars are
  # the harness contract (path / row-counts to record / ring size). Forwarded here as
  # documented. The auto-install itself is wired by the env-gated import in the
  # dsv41 engine module (exo.worker.engines.mlx.dsv41.engine), which imports the
  # operator-staged 'next18_capture' module IFF the env names a path. With the env
  # unset that import never runs, so the production path is byte-for-byte unchanged.
  #
  # ONE-VAR OPERATION. If the hook module path is staged NEXT TO the capture output
  # (the documented R1 staging: copy bench/next18_capture.py to the same dir as the
  # npz), the launcher derives PYTHONPATH from DSV41_NEXT18_CAPTURE so a single
  # `DSV41_NEXT18_CAPTURE=... ./start_cluster.sh` is enough. An explicit
  # EXO_PYTHONPATH_DIAG (above) is respected and used when already set.
  if [ -n "${DSV41_NEXT18_CAPTURE:-}" ]; then
    EXO_ENV="$EXO_ENV DSV41_NEXT18_CAPTURE=$DSV41_NEXT18_CAPTURE"
    if [ -z "${EXO_PYTHONPATH_DIAG:-}" ]; then
      _next18_hook_dir="$(dirname "$DSV41_NEXT18_CAPTURE")"
      EXO_ENV="$EXO_ENV PYTHONPATH=$_next18_hook_dir"
    fi
  fi
  [ -n "${DSV41_NEXT18_CAPTURE_NS:-}" ] && EXO_ENV="$EXO_ENV DSV41_NEXT18_CAPTURE_NS=$DSV41_NEXT18_CAPTURE_NS"
  [ -n "${DSV41_NEXT18_CAPTURE_MAX:-}" ] && EXO_ENV="$EXO_ENV DSV41_NEXT18_CAPTURE_MAX=$DSV41_NEXT18_CAPTURE_MAX"
  [ -n "${DSV41_SPARSE_FENCE_MIN_ROWS:-}" ] && EXO_ENV="$EXO_ENV DSV41_SPARSE_FENCE_MIN_ROWS=$DSV41_SPARSE_FENCE_MIN_ROWS"
  # DSV41_MOE_ALLSUM_BF16: MoE-tail collective payload dtype (mlx_lm
  # deepseek_v41/moe.py, read at import; default 0 = fp32 exact). Halves the
  # 41.94MB/call tail payload; numerics-changing (per-rank partial rounds to
  # bf16 before the cross-rank sum) -> promotion gated on the live quality
  # battery. Forwarded so the A/B can flip it. Audited: no stale values.
  [ -n "${DSV41_MOE_ALLSUM_BF16:-}" ] && EXO_ENV="$EXO_ENV DSV41_MOE_ALLSUM_BF16=$DSV41_MOE_ALLSUM_BF16"
  # DSV41_SPARSE_QTILE/KTILE/FENCE/WDTYPE/PV32/BUDGET_MB: the tiled sparse-attn
  # knobs (mlx-lm deepseek_v41/sparse_attention.py, read at import). Forwarded
  # for the sdpa-depth A/B. Audited: no stale values anywhere in the repo/shell.
  [ -n "${DSV41_SPARSE_QTILE:-}" ] && EXO_ENV="$EXO_ENV DSV41_SPARSE_QTILE=$DSV41_SPARSE_QTILE"
  [ -n "${DSV41_SPARSE_KTILE:-}" ] && EXO_ENV="$EXO_ENV DSV41_SPARSE_KTILE=$DSV41_SPARSE_KTILE"
  [ -n "${DSV41_SPARSE_FENCE:-}" ] && EXO_ENV="$EXO_ENV DSV41_SPARSE_FENCE=$DSV41_SPARSE_FENCE"
  [ -n "${DSV41_SPARSE_WDTYPE:-}" ] && EXO_ENV="$EXO_ENV DSV41_SPARSE_WDTYPE=$DSV41_SPARSE_WDTYPE"
  [ -n "${DSV41_SPARSE_PV32:-}" ] && EXO_ENV="$EXO_ENV DSV41_SPARSE_PV32=$DSV41_SPARSE_PV32"
  [ -n "${DSV41_SPARSE_BUDGET_MB:-}" ] && EXO_ENV="$EXO_ENV DSV41_SPARSE_BUDGET_MB=$DSV41_SPARSE_BUDGET_MB"
  [ -n "${DSV41_SPARSE_IMPL:-}" ] && EXO_ENV="$EXO_ENV DSV41_SPARSE_IMPL=$DSV41_SPARSE_IMPL"
  [ -n "${DSV41_SPARSE_PREFILL_CHUNK:-}" ] && EXO_ENV="$EXO_ENV DSV41_SPARSE_PREFILL_CHUNK=$DSV41_SPARSE_PREFILL_CHUNK"
  [ -n "${DSV41_SPARSE_COLSPLIT:-}" ] && EXO_ENV="$EXO_ENV DSV41_SPARSE_COLSPLIT=$DSV41_SPARSE_COLSPLIT"
  [ -n "${DSV41_SPARSE_ASYNC_FENCE:-}" ] && EXO_ENV="$EXO_ENV DSV41_SPARSE_ASYNC_FENCE=$DSV41_SPARSE_ASYNC_FENCE"
  # Lagged strip evaluation (mlx-lm lagged_eval.py; default 0 = the old blocking mx.eval per strip): DSV41_LAG_COARSE / DSV41_LAG_CAND / DSV41_LAG_EXACT pipeline the indexer's coarse, consumer-coarse and
  # exact re-score loops, DSV41_SPARSE_LAG the sparse-attention query-tile fence (unset = legacy). Depth N keeps the next N strips queued while the host waits; N+1 strips' transients are alive. Bit-identical.
  [ -n "${DSV41_LAG_COARSE:-}" ] && EXO_ENV="$EXO_ENV DSV41_LAG_COARSE=$DSV41_LAG_COARSE"
  [ -n "${DSV41_LAG_CAND:-}" ] && EXO_ENV="$EXO_ENV DSV41_LAG_CAND=$DSV41_LAG_CAND"
  [ -n "${DSV41_LAG_EXACT:-}" ] && EXO_ENV="$EXO_ENV DSV41_LAG_EXACT=$DSV41_LAG_EXACT"
  [ -n "${DSV41_SPARSE_LAG:-}" ] && EXO_ENV="$EXO_ENV DSV41_SPARSE_LAG=$DSV41_SPARSE_LAG"
  # DSV41_HIER_COMPILE=1: the coarse indexer's per-strip score expression under mx.compile (relu*w fused into one elementwise kernel; BIT-IDENTICAL, -21% on the coarse pass; default off until the lane A/B).
  [ -n "${DSV41_HIER_COMPILE:-}" ] && EXO_ENV="$EXO_ENV DSV41_HIER_COMPILE=$DSV41_HIER_COMPILE"
  # DSV41_HIER_FUSED_COARSE=1 (default off, NOT bit-identical): the indexer SOURCE layers' full-width coarse pass through the fused Metal score kernel (75 vs 148 ms per 123K keys per rank); DSV41_HIER_FUSED_ROWS (64) = rows per launch.
  [ -n "${DSV41_HIER_FUSED_COARSE:-}" ] && EXO_ENV="$EXO_ENV DSV41_HIER_FUSED_COARSE=$DSV41_HIER_FUSED_COARSE"
  [ -n "${DSV41_HIER_FUSED_ROWS:-}" ] && EXO_ENV="$EXO_ENV DSV41_HIER_FUSED_ROWS=$DSV41_HIER_FUSED_ROWS"
  # DSV41_ENGRAM_CHAIN_PREFILL=1 (bit-identical; default off until the lane A/B): a PREFILL forward reads only the first engram table at its top and the next one right after the first is consumed. The all-at-once
  # shape makes layer 1 wait ~0.39 s for ~175K preads shared by both tables (layer profile: L01 attention half wall 479 ms, GPU 91 ms); the second table is not needed until layer 14.
  [ -n "${DSV41_ENGRAM_CHAIN_PREFILL:-}" ] && EXO_ENV="$EXO_ENV DSV41_ENGRAM_CHAIN_PREFILL=$DSV41_ENGRAM_CHAIN_PREFILL"
  # DSV41_DUMP_INDEXER_DIR=<dir on each Studio> (diagnostic, default off): the first deep source-layer indexer calls write their real q/k/w and the production selection to <dir>/src*.npz for offline
  # recall / kernel experiments (see mlx-lm indexer_hierarchical._maybe_dump); _MIN_ROWS / _MIN_KEYS / _MAX_CALLS bound which calls are captured.
  [ -n "${DSV41_DUMP_INDEXER_DIR:-}" ] && EXO_ENV="$EXO_ENV DSV41_DUMP_INDEXER_DIR=$DSV41_DUMP_INDEXER_DIR"
  [ -n "${DSV41_DUMP_INDEXER_MIN_ROWS:-}" ] && EXO_ENV="$EXO_ENV DSV41_DUMP_INDEXER_MIN_ROWS=$DSV41_DUMP_INDEXER_MIN_ROWS"
  [ -n "${DSV41_DUMP_INDEXER_MIN_KEYS:-}" ] && EXO_ENV="$EXO_ENV DSV41_DUMP_INDEXER_MIN_KEYS=$DSV41_DUMP_INDEXER_MIN_KEYS"
  [ -n "${DSV41_DUMP_INDEXER_MAX_CALLS:-}" ] && EXO_ENV="$EXO_ENV DSV41_DUMP_INDEXER_MAX_CALLS=$DSV41_DUMP_INDEXER_MAX_CALLS"
  # Engram table reads (mlx-lm exl3_build.LazyEngramTable): a deep prefill lookup waits ~0.4 s at layer 1 for ~88K small SSD preads. POOL_WORKERS / SLICES deepen the read queue, ADVISE_PREFILL=1 asks the kernel for
  # every row up front, PF_LOG=1 prints one "[ENGRAM-PF] ... wait_ms= age_ms= read_ms=" line per prefill lookup (all default off / unchanged).
  [ -n "${DSV41_ENGRAM_POOL_WORKERS:-}" ] && EXO_ENV="$EXO_ENV DSV41_ENGRAM_POOL_WORKERS=$DSV41_ENGRAM_POOL_WORKERS"
  [ -n "${DSV41_ENGRAM_SLICES:-}" ] && EXO_ENV="$EXO_ENV DSV41_ENGRAM_SLICES=$DSV41_ENGRAM_SLICES"
  [ -n "${DSV41_ENGRAM_ADVISE_PREFILL:-}" ] && EXO_ENV="$EXO_ENV DSV41_ENGRAM_ADVISE_PREFILL=$DSV41_ENGRAM_ADVISE_PREFILL"
  [ -n "${DSV41_ENGRAM_PF_LOG:-}" ] && EXO_ENV="$EXO_ENV DSV41_ENGRAM_PF_LOG=$DSV41_ENGRAM_PF_LOG"
  # DSV41_ENGRAM_NOCACHE=1: F_NOCACHE on the engram table fds (no 16 KB page-in per 2 KB row read, no page-cache pollution); default off.
  [ -n "${DSV41_ENGRAM_NOCACHE:-}" ] && EXO_ENV="$EXO_ENV DSV41_ENGRAM_NOCACHE=$DSV41_ENGRAM_NOCACHE"
  # DSV41_ENGRAM_CGATHER=1: the prefill engram row read runs each slice's pread loop in C (GIL released; built once into ~/.cache/dsv41 with the host's cc, Python loop on any failure). Default off.
  [ -n "${DSV41_ENGRAM_CGATHER:-}" ] && EXO_ENV="$EXO_ENV DSV41_ENGRAM_CGATHER=$DSV41_ENGRAM_CGATHER"
  # DSV41_ENGRAM_WKV_TP=1 (mlx-lm, default off): tensor-parallel split of the engram wkv projection ([4, 6144] x [6144, 25600] fp32, ~1.95 ms per call, run IN FULL on both ranks today): each rank keeps half of the output rows
  # (-315 MB per engram layer per rank) and the partial reductions + the output are all-summed. DSV41_ENGRAM_WKV_TP_GATHER=out|value picks the gather (value = one collective per engram layer instead of two). Both
  # variables MUST reach both ranks identically (they do: one EXO_ENV string): a rank that issues collectives its peer does not wedges JACCL.
  [ -n "${DSV41_ENGRAM_WKV_TP:-}" ] && EXO_ENV="$EXO_ENV DSV41_ENGRAM_WKV_TP=$DSV41_ENGRAM_WKV_TP"
  [ -n "${DSV41_ENGRAM_WKV_TP_GATHER:-}" ] && EXO_ENV="$EXO_ENV DSV41_ENGRAM_WKV_TP_GATHER=$DSV41_ENGRAM_WKV_TP_GATHER"
  # DSV41_AFFINE_FUSE=1 (mlx-lm, default OFF; DSV41_DENSE=affineN only): the affine dense projections' launch diet -- same-input members (wq_a + wkv + the compressor's wkv / wgate; wq_b + the indexer's wq_b; the shared
  # expert's w1 + w3) share ONE cast / quantized_matmul / cast, and the grouped wo_a is one batched quantized_matmul. Bit-identical on Metal (tests/test_dsv41_affine_fuse.py on a Studio); the runner prints
  # "[DSV41] affine dense fuse ... N projections folded" when it engaged.
  [ -n "${DSV41_AFFINE_FUSE:-}" ] && EXO_ENV="$EXO_ENV DSV41_AFFINE_FUSE=$DSV41_AFFINE_FUSE"
  # DSV41_RMS_SPLIT=1 (mlx-lm, default OFF): RMSNorm in 3 launches instead of 4 (cast + square compiled as one kernel, the same Sum, the tail casts again from x): bit-identical (tests/test_dsv41_rms_split.py on CPU and
  # on a Studio's Metal GPU), one kernel fewer on each of the 7 norms of a plain layer's dependent chain. Must reach BOTH ranks (one EXO_ENV string does).
  [ -n "${DSV41_RMS_SPLIT:-}" ] && EXO_ENV="$EXO_ENV DSV41_RMS_SPLIT=$DSV41_RMS_SPLIT"
  # DSV41_GATE_COMPILE=1 (mlx-lm, default OFF): the MoE router's divide -> softplus -> sqrt -> + bias -> negate (5 dependent launches before every top-k) as ONE compiled kernel; bit-identical
  # (tests/test_dsv41_gate_compile.py on CPU and on a Studio's Metal GPU). Both ranks get it through the one EXO_ENV string.
  [ -n "${DSV41_GATE_COMPILE:-}" ] && EXO_ENV="$EXO_ENV DSV41_GATE_COMPILE=$DSV41_GATE_COMPILE"
  # DSV41_ATTN_ALLSUM_SPLIT=P: a prefill attention output (>= DSV41_ATTN_ALLSUM_SPLIT_MIN_ROWS rows) is projected and all-summed in P row chunks so the CPU-stream collective of chunk i overlaps the GPU projection of chunk
  # i+1 (bit-identical, default off = 1). EXL3_MM_SEG=v19f is forwarded by the EXL3 block above.
  [ -n "${DSV41_ATTN_ALLSUM_SPLIT:-}" ] && EXO_ENV="$EXO_ENV DSV41_ATTN_ALLSUM_SPLIT=$DSV41_ATTN_ALLSUM_SPLIT"
  [ -n "${DSV41_ATTN_ALLSUM_SPLIT_MIN_ROWS:-}" ] && EXO_ENV="$EXO_ENV DSV41_ATTN_ALLSUM_SPLIT_MIN_ROWS=$DSV41_ATTN_ALLSUM_SPLIT_MIN_ROWS"
  # DSV41_MOE_ALLSUM_SPLIT=P: the prefill FFN tail (sharded shared expert add + all_sum) in P row chunks, the collective of chunk i overlapping the shared-expert GEMMs of chunk i+1 (bit-identical, default off).
  [ -n "${DSV41_MOE_ALLSUM_SPLIT:-}" ] && EXO_ENV="$EXO_ENV DSV41_MOE_ALLSUM_SPLIT=$DSV41_MOE_ALLSUM_SPLIT"
  [ -n "${DSV41_MOE_ALLSUM_SPLIT_MIN_ROWS:-}" ] && EXO_ENV="$EXO_ENV DSV41_MOE_ALLSUM_SPLIT_MIN_ROWS=$DSV41_MOE_ALLSUM_SPLIT_MIN_ROWS"
  # DSV41_PREFILL_ASYNC_COLLECTIVES=1: after DSV41_PREFILL_ASYNC_AFTER (6) deep (>= DSV41_PREFILL_ASYNC_MIN_ROWS = 512 rows) forwards, prefill forwards stop host-syncing every collective (the always-sync rule is for first-use JIT
  # skew vs the Metal watchdog); default off.
  [ -n "${DSV41_PREFILL_ASYNC_COLLECTIVES:-}" ] && EXO_ENV="$EXO_ENV DSV41_PREFILL_ASYNC_COLLECTIVES=$DSV41_PREFILL_ASYNC_COLLECTIVES"
  [ -n "${DSV41_PREFILL_ASYNC_AFTER:-}" ] && EXO_ENV="$EXO_ENV DSV41_PREFILL_ASYNC_AFTER=$DSV41_PREFILL_ASYNC_AFTER"
  [ -n "${DSV41_PREFILL_ASYNC_MIN_ROWS:-}" ] && EXO_ENV="$EXO_ENV DSV41_PREFILL_ASYNC_MIN_ROWS=$DSV41_PREFILL_ASYNC_MIN_ROWS"
  # DSV41_COMPILE_TRACE=1: wrap mx.compile (mlx_lm/compile_trace.py) and print the retrace cost of every prefill chunk on the [PREFILLMEM] line (diagnostic; a NEW row count retraces every shape-keyed compiled function).
  [ -n "${DSV41_COMPILE_TRACE:-}" ] && EXO_ENV="$EXO_ENV DSV41_COMPILE_TRACE=$DSV41_COMPILE_TRACE"
  # DSV41_TOPK_KERNEL=1: the indexer's wide top-k selections (top blocks, candidate blocks, exact stage) run in the radix-select kernel (mlx_lm topk_select.py) instead of argpartition + sort. Default off.
  [ -n "${DSV41_TOPK_KERNEL:-}" ] && EXO_ENV="$EXO_ENV DSV41_TOPK_KERNEL=$DSV41_TOPK_KERNEL"
  # DSV41_SPARSE_PREFILL_KERNEL=1: prefill sparse attention in two MMA kernels (mlx_lm sparse_prefill.py: gather into threadgroup memory, no [rows,640,512] gather tensor, no per-tile fences) instead of the tiled MLX path. Default off.
  [ -n "${DSV41_SPARSE_PREFILL_KERNEL:-}" ] && EXO_ENV="$EXO_ENV DSV41_SPARSE_PREFILL_KERNEL=$DSV41_SPARSE_PREFILL_KERNEL"
  # DSV41_SPARSE_PREFILL_MIN_ROWS=N (default 0 = unchanged): the prefill kernels run only for forwards of more than max(16, N) rows. A short prompt gains nothing from them but would follow a different greedy path
  # (the 18-token battery prompt pencil_history loops under the kernels, CLEAN on the tiled path); N=256 keeps every short forward bit-identical to the tiled path and every real delta prefill (>= ~1K rows) on the kernels.
  [ -n "${DSV41_SPARSE_PREFILL_MIN_ROWS:-}" ] && EXO_ENV="$EXO_ENV DSV41_SPARSE_PREFILL_MIN_ROWS=$DSV41_SPARSE_PREFILL_MIN_ROWS"
  # DSV41_MOE_COMBINE_KERNEL=1: the MoE tail's top-k combine (sum_k fp32(y_k) * w_k) in one kernel (mlx_lm moe_combine.py; bit-identical, 4.4x faster than the three-kernel chain). Default off.
  [ -n "${DSV41_MOE_COMBINE_KERNEL:-}" ] && EXO_ENV="$EXO_ENV DSV41_MOE_COMBINE_KERNEL=$DSV41_MOE_COMBINE_KERNEL"
  # DSV41_HIER_FUSED_BM=1: the fused coarse-score kernel also masks invisible keys and reduces each 8-key tile to its max in its epilogue (no [rows, nb] fp32 matrix; bit-identical block maxima). Needs DSV41_HIER_FUSED_COARSE=1. Default off.
  [ -n "${DSV41_HIER_FUSED_BM:-}" ] && EXO_ENV="$EXO_ENV DSV41_HIER_FUSED_BM=$DSV41_HIER_FUSED_BM"
  # Gathered exact kernels (mlx-lm indexer_exact_kernel.py, default off, validated on a Studio by depth/idx_exact_bench.py first): DSV41_HIER_EXACT_KERNEL=1 = the exact re-score of every index layer in one dispatch,
  # DSV41_HIER_CAND_KERNEL=1 = a consumer layer scores all of its 16,384 candidate columns exactly in one dispatch (the candidate source also publishes its block ids).
  [ -n "${DSV41_HIER_EXACT_KERNEL:-}" ] && EXO_ENV="$EXO_ENV DSV41_HIER_EXACT_KERNEL=$DSV41_HIER_EXACT_KERNEL"
  [ -n "${DSV41_HIER_CAND_KERNEL:-}" ] && EXO_ENV="$EXO_ENV DSV41_HIER_CAND_KERNEL=$DSV41_HIER_CAND_KERNEL"
  # DSV41_ASYNC_EVAL: mlx-lm's mx.async_eval pipelining in the v41 forward
  # (read at import; default 1). Forwarded for the prefill-bubble A/B.
  # Audited: no stale value.
  [ -n "${DSV41_ASYNC_EVAL:-}" ] && EXO_ENV="$EXO_ENV DSV41_ASYNC_EVAL=$DSV41_ASYNC_EVAL"
  # DSV41_DENSE: DSv4.1 dense re-quant format toggle exl3 | affine6 | affine5 |
  # affine8 (mlx_lm .../exl3_build.py, read at import); unset = exl3 default.
  # affineN re-encodes the dense groups (attn wq_b/wo_b, shared experts) as MLX
  # affine and TP-shards them exactly like exl3. DSV41_DENSE_TP=0 forces the
  # affine modes back to the replicated (unsharded) path so the A/B can measure
  # sharded vs replicated vs exl3.
  [ -n "${DSV41_DENSE:-}" ] && EXO_ENV="$EXO_ENV DSV41_DENSE=$DSV41_DENSE"
  [ -n "${DSV41_DENSE_TP:-}" ] && EXO_ENV="$EXO_ENV DSV41_DENSE_TP=$DSV41_DENSE_TP"
  # DSV41_DENSE_POLICY: per-tensor dense-quant override on top of DSV41_DENSE
  # (mlx_lm .../exl3_build.py, read at import). Either an inline
  # "selector=mode,..." spec or a path to a JSON file; selectors are globs on the
  # full tensor name, last match wins, unset = the DSV41_DENSE behavior. Only the
  # quant FORMAT changes, never the sharding (needs DSV41_DENSE_TP=1, the default).
  [ -n "${DSV41_DENSE_POLICY:-}" ] && EXO_ENV="$EXO_ENV DSV41_DENSE_POLICY=$DSV41_DENSE_POLICY"
  # DSv4.1 engine prefill transient controls (mlx-lm session.py reads both; the
  # launcher previously forwarded NEITHER, so any value set in the shell was
  # silently dropped -- the read-at-code/dead-in-deployment bug class). Budget
  # caps the indexer's per-layer score-row transient (bytes = step*offset*4 for
  # the fp32 row); fence_every sets the multi-row eval fence spacing (0 off).
  # Unset => code defaults (2048 MB / every 2 layers).
  [ -n "${EXO_PREFILL_TRANSIENT_BUDGET_MB:-}" ] && EXO_ENV="$EXO_ENV EXO_PREFILL_TRANSIENT_BUDGET_MB=$EXO_PREFILL_TRANSIENT_BUDGET_MB"
  [ -n "${EXO_PREFILL_FENCE_EVERY:-}" ] && EXO_ENV="$EXO_ENV EXO_PREFILL_FENCE_EVERY=$EXO_PREFILL_FENCE_EVERY"
  # DSv4.1 session checkpoint ladder (dsv41/session.py Conversation): periodic
  # checkpoints every SPACING rows during a delta prefill bound a follow-up's
  # re-feed when its prefix undershoots the newest checkpoint (a 1-row undershoot
  # formerly rewound to 0 and re-fed the whole context). MARGIN forces one rung
  # within that many rows of the delta end (the BPE-seam site); KEEP caps the
  # retained snapshots per conversation. Unset => code defaults (1024 / 512 / 32).
  [ -n "${EXO_DSV41_CHECKPOINT_SPACING_ROWS:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CHECKPOINT_SPACING_ROWS=$EXO_DSV41_CHECKPOINT_SPACING_ROWS"
  [ -n "${EXO_DSV41_CHECKPOINT_MARGIN_ROWS:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CHECKPOINT_MARGIN_ROWS=$EXO_DSV41_CHECKPOINT_MARGIN_ROWS"
  [ -n "${EXO_DSV41_CHECKPOINT_KEEP:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CHECKPOINT_KEEP=$EXO_DSV41_CHECKPOINT_KEEP"
  # Restart-survival next21 (G1 after-turn idle checkpoint / G3 park-on-shutdown).
  # CKPT=1 arms the core treatment; SHUTDOWN_PARK=1 arms the graceful-shutdown
  # fast path (both default OFF in code). The rest size their windows; unset =>
  # code defaults (MIN_DELTA 2048 / IDLE_S 20 / DRAIN_S 10 / PARK_S ~ GRACE-drain).
  # Forwarded here so a value set in the shell is not silently dropped by the
  # allow-list (the read-at-code/dead-in-deployment bug class).
  [ -n "${EXO_DSV41_CKPT:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CKPT=$EXO_DSV41_CKPT"
  [ -n "${EXO_DSV41_CKPT_MIN_DELTA:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CKPT_MIN_DELTA=$EXO_DSV41_CKPT_MIN_DELTA"
  [ -n "${EXO_DSV41_CKPT_IDLE_S:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CKPT_IDLE_S=$EXO_DSV41_CKPT_IDLE_S"
  [ -n "${EXO_DSV41_CKPT_TICK_S:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CKPT_TICK_S=$EXO_DSV41_CKPT_TICK_S"
  [ -n "${EXO_DSV41_CKPT_RETRY_S:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_CKPT_RETRY_S=$EXO_DSV41_CKPT_RETRY_S"
  [ -n "${EXO_DSV41_SHUTDOWN_PARK:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_SHUTDOWN_PARK=$EXO_DSV41_SHUTDOWN_PARK"
  # park-on-delete (§G3 2026-12-21): the worker waits this long for a Shutdown task to complete (runner parks first)
  [ -n "${EXO_SHUTDOWN_TASK_TIMEOUT_SECONDS:-}" ] && EXO_ENV="$EXO_ENV EXO_SHUTDOWN_TASK_TIMEOUT_SECONDS=$EXO_SHUTDOWN_TASK_TIMEOUT_SECONDS"
  [ -n "${EXO_DSV41_SHUTDOWN_DRAIN_S:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_SHUTDOWN_DRAIN_S=$EXO_DSV41_SHUTDOWN_DRAIN_S"
  [ -n "${EXO_DSV41_SHUTDOWN_PARK_S:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_SHUTDOWN_PARK_S=$EXO_DSV41_SHUTDOWN_PARK_S"
  # EXO_DSV41_PARK_ALLOW_STALE=1: restore a parked session even though the build fingerprint differs (the KV-affecting sources changed). ONLY for A/B runs whose change is KV-neutral
  # (an env-gated speed change that leaves the cache bytes alone): it lets a 370K session survive a restart instead of costing a 25-minute re-prefill.
  [ -n "${EXO_DSV41_PARK_ALLOW_STALE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_PARK_ALLOW_STALE=$EXO_DSV41_PARK_ALLOW_STALE"
  [ -n "${EXO_DSV41_SHUTDOWN_EXIT_MARGIN_S:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_SHUTDOWN_EXIT_MARGIN_S=$EXO_DSV41_SHUTDOWN_EXIT_MARGIN_S"
  # next27-ringfix GATE knobs. BOTH default OFF: with neither set, a launch is
  # byte-identical to next26. They are forwarded so the deploy gate procedures
  # are EXECUTABLE on the deployed tip -- the runner env is an allow-list, so a
  # var not added here never reaches the runner (the read-at-code /
  # dead-in-deployment bug class this launcher repeatedly warns about).
  #   EXO_DSV41_SPECULATIVE   -- the DSv4.1 engine's OWN spec master switch
  #       (builder._SPEC_ENV). The generic EXO_SPECULATIVE above is IGNORED by
  #       this engine; setting EXO_SPECULATIVE=0 alone does NOT make DSv4.1
  #       greedy. =0 skips the DSpark draft head and serves plain greedy decode
  #       (the Gate-2 spec-OFF arm). Read at engine build, so it needs a
  #       relaunch to change.
  #   EXO_DSV41_SPEC_ROLLBACK_HASH / _TURN -- arm the mlx-lm TP=2 rank-
  #       consistency hash on the rollback path (Gate 1).
  [ -n "${EXO_DSV41_SPECULATIVE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_SPECULATIVE=$EXO_DSV41_SPECULATIVE"
  [ -n "${EXO_DSV41_SPEC_ROLLBACK_HASH:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_SPEC_ROLLBACK_HASH=$EXO_DSV41_SPEC_ROLLBACK_HASH"
  [ -n "${EXO_DSV41_SPEC_ROLLBACK_TURN:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_SPEC_ROLLBACK_TURN=$EXO_DSV41_SPEC_ROLLBACK_TURN"
  # MLX SDPA 2-pass blocks-heuristic override (Phase 2 exp 2 sweep).
  [ -n "$MLX_SDPA_BLOCKS" ] && EXO_ENV="$EXO_ENV MLX_SDPA_BLOCKS=$MLX_SDPA_BLOCKS"
  # mlx-lm B>1/L>1 SDPA row-split kill switch (c=2 deep-degen A/B).
  [ -n "${MLX_LM_SDPA_ROWSPLIT:-}" ] && EXO_ENV="$EXO_ENV MLX_LM_SDPA_ROWSPLIT=$MLX_LM_SDPA_ROWSPLIT"
  # JACCL per-call trace (Phase 0 c=2 corruption diagnostic). When set
  # to 1, every collective entry writes one line to
  # /tmp/jaccl_trace_rank_${MLX_RANK}.log on each runner host. Use
  # for finding the first cross-rank divergence in the call sequence;
  # don't leave on permanently (fflush per call slows decode).
  [ -n "${JACCL_TRACE_CALLS:-}" ] && EXO_ENV="$EXO_ENV JACCL_TRACE_CALLS=$JACCL_TRACE_CALLS"
  # Skip the cross-rank ack_sync_pre round-trip when the prior
  # collective on the same MeshGroup was its own ack_sync_post. At
  # gamma=2 100K decode this saves ~8 ms/forward (172 all_reduces ×
  # 50 us per skipped pre). Off by default; set to 1 to enable.
  # Implementation: mlx commit 0b8aca69 (mesh_impl.h fastskip).
  [ -n "${EXO_JACCL_ACK_PRE_FASTSKIP:-}" ] && EXO_ENV="$EXO_ENV EXO_JACCL_ACK_PRE_FASTSKIP=$EXO_JACCL_ACK_PRE_FASTSKIP"
  # Per-call output-hash diagnostic; orthogonal to JACCL_TRACE_CALLS
  # gating but uses the same trace file. Identifies transport
  # non-bit-exactness as a divergent hash at a specific call_id.
  [ -n "${JACCL_TRACE_HASH:-}" ] && EXO_ENV="$EXO_ENV JACCL_TRACE_HASH=$JACCL_TRACE_HASH"
  # Per-call real steady_clock transport-duration diagnostic (2026-08-21);
  # orthogonal to JACCL_TRACE_CALLS gating but uses the same trace file,
  # same as JACCL_TRACE_HASH above. Appends transport_us=<float> to each
  # collective's trace line, timed tightly around the actual ring-reduce
  # transport call (mesh.cpp MeshGroup::all_sum). Built to decompose the
  # moe.all_sum 34x software-overhead gap (see
  # docs/offline-collective-microbenchmark-2026-08-21.md) into real
  # jaccl-internal transport time vs overhead outside this call.
  [ -n "${JACCL_TRACE_TIMING:-}" ] && EXO_ENV="$EXO_ENV JACCL_TRACE_TIMING=$JACCL_TRACE_TIMING"
  # Per-stage RDMA progress logging (mesh_impl all_reduce +
  # drain_acks). Writes [jaccl-prog] lines to ~/exo.log stderr.
  # Localizes a wedge to a specific RDMA stage: ENTER /
  # PREFILL_DONE / POLL / CQE / DATA_DONE / ack POSTED / ack
  # DRAINED / DONE.
  [ -n "${JACCL_TRACE_PROGRESS:-}" ] && EXO_ENV="$EXO_ENV JACCL_TRACE_PROGRESS=$JACCL_TRACE_PROGRESS"
  # MLX_JACCL_ACK_SYNC_PRE: gate the ce5c64fd pre-lambda ack barrier.
  # Default OFF. Set to 1 to enable the start-of-lambda cross-rank
  # ACK round-trip (one extra ACK_SEND/RECV pair on the dedicated
  # ACK QP per collective). Intended to close the inter-lambda race
  # where peer SEND beats our recv-post on the data QP and UC
  # silently drops. Requires the bootstrap barrier in MeshGroup
  # ctors (mlx commit 3882458d on try/ack-qp-isolated). Off-by-
  # default preserves the post-Plan-A baseline; bench-time opt-in
  # via this env. See mlx/mlx/distributed/jaccl/mesh_impl.h
  # jaccl_ack_sync_pre_enabled() and the long doc block at the top.
  # Default flipped ON 2026-07-04: measured to keep c>=2 wedge failures
  # CLEANER — ACK_SYNC_PRE=1 self-heals with 0 IOConnectUnmapMemory GPU
  # faults; =0 saw the peer GPU-fault and the re-place stick in
  # RunnerConnecting. Pairs with the StallWatch UC-drop recovery
  # (mlx a5be4403). Set =0 to A/B the old off-by-default behavior.
  : "${MLX_JACCL_ACK_SYNC_PRE:=1}"
  [ -n "${MLX_JACCL_ACK_SYNC_PRE:-}" ] && EXO_ENV="$EXO_ENV MLX_JACCL_ACK_SYNC_PRE=$MLX_JACCL_ACK_SYNC_PRE"
  # MLX_JACCL_ACK_RETRANSMIT_US: how long a send waits before
  # retransmitting a frame the peer hasn't acknowledged. jaccl's own
  # default is 500000 (500ms), chosen as "far above a healthy sub-ms ACK,
  # so it only fires on genuine loss" -- see jaccl_ack_retransmit_us() in
  # mlx/mlx/distributed/jaccl/lib/jaccl/mesh_impl.h.
  #
  # 2026-08-15 (design doc Section 51): that assumption does not hold on
  # this cluster's PP decode hot path, where the timer is NOT a rare
  # backstop but a per-token tax. Measured over one 100K-context run:
  #   barrier latency <100ms : 29101   (healthy path is 71-122 MICROseconds)
  #   barrier latency  >1s   :  1403   (4.5% of barriers)
  # Each slow one is the same shape on both ranks -- rank0 posts its send
  # in ~45us, immediately sees peer_got_count=0/1, waits the FULL 500ms
  # quiet timer, retransmits (to_resend_count=1), and the retransmit
  # succeeds. That is ~1403 x 0.5s = ~700s of pure stall in a single run,
  # and it dominated decode throughput (0.48 tok/s at 100K vs 18.01 tok/s
  # at 300K on the identical config -- a 37x spread explained entirely by
  # how many of these stalls a run happened to hit).
  #
  # The underlying loss is NOT wire loss (en3 shows Ierrs 0 / Oerrs 0 /
  # Coll 0, link healthy 8X @ 10Gbps) -- it is a software race: every
  # retransmit is num_chunks=1 (bulk 2049-chunk transfers lose nothing),
  # and rank0 loses 3.7x more than rank1, i.e. the side that races ahead
  # of its peer's recv-post. mesh_impl.h's own ack_sync_pre comment names
  # this exact failure ("peer SEND lands at our empty data-QP recv FIFO
  # and UC silently drops") but that mitigation is wired into COLLECTIVE
  # lambdas, not the p2p send()/recv() path PP decode uses.
  #
  # Lowering this does not remove the race -- it collapses the cost of
  # each occurrence from 500ms to a few ms. The proper root-cause fix
  # (extending the ack_sync_pre pattern to the p2p path) is tracked
  # separately. Retransmits are cheap and idempotent here (single-chunk
  # control frames on a dedicated QP), so a short timer mainly trades a
  # few redundant sends for a large latency win. Set to 500000 to restore
  # jaccl's historical default.
  # EXPERIMENT RESULT (2026-08-15): 10000 (10ms) was tried and REVERTED --
  # it BREAKS generation outright. At 10ms the timer fires below the real
  # round-trip for these transfers, so we retransmit frames that were merely
  # IN FLIGHT, not lost. The duplicates then arrive after the receiver has
  # advanced and are discarded as stale: 184 "recv() discarded stale
  # message" events (baseline: ZERO), with the signature
  # received_seq=410 expected_seq=411 -- off-by-one duplicates from the
  # previous call. Net effect was 0 completion tokens and needle=NO at BOTH
  # 100K and 300K, i.e. no output at all, versus a working baseline.
  # Left at jaccl's default; any retune must stay above the real RTT and be
  # re-validated with the needle check, not just with a throughput number.
  : "${MLX_JACCL_ACK_RETRANSMIT_US:=500000}"
  [ -n "${MLX_JACCL_ACK_RETRANSMIT_US:-}" ] && EXO_ENV="$EXO_ENV MLX_JACCL_ACK_RETRANSMIT_US=$MLX_JACCL_ACK_RETRANSMIT_US"
  # MLX_JACCL_RECONNECT_FRESH: in-process device-context rebuild — the warmup
  # QP-flake fix (mlx e399ecfb); ~0.15s vs a 90s re-place. Validated prod default.
  : "${MLX_JACCL_RECONNECT_FRESH:=1}"
  [ -n "${MLX_JACCL_RECONNECT_FRESH:-}" ] && EXO_ENV="$EXO_ENV MLX_JACCL_RECONNECT_FRESH=$MLX_JACCL_RECONNECT_FRESH"
  # MLX_JACCL_RELIABLE_OPTIMISTIC: v2 small-collective path (no TCP barrier),
  # +29% decode @4K (mlx 57ffb39a). PP placements must keep this OFF —
  # PipelineLastLayer send/recv/all_gather ride the model group.
  : "${MLX_JACCL_RELIABLE_OPTIMISTIC:=1}"
  [ -n "${MLX_JACCL_RELIABLE_OPTIMISTIC:-}" ] && EXO_ENV="$EXO_ENV MLX_JACCL_RELIABLE_OPTIMISTIC=$MLX_JACCL_RELIABLE_OPTIMISTIC"
  # Pool-write donation threshold (session-4 pool fixes) — validated prod value.
  : "${EXO_DSV4_POOL_DEFER_COPY_MAX_BYTES:=8388608}"
  [ -n "${EXO_DSV4_POOL_DEFER_COPY_MAX_BYTES:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_POOL_DEFER_COPY_MAX_BYTES=$EXO_DSV4_POOL_DEFER_COPY_MAX_BYTES"
  # EXO_DSV4_POOL_GROW_STEP: BatchPoolingCache growth chunking. DEFAULT FLIPPED
  # to 256 in mlx-lm on 2026-08-23 after the live A/B confirmed +3.46% tok/s
  # @100K and +9.79% @352.6K -- see docs/p3-followup-poolgrow-ab-2026-08-23.md
  # Part III. Set EXO_DSV4_POOL_GROW_STEP=1 for the bit-identical legacy
  # exact-fit growth (the A/B's arm A) -- that is the escape hatch and the
  # reference arm for the byte-identity gates.
  # EXO_DSV4_POOL_GROW_MIN (default 512 in mlx-lm) and
  # EXO_DSV4_POOL_GROW_MAX_RATIO (default 4) are the neutrality gates: never
  # pad below index_topk valid columns, and never pad a ratio-128 pool
  # (CompressedAttention has no top-k, so it would attend the pads).
  # Deliberately NO ``: "${VAR:=default}"`` lines here -- the mlx-lm module
  # constants carry the defaults, so an unset var leaves the production
  # launch command line unchanged and opt-in forwarding stays exact.
  [ -n "${EXO_DSV4_POOL_GROW_STEP:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_POOL_GROW_STEP=$EXO_DSV4_POOL_GROW_STEP"
  [ -n "${EXO_DSV4_POOL_GROW_MIN:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_POOL_GROW_MIN=$EXO_DSV4_POOL_GROW_MIN"
  [ -n "${EXO_DSV4_POOL_GROW_MAX_RATIO:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_POOL_GROW_MAX_RATIO=$EXO_DSV4_POOL_GROW_MAX_RATIO"
  # EXO_DSV4_HC_EXPAND_KERNEL: fused Metal kernel for HyperConnection expand
  # (layer.attn_residual / ffn_residual). Env-gated in mlx-lm/mlx_lm/models/
  # hyper_connection.py; the kernel path itself is bit-identical to the op
  # path when the kernel is disabled (verified max_abs=0.0 vs the pre-kernel
  # code path when EXO_DSV4_HC_EXPAND_KERNEL is unset). DEFAULT FLIPPED TO
  # 1 on 2026-08-24 after the live A/B measured +3.87% prefill @70.6K real
  # tokens (arm A mean 359.89 tok/s, arm B mean 373.80 tok/s, 2 runs each,
  # needle FALCON-MERCURY-7749 recovered exact on all 4 probes) -- see
  # docs/hc-expand-kernel-ab-2026-08-24.md. Set EXO_DSV4_HC_EXPAND_KERNEL=0
  # to revert to the pre-kernel op path (bit-identical, no perf gain).
  : "${EXO_DSV4_HC_EXPAND_KERNEL:=1}"
  [ -n "${EXO_DSV4_HC_EXPAND_KERNEL:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_HC_EXPAND_KERNEL=$EXO_DSV4_HC_EXPAND_KERNEL"
  # EXO_DSV4_HC_COLLAPSE_KERNEL: fused Metal precursor kernel for the
  # HyperConnection collapse (layer.attn_hc / layer.ffn_hc), env-gated in
  # mlx-lm/mlx_lm/models/hyper_connection.py. Default OFF is bit-identical to
  # the classic astype+rms_norm+matmul precursor path (the gate is read once
  # at import, so unset => the kernel is never even compiled). DEFAULT
  # FLIPPED TO ON on 2026-08-25 after the live 2x2 A/B passed all
  # pre-registered framings (+1.89% mean prefill @ ~70.5K real tokens).
  # Set EXO_DSV4_HC_COLLAPSE_KERNEL=0 to revert to the classic
  # astype+rms_norm+matmul precursor path; see
  # docs/hc-collapse-kernel-ab-2026-08-25.md.
  : "${EXO_DSV4_HC_COLLAPSE_KERNEL:=1}"
  [ -n "${EXO_DSV4_HC_COLLAPSE_KERNEL:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_HC_COLLAPSE_KERNEL=$EXO_DSV4_HC_COLLAPSE_KERNEL"
  # Stall sampler: cheap reboot-durable stack dumps when step() stops returning.
  : "${EXO_STALL_SAMPLER_SECONDS:=10}"
  [ -n "${EXO_STALL_SAMPLER_SECONDS:-}" ] && EXO_ENV="$EXO_ENV EXO_STALL_SAMPLER_SECONDS=$EXO_STALL_SAMPLER_SECONDS"
  # PP-spec finish-decision diagnostic (2026-07-19, default off): logs
  # [PP_SPEC_FINISH] lines (per-rank call_n + is_eos decision +
  # runner status transitions) to investigate the stream-never-closed
  # hang. Distinct from EXO_TRACING_ENABLED's much noisier per-cycle
  # wire-protocol trace in pp_speculation.py. Set =1 only when actively
  # chasing that bug -- see references/pp-chained-mtp-draft-and-dspark.md.
  [ -n "${EXO_PP_SPEC_FINISH_LOG:-}" ] && EXO_ENV="$EXO_ENV EXO_PP_SPEC_FINISH_LOG=$EXO_PP_SPEC_FINISH_LOG"
  # MLX_JACCL_CONFIRMED_BARRIER: reliable ack barrier over the TCP coordinator
  # instead of the UC ack exchange (which wedges on a lost completion).
  # Deterministic recv-side wedge PREVENTION for c>=2. Default off (adds a
  # coordinator round-trip per ack barrier); set =1 for c>=2 correctness.
  [ -n "${MLX_JACCL_CONFIRMED_BARRIER:-}" ] && EXO_ENV="$EXO_ENV MLX_JACCL_CONFIRMED_BARRIER=$MLX_JACCL_CONFIRMED_BARRIER"
  # Split gates to isolate pre vs post confirmed barrier (pre is entangled with
  # RDMA data-recv ordering; post runs after data drains).
  [ -n "${MLX_JACCL_CONFIRMED_BARRIER_PRE:-}" ] && EXO_ENV="$EXO_ENV MLX_JACCL_CONFIRMED_BARRIER_PRE=$MLX_JACCL_CONFIRMED_BARRIER_PRE"
  [ -n "${MLX_JACCL_CONFIRMED_BARRIER_POST:-}" ] && EXO_ENV="$EXO_ENV MLX_JACCL_CONFIRMED_BARRIER_POST=$MLX_JACCL_CONFIRMED_BARRIER_POST"
  # MLX_JACCL_SHARDING_MODE: tells jaccl's C++ MeshGroup ctor which sharding
  # mode this runner is in, so it allocates only the QPs that mode actually
  # uses. The Thunderbolt RDMA HCA reports max_qp=3 (verified via
  # `ibv_devinfo -v` on both nodes); the ctor otherwise builds FOUR dedicated
  # QP types per peer (data + ack + pool + p2p_retry) and the 4th
  # ibv_create_qp always fails EBUSY, which _init_jaccl_with_backoff then
  # retries forever (that backoff was written for transient leaked-QP EBUSY,
  # not this structural cause) -- runners hang in PREPARING. PP drops the
  # pool QP, TP drops the p2p_retry QP; each lands at exactly 3.
  # Mirrors DSV4_SHARDING so there is a single source of truth for the mode.
  EXO_ENV="$EXO_ENV MLX_JACCL_SHARDING_MODE=${DSV4_SHARDING:-Tensor}"
  # MLX_JACCL_RELIABLE_DATA: reliable ARQ all_reduce data path (2-rank) — chunks
  # carry a seq header, receiver assembles + dedups + defers the reduce, and a
  # coordinator bitmask barrier retransmits missing chunks. Eliminates the
  # data-phase all_reduce STALLED wedge. Gated (perf cost + core-path change).
  : "${MLX_JACCL_RELIABLE_DATA:=1}" # validated prod default (task #23/24 wedge fix)
  [ -n "${MLX_JACCL_RELIABLE_DATA:-}" ] && EXO_ENV="$EXO_ENV MLX_JACCL_RELIABLE_DATA=$MLX_JACCL_RELIABLE_DATA"
  # MLX_JACCL_RELIABLE_MAX_SZ: cap reliable chunk size class (0=4KB..7=512KB).
  # Larger => fewer chunks => faster, but must still reliably COMPLETE on
  # librdma (large UC sends >=64KB/sz>=4 stick). Bisect for the sweet spot.
  : "${MLX_JACCL_RELIABLE_MAX_SZ:=2}" # 16KB — MUST stay <=2 (>=sz4 UC sends stick)
  [ -n "${MLX_JACCL_RELIABLE_MAX_SZ:-}" ] && EXO_ENV="$EXO_ENV MLX_JACCL_RELIABLE_MAX_SZ=$MLX_JACCL_RELIABLE_MAX_SZ"
  # MLX_JACCL_RELIABLE_IDLE_US: sleep per idle drain poll (anti-CPU-spin).
  # DEFAULT 0 since 2026-10-03: the 15 us sleep overshoots on macOS and capped
  # all_sum at ~2.0 GB/s (W13). Served A/B (W14, 63/63 outputs byte-identical,
  # 0 timeouts, p99/median 1.06 both arms): 16K TTFT 63.8 -> 58.8 s (-7.85%),
  # decode +2.87%, runner busy-polls ~+4 pts of one core (hosts have ~10 idle
  # P-cores). Set MLX_JACCL_RELIABLE_IDLE_US=15 to restore the old behaviour.
  : "${MLX_JACCL_RELIABLE_IDLE_US:=0}"
  [ -n "${MLX_JACCL_RELIABLE_IDLE_US:-}" ] && EXO_ENV="$EXO_ENV MLX_JACCL_RELIABLE_IDLE_US=$MLX_JACCL_RELIABLE_IDLE_US"
  # MLX_EVENT_WAIT_*: interruptible GPU-event wait (mlx event.cpp). Event::wait
  # now POLLS MTL::SharedEvent::signaledValue() in userspace instead of Apple's
  # waitUntilSignaledValue (which traps into an UNINTERRUPTIBLE kernel GPU-wait
  # that ignores its timeout when a c>=2 collective is wedged). Polling lets a
  # wedged PEER self-abort (surface a captured stream exception, or hit the
  # total timeout) and reach group.reconnect() for in-place transport recovery
  # instead of hanging until the _check_hang SIGKILL. TIMEOUT_MS default 20000
  # (< the 45s watchdog and >> any healthy/warmup wait; keeps the primary's
  # StallWatch->reconnect->coordinator-barrier wait for the peer well under the
  # watchdog). POLL_US = sleep granularity (default 50), SPIN = spins before
  # sleeping (default 2000). POLL_US=0 restores the legacy blocking wait.
  : "${MLX_EVENT_WAIT_TIMEOUT_MS:=20000}"
  # PP mode: the first decode step's p2p recv_like in PipelineLastLayer
  # blocks waiting for rank 1 to finish draining the prefill pipeline +
  # its decode forward. At high context (500K) this takes >20s (rank 1's
  # last attention microbatches over the full KV cache). The coord
  # collective fix (EXO_PP_NO_COORD_COLLECTIVE) removes the mx_any
  # rendezvous, but the p2p handoff itself is an UNAVOIDABLE rendezvous —
  # rank 0 can't proceed until rank 1 sends. Raise the event timeout to
  # 120s for PP so the legitimate pipeline-drain skew doesn't self-abort.
  if [ "${DSV4_SHARDING:-Tensor}" = "Pipeline" ]; then
    MLX_EVENT_WAIT_TIMEOUT_MS=1800000
  fi
  [ -n "${MLX_EVENT_WAIT_TIMEOUT_MS:-}" ] && EXO_ENV="$EXO_ENV MLX_EVENT_WAIT_TIMEOUT_MS=$MLX_EVENT_WAIT_TIMEOUT_MS"
  # PP mode: disable coord collectives (mx_any / agree_on_*) by default. Under
  # MlxRing (TCP backend), group.split() throws, so coord collectives would
  # share the full PP group's TCP socket with the p2p send/recv. The mx_any
  # gate is an unnecessary rendezvous for single-request PP (both ranks
  # serve the same request; the p2p handoff already synchronizes them).
  # Removing it eliminates one ~20s skew point; the 120s timeout above
  # covers the remaining one (p2p recv).
  #
  # OVERRIDABLE 2026-07-31 (was unconditionally forced to 1): confirmed via
  # direct source read that jaccl's group.split() is fully implemented
  # (mlx/mlx/distributed/jaccl/lib/jaccl/mesh.cpp MeshGroup::split(), real
  # QP allocation -- NOT a stub) -- only MlxRing's split() throws, contrary
  # to what this comment originally implied about jaccl too. The cluster's
  # DEFAULT transport (DSV4_INSTANCE_META unset -> MlxJaccl, see line 2297)
  # is real RDMA, not the TCP fallback this gating was reasoned about for.
  # Also confirmed the historical jaccl+PP p2p stall ("[jaccl] recv
  # STALLED... UC completion lost") that would have made testing this
  # dangerous was root-caused (UC send-before-recv-posted race) and fixed
  # in mlx commit c168e2f4b, already deployed. Prerequisite work for
  # supporting EXO_MAX_CONCURRENT_REQUESTS>1 under PP needs agree_on_tasks/
  # agree_on_cancellations to actually run across ranks -- testing that
  # requires the ability to turn this gate back on. Set
  # EXO_PP_NO_COORD_COLLECTIVE=0 explicitly to test; unset/anything else
  # keeps the safe default (1) for Pipeline mode.
  if [ "${DSV4_SHARDING:-Tensor}" = "Pipeline" ]; then
    : "${EXO_PP_NO_COORD_COLLECTIVE:=1}"
    EXO_ENV="$EXO_ENV EXO_PP_NO_COORD_COLLECTIVE=$EXO_PP_NO_COORD_COLLECTIVE"
  fi
  # Batched-PP sharding design, Phase 0.5 (docs/hybrid-pp-prefill-tp-
  # decode-design-2026-08-04.md): opt-in metadata-framed PP transport
  # (pp_metaframe.py), swapping today's ambient-mutable-state
  # PipelineFirstLayer/PipelineLastLayer for MetaFramedPipelineFirstLayer/
  # MetaFramedPipelineLastLayer. Validated LOCALLY (simulated 2-rank,
  # exact parity, 9/9 tests) but NOT YET A/B'd on the real cluster --
  # this launcher line exists so that A/B can happen, not because the
  # flag is production-ready. Default OFF (unset/0 keeps today's
  # trusted transport). MUST be set IDENTICALLY on both nodes --
  # pp_metaframe.py's handshake_metaframe_protocol() fails loudly at
  # warmup (not a silent hang) if the two ranks disagree, but that
  # loud failure still means the launch failed, so get it right here.
  # Does NOT change EXO_MAX_CONCURRENT_REQUESTS=1 below -- PP is
  # single-request-only regardless of which transport is active.
  if [ "${DSV4_SHARDING:-Tensor}" = "Pipeline" ]; then
    : "${EXO_PP_METAFRAME:=0}"
    EXO_ENV="$EXO_ENV EXO_PP_METAFRAME=$EXO_PP_METAFRAME"
  fi
  # Phase 1 batched-decode (design doc, Section 9): opt-in scheduler
  # (pp_batched_decode_glue.py/pp_batched_decode_runtime.py) with its
  # own real, per-request slot-based state (BatchedCacheRouter,
  # SchedulerCore) -- a STRUCTURALLY DIFFERENT design from the
  # singular-instance-attribute hazard the concurrency gate directly
  # below exists to prevent (see that gate's own comment). Verified
  # this session via a real 2-OS-process test exercising exactly the
  # N=2-concurrent-request scenario the gate below exists to block
  # for the OTHER PP paths (test_pp_batched_decode_glue_subprocess.py:
  # admit request A, admit request B mid-stream while A is already
  # decoding, decode both together, evict A via a real wire round-
  # trip, continue B solo -- matching two independent serial golden
  # references exactly). Requires EXO_PP_METAFRAME=1 as a prerequisite
  # (the batched layers are built on top of the metaframe transport,
  # not a replacement for it -- see utils_mlx.py's own EXO_PP_
  # BATCHED_DECODE branch, which only installs the batched layers
  # when EXO_PP_METAFRAME=1 is also set). Default OFF -- this
  # launcher line exists so a real cluster A/B CAN happen, not
  # because the path is production-ready; requires the user's own
  # separate explicit go-ahead per standing rule before actually
  # setting it to 1 for a live run.
  if [ "${DSV4_SHARDING:-Tensor}" = "Pipeline" ]; then
    : "${EXO_PP_BATCHED_DECODE:=0}"
    EXO_ENV="$EXO_ENV EXO_PP_BATCHED_DECODE=$EXO_PP_BATCHED_DECODE"
  fi
  # Per-token decode phase attribution (Section 59/60). Diagnostic
  # only, default off. Must be threaded explicitly: the runner
  # environment is an ALLOWLIST, so a var that is merely exported in
  # the launching shell silently never reaches the runner process --
  # which is exactly how the first attempt to use this tracer produced
  # a clean deploy with no trace output at all.
  [ -n "${EXO_DECODE_PHASE_TRACE:-}" ] && EXO_ENV="$EXO_ENV EXO_DECODE_PHASE_TRACE=$EXO_DECODE_PHASE_TRACE"
  # CORRECTNESS, not a perf tradeoff (2026-07-19, root-caused the
  # 2026-07-18 stream-never-closed hang): PP mode's speculative decode
  # path (pp_dspark_decode_loop and friends) stores its per-request
  # generator/uid state in SINGULAR instance attributes on
  # ExoBatchGenerator (self._pp_spec_gen, self._pp_spec_uid) with no
  # per-task keying whatsoever. A second concurrent request silently
  # OVERWRITES the first's in-flight generator reference -- the first
  # request's task is orphaned forever (runner wedges at RunnerRunning
  # permanently) and the second request's own output is corrupted
  # (confirmed live: it inherited stale KV/pipeline state from the
  # first request's already-advanced forward pass). EXO_PP_NO_COORD_
  # COLLECTIVE=1 above has documented "PP is single-request-only" as a
  # constraint for a long time, but nothing in the runner's dispatch
  # path actually ENFORCED it -- EXO_MAX_CONCURRENT_REQUESTS defaults
  # to 8 (shared/constants.py) and was never overridden here. Force it
  # to 1 for Pipeline mode specifically; do NOT let a higher
  # user-supplied value survive for this mode, since this is a data-
  # corruption bug, not a throughput knob. Loud log line since this
  # silently overrides whatever the caller passed in.
  #
  # EXCEPTION (2026-08-05, design doc Section 9): when
  # EXO_PP_BATCHED_DECODE=1 is genuinely active, relax the cap to 2 --
  # the batched-decode scheduler is the one PP path with real,
  # verified N=2-safe per-request state (see the comment above this
  # gate). Every OTHER Pipeline-mode path (PP-spec, plain serial PP)
  # still gets the original cap=1 enforcement below, completely
  # unchanged -- this exception applies ONLY when the batched-decode
  # flag is explicitly on, never as a default relaxation for Pipeline
  # mode generally.
  if [ "${DSV4_SHARDING:-Tensor}" = "Pipeline" ]; then
    if [ "${EXO_PP_BATCHED_DECODE:-0}" = "1" ]; then
      if [ -n "${EXO_MAX_CONCURRENT_REQUESTS:-}" ] && [ "${EXO_MAX_CONCURRENT_REQUESTS}" != "2" ]; then
        echo "  ⚠️  DSV4_SHARDING=Pipeline + EXO_PP_BATCHED_DECODE=1 forces EXO_MAX_CONCURRENT_REQUESTS=2 (was ${EXO_MAX_CONCURRENT_REQUESTS}) -- the batched-decode scheduler's max_concurrency is 2 (see BatchedDecodeSession.new's default); do not let a higher value silently overshoot the scheduler's own real slot capacity."
      fi
      EXO_MAX_CONCURRENT_REQUESTS=2
    else
      if [ -n "${EXO_MAX_CONCURRENT_REQUESTS:-}" ] && [ "${EXO_MAX_CONCURRENT_REQUESTS}" != "1" ]; then
        echo "  ⚠️  DSV4_SHARDING=Pipeline forces EXO_MAX_CONCURRENT_REQUESTS=1 (was ${EXO_MAX_CONCURRENT_REQUESTS}) -- PP's shared per-rank decode-loop state cannot survive >1 concurrent request without data corruption/wedging."
      fi
      EXO_MAX_CONCURRENT_REQUESTS=1
    fi
  fi
  [ -n "${EXO_MAX_CONCURRENT_REQUESTS:-}" ] && EXO_ENV="$EXO_ENV EXO_MAX_CONCURRENT_REQUESTS=$EXO_MAX_CONCURRENT_REQUESTS"
  [ -n "${MLX_EVENT_WAIT_POLL_US:-}" ] && EXO_ENV="$EXO_ENV MLX_EVENT_WAIT_POLL_US=$MLX_EVENT_WAIT_POLL_US"
  [ -n "${MLX_EVENT_WAIT_SPIN:-}" ] && EXO_ENV="$EXO_ENV MLX_EVENT_WAIT_SPIN=$MLX_EVENT_WAIT_SPIN"
  # MLX_DIAG_HOLD_WEDGE: diagnostic only — hold a c>=2 wedge open (no
  # reconnect/re-place) so the peer can be sampled in its real stuck location.
  [ -n "${MLX_DIAG_HOLD_WEDGE:-}" ] && EXO_ENV="$EXO_ENV MLX_DIAG_HOLD_WEDGE=$MLX_DIAG_HOLD_WEDGE"
  # MLX_STREAM_QOS: env-gated QoS pin for mlx stream worker threads
  # (see scheduler.h). user_initiated mitigates the rank-0 comm-stream
  # poll-stall under MTP load. Default off.
  [ -n "${MLX_STREAM_QOS:-}" ] && EXO_ENV="$EXO_ENV MLX_STREAM_QOS=$MLX_STREAM_QOS"
  # MLX_STREAM_RT[+_COMPUTATION_US/_CONSTRAINT_US/_PERIOD_US]: Mach
  # real-time time-constraint policy on stream worker threads. Hard
  # contract with the scheduler — kernel will not preempt during the
  # computation window. Fix for the asymmetric JACCL poll-stall.
  [ -n "${MLX_STREAM_RT:-}" ] && EXO_ENV="$EXO_ENV MLX_STREAM_RT=$MLX_STREAM_RT"
  [ -n "${MLX_STREAM_RT_COMPUTATION_US:-}" ] && EXO_ENV="$EXO_ENV MLX_STREAM_RT_COMPUTATION_US=$MLX_STREAM_RT_COMPUTATION_US"
  [ -n "${MLX_STREAM_RT_CONSTRAINT_US:-}" ] && EXO_ENV="$EXO_ENV MLX_STREAM_RT_CONSTRAINT_US=$MLX_STREAM_RT_CONSTRAINT_US"
  [ -n "${MLX_STREAM_RT_PERIOD_US:-}" ] && EXO_ENV="$EXO_ENV MLX_STREAM_RT_PERIOD_US=$MLX_STREAM_RT_PERIOD_US"
  # JACCL_POLL_INSTRUMENT: per-call wall + in-poll diagnostic for
  # all_reduce stalls (see mesh_impl.h). Emits one stderr line per
  # call whose total wall time exceeds the threshold (default 100ms).
  [ -n "${JACCL_POLL_INSTRUMENT:-}" ] && EXO_ENV="$EXO_ENV JACCL_POLL_INSTRUMENT=$JACCL_POLL_INSTRUMENT"
  [ -n "${JACCL_POLL_INSTRUMENT_THRESHOLD_US:-}" ] && EXO_ENV="$EXO_ENV JACCL_POLL_INSTRUMENT_THRESHOLD_US=$JACCL_POLL_INSTRUMENT_THRESHOLD_US"
  # MLX_SIGNAL_PROBE: per-Event::signal diagnostic on the GPU stream
  # (see mlx/backend/metal/event.cpp). Emits two stderr lines per
  # signal: SIGNAL_PROBE_ENC (ops at encode, t_enc_us) and
  # SIGNAL_PROBE_DONE (t_done_us, gap_us = SharedEvent completion
  # latency). Used to verify the γ=2 MTP bistable-stall hypothesis
  # (decode-time signal lands at the tail of a deep command buffer).
  # Diagnostic only; ZERO overhead when unset.
  [ -n "${MLX_SIGNAL_PROBE:-}" ] && EXO_ENV="$EXO_ENV MLX_SIGNAL_PROBE=$MLX_SIGNAL_PROBE"
  # EXO_CMDBUF_RING_DIAG: command-buffer commit/schedule/completion ring
  # buffer diagnostic (see mlx/backend/metal/device.cpp +
  # backend/metal/event.cpp). Dumps recent MTLCommandBuffer status +
  # timestamps to stderr whenever Event::wait()'s existing slow-wait
  # diagnostic fires (3+s stuck wait) -- answers whether the awaited
  # event's command buffer was ever committed, and if so whether it's
  # stuck at Committed (Metal driver never scheduled it), Scheduled (has
  # it, GPU hasn't started), or genuinely mid-execution. Added 2026-07-21
  # for the PP+DSpark decode-loop GPU-idle-stall investigation.
  # Diagnostic only; ZERO overhead when unset (matches MLX_SIGNAL_PROBE's
  # pattern one line above -- do NOT repeat the EXO_RUNNER_FAULTHANDLER
  # marker-file lesson here; this one genuinely is a plain env var read
  # via getenv() inside the mlx C++ library itself, not something
  # bootstrap.py gates, so plain forwarding is the correct mechanism).
  [ -n "${EXO_CMDBUF_RING_DIAG:-}" ] && EXO_ENV="$EXO_ENV EXO_CMDBUF_RING_DIAG=$EXO_CMDBUF_RING_DIAG"
  # EXO_SPEC_STATE_SPLIT_DIAG: splits RotatingKVCache.save_spec_state's
  # keys-copy vs values-copy timing (see mlx-lm's cache.py). Part of the
  # PP+DSpark snapshot_eval stall investigation -- the per-layer
  # SNAPSHOT PER-LAYER DIAG (pp_speculation.py, always-on above 0.5s)
  # already isolated the stall to one deterministic layer index; this
  # splits that one layer's cost further into keys vs values. Read via
  # plain os.environ.get() in Python, same forwarding pattern as
  # EXO_CMDBUF_RING_DIAG above. Diagnostic only; ZERO overhead when unset.
  [ -n "${EXO_SPEC_STATE_SPLIT_DIAG:-}" ] && EXO_ENV="$EXO_ENV EXO_SPEC_STATE_SPLIT_DIAG=$EXO_SPEC_STATE_SPLIT_DIAG"
  # EXO_MOE_EXPERT_HIST_DIAG: logs the per-token MoE expert-assignment
  # histogram whenever switch_mlp (GatherQMM) exceeds 300ms. Tests the
  # skewed-expert-routing hypothesis for the r0_fwd/spec_fwd GPU stall.
  # Plain os.environ.get() in Python (deepseek_v4.py); zero cost when unset.
  [ -n "${EXO_MOE_EXPERT_HIST_DIAG:-}" ] && EXO_ENV="$EXO_ENV EXO_MOE_EXPERT_HIST_DIAG=$EXO_MOE_EXPERT_HIST_DIAG"
  # EXO_MOE_GPUTRACE_DIAG: wraps the confirmed-stuck model() call in
  # mx.metal start_capture/stop_capture, keeping only slow (>2s)
  # cycles' .gputrace files. CAUTION: real per-call overhead (Metal
  # debug instrumentation), unlike the other zero-cost diagnostics --
  # deploy with a short test first, watch for jaccl distress.
  [ -n "${EXO_MOE_GPUTRACE_DIAG:-}" ] && EXO_ENV="$EXO_ENV EXO_MOE_GPUTRACE_DIAG=$EXO_MOE_GPUTRACE_DIAG"
  # MTL_CAPTURE_ENABLED: Apple's own gate for MTLCaptureManager /
  # mx.metal.start_capture(). MUST be set in the process environment
  # BEFORE Metal initializes -- confirmed live 2026-07-21: without it,
  # every EXO_MOE_GPUTRACE_DIAG start_capture() call fails cleanly
  # (caught by the diagnostic's own try/except) with "[metal::
  # start_capture] Failed to start: Capture layer is not inserted." --
  # no crash, just silently produces zero .gputrace files. Required
  # alongside EXO_MOE_GPUTRACE_DIAG for that diagnostic to do anything.
  [ -n "${MTL_CAPTURE_ENABLED:-}" ] && EXO_ENV="$EXO_ENV MTL_CAPTURE_ENABLED=$MTL_CAPTURE_ENABLED"
  # MLX_JACCL_RECV_RETRY_DEADLINE_SECS: raises jaccl's TCP recv retry
  # deadline above its 60s default (see mlx/distributed/jaccl/lib/jaccl/
  # tcp.cpp). Added 2026-07-21 as a safety buffer for profiling-adjacent
  # diagnostics (EXO_MOE_GPUTRACE_DIAG, any live xctrace/Instruments
  # attach) whose overhead can push a stalled recv past the default
  # deadline and trigger "no progress for Ns, retry deadline 60s
  # exceeded" -- confirmed to have caused one real cluster crash and one
  # self-recovered jaccl transport fault this investigation BEFORE this
  # forwarding line existed (the env var was set in the launcher's shell
  # but never reached the runner subprocess, so the raise silently had
  # no effect). Plain std::getenv() in jaccl's C++ tcp.cpp; ZERO
  # overhead when unset (falls back to the 60.0 default).
  [ -n "${MLX_JACCL_RECV_RETRY_DEADLINE_SECS:-}" ] && EXO_ENV="$EXO_ENV MLX_JACCL_RECV_RETRY_DEADLINE_SECS=$MLX_JACCL_RECV_RETRY_DEADLINE_SECS"
  # NOTE: the runner's SIGUSR1 faulthandler dumper (bootstrap.py) is now
  # armed via a marker file (`touch /tmp/exo_faulthandler_enabled` on each
  # node directly, over SSH) instead of an env var -- an earlier
  # EXO_RUNNER_FAULTHANDLER=1 env-var forwarding attempt here silently
  # never reached the runner subprocess despite looking structurally
  # identical to the working MLX_SIGNAL_PROBE line above, so this launcher
  # no longer participates in arming it at all. See bootstrap.py's comment
  # at the marker-file check for the full rationale.
  # MLX_EAGER_COMMIT_BEFORE_CPU_COLLECTIVE: when set to 1, mlx will
  # force-commit the producing GPU stream's pending command buffer
  # before a CPU primitive (e.g. AllReduce) waits on its event.
  # Targets the bistable peer-CQE-arrival-latency stall under γ=2
  # MTP-on. mlx commit 4d21baa2 / branch mtp-allreduce-eager-commit.
  [ -n "${MLX_EAGER_COMMIT_BEFORE_CPU_COLLECTIVE:-}" ] && EXO_ENV="$EXO_ENV MLX_EAGER_COMMIT_BEFORE_CPU_COLLECTIVE=$MLX_EAGER_COMMIT_BEFORE_CPU_COLLECTIVE"
  # Subgroup split init progress trace (logs per-rank to stderr at
  # each QP-exchange step). Use to localize a deadlock during
  # `MeshGroup::split` itself. Memory: dsv4_mtp_c2_split_attempt_2026_05_07.md.
  [ -n "${JACCL_TRACE_SPLIT:-}" ] && EXO_ENV="$EXO_ENV JACCL_TRACE_SPLIT=$JACCL_TRACE_SPLIT"
  # When set, MeshGroup::split opens a fresh ibv_context per
  # subgroup instead of borrowing the parent's. Required on macOS
  # librdma to fully isolate QPs across subgroups; without it both
  # subgroups share the parent's context and post-init collectives
  # deadlock after a few calls.
  [ -n "${JACCL_SPLIT_FRESH_CTX:-}" ] && EXO_ENV="$EXO_ENV JACCL_SPLIT_FRESH_CTX=$JACCL_SPLIT_FRESH_CTX"
  # When set, MeshGroup::split makes the subgroup share the parent
  # group's CPU stream (cpu::CommandEncoder thread) instead of
  # allocating its own. Funnels master + coord lambdas onto one
  # FIFO encoder thread — needed on macOS where two distinct
  # encoder threads dispatching concurrently into separate QP sets
  # appears to deadlock at the librdma layer.
  [ -n "${JACCL_SPLIT_PARENT_STREAM:-}" ] && EXO_ENV="$EXO_ENV JACCL_SPLIT_PARENT_STREAM=$JACCL_SPLIT_PARENT_STREAM"
  # Per-step BatchGenerator state snapshot; writes JSONL to
  # /tmp/jaccl_step_rank_${rank}_pid${pid}.log. Diff across ranks
  # to find the first asymmetric Python state on the prefix-cache
  # share path. Memory: next_session_plan_jaccl_c2_prefix_cache.md.
  [ -n "${JACCL_TRACE_STEP:-}" ] && EXO_ENV="$EXO_ENV JACCL_TRACE_STEP=$JACCL_TRACE_STEP"
  # Per-MTP-chain-step drift diagnostic; writes JSONL to
  # /tmp/mtp_drift_rank_${rank}_pid${pid}.log. Cross-rank diff
  # localises where in the unsharded MTP chain logits first
  # drift across ranks. Memory: jaccl_phase_f_outcome_2026_05_06.md.
  [ -n "${EXO_MTP_DRIFT_DUMP:-}" ] && EXO_ENV="$EXO_ENV EXO_MTP_DRIFT_DUMP=$EXO_MTP_DRIFT_DUMP"
  # Per-cycle dsv4_mtp BS-transition trace. Writes JSONL to
  # /tmp/dsv4_mtp_trace_rank_${rank}_pid${pid}.log. Used to
  # localize cross-rank divergence at the c=2→c=1 transition.
  [ -n "${EXO_DSV4_MTP_TRANSITION_TRACE:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV4_MTP_TRANSITION_TRACE=$EXO_DSV4_MTP_TRANSITION_TRACE"
  # Opt-in k-token chained MTP draft + batched verify for PP mode
  # (pp_chained_decode_loop in pp_speculation.py). k>1 enables it;
  # unset/1 keeps the proven single-token pp_speculative_decode_loop
  # path (default, unchanged behavior).
  [ -n "${EXO_PP_MTP_CHAIN_K:-}" ] && EXO_ENV="$EXO_ENV EXO_PP_MTP_CHAIN_K=$EXO_PP_MTP_CHAIN_K"
  # PP + DSpark (rank1-owned draft+verify, pp_dspark_decode_loop) is
  # SELECTED AUTOMATICALLY in Pipeline mode whenever DSpark is attached
  # at model load (EXO_DSV4_DSPARK=1, set above) -- highest priority in
  # batch_generate.py's dispatch when available. There used to be a
  # second EXO_PP_DSPARK flag gating "use it as the PP decode loop", but
  # it was never toggled independently of EXO_DSV4_DSPARK in practice
  # (this comment used to say so itself), so it was removed 2026-07-26 as
  # pure redundancy. If you need to attach DSpark but NOT have it
  # selected for PP decode, that's not currently a supported combination
  # -- open an issue if you have a real use case for it.
  # One-shot forward-width scaling diagnostic (pp_dspark_decode_loop) --
  # opt-in, off by default, no effect on production decode.
  [ -n "${EXO_PP_DSPARK_WIDTH_SWEEP:-}" ] && EXO_ENV="$EXO_ENV EXO_PP_DSPARK_WIDTH_SWEEP=$EXO_PP_DSPARK_WIDTH_SWEEP"
  # Verify-width truncation for pp_dspark_decode_loop -- real perf lever
  # found via the width-scaling sweep above (forward cost scales
  # ~linearly with width, not flat). Unset = verify the whole DSpark
  # block (unchanged default behavior).
  [ -n "${EXO_PP_DSPARK_VERIFY_WIDTH:-}" ] && EXO_ENV="$EXO_ENV EXO_PP_DSPARK_VERIFY_WIDTH=$EXO_PP_DSPARK_VERIFY_WIDTH"
  # Draft-ahead hit-rate diagnostic (2026-07-19, default off): logs how
  # often a hypothetical one-block-ahead speculative forward on rank0
  # (assuming full acceptance of the current verify block) would have
  # hit -- pure measurement, zero wire/KV changes, scoping whether the
  # "optimistic overlap" architecture (rank0 speculatively computes the
  # NEXT block during its otherwise-idle ~61.6ms/cycle window) is worth
  # building. See pp_speculation.py's DRAFT_AHEAD_LOG comment for the
  # full rationale and the Fable-consult numbers (~14% E2E speedup at a
  # 30% hit rate, ~22% at 50%, not worth building below ~15%).
  [ -n "${EXO_PP_DSPARK_DRAFT_AHEAD_LOG:-}" ] && EXO_ENV="$EXO_ENV EXO_PP_DSPARK_DRAFT_AHEAD_LOG=$EXO_PP_DSPARK_DRAFT_AHEAD_LOG"
  # Verify-margin diagnostic (2026-07-31, EXO_PP_DSPARK_VERIFY_MARGIN_LOG=1,
  # default OFF): direct, LOW-RISK root-cause test for the confirmed
  # self-doubt infinite-loop bug (fact 1131 -- DSpark never converges
  # on math_digit_sum at temp=0/8000 tokens, vs clean 629-token
  # resolution with speculation off). Replaces the abandoned inline
  # numerics-audit approach (EXO_PP_DSPARK_NUMERICS_AUDIT, 3 broken
  # iterations -- fault, fault, unrecovered hang -- see fact 1134;
  # extra forward passes on the live jaccl/RDMA critical path proved
  # too fragile). This diagnostic reads values ALREADY COMPUTED by the
  # real verify forward -- zero extra forward passes, zero cache
  # snapshot/restore, zero spec-layer reconfiguration -- logging the
  # top1-vs-top2 logit margin at every verify position. Tests whether
  # the self-doubt loop correlates with low-confidence (near-tied)
  # verify decisions. See pp_speculation.py's VERIFY-MARGIN DIAGNOSTIC
  # comment for the full rationale.
  [ -n "${EXO_PP_DSPARK_VERIFY_MARGIN_LOG:-}" ] && EXO_ENV="$EXO_ENV EXO_PP_DSPARK_VERIFY_MARGIN_LOG=$EXO_PP_DSPARK_VERIFY_MARGIN_LOG"
  # Draft-ahead STEP 1+2b diagnostic plumbing (2026-07-19, originally
  # default off, commits 6aff7a5f/e6e10927/fe7bbfcb): gates a msg2
  # spec-id tag exchange (rank1 builds a SpecId from the cycle's
  # anchor/drafted/bonus tokens, rank0 independently reconstructs +
  # validates a match) AND a msg1b deep-draft-extension send/recv (vw-1
  # extra tokens DSpark's draft() already computed for free, round-trip
  # shape-validated on rank0). BOTH branches are diagnostic-only --
  # decode NEVER branches on the result, this only proves the
  # wire/tagging mechanism is sound under real cross-rank timing. NOT
  # the broken EXECUTE/YIELD speculative-forward mechanism below --
  # this is just DRAFT_AHEAD's own diagnostic tagging, safe and part of
  # the validated 2026-07-22 stress-sweep config. DEFAULT ON 2026-07-23
  # alongside DSV4_SHARDING=Pipeline / DSpark auto-selection above.
  # PP-only (pp_speculation.py DRAFT_AHEAD diagnostic tagging never
  # engages under Tensor sharding -- gated 2026-08-16, TP-only pivot).
  if [ "${DSV4_SHARDING:-Tensor}" = "Pipeline" ]; then
    : "${EXO_PP_DSPARK_DRAFT_AHEAD:=1}"
    [ -n "${EXO_PP_DSPARK_DRAFT_AHEAD:-}" ] && EXO_ENV="$EXO_ENV EXO_PP_DSPARK_DRAFT_AHEAD=$EXO_PP_DSPARK_DRAFT_AHEAD"
  fi
  # Draft-ahead STEP 3a (2026-07-19, commit 0ed76f74; CONFIRMED BROKEN
  # 2026-07-22 -- see exo-stall-faulthandler-breakthrough-2026-07-21
  # skill, update 14): rank0 actually runs a real speculative forward
  # on the msg1b extension batch against the LIVE shared KV cache, then
  # restores the pre-speculative snapshot / discards the buffer on a
  # miss. This "speculate against live shared state, then roll back"
  # design is confirmed via clean 2-for-2 A/B to cause severe (15-70s)
  # GPU-confirmed-busy stalls -- a ~25-40x throughput regression --
  # whenever enabled, vs. zero stalls with DRAFT_AHEAD alone (EXECUTE
  # unset). Root cause not yet isolated as of 2026-07-22: the stall
  # shows up in BOTH EXECUTE's own added forward call AND the
  # unrelated, textually-unchanged shared forward call, pointing at
  # state pollution (KV cache / allocator pool) rather than a single
  # slow line -- likely needs a redesign (e.g. speculate against an
  # isolated cache copy, not the live one) rather than a point fix.
  # DEFAULT OFF, INTENTIONALLY NOT WIRED TO THE ENV VAR BELOW: set
  # EXO_PP_DSPARK_DRAFT_AHEAD_EXECUTE_I_KNOW_THIS_IS_BROKEN=1 (exact
  # value "1", any other value is silently ignored) to force it on for
  # deliberate root-cause/redesign debugging ONLY. Do not enable for
  # any real workload until re-validated.
  if [ "${EXO_PP_DSPARK_DRAFT_AHEAD_EXECUTE_I_KNOW_THIS_IS_BROKEN:-}" = "1" ]; then
    echo "  ⚠️  EXO_PP_DSPARK_DRAFT_AHEAD_EXECUTE force-enabled via the"
    echo "      _I_KNOW_THIS_IS_BROKEN override -- confirmed broken"
    echo "      2026-07-22 (severe GPU-confirmed-busy stalls, ~25-40x"
    echo "      throughput regression). Debugging/redesign use only."
    EXO_ENV="$EXO_ENV EXO_PP_DSPARK_DRAFT_AHEAD_EXECUTE=1"
  fi
  # Draft-ahead STEP 3b (2026-07-19, commit cca679ed): the actual perf
  # lever, requires DRAFT_AHEAD_EXECUTE=1 above -- inherits the same
  # confirmed-broken status and the same override gate (EXECUTE must
  # be force-enabled via _I_KNOW_THIS_IS_BROKEN above for YIELD to do
  # anything; YIELD itself is not separately gated since it's a no-op
  # without EXECUTE).
  [ -n "${EXO_PP_DSPARK_DRAFT_AHEAD_YIELD:-}" ] && EXO_ENV="$EXO_ENV EXO_PP_DSPARK_DRAFT_AHEAD_YIELD=$EXO_PP_DSPARK_DRAFT_AHEAD_YIELD"
  # Cache-eviction timing instrumentation (2026-07-19, default off,
  # commit f1e23561): pins down whether the multi-hundred-second
  # cluster-wide stalls seen in ~/exo_stall_dumps/ are caused by
  # KVPrefixCache.get_memory_used_percentage()'s per-eviction-iteration
  # cross-rank all-reduce. Emits [CACHE_EVICT_TIMING] evict_summary/
  # get_mem_pct/add_kv_cache log lines when a call exceeds
  # EXO_CACHE_EVICT_TIMING_MS (default 50ms). Diagnostic only, no
  # behavior change.
  [ -n "${EXO_CACHE_EVICT_TIMING_LOG:-}" ] && EXO_ENV="$EXO_ENV EXO_CACHE_EVICT_TIMING_LOG=$EXO_CACHE_EVICT_TIMING_LOG"
  [ -n "${EXO_CACHE_EVICT_TIMING_MS:-}" ] && EXO_ENV="$EXO_ENV EXO_CACHE_EVICT_TIMING_MS=$EXO_CACHE_EVICT_TIMING_MS"
  # EXO_RESIDENCY_COUNTER=<path to residency_counter.dylib> (diagnostic, default off; tools/residency_counter): injected into the runner's python with DYLD_INSERT_LIBRARIES, it counts every call into Apple's
  # IOGPUMetalResidencySet (add/removeAllocation, commit, ...) and appends the totals to /tmp/residency_counter_<pid>.log on the Studio. The residency pin's claim ("nothing is added after the freeze") is checked with it.
  [ -n "${EXO_RESIDENCY_COUNTER:-}" ] && EXO_ENV="$EXO_ENV DYLD_INSERT_LIBRARIES=$EXO_RESIDENCY_COUNTER EXO_RESIDENCY_COUNTER=$EXO_RESIDENCY_COUNTER"
  [ -n "${EXO_DSV41_RESIDENCY_FREEZE_CLEAR:-}" ] && EXO_ENV="$EXO_ENV EXO_DSV41_RESIDENCY_FREEZE_CLEAR=$EXO_DSV41_RESIDENCY_FREEZE_CLEAR"
  [ -n "${EXO_PP_DSPARK_BATCHED_SNAPSHOT_EVAL:-}" ] && EXO_ENV="$EXO_ENV EXO_PP_DSPARK_BATCHED_SNAPSHOT_EVAL=$EXO_PP_DSPARK_BATCHED_SNAPSHOT_EVAL"

  # Metal GPU timeout "mitigations" — VERIFIED INERT 2026-07-11: none of
  # these three vars is read anywhere in exo or mlx source, and macOS 26.5
  # exposes no iogpu watchdog-timeout sysctl (only wired-limit knobs). The
  # kIOGPUCommandBufferCallbackErrorTimeout runner death at 19:42 on
  # 2026-07-11 fired straight through them — the watchdog measures
  # completion latency INCLUDING queue wait, so GPU oversubscription
  # (spec-on c>=3 + Qwen co-host + concurrent prefill) is what actually
  # trips it. Real levers: MLX_MAX_OPS_PER_BUFFER / MLX_MAX_MB_PER_BUFFER
  # (bounded buffers), spec-off at c>=2 (EXO_DSV4_MTP_C2_MAX_CTX=1), and
  # the supervisor self-heal (contains the death: instance re-place,
  # field-proven 19:43:11). Kept only to avoid perturbing a known-good
  # env set; do not rely on them.
  if [ "$EXO_DISABLE_METAL_TIMEOUT" == "1" ]; then
    EXO_ENV="$EXO_ENV MTL_DISABLE_TIMEOUT=1 MTL_COMMAND_BUFFER_TIMEOUT=0 EXO_DISABLE_METAL_TIMEOUT=1"
  fi

  # Rotate log: keep previous run as exo.log.prev, then append
  ssh "$NODE" "cp ~/exo.log ~/exo.log.prev 2>/dev/null; : > ~/exo.log"

  # caffeinate -s starts as a separate background process and uses -w to
  # keep the system awake for as long as the exo process exists.
  # IMPORTANT: don't `caffeinate -s python` because caffeinate is hardened
  # and dyld strips DYLD_INSERT_LIBRARIES (and other DYLD_*) when exec-ing
  # into a hardened binary, breaking our abort_tracer interposer.
  # Regenerate the node-local relaunch script from THIS script's EXO_ENV so a
  # quick node-side restart (~/relaunch_exo.sh) always uses the exact env that
  # start_cluster.sh (the single source of truth) would launch with. Session
  # 2026-07-07 lesson: the hand-edited relaunch scripts and this script had
  # drifted apart (transport stack, prefill step, log level, ...); deriving
  # one from the other closes that class of drift permanently.
  if [ "$NODE" == "macstudio-m4-1" ]; then
    NODE_PEERS="/ip4/$M4_2_TO_M4_1/tcp/52415/p2p/$M4_2_PEER_ID"
    NODE_DISCOVERY_UNICAST="$M4_2_TS_IP"
  elif [ "$NODE" == "macstudio-m4-2" ]; then
    NODE_PEERS="/ip4/$M4_1_TO_M4_2/tcp/52415/p2p/$M4_1_PEER_ID"
    NODE_DISCOVERY_UNICAST="$M4_1_TS_IP"
  else
    NODE_PEERS="/ip4/$M4_1_TO_MBP/tcp/52415/p2p/$M4_1_PEER_ID"
    NODE_DISCOVERY_UNICAST="$M4_1_TS_IP"
  fi
  # Unicast peer discovery (see rust/networking/src/discovery.rs). macOS 26/27
  # silently drop ALL userspace multicast TX, which is exo's ONLY peer-discovery
  # path -- verified 2026-09-10: multicast RX works, group joins succeed, kernel
  # ping6 ff02::1 crosses the direct TB cable, but zero userspace multicast
  # datagrams reach the peer on any interface, v4 or v6. Both nodes then elect
  # themselves Master and the cluster never stabilizes.
  #
  # Unicast is unaffected, so we send the SAME discovery Hello directly to the
  # peer. This reuses the entire proven beacon path: it re-announces every 1s
  # forever, learns the peer's real zid from the WhatsUp reply, and defers to
  # the existing lower-zid-connects rule in lib.rs::open().
  #
  # Chosen over zenoh's connect/endpoints, which was tried first and rejected:
  # that static connect is ONE-SHOT. zenoh only re-arms its retry loop on a
  # connect FAILURE, so a connect landing on a not-yet-ready or about-to-be-
  # killed peer is recorded as success and never retried -- proven by starting
  # the dialer with the peer down, then bringing the peer up: no connection was
  # ever made and zero retries were logged. That made bring-up depend on start
  # order and timing. The beacon has no such requirement.
  #
  # Deliberately the LAN IP, not a Thunderbolt IP: discovery is a tiny 1/s
  # datagram (model tensors ride RDMA/JACCL over TB regardless), the TB
  # interfaces swap which IP they hold across reboots, and one TB subnet has a
  # standing 9000/1500 MTU asymmetry. Set EXO_DISCOVERY_UNICAST_OVERRIDE to
  # force a different target.
  NODE_DISCOVERY_UNICAST="${EXO_DISCOVERY_UNICAST_OVERRIDE:-$NODE_DISCOVERY_UNICAST}"
  if [ -n "$NODE_DISCOVERY_UNICAST" ]; then
    # Always pin the port explicitly. A bare host falls back to the SENDING
    # node's own discovery port, which is only correct by coincidence.
    ZENOH_CONNECT_ENV="EXO_DISCOVERY_UNICAST_PEERS=$NODE_DISCOVERY_UNICAST:$EXO_DISCOVERY_PORT"
  else
    ZENOH_CONNECT_ENV=""
  fi
  # LAUNCH_TAIL is single-quote-assigned so $!/$EXO_PID stay LITERAL until the
  # node's zsh runs them (double-quoted \$ escapes expanded locally when this
  # string was interpolated into ssh args — caffeinate got an empty pid).
  LAUNCH_TAIL='& EXO_PID=$!; caffeinate -s -w $EXO_PID 2>/dev/null & wait $EXO_PID'
  # EXO_FORCE_MASTER_NODE=<ssh alias of one node> (2026-12-19): start THAT node's exo with --force-master (election seniority 1_000_000). Put it on the node that serves the API (:52415, macstudio-m4-1):
  # with the default election the higher node id wins (macstudio-m4-2), so every request crosses the control link twice -- API -> master (command, 84 ms for a 491K-token turn) and master -> API-node worker
  # (TaskCreated event, +66 ms) -- and every streamed chunk crosses it twice more (runner -> master -> API). Measured on a request: S1 plan at +152 ms vs S2's +110 ms; the API node is the late rank.
  # Default unset = the old election (nothing changes).
  FORCE_MASTER_FLAG=""
  if [ -n "${EXO_FORCE_MASTER_NODE:-}" ] && [ "$NODE" == "$EXO_FORCE_MASTER_NODE" ]; then FORCE_MASTER_FLAG="--force-master"; echo "  $NODE: exo starts with --force-master"; fi
  LAUNCH_CMD="cd ~/repos/exo && $EXO_ENV EXO_DISCOVERY_PEERS=$NODE_PEERS $ZENOH_CONNECT_ENV .venv/bin/python -m exo -v $FORCE_MASTER_FLAG >> ~/exo.log 2>&1 $LAUNCH_TAIL"
  # Generate the file LOCALLY (printf does not expand $ in arguments) and scp
  # it — a remote unquoted heredoc would expand $!/$EXO_PID a second time.
  RELAUNCH_TMP=$(mktemp)
  {
    printf '#!/bin/zsh\n'
    printf '# GENERATED by start_cluster.sh %s — do not hand-edit; env changes belong\n' "$(date +%Y-%m-%d)"
    printf '# in start_cluster.sh (single source of truth). This script only restarts\n'
    printf '# the exo PROCESS; it does NOT deploy code or place models (run\n'
    printf '# start_cluster.sh for the full canonical bring-up incl. pinned DSv4).\n'
    # Quoted heredoc: nothing expands locally; the body is literal zsh
    # that runs on the node.
    cat <<'RELAUNCH_BODY'
# Graceful kill of any live exo FIRST. SIGTERM lets runners tear down their
# RDMA QPs cleanly AND release their Metal buffers before exit. Never use
# `screen -X quit` / `pkill -9` here: both skip the destructors, leaking QPs
# (TB-stack wedge) and orphaning ~60-80 GB of wired pages the OS then takes
# ~a minute (or a reboot) to reclaim.
#
# Patterns use the bracket trick (`[p]ython.*exo` matches the string
# "python..." but NOT the literal text "[p]ython...") and exclude this
# script's own pid, so the check cannot match the shell that is running it.
# This script runs ON the node rather than over ssh, so it is not exposed to
# the ssh-client self-match that forced a SIGKILL on every coordinator-driven
# deploy (docs/incidents/pkill-self-match-forces-sigkill-2026-09-10.md) — but
# a `zsh -l -c '...'` invocation carrying the pattern IS visible to pgrep, so
# the same discipline applies. Liveness is PATTERN-COMPLETE: python.*exo AND
# exo.main AND the 52415/52416 port holders, matching everything the kill
# sweep targets. The old form probed only python.*exo, so a survivor visible
# only to the other two signals would have been declared "gone".
_p1='[p]ython.*exo'
_p2='[e]xo.main'
_self=$$
_live() {
  {
    pgrep -f "$_p1" 2>/dev/null
    pgrep -f "$_p2" 2>/dev/null
    lsof -ti:52415,52416 2>/dev/null
  } | grep -v "^${_self}\$" | sort -u
}
for _p in $(_live); do kill -TERM "$_p" 2>/dev/null; done
for _i in {1..20}; do
  [ -z "$(_live | tr -d '\n ')" ] && break
  sleep 1
done
if [ -n "$(_live | tr -d '\n ')" ]; then
  echo 'WARNING: exo did not exit on SIGTERM after 20s — escalating to SIGKILL (may leak RDMA QPs; reboot if TB wedges).'
  for _p in $(_live); do kill -9 "$_p" 2>/dev/null; done
  sleep 1
fi
screen -wipe >/dev/null 2>&1 || true
# Reclaim-curve check: wait for wired+compressor to drain before relaunching
# so the first placement does not refuse on transiently-low ram_available.
# Still stuck at the deadline = post-SIGKILL orphaned AGX pages (m4-2
# 2026-07-09: 61 GB in the compressor, no owning process) — reboot to clear.
_deadline=$(( $(date +%s) + 180 ))
while :; do
  _residual=$(vm_stat | awk '/page size of/{ps=$8} /Pages wired down:/{w=$4} /Pages occupied by compressor:/{c=$5} END{printf "%d",(w+c)*ps/1e9}')
  [ -n "$_residual" ] && [ "$_residual" -le 25 ] && break
  if [ "$(date +%s)" -ge "$_deadline" ]; then
    echo "WARNING: STUCK MEMORY — wired+compressor still ${_residual} GB 180s after the kill. Placement will refuse / JIT will 503 until it clears. ESCAPE HATCH: reboot this node."
    break
  fi
  echo "waiting for memory reclaim (${_residual} GB wired+compressor)..."
  sleep 5
done
RELAUNCH_BODY
    printf "screen -dmS exorun zsh -l -c '%s'\n" "$LAUNCH_CMD"
  } >"$RELAUNCH_TMP"
  scp -q "$RELAUNCH_TMP" "$NODE:relaunch_exo.sh"
  ssh "$NODE" "chmod +x ~/relaunch_exo.sh"
  rm -f "$RELAUNCH_TMP"

  if [ "$NODE" == "macstudio-m4-1" ] || [ "$NODE" == "macstudio-m4-2" ]; then
    if [ "${EXO_LAUNCH_HOLD_SESSION:-0}" = "1" ]; then
      # EXO_LAUNCH_HOLD_SESSION=1 (2026-12-15): start exo as the child of a LIVE ssh session that this script keeps open, not
      # under a detached `screen`. macOS 27 refuses detached processes the Thunderbolt subnet (connect -> EHOSTUNREACH) but lets
      # processes in an interactive session use it (measured: 0.1 ms vs relayed Tailscale 70 ms), and that standing is inherited by
      # the runner subprocesses. The script then stays alive after READY (see the end) and stopping it stops exo. Default off.
      ssh -T -o ServerAliveInterval=15 -o ServerAliveCountMax=8 "$NODE" "zsh -l -c '$LAUNCH_CMD'" </dev/null >/dev/null 2>&1 &
      HOLD_PIDS="${HOLD_PIDS:-} $!"
      trap 'kill ${HOLD_PIDS:-} 2>/dev/null' EXIT TERM INT HUP
      echo "  exo on $NODE is held in an ssh session (pid $!)"
    else
      ssh "$NODE" "screen -dmS exorun zsh -l -c '$LAUNCH_CMD'"
    fi
  else
    ssh "$NODE" "screen -dmS exorun zsh -l -c 'cd ~/repos/exo && $EXO_ENV EXO_DISCOVERY_PEERS=$NODE_PEERS $ZENOH_CONNECT_ENV .venv/bin/python -m exo -v >> ~/exo.log 2>&1'"
  fi
done

# 4. Health Check / Topology Verification
# Wait for all 3 nodes AND their identities (friendlyName) to be populated.
#
# API_HOST resolution (fixed 2026-09-21): M4_1_IP is a HARDCODED LAN constant
# (192.168.86.201) that silently drifts from the real DHCP-assigned address --
# confirmed live this session: m4-1 was actually on .48, m4-2 on .47, both far
# from their .201/.202 constants, with a stale ARP/route entry for .201 making
# every `curl "$API/state"` call below hang for a full TCP-connect timeout
# (tens of seconds each) instead of failing fast, so "Waiting for cluster to
# stabilize" looked hung for 10+ minutes even though the cluster was actually
# already healthy. The Thunderbolt discovery path (get_node_tb_ips, NODE_PEERS
# above) was NOT affected -- it already resolves via the `macstudio-m4-1` SSH
# alias (~/.ssh/config -> adams-mac-studio-m4-1.local mDNS), which tracks the
# real current address. Apply that same drift-proof resolution here: prefer
# the mDNS hostname (works from any machine on the LAN, including this
# controller), fall back to the hardcoded IP only if mDNS resolution fails
# (e.g. no local mDNS resolver available), so this loop never silently trusts
# a stale constant without at least trying the live name first.
# 2026-09-28: chain extended to mDNS -> Tailscale ($M4_1_TS_IP) -> hardcoded,
# because mDNS resolution is now dead (LocalHostName drift) and the hardcoded
# constant is dead (DHCP drift). See the fallback comment in the block below
# and docs/launcher-address-drift-repair-2026-09-28.md.
# 2026-10-03: chain REPORDERED to Tailscale-first. mDNS is permanently dead
# (both Studios' LocalHostName drifted to M4-4/M4-5; NXDOMAIN confirmed from
# the laptop AND the studios) and the hardcoded constant is dead (DHCP drift:
# .201 -> .48). The previous mDNS -> TS -> hardcoded chain "worked" only by
# paying a failed mDNS ping on EVERY launch. Tailscale is the stable
# reference (fixed tailnet IP; reachable from anywhere); keep the other two
# as fallbacks for the corner case where the tailnet is down but the LAN is
# not. $M4_1_TS_IP was resolved at the top of this script via SSH.
API_HOST="$M4_1_TS_IP"
if [ -z "$API_HOST" ] || ! ping -c1 -t2 "$API_HOST" >/dev/null 2>&1; then
  echo "WARNING: Tailscale IP '$M4_1_TS_IP' unreachable; trying mDNS name." >&2
  API_HOST="adams-mac-studio-m4-1.local"
  if ! ping -c1 -t2 "$API_HOST" >/dev/null 2>&1; then
    echo "WARNING: mDNS resolution of $API_HOST failed too; falling back to hardcoded $M4_1_IP (may be stale)." >&2
    API_HOST="$M4_1_IP"
  fi
fi
API="http://$API_HOST:52415"

echo -n "Waiting for cluster to stabilize..."
CLUSTER_READY=false
for i in {1..90}; do
  response=$(curl -s "$API/state")
  node_count=$(echo "$response" | jq '.topology.nodes | length' 2>/dev/null)
  identity_count=$(echo "$response" | jq '.nodeIdentities | length' 2>/dev/null)

  # Handle null or empty counts
  if [ -z "$node_count" ] || [ "$node_count" == "null" ]; then node_count=0; fi
  if [ -z "$identity_count" ] || [ "$identity_count" == "null" ]; then identity_count=0; fi

  if [ "$node_count" -ge ${#NODES[@]} ] && [ "$identity_count" -ge ${#NODES[@]} ]; then
    echo " HEALTHY! (Nodes: $node_count, Identities: $identity_count)"
    CLUSTER_READY=true
    break
  fi
  echo -n "."
  sleep 2
done

if [ "$CLUSTER_READY" = false ]; then
  echo ""
  # Check for the specific pyo3 initialization panic that happens when uv.lock goes out of sync
  PYO3_PANIC=$(ssh macstudio-m4-1 "grep -i 'The Python interpreter is not initialized' ~/exo.log" 2>/dev/null || true)

  if [ -n "$PYO3_PANIC" ]; then
    echo "CRITICAL ERROR: Detected a corrupted Rust pyo3 binding state on the primary node!"
    echo "This usually happens when 'uv.lock' changes (e.g. from switching git branches) and the virtual environment gets out of sync."
    echo ""
    echo "AUTOMATIC FIX: Run the following command on ALL nodes to repair the bindings:"
    echo "  zsh -l -c 'cd ~/repos/exo && uv sync --reinstall-package exo_rs'"
    echo ""
    echo "Exiting."
    exit 1
  fi

  echo "TIMEOUT: Cluster did not stabilize."
  echo "Fetching logs from macstudio-m4-1:"
  ssh macstudio-m4-1 "tail -n 20 ~/exo.log"
  exit 1
fi

# 5. Create model instances on the Mac Studios

# Look up Mac Studio node IDs from cluster state (these differ from libp2p peer IDs).
echo "Looking up node IDs from cluster state..."
M4_1_NODE_ID=""
M4_2_NODE_ID=""
MBP_NODE_ID=""
for i in {1..15}; do
  NODE_STATE=$(curl -s "$API/state")
  # friendlyName is the macOS computer name: "Mac Studio M4-1" in the past, "Adam's Mac Studio M4 Max 1" since the macOS 27 era
  # (the old pattern `Studio.*M4-1` matched neither Studio on 2026-12-15 and the launcher skipped instance creation). Accept both.
  M4_1_NODE_ID=$(echo "$NODE_STATE" | jq -r '.nodeIdentities | to_entries[] | select(.value.friendlyName | test("Studio.*M4[- ](Max[- ])?1$")) | .key')
  M4_2_NODE_ID=$(echo "$NODE_STATE" | jq -r '.nodeIdentities | to_entries[] | select(.value.friendlyName | test("Studio.*M4[- ](Max[- ])?2$")) | .key')
  # MBP_NODE_ID=$(echo "$NODE_STATE" | jq -r '.nodeIdentities | to_entries[] | select(.value.friendlyName | test("MacBook")) | .key')

  if [ -n "$M4_1_NODE_ID" ] && [ -n "$M4_2_NODE_ID" ]; then
    break
  fi
  echo "  Waiting for node identities to propagate..."
  sleep 2
done

echo "  Mac Studio M4-1: $M4_1_NODE_ID"
echo "  Mac Studio M4-2: $M4_2_NODE_ID"

if [ -z "$M4_1_NODE_ID" ] || [ -z "$M4_2_NODE_ID" ]; then
  echo "ERROR: Could not resolve all node IDs. Skipping instance creation."
  echo "Create instances manually from the dashboard."
  exit 1
fi

create_instance_with_retry() {
  # Two-step instance creation (same as dashboard):
  #   1. GET /instance/placement — computes shard assignments (retries until state is ready)
  #   2. POST /instance — creates the instance with the computed placement
  local label="$1"
  local model_id="$2"
  local sharding="${3:-Pipeline}"
  local instance_meta="${4:-MlxJaccl}"
  local min_nodes="${5:-2}"
  local def_temp="${6:-}"
  local def_top_p="${7:-}"
  local def_top_k="${8:-}"
  local def_min_p="${9:-}"
  local def_presence="${10:-}"
  local def_repetition="${11:-}"
  local max_kv_tokens="${12:-}"
  local max_prefix_sessions="${13:-}"
  local kv_cache_bits="${14:-}"
  local max_prefix_bytes="${15:-}"
  local prefill_step="${16:-}"
  local max_attempts=30

  for attempt in $(seq 1 $max_attempts); do
    # Check if instance already exists
    local existing
    existing=$(curl -s "$API/state" | jq -r --arg m "$model_id" \
      '[.. | objects | select(has("shardAssignments")) | select(.shardAssignments.modelId == $m)] | length' 2>/dev/null)
    if [ -n "$existing" ] && [ "$existing" != "null" ] && [ "$existing" -ge 1 ] 2>/dev/null; then
      echo "  Instance for $label already exists, skipping."
      return 0
    fi

    # Step 1: GET /instance/placement to compute shard assignments
    local placement_response placement_code
    placement_response=$(curl -s -w '\n%{http_code}' -G "$API/instance/placement" \
      --data-urlencode "model_id=$model_id" \
      --data-urlencode "sharding=$sharding" \
      --data-urlencode "instance_meta=$instance_meta" \
      --data-urlencode "min_nodes=$min_nodes")
    placement_code=$(echo "$placement_response" | tail -1)
    placement_response=$(echo "$placement_response" | sed '$d')

    if [ -z "$placement_code" ] || [ "$placement_code" -lt 200 ] 2>/dev/null || [ "$placement_code" -ge 300 ] 2>/dev/null; then
      local err_msg
      err_msg=$(echo "$placement_response" | jq -r '.detail // .error.message // empty' 2>/dev/null)
      if [ "$attempt" -lt "$max_attempts" ]; then
        echo "  Attempt $attempt/$max_attempts: placement not ready ($err_msg), retrying in 5s..."
        sleep 5
        continue
      else
        echo "  ERROR: Placement failed after $max_attempts attempts: $err_msg"
        return 1
      fi
    fi

    # Step 2: POST /instance with the placement result.
    # Inject per-instance sampling defaults into the inner tagged object
    # (TaggedModel wraps it as {"MlxJacclInstance": {...}}).
    local create_payload
    create_payload=$(echo "$placement_response" | jq -c \
      --argjson temp "${def_temp:-null}" \
      --argjson top_p "${def_top_p:-null}" \
      --argjson top_k "${def_top_k:-null}" \
      --argjson min_p "${def_min_p:-null}" \
      --argjson presence "${def_presence:-null}" \
      --argjson repetition "${def_repetition:-null}" \
      --argjson kv "${max_kv_tokens:-null}" \
      --argjson sessions "${max_prefix_sessions:-null}" \
      --argjson kv_bits "${kv_cache_bits:-null}" \
      --argjson bytes "${max_prefix_bytes:-null}" \
      --argjson prefill_step "${prefill_step:-null}" \
      '
            . as $i
            | ($i | keys[0]) as $tag
            | {instance: ($i | .[$tag] |= (
                (if $temp     != null then .defaultTemperature      = $temp       else . end)
                | (if $top_p    != null then .defaultTopP             = $top_p      else . end)
                | (if $top_k    != null then .defaultTopK             = $top_k      else . end)
                | (if $min_p    != null then .defaultMinP             = $min_p      else . end)
                | (if $presence != null then .defaultPresencePenalty  = $presence   else . end)
                | (if $repetition != null then .defaultRepetitionPenalty = $repetition else . end)
                | (if $kv       != null then .maxKvTokens             = $kv         else . end)
                | (if $sessions != null then .maxPrefixSessions       = $sessions   else . end)
                | (if $kv_bits  != null then .kvCacheBits             = $kv_bits    else . end)
                | (if $bytes    != null then .maxPrefixBytes          = $bytes      else . end)
                | (if $prefill_step != null then .prefillStepSize     = $prefill_step else . end)
              ) | {($tag): .[$tag]})}
        ')

    local create_response create_code
    create_response=$(curl -s -w '\n%{http_code}' -X POST "$API/instance" \
      -H "Content-Type: application/json" \
      -d "$create_payload")
    create_code=$(echo "$create_response" | tail -1)
    create_response=$(echo "$create_response" | sed '$d')

    if [ -n "$create_code" ] && [ "$create_code" -ge 200 ] 2>/dev/null && [ "$create_code" -lt 300 ] 2>/dev/null; then
      local msg
      msg=$(echo "$create_response" | jq -r '.message // empty' 2>/dev/null)
      echo "  ${msg:-Instance created.}"
      return 0
    else
      local err_msg
      err_msg=$(echo "$create_response" | jq -r '.detail // .error.message // empty' 2>/dev/null)
      echo "  ERROR creating instance (HTTP $create_code): $err_msg"
      return 1
    fi
  done
}

EXPECTED_RUNNERS=0

# ── Auto-place DeepSeek V4 Flash with RDMA ──
# Single 2-node Tensor + MlxJaccl instance spanning both Studios — the cluster's
# primary model. ~100 GB/rank at 6-bit leaves ~24 GB headroom for KV cache +
# activations on each 128 GB node (under the 124 GB iogpu.wired_limit_mb).
# Co-hosts with the much smaller Qwen3.6 aux model (see its block below); DSv4's
# footprint is why Qwen3.6's prefix/KV cache is hard-capped.
if [ "${DSV4_ENABLED:-0}" = "1" ]; then
  echo ""
  if [ "${DSV4_SHARDING:-Tensor}" = "Pipeline" ]; then
    echo "  ⚠️  PP mode (DSV4_SHARDING=Pipeline) — SINGLE-REQUEST-ONLY."
    echo "      EXO_PP_NO_COORD_COLLECTIVE=1 disables coord collectives (mx_any,"
    echo "      agree_on_tasks, agree_on_cancellations) to avoid TCP socket contention"
    echo "      with the p2p send/recv. This means:"
    echo "        - NO concurrent requests (c>=2 will deadlock — no task-set agreement)"
    echo "        - NO mid-decode cancellation (rank 1 blocks on recv forever)"
    echo "      DSpark speculation is ON by default (EXO_SPECULATIVE=1,"
    echo "      EXO_DSV4_DSPARK=1) -- self-doubt-loop bug FIXED 2026-08-02 via"
    echo "      EXO_DSV4_ROWSEQ_FULLBLOCK + _MOE (see EXO_SPECULATIVE's comment"
    echo "      earlier in this file for the full root-cause writeup)."
    echo "      Event::wait timeout raised to 300s for pipeline-drain skew at high context."
    echo ""
    echo "      REAL PP-vs-TP TRADEOFF (2026-07-31, confirmed against both this fork"
    echo "      and upstream exo-explore/exo -- see docs/fork-notes.md 'PP vs TP:"
    echo "      concurrency tradeoff' for the full investigation): PP = single request"
    echo "      faster (~24-33 tok/s w/ DSpark, vs TP's ~15-20 tok/s"
    echo "      baseline) but genuinely ONE AT A TIME. TP = supports real concurrent"
    echo "      requests but is slower per-request. This is NOT a bug to fix -- PP's"
    echo "      pipeline layers hold mutable per-request sequencing state"
    echo "      (is_prefill/queue_sends/_pp_recv/_pp_send) representing the single"
    echo "      physical rank0<->rank1 wire link, and MLX's send/recv has no"
    echo "      request-tag concept to multiplex on. Real PP concurrency would need"
    echo "      wire-level request tagging or cross-request micro-batching --"
    echo "      genuine new engineering, not present in this fork OR upstream."
    echo ""
    if [ "${EXO_PP_METAFRAME:-0}" = "1" ]; then
      echo "  ⚠️  EXO_PP_METAFRAME=1 -- metadata-framed PP transport ACTIVE"
      echo "      (Phase 0.5, docs/hybrid-pp-prefill-tp-decode-design-2026-08-04.md)."
      echo "      Validated LOCALLY only (simulated 2-rank, exact parity, 9/9 tests)"
      echo "      -- this is the FIRST real cluster run of this path. Still"
      echo "      single-request-only, same as EXO_PP_METAFRAME=0."
      echo ""
    fi
  fi
  echo "Auto-placing DeepSeek V4 Flash ($DSV4_MODEL_ID) across both Studios via RDMA..."

  EXISTING_DSV4=$(curl -s "$API/state" | jq -r --arg m "$DSV4_MODEL_ID" \
    '[.. | objects | select(has("shardAssignments")) | select(.shardAssignments.modelId == $m)] | length' 2>/dev/null)
  if [ -z "$EXISTING_DSV4" ] || [ "$EXISTING_DSV4" = "null" ]; then
    EXISTING_DSV4=0
  fi

  if [ "$EXISTING_DSV4" -ge 1 ]; then
    echo "  DeepSeek V4 instance already running. Skipping."
  else
    create_instance_with_retry "DeepSeek V4 Flash" "$DSV4_MODEL_ID" "${DSV4_SHARDING:-Tensor}" "${DSV4_INSTANCE_META:-MlxJaccl}" 2 \
      "$DSV4_TEMPERATURE" "$DSV4_TOP_P" "$DSV4_TOP_K" "$DSV4_MIN_P" \
      "$DSV4_PRESENCE_PENALTY" "$DSV4_REPETITION_PENALTY" \
      "$DSV4_MAX_KV_TOKENS" "$DSV4_MAX_PREFIX_SESSIONS" \
      "$DSV4_KV_CACHE_BITS" "$DSV4_MAX_PREFIX_BYTES" \
      "$DSV4_PREFILL_STEP_SIZE" || true

    echo -n "Waiting for 2 DeepSeek V4 runner(s) to become Ready..."
    READY=false
    READY_COUNT=0
    for i in {1..600}; do
      READY_COUNT=$(curl -s "$API/state" | jq -r --arg m "$DSV4_MODEL_ID" '
                . as $root
                | ($root.instances | to_entries[]
                   | select(.value.MlxJacclInstance.shardAssignments.modelId == $m or .value.MlxRingInstance.shardAssignments.modelId == $m)
                   | (.value.MlxJacclInstance.shardAssignments.runnerToShard // .value.MlxRingInstance.shardAssignments.runnerToShard) | keys) as $rids
                | [ $rids[] | $root.runners[.] | select(.RunnerReady? != null) ] | length
            ' 2>/dev/null)
      if [ -z "$READY_COUNT" ] || [ "$READY_COUNT" = "null" ]; then READY_COUNT=0; fi
      if [ "$READY_COUNT" -ge 2 ]; then
        echo " READY ($READY_COUNT/2)"
        READY=true
        break
      fi
      echo -n "."
      sleep 2
    done
    if [ "$READY" = false ]; then
      echo ""
      echo "  WARNING: DeepSeek V4 only $READY_COUNT/2 runners reached Ready."
      echo "  Check ~/exo.log on the Studios."
    fi
  fi
fi

# ── Auto-place Qwen3.6-35B-A3B with RDMA (co-hosted alongside DSv4) ──
# DEFAULT ON (2026-06-26). Co-hosts Qwen3.6 (~17.5GB/node) alongside
# DSv4-Flash (~78GB/node) — leaves ~21GB/node headroom (tight but workable
# for the aux/image-model workload Qwen3.6 serves). The fused-GDN guard
# (patches/__init__.py:86dad09f) now auto-skips the Qwen3.5 fused patches
# on Qwen3.6 (tagged qwen3_5_moe but architecturally different GDN) instead
# of crashing at warmup, so co-hosting loads clean on the vanilla MLX path.
# Set QWEN36_ENABLED=0 to keep DSv4 solo (full box for context/working set).
# Qwen3.6 ships MTP weights, so self-speculation is auto-enabled per-instance
# (independent of EXO_SPECULATIVE, which is the DSv4 knob).
if [ "${QWEN36_ENABLED:-1}" = "1" ]; then
  echo ""
  echo "Auto-placing Qwen3.6 ($QWEN36_MODEL_ID) across both Studios via RDMA..."

  EXISTING_QWEN36=$(curl -s "$API/state" | jq -r --arg m "$QWEN36_MODEL_ID" \
    '[.. | objects | select(has("shardAssignments")) | select(.shardAssignments.modelId == $m)] | length' 2>/dev/null)
  if [ -z "$EXISTING_QWEN36" ] || [ "$EXISTING_QWEN36" = "null" ]; then
    EXISTING_QWEN36=0
  fi

  if [ "$EXISTING_QWEN36" -ge 1 ]; then
    echo "  Qwen3.6 instance already running. Skipping."
  else
    create_instance_with_retry "Qwen3.6 35B-A3B" "$QWEN36_MODEL_ID" "Tensor" "MlxJaccl" 2 \
      "$QWEN36_TEMPERATURE" "$QWEN36_TOP_P" "$QWEN36_TOP_K" "$QWEN36_MIN_P" \
      "$QWEN36_PRESENCE_PENALTY" "$QWEN36_REPETITION_PENALTY" \
      "$QWEN36_MAX_KV_TOKENS" "$QWEN36_MAX_PREFIX_SESSIONS" \
      "$QWEN36_KV_CACHE_BITS" "$QWEN36_MAX_PREFIX_BYTES" \
      "$QWEN36_PREFILL_STEP_SIZE" || true

    echo -n "Waiting for 2 Qwen3.6 runner(s) to become Ready..."
    READY=false
    READY_COUNT=0
    for i in {1..180}; do
      READY_COUNT=$(curl -s "$API/state" | jq -r --arg m "$QWEN36_MODEL_ID" '
                . as $root
                | [ $root.instances | to_entries[]
                    | select(.value.MlxJacclInstance.shardAssignments.modelId == $m)
                    | .value.MlxJacclInstance.shardAssignments.runnerToShard | keys[] ] as $rids
                | [ $rids[] | $root.runners[.] | select(.RunnerReady? != null) ] | length
            ' 2>/dev/null)
      if [ -z "$READY_COUNT" ] || [ "$READY_COUNT" = "null" ]; then READY_COUNT=0; fi
      if [ "$READY_COUNT" -ge 2 ]; then
        echo " READY ($READY_COUNT/2)"
        READY=true
        break
      fi
      echo -n "."
      sleep 2
    done
    if [ "$READY" = false ]; then
      echo ""
      echo "  WARNING: Qwen3.6 only $READY_COUNT/2 runners reached Ready."
      echo "  Check ~/exo.log on the Studios."
    fi
  fi
fi

# Final environment export
export IBV_FORK_SAFE=${IBV_FORK_SAFE:-1}

# EXO_LAUNCH_HOLD_SESSION=1: keep the ssh sessions that hold exo open (the trap above stops them, and so exo, when this script ends).
if [ -n "${HOLD_PIDS:-}" ]; then
  echo "EXO_LAUNCH_HOLD_SESSION: holding exo's ssh sessions open (pids:${HOLD_PIDS}); stop this script to stop exo."
  wait
fi
