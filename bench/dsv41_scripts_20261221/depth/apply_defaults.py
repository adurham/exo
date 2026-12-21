#!/usr/bin/env python3
"""apply_defaults.py START_CLUSTER_SH [--affine 0|1] [--agree coord|main] -- make the validated DSv4.1-lane settings the DEFAULTS of start_cluster.sh. Idempotent.

Two edits and nothing else:
  1. the BEGIN / END FINAL DEFAULTS block of assign-if-unset lines (``: "${VAR=value}"``), inserted before the zenoh-namespace comment (replaced in place when it is already there);
  2. EXO_PREFILL_STEP_SIZE 2048 -> 4096 (the rest of that line, the old measurements, stays as history).
Every defaulted variable is already forwarded to both ranks by the EXO_ENV lines further down (verify_defaults.py checks that), so no forwarding code changes here.
"""
import argparse
import re
import sys

BEGIN = "# ===== BEGIN FINAL DEFAULTS (2026-12-19) ====="
END = "# ===== END FINAL DEFAULTS ====="
ANCHOR = "# 2026-06-04: libp2p -> zenoh migration (exo #2132) renamed this env var."
STEP_OLD = ': "${EXO_PREFILL_STEP_SIZE:=2048}" # 2026-10-06 RETESTED, REVERTED:'
STEP_NEW = (': "${EXO_PREFILL_STEP_SIZE:=4096}" # 2026-12-19 FLIPPED to 4096 (two reps per size at 491K: mean client prefill rate 291 -> 310 tok/s, a ~1.8K-row delta is one chunk either way; peak 110.2 GiB under the '
            '111.3 GiB gc trigger; forced-output prompts give the same text at 3.86 vs 3.85 tok/round; dsv41/session.py::choose_prefill_step still caps the step at EXO_PREFILL_TRANSIENT_BUDGET_MB / offset, so deeper '
            'sessions fall back by themselves). Earlier: 2026-10-06 RETESTED, REVERTED:')

BLOCK = """# ===== BEGIN FINAL DEFAULTS (2026-12-19) =====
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
: "${EXO_DSV41_GATE_AGREE=@AGREE@}"           # how the two ranks agree on the gated width: coord = the TCP coord group, main = one tiny all_sum on the model group
: "${DSV41_RMS_SPLIT=1}"                      # RMSNorm in 3 kernels instead of 4: bit-identical (32 tests on CPU + Metal; the arm: texts 21/21 identical), round 73.0 -> 72.4 ms
: "${DSV41_GATE_COMPILE=1}"                  # the MoE router scoring in one kernel: bit-identical, shipped together with the line above
: "${DSV41_AFFINE_FUSE=@AFFINE@}"             # the affine dense launch diet (bit-identical on Metal); 1 only when its lane arm proved identical texts and a shorter round
# ===== END FINAL DEFAULTS =====
"""


def apply(text: str, affine: str, agree: str) -> str:
    block = BLOCK.replace("@AGREE@", agree).replace("@AFFINE@", affine)
    if BEGIN in text:
        text, n = re.subn(re.escape(BEGIN) + r".*?" + re.escape(END) + r"\n", lambda _m: block, text, count=1, flags=re.S)
        if n != 1:
            raise SystemExit("apply_defaults: found the BEGIN marker but not a matching END marker")
    else:
        if text.count(ANCHOR) != 1:
            raise SystemExit("apply_defaults: the insertion anchor is not unique / missing: %r" % ANCHOR)
        text = text.replace(ANCHOR, block + ANCHOR, 1)
    if STEP_OLD in text:
        text = text.replace(STEP_OLD, STEP_NEW, 1)
    elif ': "${EXO_PREFILL_STEP_SIZE:=4096}"' not in text:
        raise SystemExit("apply_defaults: the EXO_PREFILL_STEP_SIZE default line is neither the old nor the new form")
    return text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--affine", choices=("0", "1"), default="0")
    ap.add_argument("--agree", choices=("coord", "main"), default="coord")
    a = ap.parse_args()
    old = open(a.path).read()
    new = apply(old, a.affine, a.agree)
    if new == old:
        print("apply_defaults: already up to date (affine=%s agree=%s)" % (a.affine, a.agree))
        return 0
    open(a.path, "w").write(new)
    print("apply_defaults: wrote %s (affine=%s agree=%s): %+d lines" % (a.path, a.affine, a.agree, new.count("\n") - old.count("\n")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
