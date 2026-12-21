#!/bin/bash
# jaccl_bench_run.sh LABEL [VAR=VAL ...] -- run depth/jaccl_bench.py on BOTH Studios at once (lane must be stopped; run it on the Linux box).
#   rank 0 = Studio 1 (EXO_STABLE_RANK_ORDER), rank 1 = Studio 2, device matrix as the exo runner builds it ([[null,"rdma_en4"],["rdma_en3",null]]).
#   JACCL_LIB_DIR=/tmp/jaccl_new (optional, in the env list) -> DYLD_LIBRARY_PATH on both ranks: test a freshly built libjaccl.dylib without touching the venv.
# Output: the rank-0 report, then the per-phase summary of the rank-0 JACCL_TRACE_TIMING trace (pre / loop / reduce us of the 18 MB calls).
LABEL="$1"; shift
D="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"   # this dir (bench/dsv41_scripts_20261221/depth in the exo-tap snapshot)
S1="$HOME/.hermes/bin/s1"
S2="ssh -o BatchMode=yes -o IdentitiesOnly=yes macstudio-m4-2"
PY=/Users/adam.durham/repos/exo/.venv/bin/python
PORT=$((52000 + RANDOM % 3000))
COORD="192.168.86.77:$PORT"
IBV='[[null, "rdma_en4"], ["rdma_en3", null]]'
BASEENV="MLX_JACCL_RELIABLE_INFLIGHT=8 MLX_JACCL_RELIABLE_DATA=1 MLX_JACCL_RELIABLE_MAX_SZ=2 MLX_JACCL_RELIABLE_IDLE_US=0 MLX_JACCL_RELIABLE_OPTIMISTIC=1 JACCL_TRACE_CALLS=1 JACCL_TRACE_TIMING=1"
EXTRA="$*"
DYLD=""
for kv in $EXTRA; do case "$kv" in JACCL_LIB_DIR=*) DYLD="DYLD_LIBRARY_PATH=${kv#JACCL_LIB_DIR=}";; esac; done
OUT=$HOME/.hermes/cache/scratch/jb_$LABEL
mkdir -p "$OUT"
for H in "$S1" "$S2"; do
  $H "echo '$IBV' > /tmp/ibv_bench.json; rm -f /tmp/jaccl_trace_rank_*_color0_pid*.log"
done
scp -q -o IdentitiesOnly=yes "$D/jaccl_bench.py" macstudio-m4-2:/tmp/jaccl_bench.py
$S1 "cat > /tmp/jaccl_bench.py" < "$D/jaccl_bench.py"
run_rank() {  # rank, ssh-cmd
  R=$1; shift
  "$@" "cd /tmp && env MLX_RANK=$R MLX_IBV_DEVICES=/tmp/ibv_bench.json MLX_JACCL_COORDINATOR=$COORD $BASEENV $EXTRA $DYLD BENCH_MB=${BENCH_MB:-1,4,18.2,18.2} BENCH_REPS=${BENCH_REPS:-60} timeout 240 $PY /tmp/jaccl_bench.py" > "$OUT/rank$R.out" 2>&1
  echo "rank$R rc=$?" >> "$OUT/rc.txt"
}
: > "$OUT/rc.txt"
run_rank 0 $S1 &
sleep 1
run_rank 1 $S2 &
wait
cat "$OUT/rc.txt"
grep -v '^\[jaccl-v2\]' "$OUT/rank0.out" | tail -n 12 | cut -c1-220
grep -i 'error\|exception\|Traceback' "$OUT/rank0.out" "$OUT/rank1.out" | head -5 | cut -c1-200
# per-phase summary of the trace (18 MB calls only)
$S1 "f=\$(ls -t /tmp/jaccl_trace_rank_*_color0_pid*.log | head -1); cat \$f" > "$OUT/trace0.log" 2>/dev/null
$S2 "f=\$(ls -t /tmp/jaccl_trace_rank_*_color0_pid*.log | head -1); cat \$f" > "$OUT/trace1.log" 2>/dev/null
python3 - "$OUT/trace0.log" "$OUT/trace1.log" <<'EOF'
import re, statistics as st, sys
pat = re.compile(r"^(\d+)\t(\S+)\t(\d+)\ttransport_us=([\d.]+)(?:\tpre_us=([\d.]+)\tloop_us=([\d.]+)\tred_us=([\d.]+)(?:\taor=(\d+)\tpolls=(\d+)\tempty=(\d+))?)?")
def load(p):
    return [m.groups() for m in (pat.match(l) for l in open(p, errors="replace")) if m]
for rk, p in enumerate(sys.argv[1:]):
    rows = [r for r in load(p) if int(r[2]) >= 8 << 20]
    if not rows:
        print("rank%d: no big calls" % rk); continue
    tr = [float(r[3]) for r in rows]
    line = "rank%d: %d big calls, transport median %.0f us mean %.0f" % (rk, len(rows), st.median(tr), st.mean(tr))
    if rows[0][4] is not None:
        pre = [float(r[4]) for r in rows]; lp = [float(r[5]) for r in rows]; rd = [float(r[6]) for r in rows]
        line += " | pre median %.0f loop median %.0f reduce median %.0f us" % (st.median(pre), st.median(lp), st.median(rd))
        if rows[0][7] is not None:
            modes = {}
            for r_ in rows:
                modes[r_[7]] = modes.get(r_[7], 0) + 1
            polls = sum(int(r_[8]) for r_ in rows); empty = sum(int(r_[9]) for r_ in rows)
            line += " | aor modes %s | polls/call %.0f empty %.0f%%" % (modes, polls / len(rows), 100.0 * empty / max(polls, 1))
    print(line)
EOF
