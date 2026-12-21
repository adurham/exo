#!/bin/bash
# Live pool counters of both Studios (one line each) - run twice a few seconds apart to read rates.
S1="$HOME/.hermes/bin/s1"
PY='import json,sys,time; d=json.load(open(sys.argv[1])); print("age %.0fs calls %d hits %d misses %d (miss %.3f) first_touch %d evict %d | decode read %.1fs write %.1fs sync %.1fs | prefill fills %d experts %d copied %d read %d read_s %.1f write_s %.1f | GiB %.1f" % (time.time()-d["time"], d["calls"], d["hits"], d["misses"], d["miss_rate"], d["first_touch"], d["evictions"], d["read_s"], d["write_s"], d["sync_s"], d["prefill_calls"], d["prefill_experts"], d["prefill_copied"], d["prefill_read"], d["prefill_read_s"], d["prefill_write_s"], d["bytes_read"]/2**30))'
echo "S1: $("$S1" "f=\$(ls -t ~/exo-r1-traces/stream_stats_rank*.json | head -1); python3 -c '$PY' \$f" 2>&1 | tail -1)"
echo "S2: $(ssh -o BatchMode=yes macstudio-m4-2 "f=\$(ls -t ~/exo-r1-traces/stream_stats_rank*.json | head -1); python3 -c '$PY' \$f" 2>&1 | tail -1)"
