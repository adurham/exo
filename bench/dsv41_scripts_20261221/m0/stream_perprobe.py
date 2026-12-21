#!/usr/bin/env python3
"""Per-probe view of a streaming configuration: speed next to the pool counters of that probe (per pass and per token).

  stream_perprobe.py /mnt/vault/dsv41-1214-m0/window/stream/S226 [...more config dirs]

A decode pass (one verify, ~2.85 tokens with DSpark) visits 40 layers, so layer-passes / 40 = passes. Prefill fills are per layer per chunk.
"""
from __future__ import annotations

import json
import os
import sys


def main() -> int:
    for d in sys.argv[1:]:
        res = {}
        p = os.path.join(d, "results.jsonl")
        if os.path.exists(p):
            for ln in open(p):
                r = json.loads(ln)
                res[r["id"]] = r
        stats = json.load(open(os.path.join(d, "pool_stats.json"))) if os.path.exists(os.path.join(d, "pool_stats.json")) else {}
        print(f"== {os.path.basename(d.rstrip('/'))}")
        print(f"{'probe':13} {'tok/s':>6} {'late':>6} {'out':>4} | {'passes':>6} {'miss/pass':>9} {'rd ms/pass':>10} {'wr ms/pass':>10} {'sync ms/pass':>12} {'first-touch %':>13} | {'fills':>5} {'copied':>6} {'read':>5} {'rd s':>6} {'wr s':>6}")
        for pid, r in res.items():
            per = stats.get(pid, {})
            s = per.get("1") or per.get("2")
            if not s:
                print(f"{pid:13} {r.get('decode_tps') or 0:6.1f} {r.get('decode_tps_late') or 0:6.1f} {r.get('completion_tokens') or 0:4d} | (no pool statistics)")
                continue
            passes = max(1, s["calls"] / 40)
            ft = s.get("first_touch", 0)
            print(
                f"{pid:13} {r.get('decode_tps') or 0:6.1f} {r.get('decode_tps_late') or 0:6.1f} {r.get('completion_tokens') or 0:4d} | {passes:6.0f} {s['misses'] / passes:9.1f} "
                f"{s['read_s'] / passes * 1e3:10.1f} {s['write_s'] / passes * 1e3:10.1f} {s['sync_s'] / passes * 1e3:12.1f} {ft / max(1, s['misses']) * 100 if s['misses'] else 0:13.0f} | "
                f"{s['prefill_calls']:5d} {s['prefill_copied']:6d} {s['prefill_read']:5d} {s['prefill_read_s']:6.1f} {s['prefill_write_s']:6.1f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
