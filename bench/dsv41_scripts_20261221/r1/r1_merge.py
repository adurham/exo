#!/usr/bin/env python3
"""Merge several traced runs into one dataset the simulator can read.

  r1_merge.py <out_dir> <trace.bin>:<requests.jsonl>[:<exclude chains, comma separated>] ...

Each input is one rank-0 trace file with the requests.jsonl whose byte offsets index into it. The output directory gets trace_rank0.bin
(the inputs concatenated, in order) and requests.jsonl (every request, offsets shifted by the sizes of the files before it). Conversations
named in an input's exclude list are dropped from that input (use it for a conversation traced in two passes: the second copy would meet a
cache the first one already warmed). The simulator's cache is carried across requests in file order, as a lane serving several sessions would.
"""
import json
import os
import sys


def main() -> int:
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    shift = 0
    n_in = n_out = 0
    with open(os.path.join(out, "trace_rank0.bin"), "wb") as tf, open(os.path.join(out, "requests.jsonl"), "w") as rf:
        for spec in sys.argv[2:]:
            parts = spec.split(":")
            trace, reqs = parts[0], parts[1]
            exclude = set(parts[2].split(",")) if len(parts) > 2 and parts[2] else set()
            size = os.path.getsize(trace)
            kept = 0
            for ln in open(reqs):
                r = json.loads(ln)
                n_in += 1
                if r.get("error") or "off_before" not in r or r["chain"] in exclude:
                    continue
                for key in ("off_before", "off_after"):
                    r[key] = {k: v + shift for k, v in r[key].items()}
                r["source"] = os.path.basename(os.path.dirname(os.path.abspath(reqs)))
                rf.write(json.dumps(r) + "\n")
                kept += 1
                n_out += 1
            with open(trace, "rb") as src:
                while True:
                    chunk = src.read(1 << 24)
                    if not chunk:
                        break
                    tf.write(chunk)
            print(f"{trace}: {size} bytes, kept {kept} requests (excluded chains: {sorted(exclude) or '-'})")
            shift += size
    print(f"merged {n_out} of {n_in} requests into {out} ({shift} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
