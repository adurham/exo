#!/usr/bin/env python3
"""vm_sampler.py OUTFILE [INTERVAL_S=0.2]: cumulative macOS VM counters (vm_stat) with an epoch stamp, one JSON line per sample, until killed.

Run on a Studio while a probe runs; stall_report.py differences the counters across a round's wall window (translation faults, zero-fill, compressions,
decompressions, pageins/outs, swap) to tell fresh-page touching from compressor traffic from paging."""
import json
import re
import subprocess
import sys
import time

KEYS = {
    "Pages free": "free", "Pages active": "active", "Pages inactive": "inactive", "Pages wired down": "wired", "Pages purgeable": "purgeable",
    "Translation faults": "faults", "Pages zero filled": "zerofill", "Pages copy-on-write": "cow", "Pages stored in compressor": "stored",
    "Pages occupied by compressor": "occupied", "Decompressions": "decomp", "Compressions": "comp", "Pageins": "pageins", "Pageouts": "pageouts",
    "Swapins": "swapins", "Swapouts": "swapouts", "Pages reactivated": "reactivated", "Pages purged": "purged",
}


def sample():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    row = {"t": round(time.time(), 3)}
    for ln in out.splitlines():
        m = re.match(r'"?([^":]+)"?:\s+(\d+)\.?', ln)
        if m and m[1] in KEYS:
            row[KEYS[m[1]]] = int(m[2])
    return row


def main():
    path = sys.argv[1]
    iv = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
    with open(path, "a", buffering=1) as f:
        while True:
            f.write(json.dumps(sample()) + "\n")
            time.sleep(iv)


if __name__ == "__main__":
    main()
