#!/usr/bin/env python3
"""freeze_probe.py MODE -- small-scale test of the residency pin's premise, measured with residency_counter.dylib.

MODE: nofreeze | freeze | freeze_clear | shim
  nofreeze      weights-like arrays, then churn; counts the add/remove calls an unfrozen set takes.
  freeze        same, but mx.set_wired_limit(mx.get_active_memory()) between them (what the pin did so far).
  freeze_clear  same, but mx.synchronize() + mx.clear_cache() first, so freed-but-cached buffers are not in the set when the limit lands.
  shim          synchronize + clear_cache, then the interposer's own freeze: ctypes.CDLL(<the injected dylib>).rc_freeze(); MLX's capacity is left alone. The claim: fwd_* (calls forwarded to Apple
                since the freeze) stay 0 while skip_* count what MLX would have sent.

Run on a Mac Studio:
  MLX_RESIDENCY_SETS=1 MLX_RESIDENCY_SET_MAX_PCT=100 DYLD_INSERT_LIBRARIES=/path/residency_counter.dylib python freeze_probe.py freeze
Prints the counter deltas for (setup -> freeze call) and (freeze call -> after churn). The pin's claim is: the second delta is 0 for add/rm/commit.
"""
import os
import sys
import time

import mlx.core as mx

mode = sys.argv[1] if len(sys.argv) > 1 else "freeze"
LOG = "/tmp/residency_counter_%d.log" % os.getpid()
KEYS = ("add", "rm", "commit", "req", "end", "int_add", "int_rm", "int_commit", "skip_add", "skip_rm", "skip_commit", "fwd_add", "fwd_rm", "fwd_commit")


def counters():
    time.sleep(6.5)  # the reporter wakes every 5 s
    last = [ln for ln in open(LOG).read().splitlines() if " add=" in ln][-1]
    d = dict(kv.split("=", 1) for kv in last.split() if "=" in kv)
    return {k: int(d.get(k, 0)) for k in KEYS}


def diff(a, b):
    return {k: b[k] - a[k] for k in KEYS}


mx.set_cache_limit(1 << 30)
# like the engine: the wired limit (= the residency set's capacity) is the recommended working set from the start, until the freeze lowers it
mx.set_wired_limit(int(mx.metal.device_info()["max_recommended_working_set_size"]))
W = [mx.random.normal((2048, 2048)) for _ in range(12)]  # weights-like: 12 x 16 MiB
mx.eval(W)
mx.synchronize()
c0 = counters()
info = ""
if mode == "shim":
    import ctypes

    mx.synchronize()
    mx.clear_cache()
    lib = ctypes.CDLL(os.environ["DYLD_INSERT_LIBRARIES"])
    lib.rc_freeze()
    info = "shim freeze: rc_is_frozen=%d live=%d (MLX capacity untouched: %.2f GB)" % (lib.rc_is_frozen(), lib.rc_live(), mx.metal.device_info()["max_recommended_working_set_size"] / 1e9)
if mode in ("freeze", "freeze_clear"):
    if mode == "freeze_clear":
        mx.synchronize()
        mx.clear_cache()
    active = mx.get_active_memory()
    prev = mx.set_wired_limit(active)
    info = "wired limit %.2f -> %.4f GB (active %.0f MiB, cache %.0f MiB)" % (prev / 1e9, active / 1e9, active / 1048576, mx.get_cache_memory() / 1048576)
c1 = counters()
held = []
for i in range(400):  # churn: varied shapes, a few held at a time, the rest freed (fresh buffers whenever the cache misses)
    n = 512 + (i * 37) % 900
    y = mx.random.normal((n, 1024))
    y = y @ y.T
    mx.eval(y)
    held.append(y)
    if len(held) > 6:
        held.pop(0)
mx.synchronize()
c2 = counters()
print("%-12s %s" % (mode, info))
print("%-12s setup -> freeze call : %s" % (mode, diff(c0, c1)))
print("%-12s freeze call -> churn : %s" % (mode, diff(c1, c2)))
