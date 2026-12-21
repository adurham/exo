#!/usr/bin/env python3
"""Same work, different launch context. Prints ONE json line: thread QoS class, single-thread CPU loop, MLX small-op latency (CPU-submission bound, like
decode), MLX big matmul throughput (GPU bound). Run with the lane's interpreter; ~15 s, ~2 GiB of GPU memory.

  plewin_ctxbench.py LABEL
"""
import ctypes
import json
import os
import sys
import time

import mlx.core as mx

label = sys.argv[1]
libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libc.pthread_self.restype = ctypes.c_void_p
qos, rel = ctypes.c_int(0), ctypes.c_int(0)
libc.pthread_get_qos_class_np(ctypes.c_void_p(libc.pthread_self()), ctypes.byref(qos), ctypes.byref(rel))
NAMES = {0x21: "user-interactive", 0x19: "user-initiated", 0x15: "default", 0x11: "utility", 0x09: "background", 0x00: "unspecified"}

best_cpu = 1e9
for _ in range(3):
    t = time.perf_counter()
    s = 0
    for i in range(6_000_000):
        s += i * i % 7
    best_cpu = min(best_cpu, time.perf_counter() - t)

a = mx.ones((256, 256), dtype=mx.bfloat16)
mx.eval(a)
for _ in range(100):
    mx.eval(a @ a)
best_small = 1e9
for _ in range(3):
    t = time.perf_counter()
    for _ in range(1500):
        mx.eval(a @ a)
    best_small = min(best_small, (time.perf_counter() - t) / 1500 * 1e6)

x = mx.random.normal((4096, 4096)).astype(mx.bfloat16)
mx.eval(x)
mx.eval([x @ x for _ in range(4)])
best_gpu = 1e9
for _ in range(3):
    t = time.perf_counter()
    mx.eval([x @ x for _ in range(40)])
    best_gpu = min(best_gpu, time.perf_counter() - t)

print(
    json.dumps(
        {
            "label": label,
            "qos": NAMES.get(qos.value, hex(qos.value)),
            "nice": os.nice(0),
            "ppid": os.getppid(),
            "cpu_loop_s": round(best_cpu, 3),
            "mlx_small_op_us": round(best_small, 1),
            "gpu_matmul_tflops": round(40 * 2 * 4096**3 / best_gpu / 1e12, 2),
            "env_has_TMPDIR": "TMPDIR" in os.environ,
            "env_has_LANG": "LANG" in os.environ,
        }
    ),
    flush=True,
)
