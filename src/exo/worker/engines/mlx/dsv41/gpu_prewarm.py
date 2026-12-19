"""GPU clock pre-warm at request pickup (``EXO_DSV41_PREWARM_MS``, default 150 ms; ``0`` disables).

A delta prefill on a Studio starts with the GPU idle at its lowest clock. Power sampling (``powermetrics``, 10 ms) shows the first second of a prefill running at ~60% residency / ~1.1 GHz instead of
~1.5 GHz, and the per-layer profile (``EXO_PREFILL_LAYER_PROF``) shows the first fenced pair of layers taking 680 ms against 280 ms of GPU work: ~0.4 s per turn spent waiting for the clock.

Between the moment a request is picked up and the first prefill kernel, the CPU renders the chat template and tokenizes the prompt (0.15-0.6 s) while the GPU sits idle. This module submits a short chain
of big bf16 matmuls (``mx.async_eval``, never waited on) at pickup so the governor ramps during that CPU work. It is pure arithmetic on a constant operand: no collectives, no model state, no
effect on any output. A kick within ``MIN_GAP_S`` of the previous one is skipped (the GPU is already hot).
"""

from __future__ import annotations

import os
import time
from typing import Any

#: Matmul size and the time one costs at full clock on an M4 Max (4096^3 bf16 ~ 137 GFLOP ~ 12-14 ms).
_N = 4096
_MS_PER_MATMUL = 13.0
MIN_GAP_S = 2.0
_OFF = ("", "0", "false", "off", "no")


def prewarm_ms() -> float:
    raw = os.environ.get("EXO_DSV41_PREWARM_MS", "150").strip().lower()
    if raw in _OFF:
        return 0.0
    try:
        return max(0.0, min(float(raw), 1000.0))
    except ValueError:
        return 0.0


class GpuPrewarm:
    def __init__(self) -> None:
        self._operand: Any = None
        self._keep: Any = None
        self._last_kick = float("-inf")
        self.kicks = 0

    def kick(self) -> int:
        """Submit the burst; returns the number of matmuls queued (0 when disabled, too soon after the last kick, or on any failure)."""
        ms = prewarm_ms()
        now = time.monotonic()
        if ms <= 0.0 or now - self._last_kick < MIN_GAP_S:
            return 0
        try:
            import mlx.core as mx

            if self._operand is None:
                self._operand = mx.ones((_N, _N), dtype=mx.bfloat16)
                mx.eval(self._operand)
            n = max(1, round(ms / _MS_PER_MATMUL))
            x = self._operand
            scale = mx.array(1.0 / _N, dtype=mx.bfloat16)          # ones @ ones = N per element; scaled back to 1.0 so the chain stays finite (powers of two: exact in bf16)
            for _ in range(n):
                x = (x @ self._operand) * scale
            mx.async_eval(x)
            self._keep = x                                         # the previous burst's array is released here, long after it finished
            self._last_kick = now
            self.kicks += 1
            return n
        except Exception:  # noqa: BLE001 - an optimisation: never fail a request over it
            return 0


PREWARM = GpuPrewarm()
