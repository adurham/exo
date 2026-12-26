# pyright: reportAny=false
"""Keeps the GPUs of a model split by layers awake while one reply has them to itself (adurham
fork).

Each GPU then waits for the other one for half of the time. On an M4 Max, a GPU that has had
nothing to do for 6 ms needs 0.4 to 0.6 ms longer to start than one that has waited for 3 ms or
less, and a step has two such starts, of 13 ms in all (2026-12-25). So the GPU gets something to do
for the first part of each wait: a loop on a single one of its threads. It is over well before the
other node's half can be there, it is on the GPU's own queue, and nobody reads what it computes: it
can delay a step, but not change it. How long it has to be follows from how long the steps are.
"""

import os
import time
from collections import deque
from functools import lru_cache
from typing import Any, Final, final

import mlx.core as mx

# The longest that a GPU may have nothing to do, in ms, as far as this can see to it. 0: it isn't
# kept awake
NAP: Final = "EXO_PP_LONGEST_NAP_MS"
# No loop is longer than this many ms, however long the steps are
_LONGEST: Final = 12.0
# The first node starts later than it ends by about so much more than the second one: that one
# also has the LM head, and the first node's host has to get and look up the token first
_LATER_MS: Final = 0.9
_LOOP: Final = """
    uint x = rounds + thread_position_in_grid.x + 1;
    for (uint i = 0; i < rounds; i++) {
      x ^= x << 13;
      x ^= x >> 17;
      x ^= x << 5;
    }
    out[thread_position_in_grid.x] = x;
"""


def longest_nap() -> float:
    return max(0.0, float(os.environ.get(NAP, "0")))


@final
class Awake:
    """For one group of replies. `step` is called when the tokens of a step are there, and says how
    long the GPU has to be kept busy, in ms: `busy_for`, from when it has done its half (the first
    node), or from now on (the second one)."""

    def __init__(self, *, is_first: bool) -> None:
        self._nap = longest_nap() if mx.metal.is_available() else 0.0
        self._later = _LATER_MS if is_first else -_LATER_MS
        self._last: float | None = None
        # Of the last steps, in ms. The shortest one counts: a prompt that is read in between
        # makes a step long, and a loop that is too long would delay the next one
        self._steps: deque[float] = deque(maxlen=8)
        self.busy_for = 0.0

    def step(self, *, alone: bool) -> float:
        self.busy_for = self._step(alone=alone)
        return self.busy_for

    def _step(self, *, alone: bool) -> float:
        now = time.perf_counter()
        last, self._last = self._last, now if alone else None
        if not alone or self._nap <= 0.0:
            self._steps.clear()
            return 0.0
        if last is not None:
            self._steps.append((now - last) * 1000)
        if len(self._steps) < 3:
            return 0.0
        idle = min(self._steps) / 2 + self._later
        return min(max(0.0, idle - self._nap), _LONGEST)


@lru_cache(maxsize=1)
def _kernel() -> Any:
    return mx.fast.metal_kernel(
        name="exo_awake", input_names=["rounds"], output_names=["out"], source=_LOOP
    )


def _loop(rounds: int) -> mx.array:
    return _kernel()(
        inputs=[mx.array(rounds, dtype=mx.uint32)],
        grid=(1, 1, 1),
        threadgroup=(1, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.uint32],
    )[0]


def keep_busy(milliseconds: float) -> None:
    """Gives the GPU a loop that takes about so long, behind what it has to do already"""
    if milliseconds > 0.0:
        mx.async_eval(_loop(int(milliseconds * _rounds_per_ms())))


@lru_cache(maxsize=1)
def _rounds_per_ms() -> float:
    """How many rounds of the loop take a ms: measured once, with two lengths, so that what comes
    on top of the loop itself doesn't count"""

    def shortest(rounds: int) -> float:
        took: list[float] = []
        for _ in range(3):
            began = time.perf_counter()
            mx.eval(_loop(rounds))
            took.append(time.perf_counter() - began)
        return min(took)

    few, many = 100_000, 600_000
    shortest(few)
    return (many - few) / max((shortest(many) - shortest(few)) * 1000, 0.1)
