"""GPU clock pre-warm: sized from the env knob, rate-limited, numerically inert, and it never raises."""

from __future__ import annotations

import time

import mlx.core as mx
import pytest

from exo.worker.engines.mlx.dsv41 import gpu_prewarm as gp


def test_the_knob(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXO_DSV41_PREWARM_MS", raising=False)
    assert gp.prewarm_ms() == 150.0
    for raw, want in (("0", 0.0), ("off", 0.0), ("", 0.0), ("junk", 0.0), ("40", 40.0), ("5000", 1000.0), ("-3", 0.0)):
        monkeypatch.setenv("EXO_DSV41_PREWARM_MS", raw)
        assert gp.prewarm_ms() == want, raw


def test_kick_sizes_the_chain_and_rate_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gp, "_N", 64)                       # CPU-test sized; the arithmetic is the same
    monkeypatch.setenv("EXO_DSV41_PREWARM_MS", "130")
    w = gp.GpuPrewarm()
    assert w.kick() == 10                                   # 130 ms at 13 ms per matmul
    assert w.kick() == 0                                    # inside MIN_GAP_S: the GPU is already hot
    assert w.kicks == 1
    monkeypatch.setattr(gp, "MIN_GAP_S", 0.0)
    assert w.kick() == 10 and w.kicks == 2


def test_disabled_does_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_DSV41_PREWARM_MS", "0")
    w = gp.GpuPrewarm()
    assert w.kick() == 0 and w._operand is None and w.kicks == 0


def test_the_chain_stays_finite_and_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gp, "_N", 128)
    monkeypatch.setenv("EXO_DSV41_PREWARM_MS", "260")
    w = gp.GpuPrewarm()
    assert w.kick() == 20
    mx.eval(w._keep)
    assert bool(mx.all(w._keep == 1.0).item())              # ones @ ones / N == ones, at every step


def test_a_failure_is_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_DSV41_PREWARM_MS", "50")

    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("no gpu")

    monkeypatch.setattr(mx, "async_eval", boom)
    monkeypatch.setattr(gp, "_N", 32)
    w = gp.GpuPrewarm()
    t0 = time.monotonic()
    assert w.kick() == 0 and w.kicks == 0 and time.monotonic() - t0 < 5.0
