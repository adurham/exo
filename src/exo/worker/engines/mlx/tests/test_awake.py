# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownLambdaType=false
# pyright: reportUnknownArgumentType=false
"""How long a GPU that waits for the other node's half of a step is kept busy: never so long that
the loop is still at work when that half is there."""

import pytest

from exo.worker.engines.mlx.generator import awake
from exo.worker.engines.mlx.generator.awake import Awake


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = [100.0]
    monkeypatch.setattr(awake.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(awake.mx.metal, "is_available", lambda: True)
    monkeypatch.setenv(awake.NAP, "2")
    return now


def _after(clock: list[float], it: Awake, *steps: float, alone: bool = True) -> float:
    said = 0.0
    for step in steps:
        clock[0] += step / 1000
        said = it.step(alone=alone)
    return said


# How long the GPU waits in a step of so many ms, as measured with one reply: 0.35 ms until the
# first node's GPU starts, then the half of it, and the LM head's 1.6 ms on the second one
@pytest.mark.parametrize("step", [6.0, 9.0, 12.5, 20.0, 45.0])
def test_the_loop_ends_before_the_other_half_is_there(
    clock: list[float], step: float
) -> None:
    half = (step - 0.35 - 1.6 - 0.4) / 2
    waits = {True: half + 1.6 + 0.4 + 0.35, False: 0.35 + half + 0.2}
    for is_first, wait in waits.items():
        busy = _after(clock, Awake(is_first=is_first), 0, *[step] * 6)
        assert busy < wait - 1.0
        if 9.0 <= step <= 20.0:
            assert wait - busy < 3.0, "it falls asleep all the same"


def test_a_long_step_among_short_ones_makes_no_long_loop(clock: list[float]) -> None:
    """A prompt is read in between: the next step is as short as any"""
    it = Awake(is_first=False)
    usual = _after(clock, it, 0, *[12.5] * 4)
    assert 2.0 < usual < 4.0
    assert _after(clock, it, 400) == pytest.approx(usual)
    assert _after(clock, it, *[400] * 8) == awake._LONGEST
    # And a short one counts at once
    assert _after(clock, it, 6.4) < 1.0


def test_only_one_that_is_alone_waits(
    clock: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    it = Awake(is_first=True)
    assert _after(clock, it, 0, 12.5, 12.5) == 0.0, "it doesn't know yet"
    assert _after(clock, it, 12.5) > 3.0
    assert _after(clock, it, 12.5, alone=False) == 0.0
    assert _after(clock, it, 12.5, 12.5, 12.5) == 0.0, "what was before is forgotten"
    assert _after(clock, it, 12.5) > 3.0
    monkeypatch.setenv(awake.NAP, "0")
    assert _after(clock, Awake(is_first=True), 0, *[12.5] * 6) == 0.0


def test_nothing_to_do_is_nothing_for_the_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    rounds: list[int] = []
    monkeypatch.setattr(awake, "_loop", lambda n: rounds.append(n) or [])
    monkeypatch.setattr(awake, "_rounds_per_ms", 1000.0)
    monkeypatch.setattr(awake.mx, "async_eval", lambda _: None)
    awake.keep_busy(0.0)
    assert rounds == []
    awake.keep_busy(2.5)
    assert rounds == [2500]
    awake.keep_busy(1e9)
    assert rounds[1:] == [int(awake._LONGEST * 1000)]
    monkeypatch.setattr(awake, "_rounds_per_ms", 0.0)
    awake.keep_busy(2.5)
    assert len(rounds) == 2


@pytest.mark.parametrize(
    ("measured", "believed"),
    [(58_000.0, True), (3e6, False), (0.0, False), (900.0, False)],
)
def test_only_a_likely_speed_of_the_loop_is_believed(
    clock: list[float],
    monkeypatch: pytest.MonkeyPatch,
    measured: float,
    believed: bool,
) -> None:
    """Else it may be at work for much longer than it should, on the GPU's own queue"""
    monkeypatch.setattr(awake, "_rounds_per_ms", 5.0)
    monkeypatch.setattr(awake, "_measured", lambda: measured)
    awake.calibrate()
    assert awake._rounds_per_ms == (measured if believed else 0.0)
    monkeypatch.setenv(awake.NAP, "0")
    awake.calibrate()
    assert awake._rounds_per_ms == 0.0
