"""What the controller makes of a device that doesn't answer for a moment: it says nothing about what
is loaded there."""

import pytest

from exo.api.residency.tests.lab import DEEPSEEK, QWEN, S1, S2, Call, Lab, lab

MonkeyPatch = pytest.MonkeyPatch
SPLIT = (QWEN, 2)


async def _answered(it: Lab, call: Call, within: float) -> None:
    await it.until(lambda: call.ended is not None, within, "an answer")


def _begun(it: Lab) -> int:
    """How often something was to be loaded or unloaded"""
    return sum(entry["event"] == "begin" for entry in it.controller.journal.last(200))


async def test_a_device_out_of_reach_for_a_moment_is_not_nothing_loaded(
    monkeypatch: MonkeyPatch,
) -> None:
    """2026-12-24, 03:15: the split home model's other half was out of reach for 11 s. The rules
    took that for "nothing else is loaded", and began to load the guest, which needs both.
    And the next time, however much later, it was given up at once: the time it had been out of
    reach before still counted."""
    async with lab(monkeypatch) as it:
        await it.runs(2)
        await it.seconds(60)
        begun = _begun(it)
        for _ in range(2):
            it.cluster.away.add(S2)
            guest, home = it.call("guest"), it.call("home", 1)
            await it.seconds(11)
            it.cluster.away.clear()
            await _answered(it, home, 60)
            assert home.outcome == "served"
            guest.hang_up()
            await it.seconds(30)
        assert _begun(it) == begun
        assert it.cluster.forms == [SPLIT]
        assert it.controller.journal.alerts == 0


async def test_one_that_is_out_of_reach_again_and_again_is_given_up(
    monkeypatch: MonkeyPatch,
) -> None:
    """A cable with a bad contact: never out for long, and each time every reply is cut short"""
    async with lab(monkeypatch) as it:
        await it.runs(2)
        await it.seconds(600)
        for _ in range(2):
            it.cluster.away.add(S2)
            await it.seconds(4)
            it.cluster.away.clear()
            await it.seconds(120)
        assert it.cluster.forms == [SPLIT]
        it.cluster.away.add(S2)
        await it.seconds(4)
        it.cluster.away.clear()
        await it.until(
            lambda: it.cluster.forms == [SPLIT, (QWEN, 1)], 60, "whole from there on"
        )


@pytest.mark.parametrize("answers_again", [True, False])
async def test_an_unload_waits_for_a_device_that_does_not_answer(
    monkeypatch: MonkeyPatch, answers_again: bool
) -> None:
    """The drop comes as the home model is unloaded for the guest: what its device doesn't say
    is no proof that the runner there is gone"""
    async with lab(monkeypatch) as it:
        await it.runs(2)
        await it.seconds(40)
        it.cluster.exit_seconds[QWEN] = 15.0
        guest = it.call("guest")
        await it.until(
            lambda: it.controller.transition is not None
            and it.controller.transition.phase == "unloading",
            60,
            "unloading",
        )
        it.cluster.mute.add(S2)
        # The one on this device is gone already
        here = it.cluster.processes[S1]
        here.update(dict.fromkeys(here, it.now()))
        await it.seconds(5)
        moving = it.controller.transition
        assert moving is not None and moving.phase == "unloading"
        if answers_again:
            await it.seconds(6)
            it.cluster.mute.clear()
            await _answered(it, guest, 400)
            assert guest.outcome == "served"
            assert it.loaded() == {DEEPSEEK: 1}
        else:
            # It was no drop: then the device is out of the cluster, and that is known
            it.cluster.lose(S2)
            it.cluster.mute.clear()
            await it.runs(1, 300)
            assert guest.outcome == "device_away"
        assert it.controller.journal.alerts == 0
