# pyright: reportPrivateUsage=false
"""A device that went without a word (its power, its network) is in the cluster for some seconds more.
Nothing makes room for a guest that needs it: the home model goes on, with its cached prompts."""

from pytest import MonkeyPatch

from exo.api.residency.tests.lab import DEEPSEEK, QWEN, S2, config, lab


async def test_a_guest_is_refused_and_the_home_model_stays(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch, config(split=False)) as it:
        await it.home()
        await it.seconds(100)
        it.cluster.silent.add(S2)
        guest = it.call("guest")
        await it.seconds(1)
        # It takes a moment until that is known. The home model serves meanwhile
        during = it.call("home", 5)
        await it.seconds(4)
        assert guest.outcome == "device_away"
        # The cluster knows, too, a little later
        it.cluster.silent.clear()
        it.cluster.away.add(S2)
        await it.seconds(20)
        assert during.outcome == "served"
        assert it.cluster.launched == [QWEN]
        assert it.controller.journal.alerts == 0
        it.cluster.away.clear()
        await it.seconds(60)
        back = it.call("guest")
        await it.until(lambda: back.outcome == "served", 400)
        assert it.cluster.launched == [QWEN, DEEPSEEK]


async def test_one_that_goes_while_the_home_model_makes_room(
    monkeypatch: MonkeyPatch,
) -> None:
    """The guest's turn has come, and the last answers are being written: they are finished, and the
    home model isn't unloaded"""
    async with lab(monkeypatch, config(split=False)) as it:
        await it.home()
        writing = it.call("home", 300)
        guest = it.call("guest")
        await it.until(lambda: it.controller.transition is not None, 240)
        assert it.controller.transition is not None
        assert it.controller.transition.phase == "draining"
        it.cluster.silent.add(S2)
        await it.until(lambda: guest.ended is not None, 200)
        assert guest.outcome == "device_away"
        await it.until(lambda: writing.outcome == "served", 200)
        assert it.cluster.launched == [QWEN]
        again = it.call("home", 5)
        await it.seconds(10)
        assert again.outcome == "served"
        assert it.controller.journal.alerts == 0


async def test_asked_for_by_hand_it_says_who_doesnt_answer(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch, config(split=False)) as it:
        await it.home()
        it.cluster.silent.add(S2)
        await it.controller._look_at_guest()
        assert it.controller._guest_problem == "studio-2 doesn't answer"
