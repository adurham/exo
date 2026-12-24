"""The two forms of the home model: split over both simulated Studios, its state of rest, and whole
on the API's own for as long as the other one isn't there. When it changes from one to the other,
and what that costs whom. (lab.py checks after each test that nothing was cut off by the
controller; a request that a game took its instance from counts as `cut`.)"""

import random
from typing import cast

import anyio
import pytest

from exo.api.residency.tests.lab import DEEPSEEK, QWEN, S1, S2, Call, Lab, config, lab
from exo.shared.residency_config import ManagedModel
from exo.shared.types.common import ModelId, NodeId
from exo.shared.types.worker.instances import Instance, InstanceSettings

MonkeyPatch = pytest.MonkeyPatch
SPLIT, WHOLE = (QWEN, 2), (QWEN, 1)


def _without_s2(it: Lab) -> None:
    it.cluster.away.add(S2)


def _home_form(it: Lab) -> dict[str, object]:
    return cast(dict[str, object], it.controller.status()["homeForm"])


async def _served(it: Lab, call: Call, within: float = 120) -> None:
    await it.until(lambda: call.ended is not None, within, "an answer")
    assert call.outcome == "served"


async def _keep_using(it: Lab, *, every: float, for_s: float) -> None:
    """One short request after another"""
    end = it.now() + for_s
    while it.now() < end:
        await _served(it, it.call("home", 1))
        await it.seconds(every)


# --- at rest ---------------------------------------------------------------------------------


async def test_at_rest_it_runs_split(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        early = it.call("home")
        await it.runs(2)
        (launch,) = it.cluster.launches()
        assert launch.nodes == {S1, S2}
        # Each form has settings of its own
        assert launch.settings.max_prefix_sessions == 9
        await _served(it, early)
        assert it.controller.numbers().home_split is True
        # However many requests there are, it is one: that is what the other device is for
        await it.seconds(5)
        many = [it.call("home", 120) for _ in range(12)]
        await it.until(lambda: all(call.ended for call in many), 200)
        assert {call.outcome for call in many} == {"served"}
        await it.seconds(7300)
        assert it.cluster.forms == [SPLIT]


async def test_a_start_waits_a_moment_for_the_other_node(
    monkeypatch: MonkeyPatch,
) -> None:
    """Both are started together; the other one takes longer to show up, and the link to it"""
    async with lab(monkeypatch, before=_without_s2) as it:
        await it.seconds(30)
        assert it.cluster.launched == []
        it.cluster.away.clear()
        await it.runs(2, 50)
        assert it.cluster.forms == [SPLIT]


@pytest.mark.parametrize("wanted", [True, False])
async def test_a_start_without_the_other_node(
    monkeypatch: MonkeyPatch, wanted: bool
) -> None:
    async with lab(monkeypatch, before=_without_s2) as it:
        call = it.call("home") if wanted else None
        await it.until(lambda: it.cluster.launched == [QWEN], 60)
        assert it.now() - 10_000 < (25 if wanted else 60)
        await it.runs(1)
        if call is not None:
            await _served(it, call)
        assert it.controller.numbers().home_split is False


async def test_back_from_the_guest_it_is_split_again(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        await it.runs(2)
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)
        await it.seconds(310)
        home = it.call("home")
        await _served(it, home)
        assert home.nodes == 2
        assert it.cluster.forms == [SPLIT, (DEEPSEEK, 2), SPLIT]
        assert it.controller.status()["swapsInWindow"] == 2


# --- a game takes the other node, and gives it back --------------------------------------------


async def test_a_game_takes_half_of_it(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        await it.runs(2)
        reading = it.call("home", 20, reads=60)
        writing = it.call("home", 60)
        helper = it.call("home", 60, primary=False, reads=60)
        await it.seconds(10)
        it.cluster.take(S2)
        await it.seconds(1)
        # What its client has a part of can't be taken back, nor finished
        assert writing.outcome == "cut"
        # A helper goes elsewhere at once
        await it.until(lambda: helper.ended is not None, 10)
        assert helper.outcome == "not_loaded"
        # One whose prompt was still being read starts again, and so does everything new
        later = it.call("home")
        await _served(it, later, 60)
        await _served(it, reading)
        assert (reading.nodes, later.nodes) == (1, 1)
        assert it.controller.started_again == 2
        guest = it.call("guest")
        await it.seconds(3)
        assert guest.outcome == "device_away"
        assert it.cluster.forms == [SPLIT, WHOLE]
        assert it.controller.journal.alerts == 0
        assert it.controller.numbers().crashes["home"] == 0


async def test_after_a_game_it_is_split_again_once_nobody_uses_it(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.runs(2)
        await it.seconds(2000)
        it.cluster.take(S2)
        await it.runs(1)
        await _keep_using(it, every=20, for_s=1200)
        it.cluster.away.clear()
        # Used every four minutes: its cached prompts are worth more
        await _keep_using(it, every=240, for_s=1300)
        assert it.form() == 1
        await _served(it, it.call("home", 1))
        quiet_from = it.now()
        await it.runs(2, 800)
        assert it.now() - quiet_from > 540
        assert it.cluster.forms == [SPLIT, WHOLE, SPLIT]


async def test_one_that_is_never_quiet_for_long_gets_its_turn_all_the_same(
    monkeypatch: MonkeyPatch,
) -> None:
    """The longer it has been possible, the shorter a pause will do: of 600 s at first 400 are
    left after a third of the time"""
    timers = {"split_force_s": 3600}
    async with lab(monkeypatch, config(timers=timers), before=_without_s2) as it:
        await it.runs(1)
        it.cluster.away.clear()
        back = it.now()
        while it.form() != 2 and it.now() - back < 2500:
            await _served(it, it.call("home", 5))
            await it.seconds(400)
        assert it.form() == 2
        assert 1150 < it.now() - back < 1700


async def test_a_tool_that_runs_for_some_minutes_is_no_pause(
    monkeypatch: MonkeyPatch,
) -> None:
    """However long it has been possible: the next turn would be held, and read again"""
    async with lab(
        monkeypatch, config(timers={"split_force_s": 300}), before=_without_s2
    ) as it:
        await it.runs(1)
        it.cluster.away.clear()
        await _keep_using(it, every=250, for_s=3000)
        assert it.form() == 1
        await it.runs(2, 400)


async def test_a_lost_one_does_not_keep_it_whole_for_good(
    monkeypatch: MonkeyPatch,
) -> None:
    """A game ten minutes after the last one is nobody's fault. The way back gets longer by a
    pause, and still has an end."""
    timers = {"split_force_s": 3600}
    async with lab(monkeypatch, config(timers=timers)) as it:
        await it.runs(2)
        await it.seconds(100)
        it.cluster.take(S2)
        await it.runs(1)
        it.cluster.away.clear()
        back = it.now()
        while it.form() != 2 and it.now() - back < 3000:
            await _served(it, it.call("home", 5))
            await it.seconds(400)
        assert it.form() == 2
        assert 1450 < it.now() - back < 2100


async def test_who_comes_while_it_changes_its_form_is_held(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch, before=_without_s2) as it:
        await it.runs(1)
        it.cluster.away.clear()
        await it.until(lambda: it.controller.transition is not None, 800)
        await it.seconds(2)
        call, helper = it.call("home"), it.call("home", primary=False)
        await it.seconds(1)
        assert helper.outcome == "not_loaded"
        await _served(it, call, 60)
        assert call.nodes == 2


async def test_a_request_in_flight_is_waited_for_never_hurried(
    monkeypatch: MonkeyPatch,
) -> None:
    """Helpers' too, though they are no reason to stay whole"""
    async with lab(monkeypatch, before=_without_s2) as it:
        await it.runs(1)
        it.cluster.away.clear()
        await it.seconds(200)
        long = it.call("home", 900, primary=False)
        await it.seconds(890)
        assert it.controller.transition is None
        assert it.form() == 1
        await _served(it, long)
        await it.runs(2, 60)


async def test_a_node_that_comes_and_goes(monkeypatch: MonkeyPatch) -> None:
    """Every time costs the cached prompts: the pauses get longer"""
    async with lab(monkeypatch) as it:
        await it.runs(2)
        for _ in range(9):
            await it.seconds(900)
            it.cluster.take(S2)
            await it.runs(1)
            await it.seconds(100)
            it.cluster.away.clear()
        # Not ten
        assert it.cluster.forms.count(SPLIT) <= 5
        await it.seconds(4300)
        assert it.form() == 2
        # One that lasts is forgiven
        await it.seconds(1900)
        assert _home_form(it)["splitFailures"] == 0


# --- the link between them ---------------------------------------------------------------------


async def test_a_link_that_is_gone_for_good(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        await it.runs(2)
        await it.seconds(100)
        it.cluster.link_down = True
        await it.seconds(100)
        assert it.form() == 2
        await it.runs(1, 100)
        assert it.controller.journal.alerts == 0
        # Both nodes are there: that is told
        await it.seconds(3700)
        assert it.controller.numbers().home_whole_s > 3600
        it.cluster.link_down = False
        await it.runs(2, 800)
        assert it.controller.numbers().home_whole_s == 0
        assert it.cluster.forms == [SPLIT, WHOLE, SPLIT]


async def test_a_link_that_is_away_for_a_moment(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        await it.runs(2)
        for _ in range(5):
            it.cluster.link_down = True
            await it.seconds(90)
            it.cluster.link_down = False
            await it.seconds(20)
        assert it.cluster.forms == [SPLIT]


async def test_a_link_that_comes_and_goes(monkeypatch: MonkeyPatch) -> None:
    """Unused, it is taken down and brought back by the rules alone, and nothing ever failed:
    the pauses get longer all the same"""
    async with lab(monkeypatch) as it:
        await it.runs(2)
        for _ in range(9):
            it.cluster.link_down = True
            await it.seconds(200)
            it.cluster.link_down = False
            await it.seconds(800)
        # Not ten
        assert it.cluster.forms.count(SPLIT) <= 5
        assert it.controller.journal.alerts == 0


async def test_a_link_that_works_whatever_the_nodes_say(
    monkeypatch: MonkeyPatch,
) -> None:
    """An answer that got through proves it"""
    async with lab(monkeypatch) as it:
        await it.runs(2)
        it.cluster.link_down = True
        await _keep_using(it, every=15, for_s=600)
        assert it.cluster.forms == [SPLIT]


async def test_a_failed_answer_proves_nothing_about_the_link(
    monkeypatch: MonkeyPatch,
) -> None:
    """Its client tries again and again, and would keep the broken one there"""
    async with lab(monkeypatch) as it:
        await it.runs(2)
        it.cluster.link_down = True
        for _ in range(12):
            it.call("home", 1, fails=True)
            await it.seconds(20)
        await it.runs(1, 60)
        await _served(it, it.call("home", 1))


async def test_of_two_looks_at_it_the_later_one_counts(
    monkeypatch: MonkeyPatch,
) -> None:
    """One that was asked for before a cable was pulled, and is answered after the next one"""
    async with lab(monkeypatch) as it:
        await it.runs(2)
        plan, waits = it.cluster.plan, [anyio.Event()]
        slow = waits[0]

        async def answered_late(
            model: ManagedModel, node: NodeId | None, *, as_if_empty: bool
        ) -> Instance:
            instance = await plan(model, node, as_if_empty=as_if_empty)
            if waits:
                await waits.pop().wait()
            return instance

        monkeypatch.setattr(it.cluster, "plan", answered_late)
        await it.until(lambda: not waits, 60)
        it.cluster.link_down = True
        await it.controller.use_form(None)
        assert "RDMA" in str(_home_form(it)["splitProblem"])
        slow.set()
        await it.seconds(1)
        assert "RDMA" in str(_home_form(it)["splitProblem"])


async def test_a_second_one_where_it_can_not_run_split(
    monkeypatch: MonkeyPatch,
) -> None:
    """Both nodes are there and only the link isn't: one that is full gets another one"""

    def cut(it: Lab) -> None:
        it.cluster.link_down = True

    async with lab(monkeypatch, before=cut) as it:
        await it.runs(1)
        calls = [it.call("home", 200) for _ in range(5)]
        await it.until(lambda: it.loaded() == {QWEN: 2}, 100)
        await it.until(lambda: all(call.ended for call in calls), 300)
        it.cluster.link_down = False
        # Both go for the split one
        await it.runs(2, 800)
        assert it.cluster.forms == [WHOLE, WHOLE, SPLIT]
        assert it.cluster.stopped == [QWEN, QWEN]


async def test_no_second_one_where_it_could_run_split(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch, before=_without_s2) as it:
        await it.runs(1)
        it.cluster.away.clear()
        calls = [it.call("home", 200) for _ in range(8)]
        await it.until(lambda: all(call.ended for call in calls), 300)
        await it.runs(2, 800)
        assert it.cluster.forms == [WHOLE, SPLIT]


# --- when it fails -----------------------------------------------------------------------------


async def test_one_that_does_not_come_up_is_loaded_whole(
    monkeypatch: MonkeyPatch,
) -> None:
    """In the same go: somebody waits for it"""

    def fails(it: Lab) -> None:
        it.cluster.next_loads[QWEN] = ["fail"]

    async with lab(monkeypatch, before=fails) as it:
        call = it.call("home")
        await _served(it, call, 120)
        assert call.nodes == 1
        assert it.cluster.forms == [SPLIT, WHOLE]
        assert it.controller.journal.alerts == 1
        # Ten minutes unused
        await it.seconds(500)
        assert it.form() == 1
        await it.runs(2, 250)
        assert it.controller.journal.alerts == 1


async def test_one_that_never_comes_up(monkeypatch: MonkeyPatch) -> None:
    """It is tried less and less often, and only when nobody uses it: each try costs the cached
    prompts, for nothing"""
    async with lab(monkeypatch) as it:
        await it.runs(2)
        it.cluster.take(S2)
        await it.runs(1)
        it.cluster.away.clear()
        it.cluster.next_loads[QWEN] = ["fail", "ok"] * 30
        began = it.now()
        while it.now() - began < 9000:
            await _served(it, it.call("home", 1))
            await it.seconds(200)
        # Used every 200 s
        assert it.cluster.forms == [SPLIT, WHOLE]
        await it.seconds(7200)
        assert 3 <= it.cluster.forms.count(SPLIT) <= 7
        await it.runs(1)
        call = it.call("home")
        await _served(it, call, 20)


@pytest.mark.parametrize("dropped", [True, False])
async def test_one_that_crashes(monkeypatch: MonkeyPatch, dropped: bool) -> None:
    async with lab(monkeypatch) as it:
        await it.runs(2)
        await it.seconds(2000)
        it.cluster.crash(QWEN, dropped=dropped)
        call = it.call("home")
        await _served(it, call)
        # It had run for a while: once more
        assert call.nodes == 2
        await it.seconds(300)
        it.cluster.crash(QWEN, dropped=dropped)
        call = it.call("home")
        await _served(it, call)
        assert call.nodes == 1
        await it.runs(2, 1200)
        assert it.cluster.forms == [SPLIT, SPLIT, WHOLE, SPLIT]


async def test_memory_that_something_else_has_on_the_other_node(
    monkeypatch: MonkeyPatch,
) -> None:
    """What a game left behind. It isn't unloaded to find that out."""
    async with lab(monkeypatch, before=_without_s2) as it:
        await it.runs(1)
        it.cluster.memory_lost[S2] = 70.0
        it.cluster.away.clear()
        await it.seconds(100)
        call = it.call("home")
        await _served(it, call)
        await it.seconds(3000)
        assert it.cluster.forms == [WHOLE]
        assert "something else on studio-2" in str(_home_form(it)["splitProblem"])
        it.cluster.memory_lost.clear()
        await it.runs(2, 200)


@pytest.mark.parametrize("shows_after", [0.0, 2.0])
async def test_a_game_that_starts_as_it_is_loaded(
    monkeypatch: MonkeyPatch, shows_after: float
) -> None:
    """Its other half can fail before anyone knows that the node is gone"""
    async with lab(monkeypatch) as it:
        call = it.call("home")
        await it.until(lambda: it.cluster.forms == [SPLIT], 60)
        await it.seconds(10)
        if shows_after:
            it.cluster.fail(QWEN)
            await it.seconds(shows_after)
        it.cluster.take(S2)
        await _served(it, call, 120)
        assert call.nodes == 1
        assert it.controller.journal.alerts == 0
        assert _home_form(it)["splitFailures"] == 0


# --- the guest ---------------------------------------------------------------------------------


async def test_the_guest_comes_before_a_change_of_form(
    monkeypatch: MonkeyPatch,
) -> None:
    """Asked for just as the home model has made room: it isn't loaded in between"""
    async with lab(monkeypatch, before=_without_s2) as it:
        await it.runs(1)
        it.cluster.exit_seconds[QWEN] = 10.0
        it.cluster.away.clear()
        await it.until(lambda: it.cluster.stopped == [QWEN], 800)
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 200)
        assert it.cluster.forms == [WHOLE, (DEEPSEEK, 2)]


async def test_a_guest_is_not_kept_waiting_by_a_change_of_form(
    monkeypatch: MonkeyPatch,
) -> None:
    """Its clock and the home model's go on through one"""
    async with lab(monkeypatch, before=_without_s2) as it:
        await it.runs(1)
        it.cluster.away.clear()
        await it.until(lambda: len(it.cluster.launches()) == 0, 800)
        await it.until(lambda: len(it.cluster.launches()) == 1, 60)
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 300)
        # The rest of that load, and its own
        assert guest.waited < 30 + 15 + 135
        assert it.controller.status()["swapsInWindow"] == 1


# --- by hand -----------------------------------------------------------------------------------


async def test_by_hand(monkeypatch: MonkeyPatch) -> None:
    """To measure one form against the other: at once, but nothing is cut off"""
    async with lab(monkeypatch) as it:
        await it.runs(2)
        long = it.call("home", 100)
        await it.seconds(5)
        moved = await it.controller.use_form("whole")
        assert moved is not None and moved.outcome == "ready, whole"
        assert (long.outcome, it.form()) == ("served", 1)
        await it.seconds(3000)
        assert it.form() == 1
        # Forgotten, it shows
        assert it.controller.numbers().home_whole_s > 2900
        moved = await it.controller.use_form("split")
        assert moved is not None and moved.outcome == "ready, split"
        assert await it.controller.use_form("split") is None
        await it.controller.use_form("whole")
        # By the rules again: unused, and possible for long enough
        await it.controller.use_form(None)
        await it.runs(2, 400)
        assert it.controller.status()["swapsInWindow"] == 0


async def test_by_hand_and_back_it_is_not_changed_in_the_middle_of_a_chat(
    monkeypatch: MonkeyPatch,
) -> None:
    """The time it was kept whole by hand doesn't count as patience"""
    timers = {"split_force_s": 3600}
    async with lab(monkeypatch, config(timers=timers)) as it:
        await it.runs(2)
        await it.controller.use_form("whole")
        await _keep_using(it, every=350, for_s=3700)
        assert it.form() == 1
        await it.controller.use_form(None)
        await _keep_using(it, every=350, for_s=1000)
        assert it.form() == 1
        await it.runs(2, 700)


async def test_by_hand_the_guest_still_comes_first(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch, before=_without_s2) as it:
        await it.runs(1)
        await it.controller.use_form("split")
        busy = it.call("home", 100)
        await it.seconds(1)
        it.cluster.away.clear()
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)
        assert busy.outcome == "served"
        assert it.cluster.forms == [WHOLE, (DEEPSEEK, 2)]


async def test_by_hand_what_is_not_possible_now(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch, before=_without_s2) as it:
        await it.runs(1)
        assert await it.controller.use_form("split") is None
        await _keep_using(it, every=5, for_s=100)
        it.cluster.away.clear()
        await _keep_using(it, every=5, for_s=100)
        assert it.form() == 2


async def test_by_hand_the_form_counts_from_the_next_load(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.runs(2)
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)
        assert await it.controller.use_form("whole") is None
        assert it.loaded() == {DEEPSEEK: 1}
        await it.controller.go("home")
        assert it.form() == 1


# --- what a restart finds ----------------------------------------------------------------------


@pytest.mark.parametrize("nodes", [1, 2])
async def test_a_home_model_that_is_there_is_kept(
    monkeypatch: MonkeyPatch, nodes: int
) -> None:
    async with lab(monkeypatch) as it:
        await it.controller.pause()
        for launch in it.cluster.launches():
            it.cluster.remove(launch)
        await it.seconds(10)
        form = it.controller.config.form("home", nodes)
        assert form is not None
        # The whole one on the node that isn't its place
        node = S2 if nodes == 1 else None
        launched = len(it.cluster.launched)
        instance = await it.cluster.plan(form, node, as_if_empty=True)
        it.cluster.put(instance, ready=True)
        it.controller.resume()
        call = it.call("home", 30)
        await _served(it, call, 40)
        assert call.nodes == nodes
        await it.runs(2, 800)
        assert len(it.cluster.launched) == launched + (1 if nodes == 2 else 2)


async def test_a_split_one_with_other_settings_is_replaced(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.controller.pause()
        for launch in it.cluster.launches():
            it.cluster.remove(launch)
        await it.seconds(10)
        form = it.controller.config.home_split
        assert form is not None
        instance = await it.cluster.plan(form, None, as_if_empty=True)
        settings = InstanceSettings(max_prefix_sessions=99)
        it.cluster.put(instance.with_settings(settings), ready=True)
        it.controller.resume()
        await it.seconds(5)
        await it.runs(2)
        (launch,) = it.cluster.launches()
        assert launch.settings.max_prefix_sessions == 9


# --- everything at once ------------------------------------------------------------------------


async def _a_day(it: Lab, seed: int, hours: float) -> list[Call]:
    """Chats, helpers and DeepSeek sessions, while games come and go, the link is cut, and
    things break"""
    draw, calls = random.Random(seed), list[Call]()
    end = it.now() + hours * 3600
    while it.now() < end:
        match draw.choices(
            ["chat", "helper", "guest", "quiet", "game", "link", "crash", "load"],
            [30, 20, 6, 10, 3, 3, 1, 2],
        )[0]:
            case "chat":
                for _ in range(draw.randrange(1, 8)):
                    calls.append(
                        it.call(
                            "home", draw.uniform(2, 90), reads=draw.choice([0, 5, 40])
                        )
                    )
                    await it.seconds(draw.uniform(0, 40))
            case "helper":
                calls.append(it.call("home", draw.uniform(1, 10), primary=False))
            case "guest":
                for _ in range(draw.randrange(1, 5)):
                    calls.append(it.call("guest", draw.uniform(5, 120)))
                    await it.seconds(draw.uniform(5, 200))
            case "quiet":
                await it.seconds(draw.choice([60, 400, 2500]))
            case "game":
                it.cluster.take(S2)
                await it.seconds(draw.choice([30, 700, 4000]))
                it.cluster.away.clear()
            case "link":
                it.cluster.link_down = True
                await it.seconds(draw.choice([15, 100, 1000]))
                it.cluster.link_down = False
            case "crash":
                loaded: list[ModelId] = sorted(it.loaded())
                if loaded:
                    it.cluster.crash(loaded[0], dropped=draw.random() < 0.5)
            case _:
                it.cluster.next_loads[QWEN] = ["fail"] * draw.randrange(1, 3)
        await it.seconds(draw.uniform(0, 60))
    return calls


@pytest.mark.parametrize(
    "seed",
    [1, 2, *(pytest.param(seed, marks=pytest.mark.slow) for seed in range(3, 13))],
)
async def test_a_day(monkeypatch: MonkeyPatch, seed: int) -> None:
    await _a_day_and_what_is_left_of_it(monkeypatch, seed, hours=1.5)


async def _a_day_and_what_is_left_of_it(
    monkeypatch: MonkeyPatch, seed: int, hours: float
) -> None:
    async with lab(monkeypatch, within=hours * 12 + 60) as it:
        await it.runs(2)
        calls = await _a_day(it, seed, hours)
        await it.until(lambda: all(call.ended for call in calls), 1500, "every answer")
        assert {call.outcome for call in calls} >= {"served"}
        # Left alone it is back in its state of rest, whatever happened
        it.cluster.next_loads[QWEN].clear()
        await it.seconds(1900)
        await it.runs(2, 5500)
        served = it.call("home")
        await _served(it, served, 30)
        assert served.nodes == 2
        assert it.controller.status()["stuckOn"] == []
        assert it.cluster.nodes() == [S1, S2]
