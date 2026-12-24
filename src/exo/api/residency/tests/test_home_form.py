"""The two forms of the home model: split over both simulated Studios, its state of rest, and whole
on the API's own for as long as the other one isn't there. When it changes from one to the other,
and what that costs whom. (lab.py checks after each test that nothing was cut off by the
controller; a request that a game took its instance from counts as `cut`.)"""

import random

import pytest

from exo.api.residency.tests.lab import DEEPSEEK, QWEN, S1, S2, Call, Lab, config, lab
from exo.shared.types.common import ModelId
from exo.shared.types.worker.instances import InstanceSettings

MonkeyPatch = pytest.MonkeyPatch
SPLIT, WHOLE = (QWEN, 2), (QWEN, 1)


def _without_s2(it: Lab) -> None:
    it.cluster.away.add(S2)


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
        await it.runs(2, 400)
        assert it.now() - quiet_from > 290
        assert it.cluster.forms == [SPLIT, WHOLE, SPLIT]


async def test_one_that_is_never_quiet_for_long_gets_its_turn_all_the_same(
    monkeypatch: MonkeyPatch,
) -> None:
    """After half an hour a pause of 30 s is enough"""
    async with lab(monkeypatch, before=_without_s2) as it:
        await it.runs(1)
        it.cluster.away.clear()
        back = it.now()
        while it.form() != 2 and it.now() - back < 3000:
            await _served(it, it.call("home", 5))
            await it.seconds(50)
        assert it.form() == 2
        assert 1750 < it.now() - back < 2100


async def test_without_any_pause_a_moment_will_do_after_two_hours(
    monkeypatch: MonkeyPatch,
) -> None:
    timers = {"split_patience_s": 300, "split_force_s": 900}
    async with lab(monkeypatch, config(timers=timers), before=_without_s2) as it:
        await it.runs(1)
        it.cluster.away.clear()
        back = it.now()
        calls: list[Call] = []
        while it.form() != 2 and it.now() - back < 1500:
            calls.append(it.call("home", 15))
            await it.until(lambda: calls[-1].ended is not None, 90)
            await it.seconds(5)
        assert it.form() == 2
        assert 890 < it.now() - back < 1000
        assert {call.outcome for call in calls} == {"served"}


async def test_who_comes_while_it_changes_its_form_is_held(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch, before=_without_s2) as it:
        await it.runs(1)
        it.cluster.away.clear()
        await it.until(lambda: it.controller.transition is not None, 400)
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
        for _ in range(12):
            await it.seconds(400)
            it.cluster.take(S2)
            await it.runs(1)
            await it.seconds(100)
            it.cluster.away.clear()
        # In two hours, not twelve
        assert it.cluster.forms.count(SPLIT) <= 5
        await it.seconds(3700)
        assert it.form() == 2
        # One that lasts is forgiven
        await it.seconds(1900)
        assert it.controller.status()["homeForm"]["splitFailures"] == 0  # pyright: ignore[reportIndexIssue]


# --- the link between them ---------------------------------------------------------------------


async def test_a_link_that_is_gone_for_good(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        await it.runs(2)
        await it.seconds(100)
        it.cluster.link_down = True
        await it.seconds(20)
        assert it.form() == 2
        await it.runs(1, 100)
        assert it.controller.journal.alerts == 0
        # Both nodes are there: that is told
        await it.seconds(3700)
        assert it.controller.numbers().home_whole_s > 3600
        it.cluster.link_down = False
        await it.runs(2, 500)
        assert it.controller.numbers().home_whole_s == 0
        assert it.cluster.forms == [SPLIT, WHOLE, SPLIT]


async def test_a_link_that_is_away_for_a_moment(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        await it.runs(2)
        for _ in range(5):
            it.cluster.link_down = True
            await it.seconds(20)
            it.cluster.link_down = False
            await it.seconds(20)
        assert it.cluster.forms == [SPLIT]


async def test_a_link_that_works_whatever_the_nodes_say(
    monkeypatch: MonkeyPatch,
) -> None:
    """An answer that got through proves it"""
    async with lab(monkeypatch) as it:
        await it.runs(2)
        it.cluster.link_down = True
        await _keep_using(it, every=15, for_s=300)
        assert it.cluster.forms == [SPLIT]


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
        await it.runs(2, 500)
        assert it.cluster.forms == [WHOLE, WHOLE, SPLIT]
        assert it.cluster.stopped == [QWEN, QWEN]


async def test_no_second_one_where_it_could_run_split(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch, before=_without_s2) as it:
        await it.runs(1)
        it.cluster.away.clear()
        calls = [it.call("home", 200) for _ in range(8)]
        await it.until(lambda: all(call.ended for call in calls), 300)
        await it.runs(2, 500)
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
        # Five minutes unused, and as many since the failure
        await it.seconds(280)
        assert it.form() == 1
        await it.runs(2, 200)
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
        problem = it.controller.status()["homeForm"]["splitProblem"]  # pyright: ignore[reportIndexIssue]
        assert "something else on studio-2" in str(problem)  # pyright: ignore[reportUnknownArgumentType]
        it.cluster.memory_lost.clear()
        await it.runs(2, 200)


async def test_a_game_that_starts_as_it_is_loaded(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        call = it.call("home")
        await it.until(lambda: it.cluster.forms == [SPLIT], 60)
        await it.seconds(10)
        it.cluster.take(S2)
        await _served(it, call, 120)
        assert call.nodes == 1
        assert it.controller.journal.alerts == 0


# --- the guest ---------------------------------------------------------------------------------


async def test_the_guest_comes_before_a_change_of_form(
    monkeypatch: MonkeyPatch,
) -> None:
    """Asked for just as the home model has made room: it isn't loaded in between"""
    async with lab(monkeypatch, before=_without_s2) as it:
        await it.runs(1)
        it.cluster.exit_seconds[QWEN] = 10.0
        it.cluster.away.clear()
        await it.until(lambda: it.cluster.stopped == [QWEN], 500)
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
        await it.until(lambda: len(it.cluster.launches()) == 0, 500)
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
        await it.runs(2, 500)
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
