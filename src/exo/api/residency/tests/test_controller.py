"""Every rule of loading and unloading on demand, and every failure it has an answer to, on two
simulated Studios with the timers of production (see lab.py, which also checks after each test
that no request was cut off and that no two models ever shared a node).

Each test runs with the home model whole on one Studio and split over both: what is loaded when
doesn't depend on that. When it takes which form is in test_home_form.py."""

import pytest

import exo.api.residency.tests.lab as lab_module
from exo.api.residency import controller
from exo.api.residency.requests import RefusedError
from exo.api.residency.tests.lab import (
    DEEPSEEK,
    LOAD_SECONDS,
    QWEN,
    S1,
    S2,
    Call,
    Lab,
    config,
    lab,
)
from exo.shared.residency_config import Role
from exo.shared.types.common import NodeId
from exo.shared.types.worker.instances import InstanceSettings

MonkeyPatch = pytest.MonkeyPatch


@pytest.fixture(autouse=True, params=["whole", "split"])
def form(request: pytest.FixtureRequest, monkeypatch: MonkeyPatch) -> str:
    name = str(request.param)  # pyright: ignore[reportAny]
    monkeypatch.setattr(lab_module, "SPLIT", name == "split")
    return name


# For the tests of what is only there without the split form
whole = pytest.mark.parametrize("form", ["whole"], indirect=True)


@whole
async def test_the_home_model_is_loaded_on_the_apis_node(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        early = it.call("home")
        await it.home()
        (launch,) = it.cluster.launches()
        assert launch.nodes == {S1}
        assert launch.settings.max_prefix_sessions == 8
        await it.until(lambda: early.outcome == "served", 60)


async def test_a_guest_request_replaces_an_unused_home_model(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        await it.seconds(40)
        call = it.call("guest")
        await it.until(lambda: call.outcome == "served", 300)
        assert 110 < call.waited < 170
        (launch,) = it.cluster.launches()
        assert launch.nodes == {S1, S2}
        assert launch.settings.max_prefix_sessions == 4


async def test_a_guest_request_waits_until_the_home_model_is_quiet(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        busy = it.call("home", 40)
        await it.seconds(5)
        call = it.call("guest")
        await it.seconds(55)
        assert it.controller.transition is None
        await it.seconds(20)
        assert busy.outcome == "served"
        assert it.controller.transition is not None
        await it.until(lambda: call.outcome == "served", 300)
        assert 35 + 30 + 110 < call.waited < 230


async def test_steady_home_use_gives_way_after_three_minutes_and_nothing_is_cut_off(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        calls = [it.call("home", 50)]
        guest = it.call("guest")
        while guest.admitted is None:
            await it.seconds(15)
            calls.append(it.call("home", 50))
            assert it.now() - guest.started < 600
        assert 180 + 120 < guest.waited < 420
        await it.until(lambda: all(c.ended is not None for c in calls), 300)
        served = [c for c in calls if c.outcome == "served"]
        refused = {c.outcome for c in calls} - {"served"}
        assert refused <= {"making_room", "other_model_in_use"}
        assert len(served) >= 11
        # Taken as long as the guest was patient, and not after
        assert max(c.started for c in served) - guest.started < 200


async def test_a_guest_session_with_helpers_around_it_swaps_nothing(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        first = it.call("guest")
        await it.until(lambda: first.outcome == "served", 400)
        launched = len(it.cluster.launched)
        for _ in range(12):
            turn = it.call("guest", 40)
            helpers = [it.call("home", primary=False) for _ in range(3)]
            await it.until(lambda turn=turn: turn.outcome == "served", 60)
            assert {h.outcome for h in helpers} == {"not_loaded"}
            await it.seconds(110)
        assert len(it.cluster.launched) == launched
        assert it.loaded() == {DEEPSEEK: 1}


async def test_helpers_do_not_keep_the_guest_loaded_or_the_home_model_in_use(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        await it.seconds(40)
        helper = it.call("home", 3, primary=False)
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 300)
        assert helper.outcome == "served"
        assert guest.waited < 170
        for _ in range(32):
            it.call("guest", 1, primary=False)
            await it.seconds(60)
        await it.home()


async def test_the_home_model_comes_back_for_a_request_once_the_guest_is_quiet(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)
        refused = it.call("home")
        await it.seconds(200)
        assert refused.outcome == "other_model_in_use"
        assert it.loaded() == {DEEPSEEK: 1}
        await it.seconds(120)
        held = it.call("home")
        await it.until(lambda: held.outcome == "served", 100)
        assert held.waited < 60
        assert it.loaded() == {QWEN: 1}


async def test_an_unused_guest_goes_home_by_itself(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)
        ended = it.now()
        await it.seconds(1700)
        assert it.loaded() == {DEEPSEEK: 1}
        await it.home()
        assert it.now() - ended < 1900


async def test_a_starved_home_model_gets_the_guests_next_gap(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)
        turns = [it.call("guest", 100)]
        asked = [it.call("home")]
        began = it.now()
        while not any(c.outcome == "served" for c in asked):
            assert it.now() - began < 1300
            await it.seconds(20)
            if turns[-1].ended is not None:
                turns.append(it.call("guest", 100))
            asked.append(it.call("home"))
        served = next(c for c in asked if c.outcome == "served")
        assert served.started - began >= 880
        assert {c.outcome for c in asked if c.started < began + 850} == {
            "other_model_in_use"
        }
        assert all(t.outcome in ("served", "open") for t in turns)


async def test_the_home_model_serves_those_it_was_loaded_for(
    monkeypatch: MonkeyPatch,
) -> None:
    """A guest request that comes while the home model is loaded has waited for three minutes by
    the time it is there. It isn't sent away again before anyone had their turn."""
    monkeypatch.setitem(LOAD_SECONDS, QWEN, 170.0)
    async with lab(monkeypatch) as it:
        # It writes its conversations to the SSD
        it.cluster.exit_seconds[DEEPSEEK] = 30.0
        await it.home()
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)
        await it.seconds(310)
        home = it.call("home", 60)
        await it.seconds(1)
        late = it.call("guest")
        await it.until(lambda: home.outcome == "served", 400)
        await it.until(lambda: late.outcome == "served", 400)
        assert home.ended is not None and late.admitted is not None
        assert late.admitted > home.ended
        assert it.cluster.launched == [QWEN, DEEPSEEK, QWEN, DEEPSEEK]


async def test_a_home_model_that_is_waited_for_gets_its_second_try(
    monkeypatch: MonkeyPatch,
) -> None:
    """Before a guest request that came later takes the devices"""
    async with lab(monkeypatch) as it:
        await it.home()
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)
        await it.seconds(310)
        it.cluster.next_loads[QWEN] = ["fail"]
        home = it.call("home")
        await it.seconds(1)
        late = it.call("guest")
        await it.until(lambda: home.outcome == "served", 200)
        await it.until(lambda: late.outcome == "served", 400)
        assert it.cluster.launched == [QWEN, DEEPSEEK, QWEN, QWEN, DEEPSEEK]


async def test_a_client_that_gives_up_and_asks_again_gets_its_turn(
    monkeypatch: MonkeyPatch,
) -> None:
    """One with a short timeout: beside steady use of the home model no single try of its waits
    for three minutes"""
    async with lab(monkeypatch) as it:
        await it.home()
        began = it.now()
        while DEEPSEEK not in it.cluster.launched:
            assert it.now() - began < 260
            guest = it.call("guest")
            for _ in range(5):
                it.call("home", 5)
                await it.seconds(10)
            guest.hang_up()
            await it.seconds(3)
        assert it.now() - began > 180
        await it.guest()


async def test_nobody_waiting_any_more_calls_it_off(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        long = it.call("home", 400)
        guest = it.call("guest")
        await it.seconds(200)
        assert it.controller.transition is not None
        refused = it.call("home")
        await it.seconds(5)
        assert refused.outcome == "making_room"
        guest.hang_up()
        await it.seconds(10)
        assert it.controller.transition is None
        again = it.call("home")
        await it.until(lambda: again.outcome == "served", 30)
        assert it.cluster.stopped == []
        await it.until(lambda: long.outcome == "served", 300)


async def test_a_held_request_ends_after_fourteen_minutes(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        long = it.call("home", 1000)
        guest = it.call("guest")
        await it.until(lambda: guest.ended is not None, 1000)
        assert guest.outcome == "hold_timeout"
        assert guest.ended is not None
        assert 830 < guest.ended - guest.started < 880
        # Its client's next try, maybe one that would wait without a sign of life
        again = it.call("guest")
        await it.seconds(3)
        assert again.outcome == "hold_timeout"
        await it.until(lambda: long.outcome == "served", 300)
        assert it.cluster.stopped == []
        later = it.call("guest")
        await it.until(lambda: later.outcome == "served", 300)


async def test_a_load_is_waited_for_five_minutes(monkeypatch: MonkeyPatch) -> None:
    """Then its request goes elsewhere. The load goes on, and the next one finds the model."""
    monkeypatch.setitem(LOAD_SECONDS, DEEPSEEK, 350.0)
    async with lab(monkeypatch) as it:
        await it.home()
        guest = it.call("guest")
        await it.until(lambda: DEEPSEEK in it.cluster.launched, 200)
        began = it.now()
        await it.until(lambda: guest.ended is not None, 400)
        assert guest.outcome == "hold_timeout"
        assert guest.ended is not None
        assert 290 < guest.ended - began < 315
        await it.until(lambda: it.loaded() == {DEEPSEEK: 1}, 100)
        later = it.call("guest")
        await it.until(lambda: later.outcome == "served", 20)
        assert it.cluster.launched == [QWEN, DEEPSEEK]


async def test_a_seventh_swap_within_the_hour_waits(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        for swap in range(6):
            role = "guest" if swap % 2 == 0 else "home"
            await it.seconds(40 if role == "guest" else 310)
            call = it.call(role, 1)
            await it.until(lambda call=call: call.outcome == "served", 300)
        await it.seconds(40)
        refused = it.call("guest")
        await it.until(lambda: refused.ended is not None, 60)
        assert refused.outcome == "swap_limit"
        assert it.controller.journal.alerts == 1
        assert it.loaded() == {QWEN: 1}
        still = it.call("home", 1)
        await it.until(lambda: still.outcome == "served", 30)
        await it.seconds(900)
        later = it.call("guest")
        await it.until(lambda: later.outcome == "served", 300)


async def test_the_way_home_is_open_whatever_the_count(
    monkeypatch: MonkeyPatch,
) -> None:
    """A cluster that stops swapping stops with the home model there, not the guest"""
    async with lab(monkeypatch, config(max_swaps=1)) as it:
        await it.home()
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)
        await it.seconds(310)
        home = it.call("home")
        await it.until(lambda: home.outcome == "served", 100)
        assert it.controller.journal.alerts == 0
        await it.seconds(40)
        refused = it.call("guest")
        await it.seconds(5)
        assert refused.outcome == "swap_limit"
        assert it.controller.journal.alerts == 1


@whole
async def test_a_full_home_model_gets_a_second_one_on_the_other_node(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        calls = [it.call("home", 300) for _ in range(3)]
        await it.seconds(60)
        assert it.loaded() == {QWEN: 1}
        assert it.controller.transition is None
        calls.append(it.call("home", 300))
        await it.until(lambda: it.loaded() == {QWEN: 2}, 80)
        assert {node for it_ in it.cluster.launches() for node in it_.nodes} == {S1, S2}
        await it.until(lambda: all(c.outcome == "served" for c in calls), 400)
        await it.seconds(600)
        assert it.loaded() == {QWEN: 2}


@whole
async def test_a_second_one_that_is_called_off_as_it_gets_ready_cuts_nothing_off(
    monkeypatch: MonkeyPatch,
) -> None:
    """The controller looks every so often; requests come at any time in between"""
    async with lab(monkeypatch) as it:
        await it.home()
        calls = [it.call("home", 100) for _ in range(4)]
        await it.until(lambda: len(it.cluster.launched) == 2, 60)
        await it.seconds(5)
        # From here on it looks every 15 s
        monkeypatch.setattr(controller, "_POLL", 0.05)
        await it.until(lambda: it.loaded() == {QWEN: 2}, 60)
        calls += [it.call("home", 100) for _ in range(4)]
        await it.seconds(1)
        guest = it.call("guest")
        await it.seconds(30)
        monkeypatch.setattr(controller, "_POLL", 0.002)
        await it.until(lambda: guest.outcome == "served", 700)
        assert {call.outcome for call in calls} == {"served"}


async def test_helpers_never_bring_up_a_second_one(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        for _ in range(6):
            it.call("home", 100, primary=False)
        await it.seconds(80)
        assert it.loaded() == {QWEN: 1}
        assert it.controller.transition is None


@whole
async def test_a_guest_request_calls_the_second_one_off(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        calls = [it.call("home", 60) for _ in range(4)]
        await it.until(lambda: len(it.cluster.launches()) == 2, 60)
        guest = it.call("guest")
        await it.until(lambda: len(it.cluster.launches()) == 1, 15)
        await it.until(lambda: guest.outcome == "served", 400)
        assert all(c.outcome == "served" for c in calls)


@whole
async def test_both_go_for_the_guest(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        for _ in range(4):
            it.call("home", 70)
        await it.until(lambda: it.loaded() == {QWEN: 2}, 80)
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 500)
        assert it.loaded() == {DEEPSEEK: 1}


@whole
async def test_a_conversation_stays_on_its_instance_until_that_is_full(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        for _ in range(4):
            it.call("home", 80)
        await it.until(lambda: it.loaded() == {QWEN: 2}, 100)
        await it.seconds(90)
        turns: list[tuple[str, Call]] = []
        for turn in range(6):
            for who in ("a", "b"):
                turns.append((who, call := it.call("home", 2, conversation=who)))
                other = it.call("home", 4, conversation=f"{who}{turn}")
                await it.until(lambda c=call: c.outcome == "served", 30)
                assert other.instance is not None
        for who in ("a", "b"):
            assert len({c.instance for name, c in turns if name == who}) == 1
        own = turns[0][1].instance
        await it.seconds(10)
        full = [it.call("home", 60, conversation="a") for _ in range(4)]
        await it.seconds(3)
        assert {c.instance for c in full} == {own}
        spilled = it.call("home", 5, conversation="a")
        await it.until(lambda: spilled.outcome == "served", 30)
        assert spilled.instance != own


# --- failures --------------------------------------------------------------------------------


async def test_a_load_that_fails_once_is_tried_again(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        it.cluster.next_loads[DEEPSEEK] = ["fail"]
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)
        assert it.cluster.launched == [QWEN, DEEPSEEK, DEEPSEEK]


@pytest.mark.parametrize("how", ["fail", "hang"])
async def test_a_load_that_fails_twice_brings_the_home_model_back(
    monkeypatch: MonkeyPatch, how: str
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        it.cluster.next_loads[DEEPSEEK] = [how, how]
        began = it.now()
        guest = it.call("guest")
        await it.until(lambda: guest.ended is not None, 500)
        assert guest.outcome == "load_failed"
        await it.home()
        assert it.now() - began < 400
        assert it.controller.journal.alerts == 1
        # Not tried again at once; refused at once instead
        again = it.call("guest")
        await it.seconds(10)
        assert again.outcome == "load_failed"
        await it.seconds(300)
        later = it.call("guest")
        await it.until(lambda: later.outcome == "served", 300)


async def test_a_crawling_load_is_given_up_and_not_repeated(
    monkeypatch: MonkeyPatch,
) -> None:
    """It reports progress all the time, too slowly"""
    async with lab(monkeypatch) as it:
        await it.home()
        monkeypatch.setitem(LOAD_SECONDS, DEEPSEEK, 2000.0)
        guest = it.call("guest")
        await it.until(lambda: guest.ended is not None, 400)
        assert guest.outcome in ("hold_timeout", "load_failed")
        await it.home()
        assert it.cluster.launched == [QWEN, DEEPSEEK, QWEN]
        assert "not ready after" in str(it.controller.status())


async def test_a_game_during_a_guest_session(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)
        it.cluster.lose(S2)
        now = it.call("guest")
        await it.seconds(3)
        assert now.outcome == "device_away"
        await it.home()
        (launch,) = it.cluster.launches()
        assert launch.nodes == {S1}
        refused = it.call("guest")
        await it.seconds(3)
        assert refused.outcome == "device_away"
        assert it.loaded() == {QWEN: 1}
        it.cluster.away.clear()
        back = it.call("guest")
        await it.until(lambda: back.outcome == "served", 400)


@pytest.mark.parametrize("told", [True, False])
async def test_a_game_during_a_guests_load(
    monkeypatch: MonkeyPatch, told: bool
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        guest = it.call("guest")
        await it.until(lambda: DEEPSEEK in it.cluster.launched, 200)
        await it.seconds(30)
        it.cluster.lose(S2)
        if told:
            it.cluster.drop_lost()
        await it.until(lambda: guest.ended is not None, 60)
        assert guest.outcome == "device_away"
        await it.home()


@whole
async def test_a_game_takes_the_second_home_model_only(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        for _ in range(4):
            it.call("home", 70)
        await it.until(lambda: it.loaded() == {QWEN: 2}, 100)
        await it.seconds(60)
        it.cluster.lose(S2)
        call = it.call("home")
        await it.until(lambda: call.outcome == "served", 30)
        await it.until(lambda: len(it.cluster.launches()) == 1, 60)
        assert it.loaded() == {QWEN: 1}


async def test_a_short_cut_changes_nothing(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)
        it.cluster.away.add(S2)
        await it.seconds(8)
        it.cluster.away.clear()
        await it.seconds(60)
        assert it.loaded() == {DEEPSEEK: 1}
        assert it.cluster.launched == [QWEN, DEEPSEEK]


async def test_without_the_link_nothing_is_unloaded(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        it.cluster.link_down = True
        guest = it.call("guest")
        await it.seconds(5)
        assert guest.outcome == "device_away"
        assert it.cluster.stopped == []


async def test_memory_that_does_not_come_back(monkeypatch: MonkeyPatch) -> None:
    """It is waited for once, for two minutes; then the home model is back, and stays"""
    async with lab(monkeypatch) as it:
        await it.home()
        it.cluster.memory_lost[S2] = 40.0
        guest = it.call("guest")
        await it.until(lambda: guest.ended is not None, 200)
        assert guest.outcome == "device_away"
        await it.home()
        assert it.cluster.launched == [QWEN, QWEN]


@whole
async def test_memory_that_something_else_has_costs_the_home_model_nothing(
    monkeypatch: MonkeyPatch,
) -> None:
    """What a game left behind, say, and known before the guest is asked for"""
    async with lab(monkeypatch) as it:
        # (Only with nothing of ours on its device can it be known)
        await it.home()
        it.cluster.memory_lost[S2] = 40.0
        await it.seconds(130)
        guest = it.call("guest")
        await it.seconds(5)
        assert guest.outcome == "device_away"
        assert it.cluster.stopped == []
        it.cluster.memory_lost.clear()
        await it.seconds(5)
        later = it.call("guest")
        await it.until(lambda: later.outcome == "served", 300)


async def test_a_runner_that_can_not_be_stopped(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)
        it.cluster.never_exits.add(S1)
        await it.seconds(310)
        home = it.call("home")
        await it.until(lambda: home.outcome == "served", 400)
        (launch,) = it.cluster.launches()
        assert launch.nodes == {S2}
        refused = it.call("guest")
        await it.seconds(5)
        assert refused.outcome == "device_away"
        for runner in it.cluster.processes[S1]:
            it.cluster.processes[S1][runner] = it.now()
        await it.seconds(20)
        assert it.controller.status()["stuckOn"] == []


@whole
async def test_the_home_model_is_tried_again_and_on_the_other_node(
    monkeypatch: MonkeyPatch,
) -> None:
    def fails(it: Lab) -> None:
        it.cluster.next_loads[QWEN] = ["fail", "fail"]

    async with lab(monkeypatch, before=fails) as it:
        call = it.call("home")
        await it.home()
        await it.until(lambda: call.ended is not None, 60)
        assert it.cluster.launched == [QWEN, QWEN, QWEN]
        (launch,) = it.cluster.launches()
        assert launch.nodes == {S2}
        # Later its own place gets another try, while the other one goes on serving
        await it.seconds(200)
        assert it.loaded() == {QWEN: 1}
        await it.until(lambda: it.loaded() == {QWEN: 2}, 200)
        assert it.cluster.stopped == [QWEN, QWEN]


@whole
async def test_a_game_that_starts_while_the_guest_waits_costs_nothing(
    monkeypatch: MonkeyPatch,
) -> None:
    """The home model isn't unloaded for a guest that has become impossible"""
    async with lab(monkeypatch) as it:
        await it.home()
        long = it.call("home", 400)
        guest = it.call("guest")
        await it.seconds(200)
        assert it.controller.transition is not None
        it.cluster.lose_idle(S2)
        await it.until(lambda: guest.ended is not None, 10)
        assert guest.outcome == "device_away"
        again = it.call("home")
        await it.until(lambda: again.outcome == "served", 20)
        await it.until(lambda: long.outcome == "served", 300)
        assert it.cluster.stopped == []


@pytest.mark.parametrize("dropped", [True, False])
async def test_a_crashed_home_model_is_loaded_again(
    monkeypatch: MonkeyPatch, dropped: bool
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        it.cluster.crash(QWEN, dropped=dropped)
        call = it.call("home")
        await it.until(lambda: call.outcome == "served", 60)
        await it.seconds(5)
        assert it.controller.status()["models"]["home"]["crashes"] == 1  # pyright: ignore[reportIndexIssue]
        assert it.controller.journal.alerts == 0


async def test_a_home_model_that_goes_on_crashing_is_given_pauses(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        launched: list[int] = []
        for _ in range(9):
            await it.until(lambda: it.loaded() == {QWEN: 1}, 400)
            await it.seconds(5)
            it.cluster.crash(QWEN, dropped=True)
            launched.append(len(it.cluster.launched))
            await it.seconds(5)
        assert launched == list(range(1, 10))
        assert it.controller.journal.alerts == 7
        refused = it.call("home")
        await it.seconds(3)
        assert refused.outcome == "load_failed"
        await it.seconds(200)
        assert len(it.cluster.launched) == 9
        await it.home()


async def test_a_runner_that_exo_starts_again_has_crashed_all_the_same(
    monkeypatch: MonkeyPatch,
) -> None:
    """Before anyone knows whether it was a crash or a game. It needn't be loaded again then."""
    async with lab(monkeypatch) as it:
        await it.home()
        for times in (1, 2, 3):
            it.cluster.fail(QWEN)
            it.controller.changed()
            await it.seconds(1)
            it.cluster.start_again(QWEN, 6)
            await it.seconds(5)
            assert it.controller.numbers().crashes["home"] == times
            await it.home()
            await it.seconds(5)
        assert it.cluster.launched == [QWEN]
        assert it.controller.journal.alerts == 1


async def test_a_guest_that_goes_on_crashing_makes_room(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        for _ in range(3):
            guest = it.call("guest")
            await it.until(lambda g=guest: g.outcome == "served", 500)
            it.cluster.crash(DEEPSEEK, dropped=False)
            await it.seconds(5)
        refused = it.call("guest")
        await it.seconds(3)
        assert refused.outcome == "load_failed"
        await it.home()


async def test_a_game_is_not_a_crash(monkeypatch: MonkeyPatch) -> None:
    """The guest's half on the API's node fails before the other node is seen to be gone"""
    async with lab(monkeypatch) as it:
        await it.home()
        for _ in range(4):
            guest = it.call("guest")
            await it.until(lambda g=guest: g.outcome == "served", 500)
            it.cluster.fail(DEEPSEEK)
            it.controller.changed()
            await it.seconds(1)
            it.cluster.lose(S2)
            await it.home()
            it.cluster.away.clear()
            await it.seconds(30)
        assert it.controller.journal.alerts == 0
        assert it.controller.status()["models"]["guest"]["crashes"] == 0  # pyright: ignore[reportIndexIssue]


async def test_a_guest_that_lost_a_device_is_not_waited_for(
    monkeypatch: MonkeyPatch,
) -> None:
    """A request of its that hangs, waiting for the other half"""
    async with lab(monkeypatch) as it:
        await it.home()
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)
        hangs = it.controller.enter("guest", primary=True, conversation=None)
        assert await it.controller.ask(hangs)
        it.cluster.lose(S2)
        began = it.now()
        await it.home()
        assert it.now() - began < 70
        hangs.close()


async def test_a_mistake_in_the_rules_does_not_reach_exo(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()

        def broken(_now: float) -> None:
            raise ZeroDivisionError("a mistake")

        with monkeypatch.context() as patched:
            patched.setattr(it.controller, "_wanted", broken)
            # As when the API applies an event, and when a request comes and goes
            it.controller.changed()
            assert it.call("home", 5) is not None
            await it.seconds(20)
            assert 1 <= it.controller.journal.alerts <= 5
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)


async def test_nothing_is_loaded_once_exo_is_stopping(
    monkeypatch: MonkeyPatch,
) -> None:
    """The node's own departure takes its instances away: no reason to load one"""
    async with lab(monkeypatch) as it:
        await it.home()
        busy = it.call("home", 300)
        waiting = it.call("guest")
        await it.seconds(5)
        it.controller.leave()
        await it.seconds(2)
        assert waiting.outcome == "device_away"
        busy.hang_up()
        await it.seconds(2)
        for launch in it.cluster.launches():
            it.cluster.remove(launch)
        it.controller.changed()
        await it.seconds(200)
        assert it.cluster.launched == [QWEN]
        assert it.controller.status()["state"] == "leaving"


@pytest.mark.parametrize("quiet", [0, 40])
async def test_a_request_that_can_not_wait_is_no_reason_to_load(
    monkeypatch: MonkeyPatch, quiet: float
) -> None:
    """Routes without a stream to hold open: served if loaded, and then in use"""
    async with lab(monkeypatch) as it:
        await it.home()
        await it.seconds(quiet)
        refused = it.call("guest", can_wait=False)
        await it.seconds(3)
        assert refused.outcome == "not_loaded"
        assert it.controller.transition is None
        served = it.call("home", 60, can_wait=False)
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)
        assert served.outcome == "served"
        assert guest.waited > 60 + 30 + 110


async def test_an_unforeseen_error_is_not_repeated_without_a_pause(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        tried = 0

        async def broken(_launch: object) -> None:
            nonlocal tried
            tried += 1
            raise KeyError("unforeseen")

        monkeypatch.setattr(it.cluster, "stop", broken)
        guest = it.call("guest")
        await it.seconds(100)
        assert 1 <= tried <= 20
        monkeypatch.undo()
        await it.until(lambda: guest.outcome == "served", 600)


# --- what is there at the start, and what is done by hand ------------------------------------


async def _put(
    it: Lab,
    role: Role,
    node: NodeId | None = None,
    settings: InstanceSettings | None = None,
    *,
    ready: bool = True,
) -> None:
    model = it.controller.config.model(role)
    instance = await it.cluster.plan(model, node, as_if_empty=True)
    if settings is not None:
        instance = instance.with_settings(settings)
    it.cluster.put(instance, ready=ready)


async def test_a_guest_everyone_gave_up_on_makes_room_at_once(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        guest = it.call("guest")
        await it.until(lambda: DEEPSEEK in it.cluster.launched, 200)
        guest.hang_up()
        await it.guest()
        home = it.call("home")
        await it.until(lambda: home.outcome == "served", 100)


async def test_a_failed_load_that_nobody_waits_for_is_not_repeated(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        it.cluster.next_loads[DEEPSEEK] = ["fail"]
        guest = it.call("guest")
        await it.until(lambda: DEEPSEEK in it.cluster.launched, 200)
        guest.hang_up()
        await it.home()
        assert it.cluster.launched == [QWEN, DEEPSEEK, QWEN]


@pytest.mark.parametrize("wanted", [True, False])
async def test_a_guest_found_half_loaded(
    monkeypatch: MonkeyPatch, wanted: bool
) -> None:
    """After the master changed in the middle of its load, say: waited for if somebody waits"""
    async with lab(monkeypatch) as it:
        await it.controller.pause()
        for launch in it.cluster.launches():
            it.cluster.remove(launch)
        await it.seconds(10)
        await _put(it, "guest", ready=False)
        launched = len(it.cluster.launched)
        # Time for a request to come in before the first decision
        it.controller._rest_until = it.now() + 5  # pyright: ignore[reportPrivateUsage]
        it.controller.resume()
        guest = it.call("guest") if wanted else None
        if guest is not None:
            await it.until(lambda: guest.outcome == "served", 200)
            assert len(it.cluster.launched) == launched
        else:
            await it.home()
            assert it.cluster.launched[launched:] == [QWEN]


async def test_what_can_not_be_removed_is_not_tried_without_end(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        with monkeypatch.context() as patched:
            patched.setattr(it.cluster, "remove", lambda launch: None)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
            guest = it.call("guest")
            await it.seconds(100)
            assert guest.outcome == "open"
            assert 2 <= it.controller.journal.alerts <= 12
            assert it.cluster.launched == [QWEN]
        await it.until(lambda: guest.outcome == "served", 400)


async def test_a_start_with_the_guest_left_over_from_before(
    monkeypatch: MonkeyPatch,
) -> None:
    """A guest that works is kept, and goes once it is unused, as any other"""
    async with lab(monkeypatch) as it:
        await it.controller.pause()
        for launch in it.cluster.launches():
            it.cluster.remove(launch)
        await it.seconds(10)
        await _put(it, "guest")
        it.controller.resume()
        await it.seconds(1500)
        assert it.loaded() == {DEEPSEEK: 1}
        await it.home()


@whole
async def test_a_home_model_left_on_the_other_node_only(
    monkeypatch: MonkeyPatch,
) -> None:
    """As after a restart of the API's node: it serves at once, and gets its own place back"""
    async with lab(monkeypatch) as it:
        await it.home()
        await it.controller.pause()
        for launch in it.cluster.launches():
            it.cluster.remove(launch)
        await it.seconds(10)
        await _put(it, "home", S2)
        it.controller.resume()
        call = it.call("home")
        await it.until(lambda: call.outcome == "served", 10)
        await it.until(lambda: it.loaded() == {QWEN: 2}, 60)
        assert it.cluster.stopped == [QWEN]


async def test_an_instance_without_our_settings_is_replaced(
    monkeypatch: MonkeyPatch, form: str
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        await it.controller.pause()
        for launch in it.cluster.launches():
            it.cluster.remove(launch)
        await it.seconds(10)
        await _put(it, "home", S1, InstanceSettings(max_prefix_sessions=99))
        it.controller.resume()
        await it.seconds(5)
        await it.home()
        (launch,) = it.cluster.launches()
        assert launch.settings.max_prefix_sessions == (8 if form == "whole" else 9)


async def test_by_hand_goes_through_the_controller_and_counts_no_swap(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        for _ in range(5):
            await it.controller.go("guest")
            assert it.loaded() == {DEEPSEEK: 1}
            await it.controller.go("home")
            assert it.loaded() == {QWEN: 1}
        assert it.controller.status()["swapsInWindow"] == 0
        assert await it.controller.go("home") is None


async def test_by_hand_waits_for_what_is_over_in_a_moment(
    monkeypatch: MonkeyPatch,
) -> None:
    """A model that just went down: whether it crashed is known 3 s later, and until then nothing
    is begun. The operator isn't told that it failed, only to see it loaded after all."""
    async with lab(monkeypatch) as it:
        await it.home()
        (home,) = it.cluster.launches()
        it.cluster.remove(home)
        it.controller.changed()
        moved = await it.controller.go("guest")
        assert moved is not None and moved.outcome == "ready"
        assert it.loaded() == {DEEPSEEK: 1}


async def test_by_hand_what_was_refused_is_not_done_later(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        with monkeypatch.context() as patched:
            patched.setattr(it.controller, "_wanted", lambda _now: None)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
            with pytest.raises(RefusedError):
                await it.controller.go("guest")
        await it.seconds(60)
        assert it.cluster.launched == [QWEN]


async def test_paused_nothing_is_loaded_or_unloaded(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch) as it:
        await it.home()
        await it.controller.pause()
        served, refused = it.call("home"), it.call("guest")
        await it.seconds(60)
        assert (served.outcome, refused.outcome) == ("served", "paused")
        with pytest.raises(RefusedError):
            await it.controller.go("guest")
        it.controller.resume()
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)


async def test_a_pause_during_a_load(monkeypatch: MonkeyPatch) -> None:
    """As when exo is stopped by its launcher: paused, its instance deleted, and not loaded again"""
    async with lab(monkeypatch) as it:
        await it.home()
        guest = it.call("guest")
        await it.until(lambda: DEEPSEEK in it.cluster.launched, 200)
        await it.seconds(20)
        it.tg.start_soon(it.controller.pause)
        await it.seconds(5)
        for launch in it.cluster.launches():
            it.cluster.remove(launch)
        await it.until(lambda: guest.ended is not None, 30)
        assert guest.outcome == "paused"
        await it.seconds(100)
        assert it.cluster.launched == [QWEN, DEEPSEEK]
        assert it.cluster.launches() == []


async def test_other_timers(monkeypatch: MonkeyPatch) -> None:
    async with lab(monkeypatch, config(timers={"guest_idle_home_s": 60})) as it:
        await it.home()
        guest = it.call("guest")
        await it.until(lambda: guest.outcome == "served", 400)
        await it.seconds(120)
        await it.home()
