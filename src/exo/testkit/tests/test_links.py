# pyright: reportAny=false
"""The link between two machines with several networks between them (rust/networking/src/link),
under a home model that is split over both: real exo processes, each in a network namespace of its own,
with the links of two Mac Studios (exo.testkit.machines), and the grace of production.

Linux only, and not part of a plain test run: `unshare -Urn` around pytest gives it a namespace to set
the machines up in. What is the stub's here is the model and its ranks' connection, which runs over
the Thunderbolt link as RDMA does. That one goes on when only exo's own connections fail."""

import contextlib
import json
import re
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from exo.testkit.machines import LAN, PATHS, THUNDERBOLT, USB, VPN, WIRES, Machines
from exo.testkit.machines import why_not as why_no_machines
from exo.testkit.tests.test_residency_scenarios import (
    CONFIG,
    DEEPSEEK,
    QWEN,
    Reply,
    Studios,
)

_why_not = why_no_machines()
pytestmark = [
    pytest.mark.cluster,
    pytest.mark.slow,
    pytest.mark.skipif(_why_not is not None, reason=str(_why_not)),
]

GRACE = 20.0
EVERY_LINK = tuple(WIRES)
# Both nodes' addresses, the same on each, as the role that sets up the Studios gives them
PEERS = {
    "EXO_LINK_PEERS": ",".join(
        f"{name}={address.split('/')[0]}"
        for name in (THUNDERBOLT, LAN, VPN)
        for address in WIRES[name].addresses
    )
}


class Linked(Studios):
    """Studios with the link layer"""

    def __init__(self, root: Path, machines: Machines, **changes: Any) -> None:
        super().__init__(
            root,
            # The output rank is on the API's own node, as on the Studios: a reply doesn't go
            # over the link, and a request is handed to the other half over it
            {"EXO_LINK_PATHS": PATHS, "EXO_STABLE_RANK_ORDER": "1"}
            | changes.pop("environment", {}),
            # As on the Studios, where multicast doesn't get through in the background
            environment_of={
                0: {"EXO_DISCOVERY_UNICAST_PEERS": "100.64.0.2"},
                1: {"EXO_DISCOVERY_UNICAST_PEERS": "100.64.0.1"},
            },
            machines=machines,
            **{
                **changes,
                # Longer than a drop that is ridden out, as in production
                "timers": {"link_off_first_s": 25, **changes.get("timers", {})},
            },
        )
        self.machines = machines

    @property
    def ports(self) -> list[int]:
        """Those of exo's own connections, not of the ranks'"""
        node = self.cluster.nodes[0]
        return [node.zenoh_port, node.api_port]

    def link(self) -> dict[str, Any]:
        (link,) = self.status()["links"]
        return link

    def connections(self) -> set[str]:
        """The link's own on machine 0: from where to where"""
        port = self.cluster.nodes[0].zenoh_port
        ends = f"( sport = :{port} or dport = :{port} )"
        lines = self.machines.on(0, "ss", "-tnH", "state", "established", ends)
        return {" ".join(line.split()[-2:]) for line in lines.splitlines()}

    def runs_over(self, path: str | None, within: float) -> float:
        started = time.monotonic()
        self.cluster.wait_for(
            lambda: self.link()["over"] == path,
            timeout=within,
            what=f"the link over {path}, not {self.link()}",
        )
        self.cluster.note(f"the link runs over {path}")
        return time.monotonic() - started

    def goes_on(self) -> float:
        """How long after a drop is over the link takes to work again, over whichever path is the
        first to; it goes back to the best one from there"""
        started = time.monotonic()
        self.cluster.wait_for(
            lambda: self.link()["over"] is not None, timeout=10, what="the link again"
        )
        return time.monotonic() - started

    def journal(self, event: str = "") -> list[dict[str, Any]]:
        log = self.cluster.nodes[0].home / "exo_log" / "residency.jsonl"
        entries = [json.loads(line) for line in log.read_text().splitlines()]
        return [entry for entry in entries if event in ("", entry["event"])]

    def alerts(self) -> list[str]:
        return [entry["event"] for entry in self.journal() if entry.get("alert")]

    def instance(self) -> str:
        (instance,) = self.status()["models"]["home"]["instances"]
        assert instance["ready"]
        return instance["instanceId"]

    def reaches(self, phase: str, within: float = 30) -> None:
        """The transition under way"""

        def reached() -> bool:
            moving: dict[str, Any] | None = self.status()["transition"]
            return moving is not None and moving["phase"] == phase

        self.cluster.wait_for(reached, timeout=within, what=f"{phase}")
        self.cluster.note(phase)

    def goes_whole(self, within: float) -> None:
        self.cluster.wait_for(
            lambda: self.form() == "whole", timeout=within, what="the home model whole"
        )

    def was_never_lost(self) -> None:
        for node in self.cluster.nodes:
            assert " is Suspect" not in node.log(), node.name

    def paths_used(self, index: int) -> list[str]:
        return re.findall(r"runs over (\w+)", self.cluster.nodes[index].log())

    def nothing_left_over(self, within: float = 30) -> None:
        """Every runner there is belongs to an instance both nodes know"""

        def settled() -> bool:
            states = [self.cluster.state(index) for index in range(2)]
            if None in states:
                return False
            wanted = [
                sum(
                    self.cluster.nodes[index].node_id
                    in instance.shard_assignments.node_to_runner
                    for state in states[:1]
                    if state is not None
                    for instance in state.instances.values()
                )
                for index in range(2)
            ]
            return [len(self.runners(index)) for index in range(2)] == wanted

        self.cluster.wait_until_consistent(timeout=within)
        self.cluster.wait_for(settled, timeout=within, what="only runners in use")


@contextlib.contextmanager
def linked(
    root: Path,
    before: Callable[[Machines], None] | None = None,
    # The ranks go by the names of the machines
    names: tuple[str, str] = ("studio-1", "studio-2"),
    **changes: Any,
) -> Iterator[Linked]:
    machines = Machines(names)
    try:
        machines.start()
        if before is not None:
            before(machines)
        it = Linked(root, machines, **changes)
        try:
            it.start()
            it.is_split()
            yield it
        finally:
            machines.restore()
            it.cluster.close()
        for node in it.cluster.nodes:
            assert "panicked" not in node.output_path.read_text(errors="replace")
    finally:
        machines.stop()


@pytest.fixture
def pair(tmp_path: Path) -> Iterator[Linked]:
    with linked(tmp_path) as it:
        yield it


def _ended_worth_another_try(reply: Reply) -> None:
    """Hermes, for one, takes the status for a reason to ask again, there or elsewhere"""
    assert reply.error is not None, reply
    assert reply.error["code"] == 503, reply.error
    assert reply.error["type"] in ("device_unreachable", "device_left")


# --- which one it runs over ----------------------------------------------------------------------


@pytest.mark.parametrize("first", ["thunderbolt first", "thunderbolt last"])
def test_the_link_is_the_first_choice_whichever_answers_first(
    tmp_path: Path, first: str
) -> None:
    """Discovery's answers come in one order and in the other, by most of a second"""
    slow = [LAN, USB, VPN] if first == "thunderbolt first" else [THUNDERBOLT]

    def delayed(machines: Machines) -> None:
        for name in slow:
            machines.slow(name, 400)

    with linked(tmp_path, delayed) as it:
        for index in range(2):
            assert it.paths_used(index) == ["thunderbolt"], first
            # The slow adapter is on no path, and isn't used
            log = it.cluster.nodes[index].log()
            assert not re.search(r"control link.*(en8|en12|169\.254\.)", log)
        paths = it.link()
        assert paths["over"] == paths["first"] == "thunderbolt"
        assert it.ask(QWEN).ok


def test_a_better_path_that_shows_up_later_is_taken(tmp_path: Path) -> None:
    machines = Machines()
    try:
        machines.start(without=(THUNDERBOLT,))
        it = Linked(tmp_path, machines)
        try:
            it.start()
            it.wait("home")
            assert it.paths_used(0) == ["lan"]
            home = it.instance()
            machines.plug(THUNDERBOLT)
            took = it.runs_over("thunderbolt", 20)
            assert took >= 4, "not before it has proved itself"
            assert it.instance() == home
            it.was_never_lost()
        finally:
            it.cluster.close()
    finally:
        machines.stop()


def test_the_link_moves_when_a_path_dies_and_back_when_it_works(
    tmp_path: Path,
) -> None:
    with linked(tmp_path, timers={"link_off_first_s": 8}) as it:
        home, ports, machines = it.instance(), it.ports, it.machines
        chat = it.chat(QWEN, "through all of it [stub tokens=1800 rate=50]")
        time.sleep(1)
        machines.silence(THUNDERBOLT, ports=ports)
        assert it.runs_over("lan", 6) < 5
        machines.silence(LAN, ports=ports)
        assert it.runs_over("vpn", 6) < 5
        assert it.ask(QWEN, "over the last one [stub tokens=5]").ok
        # Not where it should be, for longer than `link_off_first_s`: said once
        it.cluster.wait_for(lambda: len(it.alerts()) == 1, timeout=15, what="an alert")
        machines.restore()
        it.runs_over("thunderbolt", 15)
        reply = chat.result(60)
        assert reply.ok and not reply.problems(), reply.summary()
        assert reply.longest_gap < 1.5, reply.summary()
        assert it.instance() == home
        it.cluster.wait_for(
            lambda: bool(it.journal("link back")), timeout=5, what="said"
        )
        assert it.alerts() == ["the link doesn't run over thunderbolt"]
        assert not it.journal("load failed") and len(it.journal("begin")) == 1
        it.was_never_lost()


def test_a_path_that_works_one_way_only_is_left(pair: Linked) -> None:
    """What this node sends over it doesn't arrive, though it hears the other one all the time"""
    it = pair
    home = it.instance()
    it.machines.silence(THUNDERBOLT, ports=it.ports, at=[1])
    assert it.runs_over("lan", 10) < 9
    assert it.ask(QWEN, "over the next one [stub tokens=5]").ok
    it.machines.restore()
    it.runs_over("thunderbolt", 15)
    assert it.instance() == home and it.alerts() == []
    it.was_never_lost()


@pytest.mark.parametrize("denied", [0, 1])
def test_a_node_macos_denies_its_local_network(tmp_path: Path, denied: int) -> None:
    """About a minute after its start the connections a background process made break, and it can
    make no new ones, except over the VPN. (Which of the two would connect, without the link
    layer, is up to their ids; here both do.) Then the VPN goes, too: the only way left by which
    that node could call the other one, to hand it a request, or a cancellation."""
    # The nodes' own checks of each other fail then, and the stub's ranks are placed by those:
    # RDMA's by the cable. So no rule may take the time without them for a lost link here
    with linked(tmp_path, timers={"link_lost_s": 600}) as it:
        home = it.instance()
        chat = it.chat(QWEN, "meanwhile [stub tokens=600 rate=50]")
        it.machines.deny_local_network(denied, it.ports)
        time.sleep(5)
        assert it.link()["over"] == "thunderbolt"
        it.machines.silence(VPN)
        # A client that leaves: its request is cancelled on both ranks. 30 s without that would
        # start the model's processes again
        it.ask(QWEN, "leaves [stub tokens=5000 rate=50]", stop=_after(1.0))
        assert it.ask(QWEN, "and the next [stub tokens=20]").ok
        reply = chat.result(60)
        assert reply.ok and not reply.problems(), reply.summary()
        time.sleep(33)
        assert it.instance() == home
        assert it.ask(QWEN, "later [stub tokens=20]").ok
        for index in range(2):
            assert it.paths_used(index) == ["thunderbolt"]
        assert it.alerts() == []
        it.was_never_lost()


def test_a_backlog_on_a_slow_path_is_no_drop(tmp_path: Path) -> None:
    """Only the VPN is left, and it is a slow one: four long prompts to the other half take 12 s
    to go over it, far longer than the silence after which a path counts as dead"""
    with linked(tmp_path) as it:
        home = it.instance()
        it.machines.silence(THUNDERBOLT, LAN, ports=it.ports)
        it.runs_over("vpn", 10)
        it.machines.slow(VPN, 40, rate="4mbit")
        started = time.monotonic()
        words = "word " * 300_000
        asked = [
            it.ask_later(QWEN, f"{number} {words} [stub tokens=5]")
            for number in range(4)
        ]
        for one in asked:
            assert one.wait(60).ok, one.reply
        assert time.monotonic() - started > 6, "the path was slow"
        for node in it.cluster.nodes:
            assert "no connection works" not in node.log()
        assert it.instance() == home
        it.was_never_lost()


def _after(seconds: float) -> Callable[[], bool]:
    until = time.monotonic() + seconds
    return lambda: time.monotonic() > until


# --- drops that are ridden out -------------------------------------------------------------------


@pytest.mark.parametrize("seconds", [4, 11, 18])
def test_a_drop_during_a_reply(pair: Linked, seconds: int) -> None:
    it = pair
    home = it.instance()
    chat = it.chat(QWEN, f"goes on [stub tokens={(seconds + 8) * 50} rate=50]")
    time.sleep(1)
    started = time.monotonic()
    it.machines.silence(*EVERY_LINK, ports=it.ports)
    time.sleep(1)
    # It has to be handed to the other half: that waits
    asked = it.ask_later(QWEN, "asked meanwhile [stub tokens=5]")
    time.sleep(seconds - 1)
    assert not asked.done()
    it.machines.restore()
    answer = asked.wait(20)
    waited = time.monotonic() - started - seconds
    assert answer.ok, answer
    assert waited < 4, f"{waited:.1f} s after the drop was over"
    reply = chat.result(60)
    assert reply.ok and not reply.problems(), reply.summary()
    assert reply.longest_gap < 1.5, "its tokens don't go over the link"
    it.runs_over("thunderbolt", 15)
    assert it.instance() == home
    assert it.alerts() == [] and len(it.journal("begin")) == 1
    it.was_never_lost()


def test_an_exo_that_is_frozen_for_a_while(pair: Linked) -> None:
    """Its machine is there and takes calls, but nothing answers: the ranks wait for each other,
    and go on"""
    it = pair
    home = it.instance()
    chat = it.chat(QWEN, "goes on [stub tokens=900 rate=50]")
    time.sleep(1)
    it.cluster.pause(1)
    time.sleep(11)
    it.cluster.resume(1)
    reply = chat.result(60)
    assert reply.ok and not reply.problems(), reply.summary()
    assert 10 < reply.longest_gap < 14, reply.summary()
    assert it.ask(QWEN, "and the next [stub tokens=5]").ok
    assert it.instance() == home
    assert it.alerts() == [] and len(it.journal("begin")) == 1
    it.was_never_lost()


def test_a_drop_during_a_reply_that_comes_over_the_link(tmp_path: Path) -> None:
    """The output rank on the other node: the reply waits, and goes on where it was"""
    with linked(tmp_path, names=("studio-z", "studio-a")) as it:
        chat = it.chat(QWEN, "goes on [stub tokens=900 rate=50]")
        time.sleep(1)
        it.machines.silence(*EVERY_LINK, ports=it.ports)
        time.sleep(11)
        it.machines.restore()
        reply = chat.result(60)
        assert reply.ok and not reply.problems(), reply.summary()
        assert 10 < reply.longest_gap < 16, reply.summary()
        it.was_never_lost()


def test_a_drop_while_the_home_model_drains_and_goes(tmp_path: Path) -> None:
    """Its last replies end during the drop, so it is unloaded during it: whether its runner on the
    other node is gone can't be known until the drop is over, and nothing is loaded before"""
    with linked(tmp_path) as it:
        chats = [it.chat(QWEN, f"busy {n} [stub tokens=900 rate=50]") for n in range(2)]
        time.sleep(1)
        guest = it.ask_later(DEEPSEEK, "wants its turn [stub tokens=20]")
        it.reaches("draining")
        it.machines.silence(*EVERY_LINK, ports=it.ports)
        dropped = time.monotonic()
        for chat in chats:
            reply = chat.result(60)
            assert reply.ok and not reply.problems(), reply.summary()
        it.reaches("unloading", within=5)
        time.sleep(max(0.0, dropped + 14 - time.monotonic()))
        assert it.status()["transition"]["phase"] == "unloading"
        assert (len(it.runners(0)), len(it.runners(1))) == (0, 1)
        it.machines.restore()
        assert it.goes_on() < 3
        assert guest.wait(60).ok, guest.reply
        assert it.serves() == ("guest", 1)
        ends = [(entry["to"], entry["outcome"]) for entry in it.journal("end")]
        assert ends == [("home", "ready, split"), ("guest", "ready")]
        assert it.alerts() == []
        it.was_never_lost()
        it.nothing_left_over()


def test_a_drop_during_a_load(tmp_path: Path) -> None:
    timers = {"guest_patience_s": 1, "hold_load_s": 90, "hold_total_s": 120}
    slow_guest = {**CONFIG["guest"], "no_progress_s": 30, "load_max_s": 80}
    with linked(tmp_path, guest=slow_guest, timers=timers) as it:
        guest = it.ask_later(DEEPSEEK, "loads it [stub tokens=20]")
        it.reaches("loading")
        time.sleep(1)
        it.machines.silence(*EVERY_LINK, ports=it.ports)
        time.sleep(11)
        assert it.status()["transition"]["phase"] == "loading"
        it.machines.restore()
        assert guest.wait(90).ok, guest.reply
        ends = [(entry["to"], entry["outcome"]) for entry in it.journal("end")]
        assert ends == [("home", "ready, split"), ("guest", "ready")]
        assert not it.journal("load failed") and it.alerts() == []
        it.was_never_lost()


# --- a node that is gone -------------------------------------------------------------------------


@pytest.mark.parametrize("during", ["reply", "drain", "load", "reply, frozen"])
def test_a_drop_longer_than_the_grace(tmp_path: Path, during: str) -> None:
    """The other machine loses its power, or every network at once, or its exo is stuck. What was
    under way ends with an error worth another try, the home model goes on whole on the node that
    is left, and one alert says so. Then the machine is back, with what it had: that goes, and it
    is split again."""
    slow_guest = {**CONFIG["guest"], "no_progress_s": 40, "load_max_s": 80}
    timers = {"hold_load_s": 90, "hold_total_s": 120, "memory_return_s": 60}
    with linked(tmp_path, guest=slow_guest, timers=timers) as it:
        long = "is cut short [stub tokens=9000 rate=50]"
        chat = it.ask_later(QWEN, long) if during != "load" else None
        time.sleep(1)
        frozen = during == "reply, frozen"
        guest = it.ask_later(DEEPSEEK, "x") if during in ("drain", "load") else None
        if guest is not None:
            it.reaches("draining" if during == "drain" else "loading")
        cut = time.monotonic()
        if frozen:
            it.cluster.pause(1)
        else:
            it.machines.silence(*EVERY_LINK)
        if chat is not None:
            time.sleep(10)
            asked = it.ask_later(QWEN, "in the middle [stub tokens=5]")
            _ended_worth_another_try(chat.wait(GRACE))
            took = time.monotonic() - cut
            assert GRACE - 2 < took < GRACE + 4, f"{took:.1f} s"
            if during != "drain":
                # Its client had nothing of the answer yet: it is served by what is loaded next
                assert asked.wait(40).ok, asked.reply
        if guest is not None:
            refused = guest.wait(GRACE + 15)
            assert refused.error is not None and refused.error["code"] == 503, refused
        # By itself, and it serves whoever asks
        it.goes_whole(within=40)
        assert it.ask(QWEN, "on one [stub tokens=5]").ok
        assert it.alerts() == ["lost a device"]
        if frozen:
            # It is forgotten by then, and wakes in a session with streams
            time.sleep(max(0.0, cut + GRACE + 65 - time.monotonic()))
            it.cluster.resume(1)
        it.machines.restore()
        it.nothing_left_over(60)
        it.is_split(within=90)
        assert it.ask(QWEN, "on both again [stub tokens=5]").ok
        assert it.alerts() == ["lost a device"]
        it.nothing_left_over()


def test_two_that_dont_discover_each_other_any_more(tmp_path: Path) -> None:
    """They were linked for minutes without a word from discovery. One is lost, that is told, and
    they find each other where they were."""
    with linked(tmp_path) as it:
        it.machines.stop_discovery()
        time.sleep(65)
        it.machines.silence(*EVERY_LINK)
        time.sleep(GRACE + 10)
        assert it.alerts() == ["lost a device"]
        it.machines.restore()
        it.runs_over("thunderbolt", 20)
        it.nothing_left_over(60)
        assert it.alerts() == ["lost a device"]


def test_a_cable_with_a_bad_contact(tmp_path: Path) -> None:
    """Out for two seconds again and again, which cuts the replies short each time: after the third
    the home model goes on whole"""
    with linked(tmp_path) as it:
        for _ in range(3):
            it.machines.unplug(THUNDERBOLT)
            time.sleep(2)
            it.machines.plug(THUNDERBOLT)
            time.sleep(2)
        it.goes_whole(within=30)
        assert it.ask(QWEN, "on one [stub tokens=5]").ok
        it.was_never_lost()
        it.is_split(within=120)
        it.nothing_left_over()


@pytest.mark.parametrize("can_call", ["can call", "can't call"])
def test_an_exo_that_is_killed_is_not_waited_for(tmp_path: Path, can_call: str) -> None:
    """The other exo is gone, and its machine is there: known in a second or two where this node
    can call and is turned away. Where macOS lets it make no calls, it takes a few more. Nor can
    it answer the new exo's question who is there, over any network: that one has to know where
    to call (EXO_LINK_PEERS)."""
    environment = {} if can_call == "can call" else PEERS
    with linked(tmp_path, environment=environment) as it:
        if can_call == "can't call":
            it.machines.deny_local_network(0, it.ports)
            it.machines.silence(VPN)
            time.sleep(5)
        chat = it.ask_later(QWEN, "is cut short [stub tokens=9000 rate=50]")
        time.sleep(1)
        killed = time.monotonic()
        it.cluster.kill(1)
        reply = chat.wait(25)
        took = time.monotonic() - killed
        # Its ranks say it first: the other one's connection is closed
        assert reply.error is not None and took < 4, f"{took:.1f} s"
        lost = "a device's exo has stopped"
        it.cluster.wait_for(lambda: bool(it.journal(lost)), timeout=20, what=lost)
        took = time.monotonic() - killed
        assert took < (4 if can_call == "can call" else 9), f"{took:.1f} s"
        it.goes_whole(within=30)
        assert it.ask(QWEN, "on one [stub tokens=5]").ok
        assert it.alerts() == [], "a game does that"
        it.cluster.restart(1)
        # The one that was there before is called for a minute longer. That mustn't disturb the
        # connections to the new one, which answers now where it was.
        it.cluster.wait_for(
            lambda: any(link["up"] for link in it.status()["links"]),
            timeout=30,
            what="the link to the new exo",
        )
        time.sleep(6)
        settled = it.connections()
        time.sleep(4)
        assert settled and it.connections() == settled
        assert time.monotonic() - killed < 55
        if can_call == "can call":
            # (The stub's ranks are placed by the nodes' checks of each other, which fail
            # where one can't call)
            it.is_split(within=90)
        assert it.alerts() == []
        it.nothing_left_over()


def test_a_cable_that_is_pulled_during_a_split_reply(tmp_path: Path) -> None:
    """The link goes on over the LAN at once, and the other node was never lost. The ranks' own
    connection has no other way: the reply ends within seconds, not when they give up."""
    with linked(tmp_path, timers={"link_off_first_s": 8}) as it:
        chat = it.ask_later(QWEN, "is cut short [stub tokens=9000 rate=50]")
        time.sleep(1)
        pulled = time.monotonic()
        it.machines.unplug(THUNDERBOLT)
        _ended_worth_another_try(chat.wait(20))
        took = time.monotonic() - pulled
        assert took < 4, f"{took:.1f} s"
        it.runs_over("lan", 5)
        # Nobody asked it to: whole on this node, and split again once the cable is back
        asked = it.ask_later(QWEN, "asked meanwhile [stub tokens=5]")
        assert asked.wait(60).ok, asked.reply
        assert it.form() == "whole"
        it.cluster.wait_for(lambda: len(it.alerts()) == 1, timeout=15, what="an alert")
        it.machines.plug(THUNDERBOLT)
        it.runs_over("thunderbolt", 20)
        it.is_split(within=90)
        assert it.alerts() == ["the link doesn't run over thunderbolt"]
        it.was_never_lost()
        it.nothing_left_over()
