# pyright: reportAny=false
"""Loading on request without a split home model, when exo's link between the two nodes is cut (adurham
fork): real exo processes, each in a network namespace of its own, with the links of two Mac Studios
(exo.testkit.machines), and production's timers wherever a cut meets one.

What macOS does to a process in the background, 40 to 80 s after its start: the connections it made
to its local network break, with no word to the other side. exo connects again over the VPN within a
second, and the other node refuses it for as long as it still holds the dead connection: 10 s.

Linux only, and not part of a plain test run: `unshare -Urn` around pytest gives it a namespace to set
the machines up in."""

import contextlib
import json
import re
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from exo.shared.residency_config import Timers
from exo.testkit.machines import VPN, WIRES, Machines
from exo.testkit.machines import why_not as why_no_machines
from exo.testkit.stub.config import StubConfig
from exo.testkit.tests.test_residency_scenarios import (
    CONFIG,
    DEEPSEEK,
    HELPER,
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

EVERY_LINK = tuple(WIRES)
# What a client may be told that should ask again, there or elsewhere
AWAY = ("device_away", "device_unreachable", "device_left")
# Production's, but for those that only wait for quiet
TIMERS = {name: setting.default for name, setting in Timers.model_fields.items()} | {
    "guest_quiet_s": 6,
    "home_quiet_s": 2,
    "guest_patience_s": 8,
    "scale_out_after_s": 2,
}


class Pair(Studios):
    """Two nodes with real networks between them; the home model whole, as the role sets it up"""

    def __init__(
        self,
        root: Path,
        machines: Machines,
        load_s_per_gib: float,
        timers: dict[str, float],
    ) -> None:
        super().__init__(
            root,
            {"EXO_STABLE_RANK_ORDER": "1"},
            environment_of={
                0: {"EXO_DISCOVERY_UNICAST_PEERS": "100.64.0.2"},
                1: {"EXO_DISCOVERY_UNICAST_PEERS": "100.64.0.1"},
            },
            machines=machines,
            # How long a load may take, and go without a sign of life: as the role has it
            home={**CONFIG["home"], "no_progress_s": 60, "load_max_s": 180},
            guest={**CONFIG["guest"], "no_progress_s": 120, "load_max_s": 420},
            home_split=None,
            home_full_at=2,
            timers=TIMERS | timers,
        )
        self.machines = machines
        self.cluster._stub = StubConfig(load_seconds_per_gib=load_s_per_gib)  # pyright: ignore[reportPrivateUsage]
        self.mains: list[int] = []

    @property
    def ports(self) -> list[int]:
        """Those of exo's own connections, not of the ranks'"""
        node = self.cluster.nodes[0]
        return [node.zenoh_port, node.api_port]

    def cut(self) -> float:
        """What macOS does to Studio 1's exo"""
        self.cluster.note("the connections that Studio 1 made are cut")
        self.machines.deny_local_network(0, self.ports)
        return time.monotonic()

    def away(self) -> list[float]:
        """How long Studio 2 couldn't be reached, for each time, in seconds"""
        at, gaps = None, []
        for line in self.cluster.nodes[0].log().splitlines():
            stamp = re.match(r"\[ (\S+ \S+)", line)
            if stamp is None:
                continue
            now = datetime.fromisoformat(stamp.group(1))
            if " is Suspect" in line:
                at = at or now
            elif at is not None and " is Alive" in line:
                gaps.append((now - at).total_seconds())
                at = None
        return gaps

    def reachable(self) -> bool:
        state = self.cluster.state(0)
        return state is not None and len(state.node_identities) == 2

    def journal(self, event: str = "") -> list[dict[str, Any]]:
        log = self.cluster.nodes[0].home / "exo_log" / "residency.jsonl"
        entries = [json.loads(line) for line in log.read_text().splitlines()]
        return [entry for entry in entries if event in ("", entry["event"])]

    def alerts(self) -> list[str]:
        return [entry["event"] for entry in self.journal() if entry.get("alert")]

    def instances(self, role: str) -> list[str]:
        return [
            it["instanceId"]
            for it in self.status()["models"][role]["instances"]
            if it["ready"]
        ]

    def reaches(self, phase: str, within: float = 60) -> None:
        """The transition under way"""

        def reached() -> bool:
            moving: dict[str, Any] | None = self.status()["transition"]
            return moving is not None and moving["phase"] == phase

        self.cluster.wait_for(reached, timeout=within, what=phase)
        self.cluster.note(phase)

    def tell(self, what: str, **values: object) -> None:
        said = ", ".join(f"{name}: {value}" for name, value in values.items())
        print(f"SAYS {what}: {said}", flush=True)

    def tell_journal(self) -> None:
        for entry in self.journal():
            print(f"JOURNAL {json.dumps(entry)}", flush=True)

    def exo_never_restarted(self) -> None:
        now = [node.process.pid for node in self.cluster.nodes if node.process]
        assert now == self.mains
        assert all(node.generation == 0 for node in self.cluster.nodes)


@contextlib.contextmanager
def pair(root: Path, load_s_per_gib: float = 0.04, **timers: float) -> Iterator[Pair]:
    machines = Machines()
    try:
        machines.start()
        # So that the link comes about over a local network, as it mostly does
        machines.slow(VPN, 400)
        it = Pair(root, machines, load_s_per_gib, timers)
        try:
            it.start()
            it.wait("home")
            machines.slow(VPN, 5)
            it.mains = [node.process.pid for node in it.cluster.nodes if node.process]
            yield it
            it.tell_journal()
        finally:
            machines.restore()
            it.cluster.close()
    finally:
        machines.stop()


def _all_answered(replies: list[Reply]) -> None:
    assert replies and all(it.ok for it in replies), [
        (it.status, it.error) for it in replies if not it.ok
    ]


def _chats_for(it: Pair, seconds: float) -> list[Reply]:
    """Short chats with Qwen4, one after the other"""
    replies: list[Reply] = []
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        replies.append(it.ask(QWEN, f"chat {len(replies)} [stub tokens=5 rate=50]"))
        time.sleep(0.4)
    return replies


def test_a_cut_while_only_studio_1_has_a_model(tmp_path: Path) -> None:
    with pair(tmp_path) as it:
        home = it.instances("home")
        writing = it.chat(QWEN, "goes on [stub tokens=700 rate=50]")
        time.sleep(1)
        it.cut()
        time.sleep(2)
        asked = it.ask(DEEPSEEK, "during the cut")
        it.tell(
            "a DeepSeek call during the cut",
            status=asked.status,
            error=asked.error,
            after=asked.ended_after,
        )
        assert asked.status == 503 and asked.error is not None
        assert asked.error["reason"] == "device_away" and asked.ended_after < 3
        helper = it.ask(HELPER)
        assert helper.ok
        _all_answered(_chats_for(it, 14))
        assert writing.result(30).ok
        assert it.instances("home") == home
        it.tell("Studio 2 away for", seconds=it.away())
        # And from there on DeepSeek can be asked for as before
        later = it.ask(DEEPSEEK, "after the cut")
        it.tell("a DeepSeek call after it", ok=later.ok, after=later.ended_after)
        assert later.ok
        assert it.alerts() == []
        it.exo_never_restarted()


def test_a_cut_with_a_copy_on_studio_2(tmp_path: Path) -> None:
    with pair(tmp_path) as it:
        # Two that overlap bring the second copy
        first = [
            it.chat(QWEN, f"overlap {n} [stub tokens=300 rate=50]") for n in range(2)
        ]
        it.wait("home", 2)
        assert all(chat.result(30).ok for chat in first)
        both = sorted(it.instances("home"))
        # Answers under way on both copies, streamed and in one piece
        busy = [
            it.ask_later(QWEN, f"busy {n} [stub tokens=600 rate=50]", stream=n < 2)
            for n in range(4)
        ]
        time.sleep(2)
        it.cut()
        time.sleep(1)
        _all_answered(_chats_for(it, 13))
        ended = [one.wait(60) for one in busy]
        for n, reply in enumerate(ended):
            it.tell(
                f"answer {n} under way, {'streamed' if n < 2 else 'in one piece'}",
                status=reply.status,
                finish=reply.finish,
                words=len(reply.text.split()),
                error=reply.error,
                after=round(reply.ended_after, 1),
            )
        it.tell("Studio 2 away for", seconds=it.away())
        lost = [reply for reply in ended if not reply.ok]
        # Those on Studio 1 go on. Those on Studio 2 are lost, as today, and say so
        assert len(lost) <= 2
        assert all(reply.error for reply in lost)
        it.wait("home", 2, within=30)
        assert sorted(it.instances("home")) == both, "the copy was never unloaded"
        _all_answered([it.ask(QWEN, f"after {n} [stub tokens=5]") for n in range(4)])
        assert it.alerts() == []
        it.exo_never_restarted()


@pytest.mark.parametrize("after", [1, 9])
def test_a_cut_while_deepseek_loads(tmp_path: Path, after: float) -> None:
    """20 s of load on each node, and the cut comes near its start or in its middle"""
    with pair(tmp_path, load_s_per_gib=0.2) as it:
        time.sleep(3)
        asked = it.ask_later(DEEPSEEK, "wants its turn [stub tokens=5]")
        it.reaches("loading")
        time.sleep(after)
        it.cut()
        during = it.ask(QWEN, "meanwhile")
        it.tell(
            "a Qwen4 call during the load", status=during.status, error=during.error
        )
        reply = asked.wait(120)
        it.tell(
            "the DeepSeek call",
            status=reply.status,
            ok=reply.ok,
            error=reply.error,
            after=round(reply.ended_after, 1),
        )
        it.tell("Studio 2 away for", seconds=it.away())
        it.tell("now", serves=it.serves(), alerts=it.alerts())
        assert reply.ok, reply.error
        assert it.alerts() == []
        it.exo_never_restarted()


@pytest.mark.parametrize("phase", ["unloading", "loading"])
def test_a_cut_during_the_swap_back(tmp_path: Path, phase: str) -> None:
    with pair(tmp_path, load_s_per_gib=0.15) as it:
        time.sleep(3)
        assert it.ask(DEEPSEEK, "x [stub tokens=5]").ok
        time.sleep(7)
        asked = it.ask_later(QWEN, "wants it back [stub tokens=5]")
        it.reaches(phase)
        time.sleep(0.1 if phase == "unloading" else 3)
        cut = it.cut()
        reply = asked.wait(120)
        it.tell(
            "the Qwen4 call",
            status=reply.status,
            ok=reply.ok,
            error=reply.error,
            after=round(reply.ended_after, 1),
            since_the_cut=round(time.monotonic() - cut, 1),
        )
        assert reply.ok, reply.error
        it.wait("home")
        time.sleep(12)
        it.tell("Studio 2 away for", seconds=it.away())
        assert [len(it.runners(n)) for n in (0, 1)] == [1, 0], "nothing left over"
        _all_answered([it.ask(QWEN, f"after {n} [stub tokens=5]") for n in range(3)])
        again = it.ask(DEEPSEEK, "once more [stub tokens=5]")
        it.tell(
            "DeepSeek once more",
            ok=again.ok,
            error=again.error,
            after=again.ended_after,
        )
        assert again.ok, again.error
        assert it.alerts() == []
        it.exo_never_restarted()


def test_a_cut_while_deepseek_answers(tmp_path: Path) -> None:
    """With production's five minutes until Qwen4 may have its place"""
    with pair(tmp_path, guest_quiet_s=300) as it:
        assert it.ask(DEEPSEEK, "x [stub tokens=5]").ok
        guest = it.instances("guest")
        writing = it.ask_later(DEEPSEEK, "is cut short [stub tokens=2000 rate=50]")
        reading = it.ask_later(DEEPSEEK, "reads [stub tokens=5 prefill=4]")
        time.sleep(1.5)
        it.cut()
        time.sleep(1.5)
        asked = it.ask(QWEN, "during the cut")
        it.tell(
            "a Qwen4 call during the cut",
            status=asked.status,
            error=asked.error,
            after=asked.ended_after,
        )
        for what, one in (("being written", writing), ("being read", reading)):
            reply = one.wait(60)
            it.tell(
                f"DeepSeek's answer {what}",
                ok=reply.ok,
                error=reply.error,
                after=round(reply.ended_after, 1),
            )
        time.sleep(12)
        it.tell("Studio 2 away for", seconds=it.away())
        assert it.instances("guest") == guest, "it stays loaded"
        assert it.ask(DEEPSEEK, "and goes on [stub tokens=5]").ok
        assert it.alerts() == []
        it.exo_never_restarted()


@pytest.mark.parametrize("asked_after", [1, 25])
def test_a_deepseek_call_while_studio_2_is_down_for_minutes(
    tmp_path: Path, asked_after: float
) -> None:
    """Gone without a word: its power, or every network. Right then exo doesn't know yet (its
    lease is 10 s)."""
    with pair(tmp_path) as it:
        time.sleep(3)
        it.machines.silence(*EVERY_LINK)
        gone = time.monotonic()
        time.sleep(asked_after)
        asked = it.ask_later(DEEPSEEK, "nobody can answer this")
        worst, seen = 0.0, 0
        refused: list[object] = []
        while time.monotonic() - gone < 100:
            reply = it.ask(QWEN, "meanwhile [stub tokens=5 rate=50]")
            if reply.ok:
                worst, seen = max(worst, reply.ended_after), seen + 1
            else:
                refused.append(reply.error)
            time.sleep(0.5)
        answer = asked.wait(1)
        it.tell(
            "the DeepSeek call",
            status=answer.status,
            error=answer.error,
            after=round(answer.ended_after, 1),
        )
        it.tell(
            "Qwen4 meanwhile",
            answered=seen,
            slowest=round(worst, 1),
            refused=refused[:3],
            refusals=len(refused),
        )
        assert answer.status == 503 and answer.ended_after < 5
        assert refused == [] and worst < 2, "Qwen4 serves all the time"
        assert len(it.journal("begin")) == 1, "nothing made room for it"
        for _ in range(3):
            once_more = it.ask(DEEPSEEK, "and now?")
            assert once_more.status == 503 and once_more.ended_after < 3
            assert once_more.error is not None and once_more.error["reason"] in (
                "device_away",
                "load_failed",
            )
        it.tell(
            "now",
            serves=it.serves(),
            alerts=it.alerts(),
            problem=it.status()["guestProblem"],
        )
        assert it.serves() == ("home", 1)
        it.machines.restore()
        it.cluster.wait_for(
            lambda: it.ask(DEEPSEEK, "back? [stub tokens=5]").ok,
            timeout=360,
            what="DeepSeek once Studio 2 is back",
        )
        it.tell("DeepSeek works again", after=round(time.monotonic() - gone, 1))
        it.exo_never_restarted()
