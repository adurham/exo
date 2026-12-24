# pyright: reportAny=false, reportUnknownMemberType=false, reportUnknownLambdaType=false
# pyright: reportArgumentType=false
"""Two models taking turns on two real nodes (exo.api.residency, adurham fork): real exo processes,
runners and HTTP clients; the model, the memory and the time a load takes are the stub's, and the
rules' timers are seconds instead of minutes. exo/api/residency/tests has every rule on its own,
with the timers of production."""

import contextlib
import json
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import psutil
import pytest

from exo.shared.types.common import ModelId
from exo.testkit.cluster import ChatHandle, Cluster, StubModel
from exo.testkit.machines import Machines
from exo.testkit.node import NO_CONTROLLER_ENV
from exo.testkit.stub.config import MEMORY_ENV, StubConfig

pytestmark = [pytest.mark.cluster, pytest.mark.slow]

GIB = 1024**3
QWEN, DEEPSEEK = ModelId("test/qwen4"), ModelId("test/deepseek")
HELPER = "qwen4-if-loaded"
MACHINE_GIB = 122.0
CONFIG: dict[str, Any] = {
    "home": {
        "model_id": QWEN,
        "if_loaded_aliases": [HELPER],
        "sharding": "Pipeline",
        "instance_meta": "MlxRing",
        "nodes": 1,
        "max_replicas": 2,
        "settings": {"maxPrefixSessions": 8},
        "min_free_gib": 62,
        "no_progress_s": 8,
        "load_max_s": 30,
        "unload_max_s": 60,
    },
    "home_split": {
        "model_id": QWEN,
        "sharding": "Tensor",
        "instance_meta": "MlxRing",
        "nodes": 2,
        "settings": {"maxPrefixSessions": 9},
        "min_free_gib": 62,
        "no_progress_s": 8,
        "load_max_s": 30,
        "unload_max_s": 60,
    },
    "guest": {
        "model_id": DEEPSEEK,
        "sharding": "Tensor",
        "instance_meta": "MlxRing",
        "nodes": 2,
        "settings": {"maxPrefixSessions": 4, "maxKvTokens": 1048576},
        "min_free_gib": 110,
        "no_progress_s": 8,
        "load_max_s": 30,
        "unload_max_s": 60,
    },
    "timers": {
        "guest_quiet_s": 6,
        "guest_idle_home_s": 20,
        "home_quiet_s": 2,
        "guest_patience_s": 8,
        "home_starved_s": 15,
        "home_refusal_gap_s": 6,
        "hold_load_s": 60,
        "hold_total_s": 100,
        "scale_out_after_s": 3,
        "node_away_s": 3,
        "memory_return_s": 20,
        "guest_backoff_s": 8,
        "home_backoff_s": 2,
        "split_settle_wanted_s": 4,
        "split_settle_s": 15,
        "split_steady_s": 3,
        "split_quiet_s": 8,
        "split_quiet_least_s": 2,
        "split_force_s": 80,
        "split_lasts_s": 15,
        "link_lost_s": 4,
    },
    "max_swaps": 6,
}
STUB = StubConfig(load_seconds_per_gib=0.04)


@dataclass
class Reply:
    """What an HTTP client saw, down to the comments"""

    model: str
    started: float = field(default_factory=time.monotonic)
    status: int | None = None
    headers: dict[str, str] = field(default_factory=dict)
    comments: list[float] = field(default_factory=list)
    text: str = ""
    first_text_after: float | None = None
    finish: str | None = None
    error: dict[str, Any] | None = None
    ended_after: float = 0.0

    @property
    def ok(self) -> bool:
        return self.finish in ("stop", "length") and self.error is None


class Studios:
    def __init__(
        self,
        root: Path,
        environment: dict[str, str] | None = None,
        *,
        environment_of: dict[int, dict[str, str]] | None = None,
        machines: Machines | None = None,
        **changes: Any,
    ) -> None:
        root.mkdir(parents=True, exist_ok=True)
        file = root / "residency.json"
        config = {**CONFIG, **changes}
        config["timers"] = {**CONFIG["timers"], **changes.get("timers", {})}
        file.write_text(json.dumps(config))
        self.cluster = Cluster(
            2,
            root / "cluster",
            models=(
                StubModel(QWEN, storage_bytes=58 * GIB),
                StubModel(DEEPSEEK, storage_bytes=2 * 100 * GIB),
            ),
            stub=STUB,
            environment={
                "EXO_RESIDENCY_CONFIG": str(file),
                MEMORY_ENV: str(MACHINE_GIB),
                "EXO_JIT_ENABLED": "0",
                **(environment or {}),
            },
            # Studio 1 is the master whenever it is there; Studio 2 has no API
            arguments_of={0: ("--force-master",)},
            environment_of={
                0: (environment_of or {}).get(0, {}),
                1: {NO_CONTROLLER_ENV: "1", **(environment_of or {}).get(1, {})},
            },
            machines=machines,
        )

    def start(self) -> None:
        self.cluster.start()
        assert self.cluster.wait_for_master() == 0

    @property
    def url(self) -> str:
        return self.cluster.nodes[0].url

    def status(self) -> dict[str, Any]:
        response = httpx.get(f"{self.url}/residency", timeout=20)
        response.raise_for_status()
        return response.json()

    def post(self, path: str) -> httpx.Response:
        return httpx.post(f"{self.url}{path}", timeout=120)

    def serves(self) -> tuple[str | None, int]:
        status = self.status()
        role = status["resident"]
        if role is None or status["state"] != "steady":
            return None, 0
        ready = [it for it in status["models"][role]["instances"] if it["ready"]]
        return role, len(ready)

    def form(self) -> str | None:
        """How the home model runs, once nothing is under way"""
        status = self.status()
        form: str | None = status["homeForm"]["now"]
        return form if status["state"] == "steady" else None

    def crashed(self, role: str, times: int) -> None:
        """It is counted once it is certain that no device went with it, which can be after the
        model is back"""
        self.cluster.wait_for(
            lambda: self.status()["models"][role]["crashes"] == times,
            timeout=10,
            what="the crash counted",
        )

    def is_split(self, within: float = 60) -> None:
        self.cluster.wait_for(
            lambda: _quietly(self.form) == "split",
            timeout=within,
            what="the home model split",
        )

    def wait(self, role: str, instances: int = 1, within: float = 60) -> None:
        try:
            self.cluster.wait_for(
                lambda: self.serves() == (role, instances),
                timeout=within,
                what=f"{instances} x {role}",
            )
        except Exception as error:
            raise AssertionError(f"{error}: {json.dumps(self.status())}") from error

    def ask(
        self,
        model: str,
        prompt: str = "hello [stub tokens=5]",
        *,
        stream: bool = True,
        headers: dict[str, str] | None = None,
        stop: Callable[[], bool] = lambda: False,
        **body: object,
    ) -> Reply:
        reply = Reply(model)
        request = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": stream,
            **body,
        }
        with httpx.stream(
            "POST",
            f"{self.url}/v1/chat/completions",
            json=request,
            headers=headers or {},
            timeout=httpx.Timeout(120, connect=5),
        ) as response:
            reply.status, reply.headers = response.status_code, dict(response.headers)
            if response.status_code != 200 or not stream:
                document = json.loads(response.read())
                reply.error = document.get("error")
                for choice in document.get("choices", ()):
                    reply.text = choice["message"]["content"]
                    reply.finish = choice["finish_reason"]
            else:
                self._read(response.iter_lines(), reply, stop)
        reply.ended_after = time.monotonic() - reply.started
        return reply

    @staticmethod
    def _read(lines: Iterator[str], reply: Reply, stop: Callable[[], bool]) -> None:
        for line in lines:
            if stop():
                return
            if line.startswith(":"):
                reply.comments.append(time.monotonic() - reply.started)
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line.removeprefix("data: "))
            reply.error = reply.error or event.get("error")
            for choice in event.get("choices", ()):
                if text := choice["delta"].get("content"):
                    reply.text += text
                    if reply.first_text_after is None:
                        reply.first_text_after = time.monotonic() - reply.started
                reply.finish = choice.get("finish_reason") or reply.finish

    def ask_later(
        self, model: str, prompt: str = "x", **options: Any
    ) -> "Later[Reply]":
        return Later(lambda: self.ask(model, prompt, **options))

    def runners(self, index: int) -> list[int]:
        process = self.cluster.nodes[index].process
        assert process is not None
        found: list[int] = []
        for child in psutil.Process(process.pid).children(recursive=True):
            # One that just died isn't one
            with contextlib.suppress(psutil.Error):
                if "multiprocessing.spawn" in " ".join(child.cmdline()):
                    found.append(child.pid)
        return found

    def served_by(self) -> dict[str, float]:
        """Requests completed by each instance"""
        text = httpx.get(f"{self.url}/metrics", timeout=10).text
        found: dict[str, float] = {}
        for line in text.splitlines():
            if line.startswith("exo_generation_requests_total{"):
                instance = line.split('instance_id="', 1)[1].split('"', 1)[0]
                found[instance] = found.get(instance, 0) + float(line.rsplit(" ", 1)[1])
        return found

    def chat(self, model: ModelId, prompt: str) -> ChatHandle:
        return self.cluster.chat_in_background(prompt, model=model, via=0)


class Later[T]:
    def __init__(self, run: Callable[[], T]) -> None:
        self.reply: T | None = None
        self._thread = threading.Thread(target=self._run, args=(run,), daemon=True)
        self._thread.start()

    def _run(self, run: Callable[[], T]) -> None:
        self.reply = run()

    def done(self) -> bool:
        return not self._thread.is_alive()

    def wait(self, timeout: float = 90) -> T:
        self._thread.join(timeout)
        assert self.reply is not None, "no answer in time"
        return self.reply


@pytest.fixture
def studios(tmp_path: Path) -> Iterator[Studios]:
    yield from _studios(Studios(tmp_path))


@pytest.fixture
def apart(tmp_path: Path) -> Iterator[Studios]:
    """Without the split form: the home model runs whole, on one node or on each"""
    yield from _studios(Studios(tmp_path, home_split=None))


def _studios(it: Studios) -> Iterator[Studios]:
    try:
        it.start()
        it.wait("home")
        yield it
    finally:
        it.cluster.close()
    # Reached only if the cluster came up; a failed test is reported on its own
    log = it.cluster.nodes[0].home / "exo_log" / "residency.jsonl"
    events = [json.loads(line)["event"] for line in log.read_text().splitlines()]
    assert events[-1] == "leaving", "it went on loading models as exo was stopping"
    for node in it.cluster.nodes:
        # A runner whose peer was killed says so with one. Anywhere else it is a bug
        lines = node.log().splitlines()
        for n, line in enumerate(lines):
            before = "\n".join(lines[max(0, n - 3) : n])
            if line.startswith("Traceback") and "exo.worker.runner" not in before:
                pytest.fail(f"{node.name}: {before}\n" + "\n".join(lines[n : n + 40]))


def test_a_day(studios: Studios) -> None:
    """The home model is there; a guest call swaps it out, heard by its client all the while;
    helpers go elsewhere at once; the home model comes back when it may."""
    it = studios
    (home,) = it.status()["models"]["home"]["instances"]
    assert home["maxPrefixSessions"] == 9
    assert it.form() == "split"
    assert set(
        next(
            iter(it.cluster.state(0).instances.values())  # pyright: ignore[reportOptionalMemberAccess]
        ).shard_assignments.node_to_runner
    ) == {node.node_id for node in it.cluster.nodes}
    assert it.ask(HELPER).ok
    assert it.ask(QWEN, service_tier="flex").ok
    assert it.ask("gpt-4o").status == 404
    listed = httpx.get(f"{it.url}/v1/models").json()["data"]
    lengths = {
        m["id"]: m["context_length"] for m in listed if m["id"] in (QWEN, HELPER)
    }
    assert set(lengths) == {QWEN, HELPER} and len(set(lengths.values())) == 1

    guest = it.ask(DEEPSEEK, "first [stub tokens=30]")
    assert guest.ok and guest.status == 200, guest
    assert guest.comments and guest.comments[0] < 1.0
    assert it.serves() == ("guest", 1)

    for asked in ({"model": HELPER}, {"model": QWEN, "service_tier": "flex"}):
        helper = it.ask(**asked)
        assert helper.status == 503 and helper.ended_after < 1
        assert helper.error is not None and helper.error["reason"] == "not_loaded"
    refused = it.ask(QWEN)
    assert refused.status == 503
    assert refused.headers["retry-after"] == "2"
    assert refused.headers["x-exo-residency"] == "moved-by-policy"
    assert refused.error is not None
    assert refused.error["code"] == 503 and refused.error["moved_by_policy"] is True
    assert it.serves() == ("guest", 1)

    time.sleep(6.5)
    back = it.ask(QWEN, "after a while [stub tokens=5]", stream=False)
    assert back.ok, back
    assert it.serves() == ("home", 1)

    metrics = httpx.get(f"{it.url}/metrics").text
    assert f'exo_residency_loaded{{model_id="{QWEN}",role="home"}} 1.0' in metrics
    assert 'exo_residency_number{what="home_split"} 1.0' in metrics
    assert 'reason="other_model_in_use",role="home"} 1.0' in metrics
    log = it.cluster.nodes[0].home / "exo_log" / "residency.jsonl"
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["to"] for e in events if e["event"] == "end"] == ["home", "guest", "home"]
    assert "after a while" not in log.read_text()


def test_steady_home_use_gives_way_and_no_answer_is_cut_short(studios: Studios) -> None:
    it = studios
    chats = [it.chat(QWEN, f"busy {n} [stub tokens=60 rate=20]") for n in range(3)]
    guest = it.ask_later(DEEPSEEK, "the one [stub tokens=5]")
    n = 3
    while not guest.done():
        time.sleep(0.7)
        chats.append(it.chat(QWEN, f"busy {n} [stub tokens=60 rate=20]"))
        n += 1
    assert guest.wait().ok, guest.reply
    results = [chat.result(60) for chat in chats]
    assert [r.problems() for r in results if r.problems()] == []
    served = [r for r in results if r.ok]
    assert len(served) >= 10
    assert all(r.status_code == 503 for r in results if not r.ok)


def test_four_long_streams_bring_up_a_second_home_model(apart: Studios) -> None:
    it = apart
    (home,) = it.status()["models"]["home"]["instances"]
    assert home["maxPrefixSessions"] == 8 and it.status()["homeForm"] is None
    assert len(it.runners(0)) == 1 and it.runners(1) == []
    assert it.post("/residency/form/split").status_code == 409
    streams = [it.chat(QWEN, f"long {n} [stub tokens=400 rate=20]") for n in range(4)]
    it.wait("home", 2, within=30)
    more = [
        it.ask_later(
            QWEN, f"c{n} [stub tokens=20 rate=20]", headers={"x-session-id": "c"}
        )
        for n in range(2)
    ]
    assert all(m.wait().ok for m in more)
    assert it.status()["models"]["home"]["inFlight"] == 4
    # A conversation stays on the instance that has its prompt
    before = it.served_by()
    for turn in range(5):
        assert it.ask(QWEN, f"{turn} [stub tokens=3]", headers={"x-session-id": "s"}).ok
    moved = {i: n - before.get(i, 0) for i, n in it.served_by().items()}
    assert sorted(moved.values()) in ([5], [0, 5]), moved
    guest = it.ask_later(DEEPSEEK, "now me [stub tokens=5]")
    assert all(s.result(60).ok for s in streams)
    assert guest.wait().ok
    assert it.serves() == ("guest", 1)


def test_a_load_that_fails(studios: Studios) -> None:
    it = studios
    fault = STUB.model_copy(
        update={"fault_phase": "load", "fault": "crash", "fault_model": str(DEEPSEEK)}
    )
    # Once, on one of the two: both halves go, and it is tried again
    it.cluster.configure_stub(
        fault.model_copy(update={"fault_limit": 1, "fault_rank": 1})
    )
    assert it.ask(DEEPSEEK, "one [stub tokens=5]").ok
    assert it.post("/residency/load/home").json()["ok"] is True
    # Every time: the client is told, in the stream, with a number it knows
    it.cluster.configure_stub(fault)
    guest = it.ask(DEEPSEEK, "two [stub tokens=5]")
    assert guest.status == 200 and guest.error is not None
    assert guest.error["code"] == 503 and "isn't loaded" in guest.error["message"]
    assert "Traceback" not in guest.error["message"]
    it.wait("home")
    again = it.ask(DEEPSEEK)
    assert again.status == 503 and again.headers["x-exo-residency"] == "failure"
    assert len(it.runners(0)) == len(it.runners(1)) == 1
    it.cluster.configure_stub(STUB)
    time.sleep(9)
    assert it.ask(DEEPSEEK, "three [stub tokens=5]").ok


def test_a_load_that_hangs(studios: Studios) -> None:
    it = studios
    it.cluster.configure_stub(
        STUB.model_copy(
            update={
                "fault_phase": "load",
                "fault": "hang",
                "fault_model": str(DEEPSEEK),
                "fault_rank": 1,
                "fault_limit": 1,
            }
        )
    )
    guest = it.ask(DEEPSEEK, "x [stub tokens=5]")
    assert guest.ok, guest
    assert any("no progress" in str(e.get("why")) for e in it.status()["log"])


def test_a_game_takes_the_other_node(studios: Studios) -> None:
    """exo is killed there, as the game guard does it: while the guest serves, then while it
    loads"""
    it = studios
    assert it.ask(DEEPSEEK, "warm [stub tokens=5]").ok
    cut = it.chat(DEEPSEEK, "cut [stub tokens=900 rate=20]")
    time.sleep(2)
    it.cluster.kill(1)
    assert not cut.result(60).ok
    it.wait("home", within=60)
    refused = it.ask(DEEPSEEK)
    assert refused.status == 503 and refused.ended_after < 1.5
    assert refused.error is not None and refused.error["reason"] == "device_away"
    assert it.ask(QWEN).ok

    it.cluster.restart(1)
    it.cluster.wait_for(
        lambda: it.ask(DEEPSEEK, "back [stub tokens=5]").ok, timeout=120, what="guest"
    )
    assert it.post("/residency/load/home").json()["ok"] is True
    loading = it.ask_later(DEEPSEEK, "again [stub tokens=5]")
    it.cluster.wait_for(
        lambda: (it.status()["transition"] or {}).get("phase") == "loading",
        timeout=30,
        what="the load",
    )
    time.sleep(1.5)
    it.cluster.kill(1)
    assert loading.wait().error is not None
    it.wait("home", within=60)


def test_a_game_takes_half_of_the_home_model(studios: Studios) -> None:
    """Split over both nodes, when exo is killed on one. Who has nothing of the answer yet gets all
    of it, from what is loaded then; who has a part is told that there is no more. Afterwards it is
    split again, as soon as nobody uses it, and until then it serves."""
    it = studios
    reading = it.chat(QWEN, "reading [stub tokens=20 prefill=6]")
    in_one_piece = it.ask_later(QWEN, "x [stub tokens=60 rate=15]", stream=False)
    writing = it.chat(QWEN, "writing [stub tokens=400 rate=20]")
    time.sleep(2)
    it.cluster.kill(1)
    cut = writing.result(30)
    assert not cut.ok and cut.content and cut.problems() == [], cut.summary()
    read = reading.result(60)
    assert read.ok and read.problems() == [], read.summary()
    piece = in_one_piece.wait()
    assert piece.ok and len(piece.text.split()) == 60, piece
    assert it.form() == "whole" and it.serves() == ("home", 1)
    assert it.status()["startedAgain"] == 2
    assert it.ask(DEEPSEEK).status == 503

    it.cluster.restart(1)
    chats = 0
    until = time.monotonic() + 12
    while time.monotonic() < until:
        assert it.ask(QWEN, f"chat {chats} [stub tokens=3]").ok
        assert it.form() == "whole"
        chats += 1
        time.sleep(1)
    it.cluster.wait_for(
        lambda: it.status()["transition"] is not None, timeout=60, what="the change"
    )
    # In the middle of it: held, not refused
    assert it.ask(QWEN, "held [stub tokens=5]").ok
    it.is_split()
    assert [len(it.runners(n)) for n in (0, 1)] == [1, 1]
    assert it.status()["alerts"] == 0
    assert it.status()["swapsInWindow"] == 0


def test_a_split_load_that_fails_goes_on_whole(studios: Studios) -> None:
    """In the same go, because somebody may be waiting for it; and is tried again later"""
    it = studios
    assert it.post("/residency/form/whole").json()["outcome"] == "ready, whole"
    # There is a second rank only when it is split
    it.cluster.configure_stub(
        STUB.model_copy(
            update={
                "fault_phase": "load",
                "fault": "crash",
                "fault_model": str(QWEN),
                "fault_rank": 1,
                "fault_limit": 1,
            }
        )
    )
    changing = Later(lambda: it.post("/residency/form/split"))
    it.cluster.wait_for(
        lambda: it.status()["transition"] is not None, timeout=20, what="the change"
    )
    assert it.ask(QWEN, "waits [stub tokens=5]").ok
    changed = changing.wait().json()
    assert changed["outcome"] == "ready, whole"
    assert changed["homeForm"]["splitFailures"] == 1
    assert it.status()["alerts"] == 1
    it.is_split()
    assert it.ask(QWEN, "and on [stub tokens=5]").ok


def test_the_form_by_hand(studios: Studios) -> None:
    """To measure one against the other. It waits for the answers in flight."""
    it = studios
    long = it.chat(QWEN, "long [stub tokens=100 rate=20]")
    time.sleep(1)
    moved = it.post("/residency/form/whole")
    assert moved.status_code == 200 and moved.json()["outcome"] == "ready, whole"
    assert long.result(1).ok and it.runners(1) == []
    metrics = httpx.get(f"{it.url}/metrics").text
    assert 'exo_residency_number{what="home_split"} 0.0' in metrics
    time.sleep(12)
    assert it.form() == "whole" and it.status()["homeForm"]["byHand"] == "whole"
    back = it.post("/residency/form/split").json()
    assert back["homeForm"]["now"] == "split"
    assert it.post("/residency/form/sideways").status_code == 422
    assert it.post("/residency/form/auto").json()["homeForm"]["byHand"] is None
    assert it.form() == "split" and it.status()["swapsInWindow"] == 0


def test_a_split_home_model_that_hangs(tmp_path: Path) -> None:
    """One rank stops in the middle of an answer, and the other one waits for it: as when the link
    between them dies without a word. Both are stopped, and it is loaded again."""
    it = Studios(tmp_path, environment={"EXO_RUNNER_HANG_TIMEOUT_SECONDS": "6"})
    try:
        it.start()
        it.is_split()
        stuck = it.chat(QWEN, "stuck [stub tokens=90 rate=20 fault=hang at=30 rank=1]")
        beside = it.chat(QWEN, "beside [stub tokens=200 rate=20]")
        assert not stuck.result(60).ok and not beside.result(60).ok
        assert it.ask(QWEN, "later [stub tokens=5]").ok
        it.crashed("home", 1)
    finally:
        it.cluster.close()


def test_the_deciding_node_dies_in_the_middle_of_a_swap(studios: Studios) -> None:
    it = studios
    it.cluster.expect_fallbacks = True
    guest = threading.Thread(
        target=lambda: _quietly(lambda: it.ask(DEEPSEEK, "x")), daemon=True
    )
    guest.start()
    it.cluster.wait_for(
        lambda: (it.status()["transition"] or {}).get("phase") == "loading",
        timeout=30,
        what="the load",
    )
    time.sleep(1)
    half = it.runners(1)
    it.cluster.kill(0)
    it.cluster.restart(0)
    it.cluster.wait_for(
        lambda: _quietly(it.serves) == ("home", 1), timeout=150, what="home again"
    )
    assert it.ask(QWEN).ok
    it.cluster.wait_for(
        lambda: not any(psutil.pid_exists(pid) for pid in half),
        timeout=60,
        what="no half left",
    )
    it.cluster.wait_for(
        lambda: it.ask(DEEPSEEK, "and on [stub tokens=5]").ok, timeout=150, what="guest"
    )


def _quietly(run: Callable[[], Any]) -> Any:
    try:
        return run()
    except Exception:
        return None


def test_a_cut_cable(studios: Studios) -> None:
    """The nodes stop hearing each other with the guest on both: as when the link or a switch
    goes. Each is alone then, and master of itself"""
    it = studios
    it.cluster.expect_fallbacks = True
    assert it.ask(DEEPSEEK, "warm [stub tokens=5]").ok
    it.cluster.cut(0, 1)
    it.wait("home", within=60)
    refused = it.ask(DEEPSEEK)
    assert refused.status == 503 and refused.ended_after < 1.5
    assert refused.error is not None and refused.error["reason"] == "device_away"
    it.cluster.heal()
    it.cluster.wait_for(
        lambda: it.ask(DEEPSEEK, "back [stub tokens=5]").ok, timeout=120, what="guest"
    )
    assert len(it.runners(0)) == len(it.runners(1)) == 1


def test_the_other_node_comes_back_and_this_one_goes_on(apart: Studios) -> None:
    """After a game: exo starts again there, and is alone and its own master until it has found
    this node. It has this node's model on its disk, and sees no instance of it: no reason for this
    node, which it tells about that later, to stop its own."""
    it = apart
    assert it.ask(QWEN).ok
    before = it.runners(0)
    it.cluster.kill(1)
    it.cluster.cut(0, 1)
    it.cluster.restart(1)
    time.sleep(12)
    it.cluster.heal()
    it.cluster.wait_for(
        lambda: len(it.status()["freeGib"]) == 2, timeout=90, what="both nodes"
    )
    time.sleep(6)
    assert it.runners(0) == before
    assert it.status()["models"]["home"]["crashes"] == 0
    assert it.ask(DEEPSEEK, "both of them [stub tokens=5]").ok


def test_a_restart_beside_a_second_home_model(apart: Studios) -> None:
    """exo restarts on the API's node while the other one has a home model too: that one goes (the
    new master doesn't know it), the first comes back, and both nodes can be used again"""
    it = apart
    it.cluster.expect_fallbacks = True
    streams = [it.chat(QWEN, f"long {n} [stub tokens=300 rate=20]") for n in range(4)]
    it.wait("home", 2, within=30)
    assert all(s.result(60).ok for s in streams)
    it.cluster.kill(0)
    it.cluster.restart(0)
    it.cluster.wait_for(
        lambda: _quietly(it.serves) == ("home", 1) and it.runners(1) == [],
        timeout=90,
        what="home again",
    )
    assert it.ask(QWEN).ok
    it.cluster.wait_for(
        lambda: it.ask(DEEPSEEK, "all of it [stub tokens=5]").ok,
        timeout=90,
        what="both",
    )
    assert it.serves() == ("guest", 1)


def test_other_routes(studios: Studios) -> None:
    """A model is asked for in the same way through every text API; what can't be held is served
    if the model is loaded, and no reason to load it"""
    it = studios

    def post(path: str, **body: object) -> httpx.Response:
        return httpx.post(f"{it.url}{path}", json=body, timeout=90)

    said = [{"role": "user", "content": "hi [stub tokens=5]"}]
    time.sleep(2.5)
    bench = post("/bench/chat/completions", model=DEEPSEEK, messages=said)
    assert bench.status_code == 503, bench.text
    assert bench.json()["error"]["reason"] == "not_loaded"
    time.sleep(1.5)
    assert it.serves() == ("home", 1) and it.status()["transition"] is None

    # Held, for each API in its own way
    claude = post("/v1/messages", model=DEEPSEEK, messages=said, max_tokens=50)
    assert claude.status_code == 200 and claude.json()["content"], claude.text
    assert it.serves() == ("guest", 1)
    for path, body in (
        ("/v1/responses", {"input": "hi [stub tokens=5]"}),
        ("/ollama/api/chat", {"messages": said, "stream": False}),
        ("/ollama/api/generate", {"prompt": "hi [stub tokens=5]", "stream": False}),
        ("/bench/chat/completions", {"messages": said}),
    ):
        answer = post(path, model=DEEPSEEK, **body)
        assert answer.status_code == 200, (path, answer.text)
        refused = post(path, model=HELPER, **body)
        assert refused.status_code == 503, (path, refused.text)
        assert refused.headers["x-exo-residency"] == "moved-by-policy"
    time.sleep(6.5)
    with httpx.stream(
        "POST",
        f"{it.url}/v1/responses",
        json={"model": QWEN, "input": "back [stub tokens=5]", "stream": True},
        timeout=60,
    ) as response:
        text = response.read().decode()
    assert "response.completed" in text and text.startswith(":")
    assert it.serves() == ("home", 1)


def test_a_runner_that_ignores_being_stopped_is_killed(studios: Studios) -> None:
    it = studios
    assert it.ask(DEEPSEEK, "x [stub tokens=5]").ok
    it.cluster.configure_stub(
        STUB.model_copy(update={"ignores_stop": True}), nodes=(1,)
    )
    old = it.runners(1)
    began = time.monotonic()
    assert it.post("/residency/load/home").json()["ok"] is True
    assert time.monotonic() - began > 15
    assert not any(psutil.pid_exists(pid) for pid in old)
    it.cluster.configure_stub(STUB)
    assert it.ask(DEEPSEEK, "y [stub tokens=5]").ok


def test_a_crashed_runner(studios: Studios) -> None:
    """Of the home model, and of the guest in the middle of an answer"""
    it = studios
    it.cluster.expect_fallbacks = True
    (pid,) = it.runners(0)
    psutil.Process(pid).kill()
    it.cluster.wait_for(
        lambda: it.serves() == ("home", 1) and it.runners(0) not in ([], [pid]),
        timeout=40,
        what="the home model again",
    )
    assert it.ask(QWEN).ok
    it.crashed("home", 1)
    assert it.ask(DEEPSEEK, "warm [stub tokens=5]").ok
    cut = it.chat(DEEPSEEK, "cut [stub tokens=900 rate=20]")
    time.sleep(1.5)
    psutil.Process(it.runners(1)[0]).kill()
    assert not cut.result(60).ok
    it.cluster.wait_for(
        lambda: it.ask(DEEPSEEK, "back [stub tokens=5]").ok, timeout=90, what="guest"
    )
    assert it.status()["alerts"] == 0


def test_a_client_that_leaves_calls_the_swap_off(studios: Studios) -> None:
    it = studios
    busy = it.chat(QWEN, "busy [stub tokens=500 rate=25]")
    time.sleep(0.5)
    for stream in (True, False):
        began = time.monotonic()
        if stream:
            it.ask(DEEPSEEK, stop=lambda t=began: time.monotonic() - t > 9)
        else:
            with pytest.raises(httpx.ReadTimeout):
                httpx.post(
                    f"{it.url}/v1/chat/completions",
                    json={
                        "model": DEEPSEEK,
                        "messages": [{"role": "user", "content": "x"}],
                    },
                    timeout=httpx.Timeout(4, connect=5),
                )
        it.cluster.wait_for(
            lambda: it.status()["models"]["guest"]["waiting"] == 0
            and it.status()["state"] == "steady",
            timeout=20,
            what="nobody waits",
        )
    assert it.ask(QWEN, "still here [stub tokens=5]").ok
    assert busy.result(60).ok
    assert it.serves() == ("home", 1)


def test_by_hand(studios: Studios) -> None:
    it = studios
    placement = httpx.get(
        f"{it.url}/instance/placement", params={"model_id": QWEN}, timeout=30
    ).json()
    by_hand = {"instance": placement}
    assert httpx.post(f"{it.url}/instance", json=by_hand).status_code == 409
    (home,) = it.status()["models"]["home"]["instances"]
    url = f"{it.url}/instance/{home['instanceId']}"
    assert httpx.delete(url).status_code == 409

    swap = httpx.post(
        f"{it.url}/instance/swap", json={"to_model_id": DEEPSEEK}, timeout=90
    )
    assert swap.status_code == 200 and it.serves() == ("guest", 1)
    (guest,) = it.status()["models"]["guest"]["instances"]
    gone = httpx.delete(f"{it.url}/instance/{guest['instanceId']}", timeout=90)
    assert gone.status_code == 200 and it.serves() == ("home", 1)

    # Work by hand: nothing comes back until it is over
    assert it.post("/residency/pause").json()["state"] == "paused"
    (home,) = it.status()["models"]["home"]["instances"]
    assert (
        httpx.delete(f"{it.url}/instance/{home['instanceId']}", timeout=60).status_code
        == 200
    )
    time.sleep(3)
    assert it.status()["models"]["home"]["instances"] == []
    assert it.post("/residency/resume").status_code == 200
    it.wait("home")


def test_many_swaps_leave_nothing_behind(studios: Studios) -> None:
    it = studios

    def free() -> dict[str, float]:
        return it.status()["freeGib"]

    # The nodes tell it every few seconds: the last part of a load shows after it serves
    before: dict[str, float] = {}
    while before != (before := free()):
        time.sleep(5)
    for turn in range(10):
        for role in ("guest", "home"):
            assert it.post(f"/residency/load/{role}").json()["ok"] is True
        model = DEEPSEEK if turn % 2 else QWEN
        assert it.ask(model, f"{turn} [stub tokens=5]").ok
        it.post("/residency/load/home")
    it.cluster.wait_for(lambda: free() == before, timeout=20, what="the memory back")
    assert len(it.runners(0)) == len(it.runners(1)) == 1
    assert it.status()["alerts"] == 0


def test_a_starved_home_model_and_too_many_swaps(tmp_path: Path) -> None:
    it = Studios(tmp_path, max_swaps=2, freeze_s=30)
    try:
        it.start()
        it.wait("home")
        assert it.ask(DEEPSEEK, "x [stub tokens=5]").ok
        over = threading.Event()

        def session() -> None:
            turn = 0
            while not over.is_set():
                turn += 1
                it.ask(DEEPSEEK, f"turn {turn} [stub tokens=30 rate=20]")
                time.sleep(0.3)

        user = threading.Thread(target=session, daemon=True)
        user.start()
        began = time.monotonic()
        answers: list[Reply] = []
        while not (answers and answers[-1].ok):
            assert time.monotonic() - began < 60
            answers.append(it.ask(QWEN, "please [stub tokens=5]"))
            time.sleep(1.5)
        over.set()
        assert time.monotonic() - began > 13
        user.join(60)
        # That was the second swap
        frozen = it.ask(DEEPSEEK)
        assert frozen.error is not None and "too often" in frozen.error["message"]
        assert it.status()["alerts"] == 1
    finally:
        it.cluster.close()


def test_the_first_start_after_the_old_lane(tmp_path: Path) -> None:
    """What the lane is now: two home instances, placed by the launcher and kept on both nodes'
    disks for the next start. The first start of this build must not bring them back."""
    it = Studios(tmp_path)
    residency = it.cluster.environment.pop("EXO_RESIDENCY_CONFIG")
    try:
        it.start()
        for count in (1, 2):
            query = {"model_id": QWEN, "sharding": "Pipeline", "min_nodes": "1"}
            placed = httpx.get(
                f"{it.url}/instance/placement", params=query, timeout=30
            ).json()
            body = next(iter(placed.values()))
            body["maxPrefixSessions"] = 8
            answer = httpx.post(
                f"{it.url}/instance", json={"instance": placed}, timeout=30
            )
            assert answer.status_code == 200, answer.text
            it.cluster.wait_for(
                lambda n=count: len(it.runners(0)) + len(it.runners(1)) == n,
                timeout=40,
                what="a runner",
            )
            time.sleep(4)
        it.cluster.wait_for(
            lambda: len(it.runners(0)) == len(it.runners(1)) == 1,
            timeout=40,
            what="both",
        )
        for index in (0, 1):
            it.cluster.quit(index)
        kept = list(it.cluster.nodes[0].home.glob("deployments*.json"))
        assert kept and QWEN in kept[0].read_text()

        it.cluster.environment["EXO_RESIDENCY_CONFIG"] = residency
        for index in (0, 1):
            it.cluster.restart(index)
        it.cluster.wait_for(
            lambda: _quietly(it.serves) == ("home", 1), timeout=60, what="home"
        )
        time.sleep(5)
        assert it.serves() == ("home", 1) and it.form() == "split"
        assert len(it.runners(0)) == len(it.runners(1)) == 1
        (home,) = it.status()["models"]["home"]["instances"]
        assert home["maxPrefixSessions"] == 9
        assert it.ask(DEEPSEEK, "x [stub tokens=5]").ok
    finally:
        it.cluster.close()
