"""A cluster of two simulated Studios for the residency controller, with the timers of production.

The clock runs SPEED times faster than the wall's, so that half an hour takes seconds; the
controller, its waits and its races are the real ones. The simulated cluster notes everything that
must never happen, whatever the rules decide: two models on one node, more memory used than there
is, a request cut off, an instance without the limit on its cached prompts.
"""

import contextlib
import json
import time
from collections.abc import AsyncIterator, Callable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from typing import final

import anyio
import pytest
from anyio.abc import TaskGroup

import exo.api.residency.controller as controller_module
from exo.api.residency.cluster import (
    CannotPlaceError,
    Cluster,
    Launch,
    LaunchError,
    LinkNow,
)
from exo.api.residency.controller import ResidencyController
from exo.api.residency.journal import Journal
from exo.api.residency.requests import Lease, RefusedError
from exo.shared.residency_config import ManagedModel, ResidencyConfig, Role
from exo.shared.types.common import DeploymentId, ModelId, NodeId
from exo.shared.types.worker.instances import (
    Instance,
    InstanceId,
    InstanceMeta,
    InstanceSettings,
)
from exo.shared.types.worker.runners import RunnerId
from exo.shared.types.worker.shards import Sharding
from exo.worker.tests.unittests.conftest import (
    get_mlx_ring_instance,
    get_pipeline_shard_metadata,
)

SPEED = 300.0
QWEN = ModelId("test/qwen4")
DEEPSEEK = ModelId("test/deepseek")
S1, S2 = NodeId("studio-1"), NodeId("studio-2")
TOTAL_GIB = 122.0
# On each node: Qwen4 whole, and split over both. It is read whole and then cut in either case
FOOTPRINT = {QWEN: 58.0, DEEPSEEK: 107.0}
SPLIT_FOOTPRINT = {QWEN: 42.0, DEEPSEEK: 107.0}
LOAD_SECONDS = {QWEN: 30.0, DEEPSEEK: 120.0}


# Whether Qwen4 has its split form, where a test doesn't say (see test_controller.py)
SPLIT = True


def config(*, split: bool | None = None, **changes: object) -> ResidencyConfig:
    """As on the Studios. Without `split`, Qwen4 always runs whole, on one or on both."""
    if split is None:
        split = SPLIT
    home_split = ManagedModel(
        model_id=QWEN,
        sharding=Sharding.Tensor,
        instance_meta=InstanceMeta.MlxJaccl,
        nodes=2,
        settings=InstanceSettings(max_prefix_sessions=9),
        min_free_gib=62,
        no_progress_s=90,
        load_max_s=180,
    )
    return ResidencyConfig.model_validate(
        {
            "home_split": home_split if split else None,
            "home": ManagedModel(
                model_id=QWEN,
                if_loaded_aliases=("qwen4-if-loaded",),
                sharding=Sharding.Pipeline,
                instance_meta=InstanceMeta.MlxRing,
                nodes=1,
                max_replicas=2,
                settings=InstanceSettings(max_prefix_sessions=8),
                min_free_gib=62,
                load_max_s=180,
            ),
            "guest": ManagedModel(
                model_id=DEEPSEEK,
                sharding=Sharding.Tensor,
                instance_meta=InstanceMeta.MlxJaccl,
                nodes=2,
                settings=InstanceSettings(
                    max_prefix_sessions=4, max_kv_tokens=1048576, kv_cache_bits=0
                ),
                min_free_gib=110,
                no_progress_s=120,
                load_max_s=420,
            ),
            **changes,
        }
    )


@final
@dataclass(eq=False)
class Running:
    launch: Launch
    placed_at: float
    ready_at: float
    # The state shows a deployment a moment before its instance
    shows_at: float
    # What becomes of its load
    fails_at: float | None = None
    hangs: bool = False
    # Set once it is gone without having been told to stop, with the requests it had
    lost: anyio.Event = field(default_factory=anyio.Event)


@final
class FakeCluster(Cluster):
    def __init__(self, now: Callable[[], float]) -> None:
        self.now = now
        self.running: dict[DeploymentId, Running] = {}
        self.away: set[NodeId] = set()
        # There, but not answering at the moment
        self.mute: set[NodeId] = set()
        self.linked: dict[NodeId, LinkNow] = {}
        # Runner processes, and when each is gone once its instance was stopped
        self.processes: dict[NodeId, dict[str, float | None]] = {S1: {}, S2: {}}
        # What each holds, while it loads (until then) and afterwards
        self.memory: dict[str, tuple[NodeId, float, float, float]] = {}
        self.exit_seconds = {QWEN: 1.0, DEEPSEEK: 5.0}
        self.memory_lag = 2.0
        self.never_exits: set[NodeId] = set()
        self.memory_lost: dict[NodeId, float] = {}
        self.link_down = False
        # How the next loads of a model end: "ok", "fail" or "hang"
        self.next_loads: dict[ModelId, list[str]] = {QWEN: [], DEEPSEEK: []}
        self.in_flight: dict[InstanceId, int] = {}
        self.violations: list[str] = []
        self.launched: list[ModelId] = []
        # The same, with the number of nodes
        self.forms: list[tuple[ModelId, int]] = []
        self.stopped: list[ModelId] = []

    @property
    def node_id(self) -> NodeId:
        return S1

    def in_charge(self) -> bool:
        return True

    def launches(self) -> list[Launch]:
        return [
            it.launch
            if self.now() >= it.shows_at
            else replace(it.launch, instance=None)
            for it in self.running.values()
        ]

    def reachable(self, launch: Launch) -> bool:
        return launch.instance is not None and not (launch.nodes & self.away)

    def usable(self, launch: Launch) -> bool:
        it = self.running.get(launch.deployment_id)
        return (
            it is not None
            and self.reachable(launch)
            and not it.hangs
            and it.fails_at is None
            and self.now() >= it.ready_at
        )

    def failure(self, launch: Launch) -> str | None:
        it = self.running.get(launch.deployment_id)
        if it is None or it.fails_at is None or self.now() < it.fails_at:
            return None
        return "boom\nTraceback (most recent call last):\n  File x"

    def nodes(self) -> list[NodeId]:
        return [it for it in (S1, S2) if it not in self.away]

    def reports(self) -> bool:
        return True

    def free_gib(self, node: NodeId) -> float | None:
        for runner, gone_at in list(self.processes[node].items()):
            if gone_at is not None and self.now() >= gone_at + self.memory_lag:
                self.memory.pop(runner, None)
        used = sum(
            loading if self.now() < until else loaded
            for at, loading, loaded, until in self.memory.values()
            if at == node
        )
        return TOTAL_GIB - used - self.memory_lost.get(node, 0.0)

    def name_of(self, node: NodeId) -> str:
        return str(node)

    async def plan(
        self, model: ManagedModel, node: NodeId | None, *, as_if_empty: bool
    ) -> Instance:
        nodes = [node] if node is not None else self.nodes()
        if len(nodes) < model.nodes or any(it in self.away for it in nodes):
            raise CannotPlaceError(f"it needs {model.nodes} devices")
        if model.nodes > 1 and self.link_down:
            raise CannotPlaceError("no RDMA-connected cycles available")
        nodes = nodes[: model.nodes]
        runners = {it: RunnerId() for it in nodes}
        return get_mlx_ring_instance(
            instance_id=InstanceId(),
            model_id=model.model_id,
            node_to_runner=runners,
            runner_to_shard={
                runner: get_pipeline_shard_metadata(model.model_id, rank, len(nodes))
                for rank, runner in enumerate(runners.values())
            },
        ).with_settings(model.settings)

    async def launch(self, instance: Instance) -> DeploymentId:
        await anyio.sleep(0)
        return self.put(instance)

    def put(self, instance: Instance, *, ready: bool = False) -> DeploymentId:
        deployment_id = DeploymentId()
        model = instance.shard_assignments.model_id
        launch = Launch(deployment_id, model, instance.settings, instance)
        now = self.now()
        if instance.settings.max_prefix_sessions is None:
            self.violations.append(f"{model} launched without a limit on its prompts")
        for node in launch.nodes:
            if node in self.away:
                raise LaunchError("a node can't be reached")
            if self._alive(node):
                self.violations.append(f"{model} launched beside a model on {node}")
            if (self.free_gib(node) or 0) < FOOTPRINT[model]:
                self.violations.append(f"{model} doesn't fit on {node}")
        split = len(launch.nodes) > 1
        how = (
            "ok"
            if ready or not self.next_loads[model]
            else self.next_loads[model].pop(0)
        )
        self.running[deployment_id] = Running(
            launch,
            now,
            now if ready else now + LOAD_SECONDS[model],
            now if ready else now + 1.5,
            fails_at=now + 10 if how == "fail" else None,
            hangs=how == "hang",
        )
        held = SPLIT_FOOTPRINT[model] if split else FOOTPRINT[model]
        until = self.running[deployment_id].ready_at
        for node, runner in launch.runners.items():
            self.processes[node][runner] = None
            self.memory[runner] = (node, FOOTPRINT[model], held, until)
        self.launched.append(model)
        self.forms.append((model, len(launch.nodes)))
        return deployment_id

    def _alive(self, node: NodeId) -> list[str]:
        return [
            runner
            for runner, gone_at in self.processes[node].items()
            if gone_at is None or self.now() < gone_at
        ]

    async def stop(self, launch: Launch) -> None:
        await anyio.sleep(0)
        self.remove(launch)

    def remove(self, launch: Launch) -> None:
        it = self.running.pop(launch.deployment_id, None)
        if it is None:
            return
        launch = it.launch
        assert launch.instance is not None
        if count := self.in_flight.get(launch.instance.instance_id, 0):
            self.violations.append(f"{launch.model_id}: {count} request(s) cut off")
        self.stopped.append(launch.model_id)
        for node, runner in launch.runners.items():
            self.processes[node][runner] = (
                float("inf")
                if node in self.never_exits
                else self.now() + self.exit_seconds[launch.model_id]
            )

    async def processes_on(self, node: NodeId) -> AbstractSet[str] | None:
        silent = node in self.away or node in self.mute
        return None if silent else set(self._alive(node))

    def links(self) -> Mapping[NodeId, LinkNow]:
        return self.linked

    # --- what happens to it ----------------------------------------------------------------

    def lose(self, node: NodeId) -> None:
        """A game: exo and its runners are gone from the node within seconds"""
        self.away.add(node)
        for it in self.running.values():
            if node in it.launch.nodes:
                self._end_requests(it)
        for runner in self.processes[node]:
            self.processes[node][runner] = self.now()
            self.memory.pop(runner, None)

    def _end_requests(self, it: Running) -> None:
        """Of an instance that is lost: they can't be finished, and nobody cut them off"""
        assert it.launch.instance is not None
        self.in_flight.pop(it.launch.instance.instance_id, None)
        it.lost.set()

    def take(self, node: NodeId) -> None:
        """A game, as the cluster sees it a moment later: the node has said goodbye, and what
        ran on it is out of the state"""
        self.lose(node)
        self.drop_lost()

    def crash(self, model: ModelId, *, dropped: bool) -> None:
        """The runners of one instance die. The cluster shows them as failed, or has dropped the
        instance by the time anyone looks."""
        it = next(it for it in self.running.values() if it.launch.model_id == model)
        for node, runner in it.launch.runners.items():
            self.processes[node][runner] = self.now()
            self.memory.pop(runner, None)
        self._end_requests(it)
        it.fails_at = self.now()
        if dropped:
            del self.running[it.launch.deployment_id]

    def fail(self, model: ModelId) -> None:
        """Its runners report that they failed"""
        it = next(it for it in self.running.values() if it.launch.model_id == model)
        it.fails_at = self.now()

    def start_again(self, model: ModelId, seconds: float) -> None:
        """What exo does with a runner that died: another one in the same instance"""
        it = next(it for it in self.running.values() if it.launch.model_id == model)
        it.fails_at, it.ready_at = None, self.now() + seconds

    def lose_idle(self, node: NodeId) -> None:
        """As `lose`, of a node that runs nothing: requests elsewhere go on"""
        assert not self._alive(node)
        self.away.add(node)

    def drop_lost(self) -> None:
        """What the master does with instances that lost a node, managed ones for good"""
        for it in list(self.running.values()):
            if it.launch.nodes & self.away:
                self._end_requests(it)
                self.remove(it.launch)


@final
@dataclass(eq=False)
class Call:
    """One client's request"""

    role: Role
    started: float
    # How long its prompt is read, with nothing for its client yet
    reads: float = 0.0
    # It ends with an error, and the instance goes on
    fails: bool = False
    outcome: str = "open"
    # The number of nodes of the instance that serves it
    nodes: int = 0
    admitted: float | None = None
    ended: float | None = None
    instance: InstanceId | None = None
    scope: anyio.CancelScope = field(default_factory=anyio.CancelScope)

    @property
    def waited(self) -> float:
        assert self.admitted is not None, self.outcome
        return self.admitted - self.started

    def hang_up(self) -> None:
        self.scope.cancel()


@final
class Lab:
    def __init__(self, residency: ResidencyConfig, tg: TaskGroup) -> None:
        self._zero = time.monotonic()
        self.cluster = FakeCluster(self.now)
        self.tg = tg
        self.controller = ResidencyController(
            residency,
            self.cluster,
            Journal(None),
            clock=self.now,
            in_flight=lambda: self.cluster.in_flight,
        )

    def now(self) -> float:
        return (time.monotonic() - self._zero) * SPEED + 10_000.0

    async def seconds(self, seconds: float) -> None:
        await anyio.sleep(seconds / SPEED)

    def loaded(self) -> dict[ModelId, int]:
        """The models that serve now, and how many instances of each"""
        found: dict[ModelId, int] = {}
        for launch in self.cluster.launches():
            if self.cluster.usable(launch):
                found[launch.model_id] = found.get(launch.model_id, 0) + 1
        return found

    async def until(
        self, check: Callable[[], bool], within: float, what: str = ""
    ) -> None:
        end = self.now() + within
        while not check():
            if self.now() > end:
                status = self.controller.status()
                raise AssertionError(f"not within {within:.0f} s: {what}; {status}")
            await anyio.sleep(0.001)

    async def home(self) -> None:
        await self.until(
            lambda: self.loaded() == {QWEN: 1} and self.controller.transition is None,
            400,
            "home",
        )

    def form(self) -> int | None:
        """On how many nodes the home model runs, None if it doesn't"""
        found = [
            len(it.nodes)
            for it in self.cluster.launches()
            if it.model_id == QWEN and self.cluster.usable(it)
        ]
        return max(found, default=None)

    async def runs(self, nodes: int, within: float = 400) -> None:
        """Until the home model runs on this many nodes, and nothing is under way"""
        await self.until(
            lambda: self.form() == nodes and self.controller.transition is None,
            within,
            f"the home model on {nodes}",
        )

    async def guest(self) -> None:
        await self.until(
            lambda: self.loaded() == {DEEPSEEK: 1}
            and self.controller.transition is None,
            900,
            "the guest",
        )

    def call(
        self,
        role: Role,
        seconds: float = 5.0,
        *,
        primary: bool = True,
        conversation: str | None = None,
        can_wait: bool = True,
        reads: float = 0.0,
        fails: bool = False,
    ) -> Call:
        call = Call(role, self.now(), reads, fails)
        lease = self.controller.enter(
            role, primary=primary, conversation=conversation, can_wait=can_wait
        )
        self.tg.start_soon(self._run, call, lease, seconds)
        return call

    async def _run(self, call: Call, lease: Lease, seconds: float) -> None:
        try:
            with call.scope:
                await self._be_served(call, lease, seconds)
        finally:
            if call.outcome == "open":
                call.outcome = "hung up"
            call.ended = self.now()
            lease.close()

    async def _be_served(self, call: Call, lease: Lease, seconds: float) -> None:
        """As the API does it (exo.api.main: _managed_chunks)"""
        controller = self.controller
        try:
            if not await controller.ask(lease):
                await controller.wait(lease)
            if not await self._serve(call, lease, seconds):
                await controller.again(lease)
                await controller.wait(lease)
                if not await self._serve(call, lease, seconds):
                    call.outcome = "cut"
        except RefusedError as error:
            call.outcome = error.refusal.reason

    async def _serve(self, call: Call, lease: Lease, seconds: float) -> bool:
        """False: its instance went away before its client had anything"""
        controller, in_flight = self.controller, self.cluster.in_flight
        model = controller.config.model(call.role).model_id
        candidates = sorted(
            (
                it.instance.instance_id
                for it in self.cluster.launches()
                if it.model_id == model and self.cluster.usable(it) and it.instance
            ),
            key=lambda key: in_flight.get(key, 0),
        )
        if not candidates:
            self.cluster.violations.append(f"{model}: admitted with nothing to run on")
            return True
        call.instance = controller.order(lease, candidates, in_flight)[0]
        controller.sent_to(lease, call.instance)
        call.admitted = self.now()
        in_flight[call.instance] = in_flight.get(call.instance, 0) + 1
        running = next(
            it
            for it in self.cluster.running.values()
            if it.launch.instance and it.launch.instance.instance_id == call.instance
        )
        call.nodes = len(running.launch.nodes)
        try:
            with anyio.move_on_after((call.reads + seconds) / SPEED) as done:
                await running.lost.wait()
        finally:
            in_flight[call.instance] = max(0, in_flight.get(call.instance, 0) - 1)
        if done.cancelled_caught:
            call.outcome = "failed" if call.fails else "served"
            if not call.fails:
                controller.hears(lease)
        elif self.now() - call.admitted < call.reads and call.nodes > 1:
            return False
        else:
            call.outcome = "cut"
        return True

    async def pulse(self) -> None:
        """What the API passes on: runners reporting progress, and changes of the state"""
        before: Mapping[ModelId, int] = {}
        while True:
            for it in list(self.cluster.running.values()):
                if not it.hangs and self.now() < it.ready_at:
                    for runner in it.launch.runners.values():
                        self.controller.heard_from(runner)
            if (loaded := self.loaded()) != before:
                before = loaded
                self.controller.changed()
            await anyio.sleep(0.002)


@contextlib.asynccontextmanager
async def lab(
    monkeypatch: pytest.MonkeyPatch,
    residency: ResidencyConfig | None = None,
    before: Callable[[Lab], None] | None = None,
    within: float = 60,
) -> AsyncIterator[Lab]:
    monkeypatch.setattr(controller_module, "_POLL", 0.002)
    monkeypatch.setattr(controller_module, "_TICK", 0.004)
    async with anyio.create_task_group() as tg:
        it = Lab(residency or config(), tg)
        if before is not None:
            before(it)
        tg.start_soon(it.controller.run)
        tg.start_soon(it.pulse)
        with anyio.fail_after(within):
            yield it
        # What GET /residency sends
        json.dumps(it.controller.status())
        assert it.cluster.violations == []
        tg.cancel_scope.cancel()
