"""M2 dynamic swap: POST /instance/swap logic (exo.api.swap) with a fake API/state.

No GPU, no cluster: the fake API records what the swap asks of it and changes the state as the
master and the workers would (a stopped instance leaves it, a launched one enters it).
exo/testkit/tests has the swap between real nodes.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from fastapi import HTTPException

from exo.api.swap import SwapInstanceParams, swap_instances
from exo.api.types import CreateInstanceParams
from exo.shared.models.model_cards import ModelCard, ModelId, ModelTask
from exo.shared.types.backends import Backend
from exo.shared.types.common import DeploymentId, NodeId
from exo.shared.types.memory import Memory
from exo.shared.types.worker.instances import InstanceId, MlxJacclInstance
from exo.shared.types.worker.runners import (
    RunnerFailed,
    RunnerId,
    RunnerReady,
    ShardAssignments,
)
from exo.shared.types.worker.shards import (
    Sharding,
    TensorShardMetadata,
)

OLD = ModelId("org/old-model")
NEW = ModelId("org/new-model")


def _card(model_id: ModelId) -> ModelCard:
    return ModelCard(
        model_id=model_id,
        storage_size=Memory.from_mb(100000),
        n_layers=32,
        hidden_size=1000,
        supports_tensor=True,
        tasks=[ModelTask.TextGeneration],
        backends=[Backend.MlxMetal],
    )


def _instance(
    model: ModelId,
    instance_id: str,
    runners: list[str],
    **settings: Any,
) -> MlxJacclInstance:
    card = _card(model)
    n = len(runners)
    node_to_runner = {NodeId(f"node-{i}"): RunnerId(r) for i, r in enumerate(runners)}
    runner_to_shard = {
        RunnerId(r): TensorShardMetadata(
            model_card=card,
            device_rank=i,
            world_size=n,
            start_layer=0,
            end_layer=32,
            n_layers=32,
        )
        for i, r in enumerate(runners)
    }
    return MlxJacclInstance(
        instance_id=InstanceId(instance_id),
        shard_assignments=ShardAssignments(
            model_id=model,
            node_to_runner=node_to_runner,
            runner_to_shard=runner_to_shard,
        ),
        jaccl_devices=[[None, None]],
        jaccl_coordinators={NodeId("node-0"): "127.0.0.1:5000"},
        **settings,
    )


def _mem(avail_gb: float) -> Any:
    return SimpleNamespace(ram_available=Memory.from_gb(avail_gb))


class FakeAPI:
    """The API's own placement, launch and stop, with the state changing as the master and
    the workers would change it: a stopped instance leaves the state at once, its runners'
    processes some time later."""

    def __init__(self) -> None:
        self.state = SimpleNamespace(
            instances={},
            runners={},
            deployments={},
            node_memory={"n1": _mem(105), "n2": _mem(107)},
        )
        self.calls: list[tuple[str, Any]] = []
        self._swap_lock: Any = None
        self.delete_applies = True
        self.memory_returns = True
        self.new_ready = True
        self.new_failed = False
        self.placement_calls = 0
        self.processes: dict[NodeId, set[RunnerId]] = {}
        # How often a node is asked for its runners before a stopped one has exited; None: a
        # node that doesn't answer
        self.asked_until_exit: int | None = 0
        # Where the nodes reach the coordinator, placement by placement
        self.coordinators: list[str] = ["10.0.0.1"]

    async def get_placement(
        self,
        model_id: ModelId,
        sharding: Sharding,
        instance_meta: Any,
        min_nodes: int,
    ) -> MlxJacclInstance:
        self.placement_calls += 1
        at = self.coordinators[min(self.placement_calls, len(self.coordinators)) - 1]
        return _instance(
            model_id,
            f"inst-{model_id}-{self.placement_calls}",
            [f"r-new-{self.placement_calls}-1", f"r-new-{self.placement_calls}-2"],
        ).model_copy(
            update={
                "jaccl_coordinators": {
                    NodeId("node-0"): "0.0.0.0:5000",
                    NodeId("node-1"): f"{at}:5000",
                }
            }
        )

    async def create_instance(self, payload: CreateInstanceParams) -> Any:
        instance = payload.instance.model_copy(update={"deployment_id": DeploymentId()})
        self.calls.append(("create", instance))
        model = instance.shard_assignments.model_id
        self.state.instances[instance.instance_id] = instance
        self.state.deployments[instance.deployment_id] = SimpleNamespace(hold=None)
        for node, rid in instance.shard_assignments.node_to_runner.items():
            self.processes.setdefault(node, set()).add(rid)
            if self.new_failed and model == NEW:
                self.state.runners[rid] = RunnerFailed.model_construct(
                    runner_id=rid, error_message="boom during load"
                )
            elif model == NEW and not self.new_ready:
                pass  # runner never shows up
            else:
                self.state.runners[rid] = RunnerReady.model_construct(runner_id=rid)
        return SimpleNamespace(deployment_id=instance.deployment_id)

    async def delete_instance(self, instance_id: InstanceId) -> None:
        self.calls.append(("delete", instance_id))
        if not self.delete_applies:
            return
        # As DELETE /instance: an instance's id, or its deployment's
        found = [
            instance
            for instance in self.state.instances.values()
            if instance_id in (instance.instance_id, instance.deployment_id)
        ]
        if not found and instance_id in self.state.deployments:
            del self.state.deployments[instance_id]
            return
        if not found:
            raise HTTPException(status_code=404, detail="Instance not found")
        (old,) = found
        del self.state.instances[old.instance_id]
        self.state.deployments.pop(old.deployment_id, None)
        for rid in old.shard_assignments.runner_to_shard:
            self.state.runners.pop(rid, None)
        # the unloaded runner's wired memory comes back to the OS
        if self.memory_returns:
            self.state.node_memory = {"n1": _mem(105), "n2": _mem(107)}

    async def runners_on(self, node_id: NodeId) -> set[RunnerId] | None:
        if self.asked_until_exit is None:
            return None
        if self.asked_until_exit > 0:
            self.asked_until_exit -= 1
        else:
            self.processes[node_id] = {
                rid
                for rid in self.processes.get(node_id, set())
                if rid in self.state.runners
            }
        return self.processes.get(node_id, set())

    def called(self) -> list[str]:
        return [name for name, _ in self.calls]


def _seed_old(api: FakeAPI) -> MlxJacclInstance:
    old = _instance(
        OLD,
        "inst-old",
        ["r-old-1", "r-old-2"],
        max_kv_tokens=1048576,
        max_prefix_sessions=4,
        kv_cache_bits=0,
        max_prefix_bytes=12884901888,
    )
    api.state.instances[old.instance_id] = old
    for node, rid in old.shard_assignments.node_to_runner.items():
        api.state.runners[rid] = RunnerReady.model_construct(runner_id=rid)
        api.processes[node] = {rid}
    return old


async def test_swap_unloads_gates_places_and_copies_settings() -> None:
    api = FakeAPI()
    _seed_old(api)
    # while the old model is resident both nodes are nearly full
    api.state.node_memory = {"n1": _mem(20), "n2": _mem(25)}

    payload = SwapInstanceParams(
        to_model_id=NEW, settings={"maxKvTokens": 4096, "jit": False}
    )
    res = await swap_instances(api, payload)

    assert res["ok"] is True
    assert api.called() == ["delete", "create"]
    assert api.calls[0][1] == "inst-old"
    created = api.calls[1][1]
    assert created.shard_assignments.model_id == NEW
    assert created.max_kv_tokens == 4096
    assert res["unload"]["instance_id"] == "inst-old"
    assert res["unload"]["ram_available_gb_before"] == {"n1": 20.0, "n2": 25.0}
    assert res["unload"]["ram_available_gb_after"] == {"n1": 105.0, "n2": 107.0}
    assert res["placed"]["model_id"] == str(NEW)


async def test_swap_waits_for_reclaim_gate_before_placing() -> None:
    api = FakeAPI()
    _seed_old(api)
    api.memory_returns = False

    class CountingMem(dict):  # type: ignore[type-arg]
        reads = 0

        def items(self):  # type: ignore[override]
            CountingMem.reads += 1
            if CountingMem.reads >= 3:
                dict.update(self, {"n1": _mem(105), "n2": _mem(107)})
            else:
                dict.update(self, {"n1": _mem(30), "n2": _mem(35)})
            return super().items()

    api.state.node_memory = CountingMem({"n1": _mem(30), "n2": _mem(35)})
    res = await swap_instances(api, SwapInstanceParams(to_model_id=NEW))
    assert res["ok"] is True
    assert CountingMem.reads >= 3  # the gate polled until ram_available came back
    assert res["unload"]["reclaim_min_gb"] == 60.0


async def test_swap_reclaim_timeout_places_nothing() -> None:
    api = FakeAPI()
    _seed_old(api)
    api.memory_returns = False
    api.state.node_memory = {"n1": _mem(30), "n2": _mem(35)}

    with pytest.raises(HTTPException) as ei:
        await swap_instances(
            api, SwapInstanceParams(to_model_id=NEW, wait_reclaim_s=0.3)
        )
    assert ei.value.status_code == 504
    assert isinstance(
        ei.value.detail, str
    )  # ErrorInfo.message is a str; a dict detail breaks the handler
    detail = json.loads(ei.value.detail)
    assert detail["stage"] == "reclaim"
    assert api.called() == ["delete"]


async def test_swap_unload_timeout_places_nothing() -> None:
    api = FakeAPI()
    _seed_old(api)
    api.delete_applies = False

    with pytest.raises(HTTPException) as ei:
        await swap_instances(
            api, SwapInstanceParams(to_model_id=NEW, wait_unload_s=0.3)
        )
    assert ei.value.status_code == 504
    assert isinstance(ei.value.detail, str)
    assert json.loads(ei.value.detail)["stage"] == "unload"
    assert api.called() == ["delete"]


async def test_swap_place_failure_rolls_back_to_old_model() -> None:
    api = FakeAPI()
    _seed_old(api)
    api.new_failed = True

    with pytest.raises(HTTPException) as ei:
        await swap_instances(api, SwapInstanceParams(to_model_id=NEW, wait_ready_s=0.5))
    assert ei.value.status_code == 502
    assert isinstance(ei.value.detail, str)
    detail = json.loads(ei.value.detail)
    assert detail["stage"] == "place"
    assert detail["rollback"]["ok"] is True
    assert detail["rollback"]["model_id"] == str(OLD)
    # The failed launch is stopped before the old model is placed again: the cluster would
    # otherwise keep starting its runners next to it
    assert api.called() == ["delete", "create", "delete", "create"]
    assert api.calls[2][1] == api.calls[1][1].deployment_id
    restored = api.calls[3][1]
    assert restored.shard_assignments.model_id == OLD
    # the old model's settings were carried into the rollback placement
    assert restored.max_kv_tokens == 1048576
    assert restored.max_prefix_sessions == 4
    assert [i.shard_assignments.model_id for i in api.state.instances.values()] == [OLD]


async def test_swap_waits_until_the_old_runners_have_exited() -> None:
    """A deleted instance and its runners leave the state at once, while a runner still parks
    its sessions and holds the model's memory: its nodes are asked until it is gone."""
    api = FakeAPI()
    _seed_old(api)
    api.asked_until_exit = 3

    res = await swap_instances(api, SwapInstanceParams(to_model_id=NEW))

    assert res["ok"] is True
    assert api.asked_until_exit == 0
    assert api.called() == ["delete", "create"]


async def test_swap_places_nothing_while_the_old_runners_live() -> None:
    api = FakeAPI()
    _seed_old(api)
    api.asked_until_exit = 10_000

    with pytest.raises(HTTPException) as ei:
        await swap_instances(
            api, SwapInstanceParams(to_model_id=NEW, wait_unload_s=0.3)
        )

    assert ei.value.status_code == 504
    assert json.loads(ei.value.detail)["stage"] == "unload"
    assert api.called() == ["delete"]


async def test_swap_leaves_a_node_that_does_not_answer_to_the_reclaim_gate() -> None:
    api = FakeAPI()
    _seed_old(api)
    api.asked_until_exit = None

    res = await swap_instances(api, SwapInstanceParams(to_model_id=NEW))

    assert res["ok"] is True
    assert api.called() == ["delete", "create"]


async def test_swap_stops_a_launch_that_never_gets_ready() -> None:
    api = FakeAPI()
    _seed_old(api)
    api.new_ready = False

    with pytest.raises(HTTPException) as ei:
        await swap_instances(
            api,
            SwapInstanceParams(
                to_model_id=NEW, wait_ready_s=0.3, reload_on_failure=False
            ),
        )

    assert ei.value.status_code == 504
    assert "rollback" not in json.loads(ei.value.detail)
    assert api.called() == ["delete", "create", "delete"]
    assert api.state.instances == {}


async def test_swap_is_one_at_a_time() -> None:
    import anyio

    api = FakeAPI()
    _seed_old(api)
    api._swap_lock = anyio.Lock()
    await api._swap_lock.acquire()

    with pytest.raises(HTTPException) as ei:
        await swap_instances(api, SwapInstanceParams(to_model_id=NEW))
    assert ei.value.status_code == 409


async def test_swap_empty_cluster_just_places() -> None:
    api = FakeAPI()
    res = await swap_instances(api, SwapInstanceParams(to_model_id=NEW))
    assert res["ok"] is True
    assert "unload" not in res
    assert api.called() == ["create"]


# adurham fork: a model that needs all of the cluster, in turns with several instances of another


def _seed_home(api: FakeAPI) -> list[MlxJacclInstance]:
    """An instance of the old model on each node, as launched through the API"""
    home: list[MlxJacclInstance] = []
    for n in (0, 1):
        instance = _instance(
            OLD, f"inst-old-{n}", [f"r-old-{n}"], max_prefix_sessions=8
        )
        assignments = instance.shard_assignments.model_copy(
            update={"node_to_runner": {NodeId(f"node-{n}"): RunnerId(f"r-old-{n}")}}
        )
        instance = instance.model_copy(
            update={
                "shard_assignments": assignments,
                "deployment_id": DeploymentId(f"dep-old-{n}"),
            }
        )
        home.append(instance)
        api.state.instances[instance.instance_id] = instance
        api.state.deployments[instance.deployment_id] = SimpleNamespace(hold=None)
        api.state.runners[RunnerId(f"r-old-{n}")] = RunnerReady.model_construct()
        api.processes[NodeId(f"node-{n}")] = {RunnerId(f"r-old-{n}")}
    return home


def _all(**changes: Any) -> SwapInstanceParams:
    return SwapInstanceParams.model_validate(
        {
            "to_model_id": NEW,
            "unload_all": True,
            "reload_on_failure": False,
            **changes,
        }
    )


async def test_swap_unloads_every_instance_and_every_waiting_deployment() -> None:
    api = FakeAPI()
    _seed_home(api)
    # One more deployment of the old model, waiting for a device: the cluster would place it
    # beside the new model as soon as it could
    api.state.deployments[DeploymentId("dep-waiting")] = SimpleNamespace(hold=None)

    res = await swap_instances(api, _all())

    assert res["ok"] is True
    assert [c for c in api.called()] == ["delete", "delete", "delete", "create"]
    assert {i["instance_id"] for i in res["unload"]["instances"]} == {
        "inst-old-0",
        "inst-old-1",
    }
    (left,) = api.state.instances.values()
    assert left.shard_assignments.model_id == NEW
    assert list(api.state.deployments) == [left.deployment_id]


async def test_swap_into_an_empty_cluster_with_unload_all() -> None:
    api = FakeAPI()
    res = await swap_instances(api, _all())
    assert res["ok"] is True
    assert res["unload"]["instances"] == []
    assert api.called() == ["create"]


async def test_unload_all_waits_for_the_runners_on_every_node() -> None:
    api = FakeAPI()
    _seed_home(api)
    api.asked_until_exit = 5
    res = await swap_instances(api, _all())
    assert res["ok"] is True
    assert api.asked_until_exit == 0


async def test_unload_all_puts_nothing_back() -> None:
    """What comes back is one caller's to say: with both the swap and the caller placing, there
    would be two of it."""
    api = FakeAPI()
    _seed_home(api)
    with pytest.raises(HTTPException) as ei:
        await swap_instances(api, _all(reload_on_failure=True))
    assert ei.value.status_code == 400
    assert api.calls == []

    api.new_failed = True
    with pytest.raises(HTTPException) as ei:
        await swap_instances(api, _all())
    assert ei.value.status_code == 502
    assert "rollback" not in json.loads(ei.value.detail)
    assert api.state.instances == {}
    assert api.state.deployments == {}


@pytest.mark.parametrize("launched", ["an instance", "a deployment"])
async def test_unload_all_gives_way_to_a_launch_made_meanwhile(
    launched: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Someone ends the window while the memory comes back: the old model is placed again, and
    the new one must not land beside it."""
    api = FakeAPI()
    _seed_home(api)
    api.coordinators = ["100.64.0.1", "192.168.201.1"]

    async def launch(_seconds: float) -> None:
        api.state.deployments[DeploymentId("dep-back")] = SimpleNamespace(hold=None)
        if launched == "an instance":
            back = _instance(OLD, "inst-back", ["r-back"])
            api.state.instances[back.instance_id] = back

    monkeypatch.setattr("exo.api.swap.anyio.sleep", launch)
    with pytest.raises(HTTPException) as ei:
        await swap_instances(api, _all(coordinator_prefix="192.168.201."))

    assert ei.value.status_code == 409
    assert "giving way" in json.loads(ei.value.detail)["error"]
    assert "create" not in api.called()


async def test_a_deployment_on_hold_does_not_stop_a_swap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a restart of the cluster, launches that a node had on its disk come back on hold."""
    api = FakeAPI()
    api.coordinators = ["100.64.0.1", "192.168.201.1"]

    async def node_arrives(_seconds: float) -> None:
        api.state.deployments[DeploymentId("dep-disk")] = SimpleNamespace(
            hold=SimpleNamespace(kind="Restored")
        )

    monkeypatch.setattr("exo.api.swap.anyio.sleep", node_arrives)
    assert (await swap_instances(api, _all(coordinator_prefix="192.168.201.")))["ok"]


async def test_unload_all_does_not_go_with_one_target() -> None:
    api = FakeAPI()
    _seed_home(api)
    with pytest.raises(HTTPException) as ei:
        await swap_instances(api, _all(unload_model_id=OLD))
    assert ei.value.status_code == 400
    assert api.calls == []


async def test_swap_waits_for_the_link_the_control_channel_should_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The nodes check their links every 10 s: right after a start the fast one isn't known, and
    a placement made then would use a slow one."""
    api = FakeAPI()
    api.coordinators = ["100.64.0.1", "100.64.0.1", "192.168.201.1"]
    monkeypatch.setattr("exo.api.swap.anyio.sleep", _no_sleep)

    res = await swap_instances(api, _all(coordinator_prefix="192.168.201."))

    assert res["ok"] is True
    assert api.placement_calls == 3
    created = api.calls[-1][1]
    assert created.jaccl_coordinators[NodeId("node-1")] == "192.168.201.1:5000"


async def test_swap_refuses_a_control_channel_over_another_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeAPI()
    api.coordinators = ["100.64.0.1"]
    monkeypatch.setattr("exo.api.swap._COORDINATOR_LINK_TIMEOUT_SECONDS", 0.0)

    with pytest.raises(HTTPException) as ei:
        await swap_instances(api, _all(coordinator_prefix="192.168.201."))

    assert ei.value.status_code == 409
    assert "100.64.0.1" in json.loads(ei.value.detail)["error"]
    assert api.called() == []


async def test_swap_ends_when_someone_stops_the_new_model() -> None:
    """Its launch taken away while it loads (someone wants the devices back): said at once, not
    when wait_ready_s is over."""
    api = FakeAPI()
    api.new_ready = False

    async def take_it_away() -> None:
        while not api.state.deployments:
            await anyio.sleep(0.01)
        await api.delete_instance(InstanceId(next(iter(api.state.deployments))))

    with anyio.fail_after(10):
        async with anyio.create_task_group() as tg:
            tg.start_soon(take_it_away)
            with pytest.raises(HTTPException) as ei:
                await swap_instances(api, _all(wait_ready_s=600))
    assert ei.value.status_code == 409
    assert "was stopped" in json.loads(ei.value.detail)["error"]


async def _no_sleep(_seconds: float) -> None:
    pass
