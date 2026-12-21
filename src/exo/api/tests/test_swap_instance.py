"""M2 dynamic swap: POST /instance/swap logic (exo.api.swap) with a fake API/state.

No GPU, no cluster: the fake API records commands and simulates the event-sourced
state transitions the master would apply (DeleteInstance removes the instance and
its runners; CreateInstance adds the new instance and its runners).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from exo.api.swap import SwapInstanceParams, swap_instances
from exo.shared.models.model_cards import ModelId
from exo.shared.types.commands import CreateInstance, DeleteInstance
from exo.shared.types.memory import Memory
from exo.shared.types.worker.instances import InstanceMeta
from exo.shared.types.worker.runners import RunnerFailed, RunnerReady
from exo.shared.types.worker.shards import Sharding

OLD = ModelId("org/old-model")
NEW = ModelId("org/new-model")


class TensorShardMetadata:  # noqa: N801 - matches the tagged type name the swap code checks
    pass


class MlxJacclInstance:  # noqa: N801 - matches the tagged type name the swap code checks
    pass


def _instance(
    model: ModelId,
    instance_id: str,
    runners: list[str],
    *,
    meta: str = "jaccl",
    **settings: Any,
) -> Any:
    shard = TensorShardMetadata()
    cls = MlxJacclInstance if meta == "jaccl" else SimpleNamespace
    inst = cls()
    inst.instance_id = instance_id
    inst.shard_assignments = SimpleNamespace(
        model_id=model,
        runner_to_shard={r: shard for r in runners},
    )
    defaults: dict[str, Any] = {
        "jit": False,
        "max_kv_tokens": None,
        "max_prefix_sessions": None,
        "max_prefix_bytes": None,
        "prefill_step_size": None,
        "kv_cache_bits": None,
        "default_temperature": None,
        "default_top_p": None,
        "default_top_k": None,
        "default_min_p": None,
        "default_presence_penalty": None,
        "default_repetition_penalty": None,
        "default_frequency_penalty": None,
    }
    defaults.update(settings)
    for k, v in defaults.items():
        setattr(inst, k, v)
    return inst


def _mem(avail_gb: float) -> Any:
    return SimpleNamespace(ram_available=Memory.from_gb(avail_gb))


class _Placement:
    def __init__(self, model: ModelId, instance_id: str, runners: list[str]) -> None:
        self._inst = _instance(model, instance_id, runners)
        for attr in (
            "jit",
            "max_kv_tokens",
            "max_prefix_sessions",
            "max_prefix_bytes",
            "prefill_step_size",
            "kv_cache_bits",
            "default_temperature",
            "default_top_p",
            "default_top_k",
            "default_min_p",
            "default_presence_penalty",
            "default_repetition_penalty",
            "default_frequency_penalty",
        ):
            setattr(self, attr, getattr(self._inst, attr))

    def model_copy(self, update: dict[str, Any]) -> Any:
        clone = _Placement(
            self._inst.shard_assignments.model_id,
            self._inst.instance_id,
            [str(r) for r in self._inst.shard_assignments.runner_to_shard],
        )
        for k, v in update.items():
            setattr(clone, k, v)
        return clone

    def as_instance(self) -> Any:
        inst = self._inst
        for attr in (
            "jit",
            "max_kv_tokens",
            "max_prefix_sessions",
            "max_prefix_bytes",
            "prefill_step_size",
            "kv_cache_bits",
            "default_temperature",
            "default_top_p",
            "default_top_k",
            "default_min_p",
            "default_presence_penalty",
            "default_repetition_penalty",
            "default_frequency_penalty",
        ):
            setattr(inst, attr, getattr(self, attr))
        return inst


class FakeAPI:
    def __init__(self) -> None:
        self.state = SimpleNamespace(
            instances={}, runners={}, node_memory={"n1": _mem(105), "n2": _mem(107)}
        )
        self.commands: list[Any] = []
        self._swap_lock = None
        self.delete_applies = True
        self.new_ready = True
        self.new_failed = False
        self.reclaim_after_gb = 100.0
        self._placed: dict[str, Any] = {}
        self.placement_calls = 0

    async def get_placement(
        self, model_id: ModelId, sharding: Sharding, instance_meta: InstanceMeta, min_nodes: int
    ) -> Any:
        self.placement_calls += 1
        return _Placement(model_id, f"inst-{model_id}-{self.placement_calls}", ["r-new-1", "r-new-2"])

    async def _send(self, command: Any) -> None:
        self.commands.append(command)
        if isinstance(command, DeleteInstance):
            if not self.delete_applies:
                return
            old = self.state.instances.pop(command.instance_id)
            for rid in list(old.shard_assignments.runner_to_shard):
                self.state.runners.pop(rid, None)
            return
        if isinstance(command, CreateInstance):
            inst = command.instance
            model = inst.shard_assignments.model_id
            self.state.instances[inst.instance_id] = inst
            for rid in inst.shard_assignments.runner_to_shard:
                if self.new_failed and model == NEW:
                    self.state.runners[rid] = RunnerFailed.model_construct(
                        runner_id=rid, error_message="boom during load"
                    )
                elif model == NEW and not self.new_ready:
                    pass  # runner never shows up
                else:
                    self.state.runners[rid] = RunnerReady.model_construct(runner_id=rid)


def _seed_old(api: FakeAPI) -> Any:
    old = _instance(
        OLD,
        "inst-old",
        ["r-old-1", "r-old-2"],
        max_kv_tokens=1048576,
        max_prefix_sessions=4,
        kv_cache_bits=0,
        max_prefix_bytes=12884901888,
    )
    api.state.instances["inst-old"] = old
    for rid in ("r-old-1", "r-old-2"):
        api.state.runners[rid] = RunnerReady.model_construct(runner_id=rid)
    return old


async def test_swap_unloads_gates_places_and_copies_settings() -> None:
    api = FakeAPI()
    _seed_old(api)
    # while the old model is resident both nodes are nearly full
    api.state.node_memory = {"n1": _mem(20), "n2": _mem(25)}

    payload = SwapInstanceParams(to_model_id=NEW, settings={"maxKvTokens": 4096, "jit": False})
    res = await swap_instances(api, payload)

    assert res["ok"] is True
    assert [type(c).__name__ for c in api.commands] == ["DeleteInstance", "CreateInstance"]
    assert api.commands[0].instance_id == "inst-old"
    created = api.commands[1].instance
    assert created.shard_assignments.model_id == NEW
    assert created.max_kv_tokens == 4096
    assert res["unload"]["instance_id"] == "inst-old"
    assert res["unload"]["ram_available_gb_before"] == {"n1": 20.0, "n2": 25.0}
    assert res["unload"]["ram_available_gb_after"] == {"n1": 105.0, "n2": 107.0}
    assert res["placed"]["model_id"] == str(NEW)


async def test_swap_waits_for_reclaim_gate_before_placing() -> None:
    api = FakeAPI()
    _seed_old(api)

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
    api.state.node_memory = {"n1": _mem(30), "n2": _mem(35)}

    with pytest.raises(HTTPException) as ei:
        await swap_instances(
            api, SwapInstanceParams(to_model_id=NEW, wait_reclaim_s=0.3)
        )
    assert ei.value.status_code == 504
    detail = ei.value.detail
    assert detail["stage"] == "reclaim"
    assert [type(c).__name__ for c in api.commands] == ["DeleteInstance"]


async def test_swap_unload_timeout_places_nothing() -> None:
    api = FakeAPI()
    _seed_old(api)
    api.delete_applies = False

    with pytest.raises(HTTPException) as ei:
        await swap_instances(api, SwapInstanceParams(to_model_id=NEW, wait_unload_s=0.3))
    assert ei.value.status_code == 504
    assert ei.value.detail["stage"] == "unload"
    assert [type(c).__name__ for c in api.commands] == ["DeleteInstance"]


async def test_swap_place_failure_rolls_back_to_old_model() -> None:
    api = FakeAPI()
    _seed_old(api)
    api.new_failed = True

    with pytest.raises(HTTPException) as ei:
        await swap_instances(api, SwapInstanceParams(to_model_id=NEW, wait_ready_s=0.5))
    assert ei.value.status_code == 502
    detail = ei.value.detail
    assert detail["stage"] == "place"
    assert detail["rollback"]["ok"] is True
    assert detail["rollback"]["model_id"] == str(OLD)
    assert [type(c).__name__ for c in api.commands] == [
        "DeleteInstance",
        "CreateInstance",
        "CreateInstance",
    ]
    assert api.commands[2].instance.shard_assignments.model_id == OLD
    # the old model's settings/sharding were carried into the rollback placement
    assert api.commands[2].instance.max_kv_tokens == 1048576
    assert api.commands[2].instance.max_prefix_sessions == 4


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
    assert [type(c).__name__ for c in api.commands] == ["CreateInstance"]
