"""M2 dynamic model swap (unload -> reclaim gate -> place next) on the exo API.

``POST /instance/swap`` is the one call the residency broker uses to hand the
cluster from one resident model to another WITHOUT restarting any exo process:

1. UNLOAD: what ``DELETE /instance`` does (the instance's deployment is removed, so
   nothing places it again). ``unload_all`` takes every instance, and the deployments that
   wait for one. The worker sends a ``Shutdown`` task to each runner;
   with ``EXO_DSV41_SHUTDOWN_PARK=1`` the runner parks its KV to SSD before exiting
   (park-on-delete, M1) and the worker waits ``EXO_SHUTDOWN_TASK_TIMEOUT_SECONDS``
   for that task. The instance and its runners leave the state at once, so the API
   asks their nodes until the runners' processes have exited (``wait_unload_s``).
2. RECLAIM GATE: wait until every node's reported ``ram_available`` is at least
   ``reclaim_min_gb`` (default ``EXO_SWAP_RECLAIM_MIN_GB`` = 60 GiB). macOS frees a
   dead runner's wired memory asynchronously; the gate makes sure it is back
   before the next model is placed (a timeout here never places anything).
3. PLACE: the same placement computation ``GET /instance/placement`` uses, the
   caller's ``settings`` copied onto the new instance, what ``POST /instance`` does,
   then wait until every runner is ready. ``coordinator_prefix`` refuses an RDMA
   placement whose control channel would run over any other network (a slow relay, say).
4. ROLLBACK: if the new model fails or times out, its launch is stopped, and
   (``reload_on_failure``) the unloaded model is placed again with its old
   settings/sharding/meta. Only for one unloaded instance: after ``unload_all`` a failure
   leaves the cluster empty, for the caller to fill. Such a swap also gives way (409) to
   whatever is launched while it waits for the memory: someone has taken the devices back.

One swap at a time: the API's ``_swap_lock`` answers 409 while another swap runs.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

import anyio
from fastapi import HTTPException
from loguru import logger
from pydantic import BaseModel, Field

from exo.api.types import CreateInstanceParams
from exo.shared.model_readiness import instance_is_ready
from exo.shared.models.model_cards import ModelId
from exo.shared.types.common import DeploymentId, NodeId
from exo.shared.types.worker.instances import (
    Instance,
    InstanceId,
    InstanceMeta,
    MlxJacclInstance,
)
from exo.shared.types.worker.runners import RunnerFailed, RunnerId
from exo.shared.types.worker.shards import Sharding

#: How long a failed launch may take to be gone before the previous model is placed again
_WITHDRAW_TIMEOUT_SECONDS = 120.0
#: How long a link with the wanted prefix may take to show. The nodes check their links to each
#: other every 10 s, so after a start or a cut one is found within that time
_COORDINATOR_LINK_TIMEOUT_SECONDS = 45.0
#: The coordinator's own entry: it listens on every address
_ANY_ADDRESS = "0.0.0.0"  # noqa: S104 - compared with, never bound

#: request JSON name (camelCase as start_cluster.sh sends it, or snake_case) -> instance attribute
_SETTING_FIELDS: dict[str, str] = {
    "maxKvTokens": "max_kv_tokens",
    "max_kv_tokens": "max_kv_tokens",
    "maxPrefixSessions": "max_prefix_sessions",
    "max_prefix_sessions": "max_prefix_sessions",
    "maxPrefixBytes": "max_prefix_bytes",
    "max_prefix_bytes": "max_prefix_bytes",
    "prefillStepSize": "prefill_step_size",
    "prefill_step_size": "prefill_step_size",
    "kvCacheBits": "kv_cache_bits",
    "kv_cache_bits": "kv_cache_bits",
    "defaultTemperature": "default_temperature",
    "default_temperature": "default_temperature",
    "defaultTopP": "default_top_p",
    "default_top_p": "default_top_p",
    "defaultTopK": "default_top_k",
    "default_top_k": "default_top_k",
    "defaultMinP": "default_min_p",
    "default_min_p": "default_min_p",
    "defaultPresencePenalty": "default_presence_penalty",
    "default_presence_penalty": "default_presence_penalty",
    "defaultRepetitionPenalty": "default_repetition_penalty",
    "default_repetition_penalty": "default_repetition_penalty",
    "defaultFrequencyPenalty": "default_frequency_penalty",
    "default_frequency_penalty": "default_frequency_penalty",
    "jit": "jit",
}

_INSTANCE_SETTING_ATTRS: tuple[str, ...] = tuple(
    dict.fromkeys(_SETTING_FIELDS.values())
)


class SwapInstanceParams(BaseModel):
    """Body of ``POST /instance/swap``."""

    to_model_id: ModelId
    sharding: Sharding = Sharding.Tensor
    instance_meta: InstanceMeta = InstanceMeta.MlxJaccl
    min_nodes: int = 2
    #: Which resident instance to unload. Default: the only resident instance
    #: (an empty cluster just places ``to_model_id``). ``unload_model_id`` matches
    #: by model when several instances could be resident.
    unload_instance_id: InstanceId | None = None
    unload_model_id: ModelId | None = None
    #: Unload everything: every instance, and every deployment without one.
    unload_all: bool = False
    #: Per-instance settings copied onto the new instance (``maxKvTokens`` etc.).
    settings: dict[str, Any] = Field(default_factory=dict)
    #: Reclaim gate threshold; None -> EXO_SWAP_RECLAIM_MIN_GB (default 60 GiB).
    reclaim_min_gb: float | None = None
    wait_unload_s: float = 180.0
    wait_reclaim_s: float = 60.0
    wait_ready_s: float = 900.0
    reload_on_failure: bool = True
    #: The nodes must reach the RDMA instance's coordinator at an address that starts with this.
    coordinator_prefix: str | None = None


def _gb(mem: Any) -> float:
    return round(mem.in_bytes / float(1024**3), 2)


def _ram_available(api: Any) -> dict[str, float]:
    return {str(nid): _gb(m.ram_available) for nid, m in api.state.node_memory.items()}


def _normalize_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in (settings or {}).items():
        attr = _SETTING_FIELDS.get(key)
        if attr is None:
            raise HTTPException(status_code=400, detail=f"unknown swap setting {key!r}")
        out[attr] = value
    return out


def _instance_sharding(instance: Any) -> Sharding:
    for shard in instance.shard_assignments.runner_to_shard.values():
        if type(shard).__name__ == "TensorShardMetadata":
            return Sharding.Tensor
    return Sharding.Pipeline


def _instance_meta(instance: Any) -> InstanceMeta:
    if type(instance).__name__ == "MlxJacclInstance":
        return InstanceMeta.MlxJaccl
    return InstanceMeta.MlxRing


def _unload_targets(api: Any, payload: SwapInstanceParams) -> list[InstanceId]:
    if payload.unload_all:
        if (
            payload.unload_instance_id is not None
            or payload.unload_model_id is not None
        ):
            raise HTTPException(
                status_code=400,
                detail="unload_all goes without unload_instance_id and unload_model_id",
            )
        return list(api.state.instances)
    target = _resolve_unload_target(api, payload)
    return [] if target is None else [target]


def _resolve_unload_target(api: Any, payload: SwapInstanceParams) -> InstanceId | None:
    if payload.unload_instance_id is not None:
        if payload.unload_instance_id not in api.state.instances:
            raise HTTPException(
                status_code=404, detail="unload_instance_id not found in state"
            )
        return payload.unload_instance_id
    if payload.unload_model_id is not None:
        matches = [
            iid
            for iid, inst in api.state.instances.items()
            if inst.shard_assignments.model_id == payload.unload_model_id
        ]
        if len(matches) == 0:
            return None
        if len(matches) > 1:
            raise HTTPException(
                status_code=409,
                detail=f"{len(matches)} instances for model {payload.unload_model_id}; pass unload_instance_id",
            )
        return matches[0]
    ids = list(api.state.instances.keys())
    if len(ids) == 0:
        return None
    if len(ids) == 1:
        return ids[0]
    raise HTTPException(
        status_code=409,
        detail="multiple instances resident; pass unload_instance_id or unload_model_id",
    )


async def _wait_unloaded(
    api: Any,
    instance_id: InstanceId,
    node_to_runner: Mapping[NodeId, RunnerId],
    timeout: float,
) -> None:
    """Wait until the instance has left the state and its runners' processes have exited.

    The state drops an instance's runners with it, before they have parked and exited, so
    each node is asked for the runners it still has. A node that doesn't say is left to the
    reclaim gate."""
    deadline = anyio.current_time() + timeout
    while True:
        gone = instance_id not in api.state.instances
        for node_id, runner_id in node_to_runner.items():
            if not gone:
                break
            present = await api.runners_on(node_id)
            gone = present is None or runner_id not in present
        if gone:
            return
        if anyio.current_time() >= deadline:
            raise HTTPException(
                status_code=504,
                detail=f"instance {instance_id} still resident after {timeout:.0f}s",
            )
        await anyio.sleep(0.25)


async def _reclaim_gate(api: Any, min_gb: float, timeout: float) -> dict[str, float]:
    deadline = anyio.current_time() + timeout
    while True:
        mem = _ram_available(api)
        if mem and all(v >= min_gb for v in mem.values()):
            return mem
        if anyio.current_time() >= deadline:
            raise HTTPException(
                status_code=504,
                detail=f"reclaim gate: ram_available {mem} below {min_gb:.1f} GiB after {timeout:.0f}s",
            )
        await anyio.sleep(0.25)


async def _place(
    api: Any,
    model_id: ModelId,
    sharding: Sharding,
    instance_meta: InstanceMeta,
    min_nodes: int,
    settings: dict[str, Any],
    wait_ready_s: float,
    *,
    coordinator_prefix: str | None = None,
    into_empty: bool = False,
) -> dict[str, Any]:
    placement = await _placement(
        api, model_id, sharding, instance_meta, min_nodes, coordinator_prefix
    )
    if into_empty and _anything_launched(api):
        raise HTTPException(
            status_code=409,
            detail=f"something else was launched before {model_id} could be: giving way to it",
        )
    instance = placement.model_copy(update=settings) if settings else placement
    created = await api.create_instance(CreateInstanceParams(instance=instance))
    try:
        return await _wait_ready(api, created.deployment_id, model_id, wait_ready_s)
    except HTTPException:
        # Not left behind: its runners would be started again (the cluster keeps a launch
        # running until it is stopped) next to whatever is placed instead of it
        await _withdraw(api, created.deployment_id)
        raise


def _anything_launched(api: Any) -> bool:
    """Whether the cluster runs a model, or is about to. A deployment on hold isn't: one that a
    node had on its disk comes back like that."""
    return bool(api.state.instances) or any(
        deployment.hold is None for deployment in api.state.deployments.values()
    )


async def _placement(
    api: Any,
    model_id: ModelId,
    sharding: Sharding,
    instance_meta: InstanceMeta,
    min_nodes: int,
    coordinator_prefix: str | None,
) -> Instance:
    """The placement, once its nodes reach the coordinator at the wanted address. Placement
    itself takes another address when that one isn't there, which works, but slowly."""
    deadline = anyio.current_time() + _COORDINATOR_LINK_TIMEOUT_SECONDS
    while True:
        placement = await api.get_placement(
            model_id, sharding, instance_meta, min_nodes
        )
        if coordinator_prefix is None:
            return placement
        if not isinstance(placement, MlxJacclInstance):
            raise HTTPException(
                status_code=409,
                detail=f"coordinator_prefix is for RDMA instances, not {type(placement).__name__}",
            )
        reached = [
            address
            for address in placement.jaccl_coordinators.values()
            if not address.startswith(_ANY_ADDRESS)
        ]
        if all(address.startswith(coordinator_prefix) for address in reached):
            return placement
        if anyio.current_time() >= deadline:
            raise HTTPException(
                status_code=409,
                detail=f"the nodes reach the coordinator at {reached}, not at {coordinator_prefix}*",
            )
        await anyio.sleep(1)


async def _wait_ready(
    api: Any, deployment_id: DeploymentId, model_id: ModelId, wait_ready_s: float
) -> dict[str, Any]:
    deadline = anyio.current_time() + wait_ready_s
    while True:
        inst = _instance_of(api, deployment_id)
        if inst is not None:
            runner_ids = list(inst.shard_assignments.runner_to_shard.keys())
            if runner_ids and instance_is_ready(inst, api.state.runners):
                return {
                    "instance_id": str(inst.instance_id),
                    "model_id": str(model_id),
                    "runners": [str(r) for r in runner_ids],
                }
            for rid in runner_ids:
                status = api.state.runners.get(rid)
                if isinstance(status, RunnerFailed):
                    raise HTTPException(
                        status_code=502,
                        detail=f"runner {rid} failed: {status.error_message}",
                    )
        elif deployment_id not in api.state.deployments:
            # A launch is in the state by the time the API has made it: someone stopped it, or
            # it lost a node and is a guest (exo.shared.turns)
            raise HTTPException(
                status_code=409,
                detail=f"{model_id} was stopped, or lost a node, before it was ready",
            )
        if anyio.current_time() >= deadline:
            raise HTTPException(
                status_code=504,
                detail=f"timed out after {wait_ready_s:.0f}s waiting for {model_id}",
            )
        await anyio.sleep(0.25)


def _instance_of(api: Any, deployment_id: DeploymentId) -> Instance | None:
    return next(
        (i for i in api.state.instances.values() if i.deployment_id == deployment_id),
        None,
    )


async def _withdraw(api: Any, deployment_id: DeploymentId) -> None:
    """Stop a launch that failed. Best effort: the failure is what the caller reports."""
    inst = _instance_of(api, deployment_id)
    try:
        await api.delete_instance(InstanceId(deployment_id))
        if inst is not None:
            await _wait_unloaded(
                api,
                inst.instance_id,
                inst.shard_assignments.node_to_runner,
                _WITHDRAW_TIMEOUT_SECONDS,
            )
    except HTTPException as exc:
        logger.warning(
            f"Could not stop the failed launch {deployment_id}: {exc.detail}"
        )


async def _unload(
    api: Any, payload: SwapInstanceParams, targets: list[InstanceId]
) -> dict[str, Any]:
    """Stop the instances, wait until their runners are gone and the nodes have the memory."""
    old = {target: api.state.instances[target] for target in targets}
    unloaded = [
        {
            "instance_id": str(target),
            "model_id": str(instance.shard_assignments.model_id),
        }
        for target, instance in old.items()
    ]
    before = _ram_available(api)
    t0 = anyio.current_time()
    try:
        for target in targets:
            await api.delete_instance(target)
        if payload.unload_all:
            # The ones without an instance too, or the cluster would place them later
            for deployment_id in list(api.state.deployments):
                await api.delete_instance(InstanceId(deployment_id))
        for target, instance in old.items():
            await _wait_unloaded(
                api,
                target,
                instance.shard_assignments.node_to_runner,
                t0 + payload.wait_unload_s - anyio.current_time(),
            )
    except HTTPException as exc:
        raise HTTPException(
            status_code=504,
            detail=json.dumps(
                {
                    "stage": "unload",
                    "error": str(exc.detail),
                    "seconds": round(anyio.current_time() - t0, 2),
                }
            ),
        ) from exc
    unload_s = round(anyio.current_time() - t0, 2)
    min_gb = (
        payload.reclaim_min_gb
        if payload.reclaim_min_gb is not None
        else float(os.environ.get("EXO_SWAP_RECLAIM_MIN_GB", "60") or "60")
    )
    report: dict[str, Any] = {
        # Of a swap of one model for another
        **(unloaded[0] if len(unloaded) == 1 else {}),
        "instances": unloaded,
        "seconds": unload_s,
        "ram_available_gb_before": before,
    }
    t1 = anyio.current_time()
    try:
        avail = await _reclaim_gate(api, min_gb, payload.wait_reclaim_s)
    except HTTPException as exc:
        raise HTTPException(
            status_code=504,
            detail=json.dumps(
                {
                    "stage": "reclaim",
                    "error": str(exc.detail),
                    "unload": report,
                    "seconds": round(anyio.current_time() - t0, 2),
                }
            ),
        ) from exc
    return {
        **report,
        "ram_available_gb_after": avail,
        "reclaim_seconds": round(anyio.current_time() - t1, 2),
        "reclaim_min_gb": min_gb,
    }


async def swap_instances(api: Any, payload: SwapInstanceParams) -> dict[str, Any]:
    """Run one swap; see the module docstring for the sequence and the failure rules."""
    if payload.unload_all and payload.reload_on_failure:
        raise HTTPException(
            status_code=400,
            detail="after unload_all nothing is put back: pass reload_on_failure=false",
        )
    lock = getattr(api, "_swap_lock", None)
    if lock is None:
        lock = anyio.Lock()
        api._swap_lock = lock  # noqa: SLF001
    if lock.locked():
        raise HTTPException(status_code=409, detail="a swap is already in progress")
    async with lock:
        t_start = anyio.current_time()
        settings = _normalize_settings(payload.settings)
        targets = _unload_targets(api, payload)
        result: dict[str, Any] = {"ok": False}
        rollback: dict[str, Any] | None = None

        if targets and payload.reload_on_failure:
            (target,) = targets
            old = api.state.instances[target]
            rollback = {
                "model_id": old.shard_assignments.model_id,
                "sharding": _instance_sharding(old),
                "instance_meta": _instance_meta(old),
                "settings": {
                    attr: getattr(old, attr)
                    for attr in _INSTANCE_SETTING_ATTRS
                    if getattr(old, attr, None) is not None
                },
            }
        if targets or payload.unload_all:
            result["unload"] = await _unload(api, payload, targets)

        t2 = anyio.current_time()
        try:
            placed = await _place(
                api,
                payload.to_model_id,
                payload.sharding,
                payload.instance_meta,
                payload.min_nodes,
                settings,
                payload.wait_ready_s,
                coordinator_prefix=payload.coordinator_prefix,
                into_empty=payload.unload_all,
            )
        except HTTPException as exc:
            detail: dict[str, Any] = {"stage": "place", "error": str(exc.detail)}
            if rollback is not None and rollback["model_id"] != payload.to_model_id:
                try:
                    restored = await _place(
                        api,
                        rollback["model_id"],
                        rollback["sharding"],
                        rollback["instance_meta"],
                        payload.min_nodes,
                        rollback["settings"],
                        payload.wait_ready_s,
                    )
                    detail["rollback"] = {"ok": True, **restored}
                except HTTPException as rexc:
                    detail["rollback"] = {"ok": False, "error": str(rexc.detail)}
            raise HTTPException(
                status_code=exc.status_code, detail=json.dumps(detail)
            ) from exc
        placed["seconds"] = round(anyio.current_time() - t2, 2)
        result.update(
            {
                "ok": True,
                "placed": placed,
                "seconds": round(anyio.current_time() - t_start, 2),
            }
        )
        return result
