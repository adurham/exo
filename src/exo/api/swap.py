"""M2 dynamic model swap (unload -> reclaim gate -> place next) on the exo API.

``POST /instance/swap`` is the one call the residency broker uses to hand the
cluster from one resident model to another WITHOUT restarting any exo process:

1. UNLOAD: ``DeleteInstance`` for the resident instance. The worker sends a
   ``Shutdown`` task to each runner; with ``EXO_DSV41_SHUTDOWN_PARK=1`` the
   runner parks its KV to SSD before exiting (park-on-delete, M1) and the worker
   waits ``EXO_SHUTDOWN_TASK_TIMEOUT_SECONDS`` for that task. The API waits until
   the instance AND all of its runners have left the state.
2. RECLAIM GATE: wait until every node's reported ``ram_available`` is at least
   ``reclaim_min_gb`` (default ``EXO_SWAP_RECLAIM_MIN_GB`` = 60 GiB). macOS frees a
   dead runner's wired memory asynchronously; the gate makes sure it is back
   before the next model is placed (a timeout here never places anything).
3. PLACE: the same placement computation ``GET /instance/placement`` uses, the
   caller's ``settings`` copied onto the new instance, ``CreateInstance``, then
   wait until every runner is ``RunnerReady``.
4. ROLLBACK: if the new model fails or times out (``reload_on_failure``), the
   unloaded model is placed again with its old settings/sharding/meta.

One swap at a time: the API's ``_swap_lock`` answers 409 while another swap runs.
"""

from __future__ import annotations

import json
import os
from typing import Any

import anyio
from fastapi import HTTPException
from pydantic import BaseModel, Field

from exo.shared.models.model_cards import ModelId
from exo.shared.types.commands import CreateInstance, DeleteInstance
from exo.shared.types.worker.instances import (
    InstanceId,
    InstanceMeta,
)
from exo.shared.types.worker.runners import RunnerFailed, RunnerReady
from exo.shared.types.worker.shards import Sharding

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

_INSTANCE_SETTING_ATTRS: tuple[str, ...] = tuple(dict.fromkeys(_SETTING_FIELDS.values()))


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
    #: Per-instance settings copied onto the new instance (``maxKvTokens`` etc.).
    settings: dict[str, Any] = Field(default_factory=dict)
    #: Reclaim gate threshold; None -> EXO_SWAP_RECLAIM_MIN_GB (default 60 GiB).
    reclaim_min_gb: float | None = None
    wait_unload_s: float = 180.0
    wait_reclaim_s: float = 60.0
    wait_ready_s: float = 900.0
    reload_on_failure: bool = True


def _gb(mem: Any) -> float:
    return round(mem.in_bytes / float(1024**3), 2)


def _ram_available(api: Any) -> dict[str, float]:
    return {str(nid): _gb(m.ram_available) for nid, m in api.state.node_memory.items()}


def _normalize_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in (settings or {}).items():
        attr = _SETTING_FIELDS.get(key)
        if attr is None:
            raise HTTPException(
                status_code=400, detail=f"unknown swap setting {key!r}"
            )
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
    api: Any, instance_id: InstanceId, runner_ids: list[Any], timeout: float
) -> None:
    deadline = anyio.current_time() + timeout
    while True:
        gone = instance_id not in api.state.instances and all(
            rid not in api.state.runners for rid in runner_ids
        )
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
) -> dict[str, Any]:
    placement = await api.get_placement(model_id, sharding, instance_meta, min_nodes)
    instance = placement.model_copy(update=settings) if settings else placement
    await api._send(CreateInstance(instance=instance))  # noqa: SLF001 - same API object
    deadline = anyio.current_time() + wait_ready_s
    while True:
        inst = next(
            (
                i
                for i in api.state.instances.values()
                if i.shard_assignments.model_id == model_id
            ),
            None,
        )
        if inst is not None:
            runner_ids = list(inst.shard_assignments.runner_to_shard.keys())
            if runner_ids and all(
                isinstance(api.state.runners.get(rid), RunnerReady)
                for rid in runner_ids
            ):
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
        if anyio.current_time() >= deadline:
            raise HTTPException(
                status_code=504,
                detail=f"timed out after {wait_ready_s:.0f}s waiting for {model_id}",
            )
        await anyio.sleep(0.25)


async def swap_instances(api: Any, payload: SwapInstanceParams) -> dict[str, Any]:
    """Run one swap; see the module docstring for the sequence and the failure rules."""
    lock = getattr(api, "_swap_lock", None)
    if lock is None:
        lock = anyio.Lock()
        api._swap_lock = lock  # noqa: SLF001
    if lock.locked():
        raise HTTPException(status_code=409, detail="a swap is already in progress")
    async with lock:
        t_start = anyio.current_time()
        settings = _normalize_settings(payload.settings)
        target_id = _resolve_unload_target(api, payload)
        result: dict[str, Any] = {"ok": False}
        rollback: dict[str, Any] | None = None

        if target_id is not None:
            old = api.state.instances[target_id]
            old_model = old.shard_assignments.model_id
            old_runner_ids = list(old.shard_assignments.runner_to_shard.keys())
            old_settings = {
                attr: getattr(old, attr)
                for attr in _INSTANCE_SETTING_ATTRS
                if getattr(old, attr, None) is not None
            }
            rollback = {
                "model_id": old_model,
                "sharding": _instance_sharding(old),
                "instance_meta": _instance_meta(old),
                "settings": old_settings,
            }
            before = _ram_available(api)
            t0 = anyio.current_time()
            await api._send(DeleteInstance(instance_id=target_id))  # noqa: SLF001
            try:
                await _wait_unloaded(
                    api, target_id, old_runner_ids, payload.wait_unload_s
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
            unload_s = anyio.current_time() - t0
            min_gb = (
                payload.reclaim_min_gb
                if payload.reclaim_min_gb is not None
                else float(os.environ.get("EXO_SWAP_RECLAIM_MIN_GB", "60") or "60")
            )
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
                            "unload": {
                                "instance_id": str(target_id),
                                "model_id": str(old_model),
                                "seconds": round(unload_s, 2),
                                "ram_available_gb_before": before,
                            },
                            "seconds": round(anyio.current_time() - t_start, 2),
                        }
                    ),
                ) from exc
            result["unload"] = {
                "instance_id": str(target_id),
                "model_id": str(old_model),
                "seconds": round(unload_s, 2),
                "ram_available_gb_before": before,
                "ram_available_gb_after": avail,
                "reclaim_seconds": round(anyio.current_time() - t1, 2),
                "reclaim_min_gb": min_gb,
            }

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
            )
        except HTTPException as exc:
            detail: dict[str, Any] = {"stage": "place", "error": str(exc.detail)}
            if (
                rollback is not None
                and payload.reload_on_failure
                and rollback["model_id"] != payload.to_model_id
            ):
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
