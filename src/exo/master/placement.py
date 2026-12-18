import os
from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy
from typing import Sequence

from exo.master.placement_utils import (
    Cycle,
    InsufficientMemoryError,
    cycle_admits_with_reserve,
    filter_cycles_by_memory,
    get_mlx_jaccl_coordinators,
    get_mlx_jaccl_devices_matrix,
    get_mlx_ring_hosts_by_node,
    get_shard_assignments,
    get_smallest_cycles,
    jit_memory_reserve,
    weight_share_per_node,
)
from exo.shared.models.model_cards import ModelCard, ModelId
from exo.shared.topology import Topology
from exo.shared.types.backends import Backend
from exo.shared.types.commands import (
    CancelDownload,
    CreateInstance,
    DeleteInstance,
    DownloadCommand,
    PlaceInstance,
)
from exo.shared.types.common import NodeId
from exo.shared.types.events import (
    Event,
    InstanceCreated,
    InstanceDeleted,
    TaskStatusUpdated,
)
from exo.shared.types.memory import Memory
from exo.shared.types.profiling import (
    MemoryUsage,
    NodeIdentity,
    NodeNetworkInfo,
    NodeRdmaCtlStatus,
)
from exo.shared.types.tasks import Task, TaskId, TaskStatus
from exo.shared.types.worker.downloads import (
    DownloadCompleted,
    DownloadFailed,
    DownloadOngoing,
    DownloadPending,
    DownloadProgress,
)
from exo.shared.types.worker.instances import (
    Instance,
    InstanceId,
    InstanceMeta,
    MlxJacclInstance,
    MlxRingInstance,
)
from exo.shared.types.worker.runners import (
    RunnerId,
    RunnerLoaded,
    RunnerReady,
    RunnerRunning,
    RunnerShutdown,
    RunnerShuttingDown,
    RunnerStatus,
    RunnerWarmingUp,
)
from exo.shared.types.worker.shards import (
    Sharding,
    ShardMetadata,
    TensorShardMetadata,
)
from exo.utils.ports import random_ephemeral_port

INSTANCE_META_BACKENDS: dict[InstanceMeta, list[Backend]] = {
    InstanceMeta.MlxRing: [Backend.MlxMetal, Backend.MlxCuda, Backend.MlxCpu],
    InstanceMeta.MlxJaccl: [Backend.MlxMetal],
}


def add_instance_to_placements(
    command: CreateInstance,
    topology: Topology,
    current_instances: Mapping[InstanceId, Instance],
) -> Mapping[InstanceId, Instance]:
    # TODO: validate against topology

    return {**current_instances, command.instance.instance_id: command.instance}


def _get_node_download_fraction(
    node_id: NodeId,
    model_id: ModelId,
    download_status: Mapping[NodeId, Sequence[DownloadProgress]],
) -> float:
    """Return the download fraction (0.0–1.0) for a model on a given node."""
    for progress in download_status.get(node_id, []):
        if progress.shard_metadata.model_card.model_id != model_id:
            continue
        match progress:
            case DownloadCompleted():
                return 1.0
            case DownloadOngoing():
                total = progress.download_progress.total.in_bytes
                return (
                    progress.download_progress.downloaded.in_bytes / total
                    if total > 0
                    else 0.0
                )
            case DownloadPending():
                total = progress.total.in_bytes
                return progress.downloaded.in_bytes / total if total > 0 else 0.0
            case DownloadFailed():
                return 0.0
    return 0.0


def _cycle_download_score(
    cycle: Cycle,
    model_id: ModelId,
    download_status: Mapping[NodeId, Sequence[DownloadProgress]],
) -> float:
    """Sum of download fractions across all nodes in a cycle."""
    return sum(
        _get_node_download_fraction(node_id, model_id, download_status)
        for node_id in cycle
    )


#: A DSv4.1 lane that streams its routed experts (``EXO_DSV41_STREAM_SLOTS``) keeps per rank: the dense weights, the DSpark draft head's experts and the KV/activation
#: working set (~22 GiB, measured: dense 9.6 + draft head 7.2 + ~5) plus ``slots`` x 40 layers x ~6.4 MiB of pool (0.2485 GiB per slot). The placement must find THAT free, not
#: the whole 196 GB of the checkpoint, or the lane could never be placed beside another model.
_DSV41_STREAM_FIXED_GB = 22.0
_DSV41_STREAM_GB_PER_SLOT = 0.2485


#: A DSv4.1 lane built from a LAYER SUBSET (``EXO_DSV41_LAYERS``, the engine's harness path: structurally incomplete, wiring/latency experiments only) holds only that share of
#: the weights, plus embeddings, head and working set (~6 GiB per rank).
_DSV41_SUBSET_FIXED_GB = 12.0


def _dsv41_subset_layers() -> int:
    """How many layers ``EXO_DSV41_LAYERS`` asks for (0 = unset or unusable, i.e. the whole stack)."""
    raw = os.environ.get("EXO_DSV41_LAYERS", "").strip()
    try:
        return len({int(x) for x in raw.split(",") if x.strip()}) if raw else 0
    except ValueError:
        return 0


def placement_storage(model_card: ModelCard) -> Memory:
    """What placement must find free for ``model_card``: its ``storage_size`` (the whole checkpoint) except for a streaming DSv4.1 lane (pool + fixed part) or a layer-subset one."""
    if getattr(model_card, "engine", None) != "dsv41":
        return model_card.storage_size
    need = model_card.storage_size
    raw = os.environ.get("EXO_DSV41_STREAM_SLOTS", "").strip()
    if raw.isdigit() and int(raw) > 0:
        fixed = float(
            os.environ.get("EXO_DSV41_STREAM_FIXED_GB", _DSV41_STREAM_FIXED_GB)
        )
        per_rank = fixed + int(raw) * _DSV41_STREAM_GB_PER_SLOT
        need = Memory.from_gb(
            min(need.in_gb, 2 * per_rank)
        )  # two tensor-parallel ranks
    subset = _dsv41_subset_layers()
    n_layers = int(getattr(model_card, "n_layers", 0) or 0)
    if subset and n_layers and subset < n_layers:
        need = Memory.from_gb(
            min(need.in_gb, need.in_gb * subset / n_layers + _DSV41_SUBSET_FIXED_GB)
        )
    return need


def _not_enough_memory(
    command: PlaceInstance,
    cycles: Sequence[Cycle],
    node_memory: Mapping[NodeId, MemoryUsage],
) -> str:
    reported = [cycle for cycle in cycles if all(node in node_memory for node in cycle)]
    if not reported:
        return "Waiting for the nodes to report their memory"
    most_free = max(
        sum((node_memory[node].ram_available for node in cycle), start=Memory())
        for cycle in reported
    )
    return (
        f"Not enough memory: {command.model_card.model_id} needs "
        f"{placement_storage(command.model_card).in_gb:.1f} GB, but connected nodes have at most "
        f"{most_free.in_gb:.1f} GB free between them"
    )


# Runners whose memory is already in their node's report (loaded), or about to be freed
_NOT_PENDING = (
    RunnerLoaded,
    RunnerWarmingUp,
    RunnerReady,
    RunnerRunning,
    RunnerShuttingDown,
    RunnerShutdown,
)


def _shard_bytes(shard: ShardMetadata) -> int:
    """The memory a runner needs for its shard of the model."""
    storage = placement_storage(shard.model_card).in_bytes
    if isinstance(shard, TensorShardMetadata):
        return storage // shard.world_size
    if shard.n_layers == 0:
        return storage
    return storage * (shard.end_layer - shard.start_layer) // shard.n_layers


def memory_once_loaded(
    node_memory: Mapping[NodeId, MemoryUsage],
    instances: Mapping[InstanceId, Instance],
    runners: Mapping[RunnerId, RunnerStatus],
) -> dict[NodeId, MemoryUsage]:
    """Each node's free memory once the runners placed on it have loaded.

    A node reports the memory its loaded models use. A runner that is still starting or loading
    (or failed, and will load again) hasn't taken its memory yet, so without this the next
    placement would see that memory as free and could put a second model in it.
    """
    pending: defaultdict[NodeId, int] = defaultdict(int)
    for instance in instances.values():
        assignments = instance.shard_assignments
        for node_id, runner_id in assignments.node_to_runner.items():
            if isinstance(runners.get(runner_id), _NOT_PENDING):
                continue
            pending[node_id] += _shard_bytes(assignments.runner_to_shard[runner_id])
    return {
        node_id: usage.model_copy(
            update={
                "ram_available": Memory.from_bytes(
                    max(0, usage.ram_available.in_bytes - pending[node_id])
                )
            }
        )
        for node_id, usage in node_memory.items()
    }


def stable_rank_order(
    cycle: Cycle, identities: Mapping[NodeId, NodeIdentity] | None
) -> Cycle:
    """Rotate ``cycle`` so the node with the smallest friendly name comes first (EXO_STABLE_RANK_ORDER=1; otherwise the cycle is returned as it is).

    Tensor-parallel rank i is the i-th node of the selected cycle, and the cycle search starts wherever the graph happens to start (node ids are random on every launch), so
    rank 0 swapped between the two Studios from launch to launch. Anything cut per rank (the DSv4.1 expert repack, whose files sit on one Studio's SSD) needs the same host to
    be the same rank every time. A ROTATION keeps the cyclic order, so a ring stays a ring. With the flag on, a node whose name has not arrived yet is an ERROR (the placement
    is retried): guessing would give a random rank 0 for that launch.
    """
    if (
        os.environ.get("EXO_STABLE_RANK_ORDER", "").strip() in ("", "0")
        or len(cycle) < 2
    ):
        return cycle
    ids = list(cycle.node_ids)
    unnamed = [n for n in ids if identities is None or n not in identities]
    if unnamed:
        raise ValueError(
            f"EXO_STABLE_RANK_ORDER: the friendly name of {len(unnamed)} of {len(ids)} nodes is not known yet"
        )
    assert identities is not None

    def key(i: int) -> tuple[str, str]:
        return (identities[ids[i]].friendly_name, str(ids[i]))

    first = min(range(len(ids)), key=key)
    return cycle if first == 0 else Cycle(node_ids=ids[first:] + ids[:first])


def place_instance(
    command: PlaceInstance,
    topology: Topology,
    current_instances: Mapping[InstanceId, Instance],
    node_memory: Mapping[NodeId, MemoryUsage],
    node_network: Mapping[NodeId, NodeNetworkInfo],
    node_backends: Mapping[NodeId, list[Backend]],
    required_nodes: set[NodeId] | None = None,
    download_status: Mapping[NodeId, Sequence[DownloadProgress]] | None = None,
    node_rdma_ctl: Mapping[NodeId, NodeRdmaCtlStatus] | None = None,
    runners: Mapping[RunnerId, RunnerStatus] | None = None,
    node_identities: Mapping[NodeId, NodeIdentity] | None = None,
) -> dict[InstanceId, Instance]:
    """Place an instance of the command's model on the best group of nodes.

    Pass the cluster's `runners` so that memory taken by instances that haven't loaded yet is
    counted as used; without them every instance is assumed loaded.
    """
    if runners is not None:
        node_memory = memory_once_loaded(node_memory, current_instances, runners)
    cycles = topology.get_cycles()
    if not cycles:
        raise ValueError("No nodes are available")
    candidate_cycles = list(filter(lambda it: len(it) >= command.min_nodes, cycles))
    if not candidate_cycles:
        largest = max(len(cycle) for cycle in cycles)
        raise ValueError(
            f"Needs {command.min_nodes} connected nodes, but at most {largest} are connected to each other"
        )

    # Filter to cycles containing all required nodes (subset matching)
    if required_nodes:
        candidate_cycles = [
            cycle
            for cycle in candidate_cycles
            if required_nodes.issubset(cycle.node_ids)
        ]
        if not candidate_cycles:
            raise ValueError("The chosen nodes aren't all connected to each other")
    cycles_with_sufficient_memory = filter_cycles_by_memory(
        candidate_cycles, node_memory, placement_storage(command.model_card)
    )
    if len(cycles_with_sufficient_memory) == 0:
        # Cycles exist (upstream raises above when there are none / too few /
        # disconnected required nodes); the ONLY blocker is currently-reported
        # ram_available (or a node's memory report not having arrived yet).
        # Typed (ValueError subclass) so the JIT request path can poll through
        # the post-kill reclaim-lag window instead of 503ing; message from
        # upstream #2383.
        raise InsufficientMemoryError(
            _not_enough_memory(command, candidate_cycles, node_memory)
        )

    # JIT auto-placements must additionally leave a per-node growth reserve free
    # for whatever is already resident (the interactive model's KV/working-set
    # grows with context; storage_size is weights-only and does NOT capture it).
    # Hard-refuse when no cycle clears the reserve — the request path surfaces a
    # clean 503 and the caller falls back, rather than silently OOMing the box.
    # Explicit user placements (jit=False) skip this and behave as before.
    if command.jit:
        reserve = jit_memory_reserve()
        admissible_cycles = [
            cycle
            for cycle in cycles_with_sufficient_memory
            if cycle_admits_with_reserve(
                cycle,
                node_memory,
                weight_share_per_node(
                    command.model_card, cycle, node_memory, command.sharding
                ),
                reserve,
            )
        ]
        if not admissible_cycles:
            raise InsufficientMemoryError(
                f"No cycle leaves the required {reserve.in_gb:.1f} GB/node JIT "
                f"memory reserve free after placing {command.model_card.model_id}"
            )
        cycles_with_sufficient_memory = admissible_cycles

    if command.sharding == Sharding.Tensor:
        if not command.model_card.supports_tensor:
            raise ValueError(
                f"Requested Tensor sharding but this model does not support tensor parallelism: {command.model_card.model_id}"
            )
        # TODO: the condition here for tensor parallel is not correct, but it works good enough for now.
        # Pure-MQA models (kv_heads == 1, e.g. DeepSeek V4 Flash) replicate the
        # single K/V head across ranks rather than splitting it; treat that as
        # a valid TP candidate even though `1 % N != 0` for N > 1.
        kv_heads = command.model_card.num_key_value_heads
        cycles_with_sufficient_memory = [
            cycle
            for cycle in cycles_with_sufficient_memory
            if command.model_card.hidden_size % len(cycle) == 0
            and (kv_heads is None or kv_heads == 1 or kv_heads % len(cycle) == 0)
        ]
        if not cycles_with_sufficient_memory:
            raise ValueError(
                f"No tensor sharding found for model with "
                f"hidden_size={command.model_card.hidden_size}"
                f"{f', num_key_value_heads={kv_heads}' if kv_heads is not None else ''}"
                f" across candidate cycles"
            )
    if command.sharding == Sharding.Pipeline and command.model_card.model_id == ModelId(
        "mlx-community/DeepSeek-V3.1-8bit"
    ):
        raise ValueError(
            "Pipeline parallelism is not supported for DeepSeek V3.1 (8-bit)"
        )
    if (
        command.sharding == Sharding.Pipeline
        and command.model_card.base_model.startswith("Gemma 4")
    ):
        cycles_with_sufficient_memory = [
            cycle for cycle in cycles_with_sufficient_memory if len(cycle) == 1
        ]
        if not cycles_with_sufficient_memory:
            raise ValueError(
                "Pipeline parallelism is not supported for Gemma 4; use tensor parallelism instead."
            )

    smallest_cycles = get_smallest_cycles(cycles_with_sufficient_memory)

    required_backends = set(INSTANCE_META_BACKENDS[command.instance_meta]) & set(
        command.model_card.backends
    )
    if not required_backends:
        raise ValueError(
            f"Model {command.model_card.model_id} backends "
            f"{sorted(b.value for b in command.model_card.backends)} cannot satisfy engine "
            f"{command.instance_meta.value} which requires "
            f"{sorted(b.value for b in INSTANCE_META_BACKENDS[command.instance_meta])}"
        )
    smallest_cycles = [
        cycle
        for cycle in smallest_cycles
        if all(
            set(node_backends.get(node_id, [])) & required_backends for node_id in cycle
        )
    ]
    if not smallest_cycles:
        raise ValueError(
            f"No cycle where every node supports a backend in "
            f"{sorted(b.value for b in required_backends)} for {command.model_card.model_id}"
        )

    rdma_ctl_status = node_rdma_ctl or {}

    def _all_rdma_ctl_enabled(cycle: Cycle) -> bool:
        return all(
            ((status := rdma_ctl_status.get(node_id)) is not None and status.enabled)
            for node_id in cycle
        )

    smallest_rdma_cycles = [
        cycle
        for cycle in smallest_cycles
        if topology.is_rdma_cycle(cycle) and _all_rdma_ctl_enabled(cycle)
    ]

    if command.instance_meta == InstanceMeta.MlxJaccl:
        if not smallest_rdma_cycles:
            raise ValueError(
                "Requested RDMA (MlxJaccl) but no RDMA-connected cycles available"
            )
        smallest_cycles = smallest_rdma_cycles

    cycles_with_leaf_nodes: list[Cycle] = [
        cycle
        for cycle in smallest_cycles
        if any(topology.node_is_leaf(node_id) for node_id in cycle)
    ]

    resolved_download_status = download_status or {}
    candidate_cycles = (
        cycles_with_leaf_nodes if cycles_with_leaf_nodes != [] else smallest_cycles
    )

    selected_cycle = max(
        candidate_cycles,
        key=lambda cycle: (
            _cycle_download_score(
                cycle, command.model_card.model_id, resolved_download_status
            ),
            sum(
                (node_memory[node_id].ram_available for node_id in cycle),
                start=Memory(),
            ),
        ),
    )

    selected_cycle = stable_rank_order(selected_cycle, node_identities)

    # Single-node: force Pipeline/Ring (Tensor and Jaccl require multi-node)
    if len(selected_cycle) == 1:
        command = command.model_copy(
            update={
                "instance_meta": InstanceMeta.MlxRing,
                "sharding": Sharding.Pipeline,
            }
        )

    shard_assignments = get_shard_assignments(
        command.model_card, selected_cycle, command.sharding, node_memory
    )

    cycle_digraph: Topology = topology.get_subgraph_from_nodes(selected_cycle.node_ids)

    instance_id = InstanceId()
    target_instances = dict(deepcopy(current_instances))

    match command.instance_meta:
        case InstanceMeta.MlxJaccl:
            # TODO(evan): shard assignments should contain information about ranks, this is ugly
            def get_device_rank(node_id: NodeId) -> int:
                runner_id = shard_assignments.node_to_runner[node_id]
                shard_metadata = shard_assignments.runner_to_shard.get(runner_id)
                assert shard_metadata is not None
                return shard_metadata.device_rank

            zero_node_ids = [
                node_id
                for node_id in selected_cycle.node_ids
                if get_device_rank(node_id) == 0
            ]
            assert len(zero_node_ids) == 1
            coordinator_node_id = zero_node_ids[0]

            mlx_jaccl_devices = get_mlx_jaccl_devices_matrix(
                [node_id for node_id in selected_cycle],
                cycle_digraph,
            )
            mlx_jaccl_coordinators = get_mlx_jaccl_coordinators(
                coordinator=coordinator_node_id,
                coordinator_port=random_ephemeral_port(),
                cycle_digraph=cycle_digraph,
                node_network=node_network,
            )
            target_instances[instance_id] = MlxJacclInstance(
                instance_id=instance_id,
                shard_assignments=shard_assignments,
                jaccl_devices=mlx_jaccl_devices,
                jaccl_coordinators=mlx_jaccl_coordinators,
                jit=command.jit,
            )
        case InstanceMeta.MlxRing:
            ephemeral_port = random_ephemeral_port()
            hosts_by_node = get_mlx_ring_hosts_by_node(
                selected_cycle=selected_cycle,
                cycle_digraph=cycle_digraph,
                ephemeral_port=ephemeral_port,
                node_network=node_network,
            )
            target_instances[instance_id] = MlxRingInstance(
                instance_id=instance_id,
                shard_assignments=shard_assignments,
                hosts_by_node=hosts_by_node,
                ephemeral_port=ephemeral_port,
                jit=command.jit,
            )

    return target_instances


def delete_instance(
    command: DeleteInstance,
    current_instances: Mapping[InstanceId, Instance],
) -> dict[InstanceId, Instance]:
    target_instances = dict(deepcopy(current_instances))
    if command.instance_id in target_instances:
        del target_instances[command.instance_id]
        return target_instances
    raise ValueError(f"Instance {command.instance_id} not found")


def get_transition_events(
    current_instances: Mapping[InstanceId, Instance],
    target_instances: Mapping[InstanceId, Instance],
    tasks: Mapping[TaskId, Task],
) -> Sequence[Event]:
    events: list[Event] = []

    # find instances to create
    for instance_id, instance in target_instances.items():
        if instance_id not in current_instances:
            events.append(
                InstanceCreated(
                    instance=instance,
                )
            )

    # find instances to delete
    for instance_id in current_instances:
        if instance_id not in target_instances:
            for task in tasks.values():
                if task.instance_id == instance_id and task.task_status in [
                    TaskStatus.Pending,
                    TaskStatus.Running,
                ]:
                    events.append(
                        TaskStatusUpdated(
                            task_status=TaskStatus.Cancelled,
                            task_id=task.task_id,
                        )
                    )

            events.append(
                InstanceDeleted(
                    instance_id=instance_id,
                )
            )

    return events


def cancel_unnecessary_downloads(
    instances: Mapping[InstanceId, Instance],
    download_status: Mapping[NodeId, Sequence[DownloadProgress]],
) -> Sequence[DownloadCommand]:
    commands: list[DownloadCommand] = []
    currently_downloading = [
        (k, v.shard_metadata.model_card.model_id)
        for k, vs in download_status.items()
        for v in vs
        if isinstance(v, (DownloadOngoing))
    ]
    active_models = set(
        (
            node_id,
            instance.shard_assignments.runner_to_shard[runner_id].model_card.model_id,
        )
        for instance in instances.values()
        for node_id, runner_id in instance.shard_assignments.node_to_runner.items()
    )
    for pair in currently_downloading:
        if pair not in active_models:
            commands.append(CancelDownload(target_node_id=pair[0], model_id=pair[1]))

    return commands
