import ipaddress
import os
from collections.abc import Generator, Mapping

from loguru import logger

from exo.shared.models.model_cards import ModelCard
from exo.shared.topology import Topology
from exo.shared.types.common import Host, NodeId
from exo.shared.types.memory import Memory
from exo.shared.types.profiling import MemoryUsage, NodeNetworkInfo
from exo.shared.types.topology import Cycle, RDMAConnection, SocketConnection
from exo.shared.types.worker.instances import Instance, InstanceId
from exo.shared.types.worker.runners import RunnerId, ShardAssignments
from exo.shared.types.worker.shards import (
    CfgShardMetadata,
    PipelineShardMetadata,
    Sharding,
    ShardMetadata,
    TensorShardMetadata,
)
from exo.worker.engines.mlx.models.spec_registry import placement_rules_for_model_type


class InsufficientMemoryError(ValueError):
    """Placement failed ONLY because of currently-reported node memory.

    Raised instead of a bare ``ValueError`` when candidate cycles exist
    (topology and node set are fine) but ``ram_available`` — or the JIT
    growth reserve derived from it — is what blocks the placement. This
    matters operationally: after an exo kill, macOS takes ~a minute to
    reclaim the previous runners' wired Metal pages, so a quick relaunch
    reports transiently-low ``ram_available``. The JIT request path treats
    this error class as retryable (poll node memory up to
    ``EXO_JIT_PLACEMENT_WAIT_SECONDS``) where every other placement error
    stays an immediate hard failure.
    """


# Headroom (in GB, per node) that a JIT/auto-placed instance must leave FREE on
# every node it lands on, on top of its own weight share. This protects an
# already-resident interactive model (e.g. DeepSeek-V4-Flash) whose KV cache and
# transient prefill working-set GROW with context: `MemoryUsage.ram_available`
# at admission time reflects the resident model's WEIGHTS but NOT its future
# growth, so a naive weights-fit check can admit a second model that then OOMs
# the box on the next deep prefill. Empirically DSv4-Flash active climbs to
# ~85 GB/node at ~140K ctx with ~10 GB transient prefill peaks on top of its
# ~77.5 GB weights — i.e. ~18 GB/node of growth headroom must stay free. Tunable
# via EXO_JIT_MEMORY_RESERVE_GB; 0 disables the reserve (pre-JIT behavior).
_JIT_MEMORY_RESERVE_GB_DEFAULT = 18.0
_JIT_LOAD_TIMEOUT_SECONDS_DEFAULT = 120.0
_JIT_IDLE_UNLOAD_SECONDS_DEFAULT = 300.0
# Default OFF (0 = hard-fail immediately, the pre-existing behavior) per the
# standing default-off-until-validated discipline. Flip to ~120 in
# start_cluster.sh once the kill/relaunch-cycling gate passes (zero placement
# 503s, bounded time-to-first-token after relaunch).
_JIT_PLACEMENT_WAIT_SECONDS_DEFAULT = 0.0


def jit_memory_reserve() -> Memory:
    """Per-node free-memory reserve required to admit a JIT/auto-placed model.

    Read from EXO_JIT_MEMORY_RESERVE_GB (float GB); falls back to
    ``_JIT_MEMORY_RESERVE_GB_DEFAULT``. A malformed value logs and uses the
    default rather than raising — admission must never crash the master loop.
    """
    raw = os.environ.get("EXO_JIT_MEMORY_RESERVE_GB", "")
    if raw.strip():
        try:
            return Memory.from_gb(float(raw))
        except ValueError:
            logger.warning(
                "Invalid EXO_JIT_MEMORY_RESERVE_GB=%r; using default %.1f GB",
                raw,
                _JIT_MEMORY_RESERVE_GB_DEFAULT,
            )
    return Memory.from_gb(_JIT_MEMORY_RESERVE_GB_DEFAULT)


def jit_enabled() -> bool:
    """Master kill-switch for the JIT model lifecycle feature.

    Read from EXO_JIT_ENABLED (truthy: ``1``/``true``/``yes``/``on``). Default
    OFF — auto-place and the idle reaper stay dormant and behavior is identical
    to pre-JIT exo until explicitly enabled at launch.
    """
    return os.environ.get("EXO_JIT_ENABLED", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _jit_float_env(name: str, default: float) -> float:
    """Read a non-negative float JIT knob; malformed → warn + default."""
    raw = os.environ.get(name, "")
    if raw.strip():
        try:
            value = float(raw)
            if value >= 0:
                return value
            logger.warning("Negative %s=%r; using default %.1f", name, raw, default)
        except ValueError:
            logger.warning("Invalid %s=%r; using default %.1f", name, raw, default)
    return default


def jit_load_timeout_seconds() -> float:
    """Bound on how long an auto-placed model may take to reach RunnerReady.

    Read from EXO_JIT_LOAD_TIMEOUT_SECONDS; on timeout the request gets a clean
    503 rather than hanging. Malformed → default.
    """
    return _jit_float_env(
        "EXO_JIT_LOAD_TIMEOUT_SECONDS", _JIT_LOAD_TIMEOUT_SECONDS_DEFAULT
    )


def jit_placement_wait_seconds() -> float:
    """Window to poll node memory when a JIT placement is memory-blocked.

    Read from EXO_JIT_PLACEMENT_WAIT_SECONDS. Applies ONLY when every viable
    placement candidate failed with :class:`InsufficientMemoryError` (nodes
    present, topology fine, just not enough ``ram_available`` yet) — the
    post-kill reclaim-lag window where memory recovers by itself within
    ~a minute. 0 (the default) preserves the immediate hard-fail. Malformed
    → default.
    """
    return _jit_float_env(
        "EXO_JIT_PLACEMENT_WAIT_SECONDS", _JIT_PLACEMENT_WAIT_SECONDS_DEFAULT
    )


def jit_idle_unload_seconds() -> float:
    """Idle window after which a JIT-placed instance is auto-unloaded.

    Read from EXO_JIT_IDLE_UNLOAD_SECONDS. Only JIT-placed instances with zero
    in-flight requests are reaped; the interactive (non-JIT) model is immune.
    Malformed → default.
    """
    return _jit_float_env(
        "EXO_JIT_IDLE_UNLOAD_SECONDS", _JIT_IDLE_UNLOAD_SECONDS_DEFAULT
    )


def weight_share_per_node(
    model_card: ModelCard,
    cycle: Cycle,
    node_memory: Mapping[NodeId, MemoryUsage],
    sharding: Sharding,
) -> dict[NodeId, Memory]:
    """Per-node weight footprint (weights only, sharded) for a candidate cycle.

    This is the ``weight_share_per_node`` input that ``cycle_admits_with_reserve``
    needs. It mirrors how ``get_shard_assignments`` lays weights out:

    - **Tensor**: weights split ~evenly across ranks → ``storage / world_size``.
    - **Pipeline**: weights split by layer allocation, which is proportional to
      each node's available memory (same largest-remainder split as
      ``_allocate_and_validate_layers``) → ``storage * layers[node] / n_layers``.

    A single-node cycle holds the whole model regardless of sharding.
    """
    node_ids = cycle.node_ids
    world_size = len(node_ids)
    total_storage = model_card.storage_size

    if world_size <= 1:
        return {node_ids[0]: total_storage} if node_ids else {}

    if sharding == Sharding.Tensor:
        return {node_id: total_storage / world_size for node_id in node_ids}

    # Pipeline: proportional to per-node layer allocation.
    total_memory = sum(
        (node_memory[node_id].ram_available for node_id in node_ids),
        start=Memory(),
    )
    if total_memory.in_bytes == 0:
        # Degenerate; fall back to an even split so admission stays conservative.
        return {node_id: total_storage / world_size for node_id in node_ids}

    layer_allocations = allocate_layers_proportionally(
        total_layers=model_card.n_layers,
        memory_fractions=_shares_of_layers(
            node_ids, node_memory, total_memory, model_card
        ),
    )
    return {
        node_id: (total_storage * layer_allocations[i]) // model_card.n_layers
        for i, node_id in enumerate(node_ids)
    }


def cycle_admits_with_reserve(
    cycle: Cycle,
    node_memory: Mapping[NodeId, MemoryUsage],
    weight_share_per_node: Mapping[NodeId, Memory],
    reserve: Memory,
) -> bool:
    """True iff placing an instance leaves >= ``reserve`` free on EVERY node.

    Unlike the bare ``total_mem >= required`` cycle check, this is evaluated
    PER NODE (a cycle can have lopsided free memory) and accounts for a growth
    reserve for whatever is already resident. ``weight_share_per_node`` is the
    incoming instance's weight footprint on each node (sharded), so the test is:
    ``ram_available[node] - weight_share[node] >= reserve`` for all nodes.
    """
    for node_id in cycle.node_ids:
        if node_id not in node_memory:
            return False
        available = node_memory[node_id].ram_available
        share = weight_share_per_node.get(node_id, Memory())
        if available - share < reserve:
            return False
    return True


def jit_instances_to_reap(
    instances: Mapping[InstanceId, Instance],
    inflight_by_instance: Mapping[InstanceId, int],
    last_use: Mapping[InstanceId, float],
    now: float,
    idle_window: float,
) -> list[InstanceId]:
    """Pure policy: which JIT instances are eligible for idle-unload right now.

    An instance is reaped iff ALL of:
      - it is JIT-placed (``instance.jit``) — the interactive/explicitly-placed
        model (jit=False) is never auto-unloaded;
      - it has zero in-flight (Pending/Running) tasks — closes the
        check→delete race;
      - it has a recorded last-use timestamp AND ``now - last_use >= idle_window``.

    Instances with no last-use record yet (placed but never observed) are NOT
    reaped on this pass — the caller seeds the clock so the window is measured
    from first observation rather than from epoch 0.
    """
    reap: list[InstanceId] = []
    for instance_id, instance in instances.items():
        if not instance.jit:
            continue
        if inflight_by_instance.get(instance_id, 0) > 0:
            continue
        last = last_use.get(instance_id)
        if last is None:
            continue
        if now - last >= idle_window:
            reap.append(instance_id)
    return reap


def filter_cycles_by_memory(
    cycles: list[Cycle],
    node_memory: Mapping[NodeId, MemoryUsage],
    required_memory: Memory,
) -> list[Cycle]:
    # In bytes: summing Memory objects over every cycle of a large cluster (16,000 for 8
    # nodes) made this the costliest part of placing a model
    free = {
        node_id: usage.ram_available.in_bytes for node_id, usage in node_memory.items()
    }
    required = required_memory.in_bytes
    return [
        cycle
        for cycle in cycles
        if all(node in free for node in cycle)
        and sum(free[node_id] for node_id in cycle.node_ids) >= required
    ]


def get_smallest_cycles(
    cycles: list[Cycle],
) -> list[Cycle]:
    min_nodes = min(len(cycle) for cycle in cycles)
    return [cycle for cycle in cycles if len(cycle) == min_nodes]


def allocate_layers_proportionally(
    total_layers: int,
    memory_fractions: list[float],
) -> list[int]:
    n = len(memory_fractions)
    if n == 0:
        raise ValueError("Cannot allocate layers to an empty node list")
    if total_layers < n:
        raise ValueError(
            f"Cannot distribute {total_layers} layers across {n} nodes "
            "(need at least 1 layer per node)"
        )

    # Largest remainder: floor each, then distribute remainder by fractional part
    raw = [f * total_layers for f in memory_fractions]
    result = [int(r) for r in raw]
    by_remainder = sorted(range(n), key=lambda i: raw[i] - result[i], reverse=True)
    for i in range(total_layers - sum(result)):
        result[by_remainder[i]] += 1

    # Ensure minimum 1 per node by taking from the largest
    for i in range(n):
        if result[i] == 0:
            max_idx = max(range(n), key=lambda j: result[j])
            assert result[max_idx] > 1
            result[max_idx] -= 1
            result[i] = 1

    return result


def _validate_cycle(cycle: Cycle) -> None:
    if not cycle.node_ids:
        raise ValueError("Cannot create shard assignments for empty node cycle")


def _compute_total_memory(
    node_ids: list[NodeId],
    node_memory: Mapping[NodeId, MemoryUsage],
) -> Memory:
    total_memory = sum(
        (node_memory[node_id].ram_available for node_id in node_ids),
        start=Memory(),
    )
    if total_memory.in_bytes == 0:
        raise ValueError("Cannot create shard assignments: total available memory is 0")
    return total_memory


def _shares_of_layers(
    node_ids: list[NodeId],
    node_memory: Mapping[NodeId, MemoryUsage],
    total_memory: Memory,
    model_card: ModelCard,
) -> list[float]:
    """What part of a model's layers each node gets in a pipeline: by the memory it has free, or
    the same for all where the family's rules say so (pipeline_even_layers; adurham fork)."""
    if placement_rules_for_model_type(model_card.model_type).pipeline_even_layers:
        return [1 / len(node_ids)] * len(node_ids)
    return [node_memory[node_id].ram_available / total_memory for node_id in node_ids]


def _layer_split_override_for_model(
    override: str, model_card: ModelCard
) -> list[int] | None:
    """The EXO_PP_LAYER_SPLIT that belongs to THIS model (adurham fork).

    Two forms are accepted:
      "23,17"                            one split: used by the model whose layer count it sums
                                         to (other models on the cluster keep the normal
                                         allocation)
      "qwen4_moe=23,17;nemochonk=36,36"  one entry per model_type: a model whose type has no
                                         entry keeps the normal allocation
    """
    raw = (override or "").strip()
    if not raw:
        return None
    if "=" not in raw:
        values = [int(x) for x in raw.split(",")]
        if sum(values) != model_card.n_layers:
            return None  # the split is for another model on this cluster
        return values
    entries: dict[str, list[int]] = {}
    for item in raw.split(";"):
        key, sep, val = item.partition("=")
        if not sep:
            raise ValueError(
                f"EXO_PP_LAYER_SPLIT entry {item!r} is not model_type=a,b"
            )
        entries[key.strip()] = [int(x) for x in val.split(",")]
    return entries.get(str(model_card.model_type or ""))


def _allocate_and_validate_layers(
    node_ids: list[NodeId],
    node_memory: Mapping[NodeId, MemoryUsage],
    total_memory: Memory,
    model_card: ModelCard,
) -> list[int]:
    # EXO_PP_LAYER_SPLIT overrides proportional allocation.
    # Format: "33,27" for a 2-node split giving R0=33 layers, R1=27 layers (or
    # "qwen4_moe=23,17;nemochonk=36,36" when several models share the cluster).
    # Use this to balance pipeline stages when one rank is consistently faster.
    # adurham fork: a model that comes to a single node instead has nothing to split, and an
    # override that is not this model's (its layers don't sum to it) leaves the model its
    # normal allocation.
    layer_split_override = _layer_split_override_for_model(
        os.environ.get("EXO_PP_LAYER_SPLIT", ""), model_card
    )
    if layer_split_override is not None and len(node_ids) > 1:
        layer_allocations = layer_split_override
        if len(layer_allocations) != len(node_ids):
            raise ValueError(
                f"EXO_PP_LAYER_SPLIT has {len(layer_allocations)} entries "
                f"but {len(node_ids)} nodes"
            )
        if sum(layer_allocations) != model_card.n_layers:
            raise ValueError(
                f"EXO_PP_LAYER_SPLIT sums to {sum(layer_allocations)} "
                f"but model has {model_card.n_layers} layers"
            )
        logger.info(
            f"Using EXO_PP_LAYER_SPLIT override: {layer_allocations} "
            f"(total={model_card.n_layers})"
        )
    else:
        layer_allocations = allocate_layers_proportionally(
            total_layers=model_card.n_layers,
            memory_fractions=_shares_of_layers(
                node_ids, node_memory, total_memory, model_card
            ),
        )

    total_storage = model_card.resident_size
    total_layers = model_card.n_layers
    for i, node_id in enumerate(node_ids):
        node_layers = layer_allocations[i]
        required_memory = (total_storage * node_layers) // total_layers
        available_memory = node_memory[node_id].ram_available
        if required_memory > available_memory:
            raise InsufficientMemoryError(
                f"Node {i} ({node_id}) has insufficient memory: "
                f"requires {required_memory.in_gb:.2f} GB for {node_layers} layers, "
                f"but only has {available_memory.in_gb:.2f} GB available"
            )

    return layer_allocations


def get_shard_assignments_for_pipeline_parallel(
    model_card: ModelCard,
    cycle: Cycle,
    node_memory: Mapping[NodeId, MemoryUsage],
) -> ShardAssignments:
    """Create shard assignments for pipeline parallel execution."""
    world_size = len(cycle)
    use_cfg_parallel = model_card.uses_cfg and world_size >= 2 and world_size % 2 == 0

    if use_cfg_parallel:
        return _get_shard_assignments_for_cfg_parallel(model_card, cycle, node_memory)
    else:
        return _get_shard_assignments_for_pure_pipeline(model_card, cycle, node_memory)


def _get_shard_assignments_for_cfg_parallel(
    model_card: ModelCard,
    cycle: Cycle,
    node_memory: Mapping[NodeId, MemoryUsage],
) -> ShardAssignments:
    """Create shard assignments for CFG parallel execution.

    CFG parallel runs two independent pipelines. Group 0 processes the positive
    prompt, group 1 processes the negative prompt. The ring topology places
    group 1's ranks in reverse order so both "last stages" are neighbors for
    efficient CFG exchange.
    """
    _validate_cycle(cycle)

    world_size = len(cycle)
    cfg_world_size = 2
    pipeline_world_size = world_size // cfg_world_size

    # Allocate layers for one pipeline group (both groups run the same layers)
    pipeline_node_ids = cycle.node_ids[:pipeline_world_size]
    pipeline_memory = _compute_total_memory(pipeline_node_ids, node_memory)
    layer_allocations = _allocate_and_validate_layers(
        pipeline_node_ids, node_memory, pipeline_memory, model_card
    )

    # Ring topology: group 0 ascending [0,1,2,...], group 1 descending [...,2,1,0]
    # This places both last stages as neighbors for CFG exchange.
    position_to_cfg_pipeline = [(0, r) for r in range(pipeline_world_size)] + [
        (1, r) for r in reversed(range(pipeline_world_size))
    ]

    runner_to_shard: dict[RunnerId, ShardMetadata] = {}
    node_to_runner: dict[NodeId, RunnerId] = {}

    for device_rank, node_id in enumerate(cycle.node_ids):
        cfg_rank, pipeline_rank = position_to_cfg_pipeline[device_rank]
        layers_before = sum(layer_allocations[:pipeline_rank])
        node_layers = layer_allocations[pipeline_rank]

        shard = CfgShardMetadata(
            model_card=model_card,
            device_rank=device_rank,
            world_size=world_size,
            start_layer=layers_before,
            end_layer=layers_before + node_layers,
            n_layers=model_card.n_layers,
            cfg_rank=cfg_rank,
            cfg_world_size=cfg_world_size,
            pipeline_rank=pipeline_rank,
            pipeline_world_size=pipeline_world_size,
        )

        runner_id = RunnerId()
        runner_to_shard[runner_id] = shard
        node_to_runner[node_id] = runner_id

    return ShardAssignments(
        model_id=model_card.model_id,
        runner_to_shard=runner_to_shard,
        node_to_runner=node_to_runner,
    )


def _get_shard_assignments_for_pure_pipeline(
    model_card: ModelCard,
    cycle: Cycle,
    node_memory: Mapping[NodeId, MemoryUsage],
) -> ShardAssignments:
    """Create shard assignments for pure pipeline execution."""
    _validate_cycle(cycle)
    total_memory = _compute_total_memory(cycle.node_ids, node_memory)

    layer_allocations = _allocate_and_validate_layers(
        cycle.node_ids, node_memory, total_memory, model_card
    )

    runner_to_shard: dict[RunnerId, ShardMetadata] = {}
    node_to_runner: dict[NodeId, RunnerId] = {}

    for pipeline_rank, node_id in enumerate(cycle.node_ids):
        layers_before = sum(layer_allocations[:pipeline_rank])
        node_layers = layer_allocations[pipeline_rank]

        shard = PipelineShardMetadata(
            model_card=model_card,
            device_rank=pipeline_rank,
            world_size=len(cycle),
            start_layer=layers_before,
            end_layer=layers_before + node_layers,
            n_layers=model_card.n_layers,
        )

        runner_id = RunnerId()
        runner_to_shard[runner_id] = shard
        node_to_runner[node_id] = runner_id

    return ShardAssignments(
        model_id=model_card.model_id,
        runner_to_shard=runner_to_shard,
        node_to_runner=node_to_runner,
    )


def get_shard_assignments_for_tensor_parallel(
    model_card: ModelCard,
    cycle: Cycle,
):
    total_layers = model_card.n_layers
    world_size = len(cycle)
    runner_to_shard: dict[RunnerId, ShardMetadata] = {}
    node_to_runner: dict[NodeId, RunnerId] = {}

    for i, node_id in enumerate(cycle):
        shard = TensorShardMetadata(
            model_card=model_card,
            device_rank=i,
            world_size=world_size,
            start_layer=0,
            end_layer=total_layers,
            n_layers=total_layers,
        )

        runner_id = RunnerId()

        runner_to_shard[runner_id] = shard
        node_to_runner[node_id] = runner_id

    shard_assignments = ShardAssignments(
        model_id=model_card.model_id,
        runner_to_shard=runner_to_shard,
        node_to_runner=node_to_runner,
    )

    return shard_assignments


def get_shard_assignments(
    model_card: ModelCard,
    cycle: Cycle,
    sharding: Sharding,
    node_memory: Mapping[NodeId, MemoryUsage],
) -> ShardAssignments:
    match sharding:
        case Sharding.Pipeline:
            return get_shard_assignments_for_pipeline_parallel(
                model_card=model_card,
                cycle=cycle,
                node_memory=node_memory,
            )
        case Sharding.Tensor:
            return get_shard_assignments_for_tensor_parallel(
                model_card=model_card,
                cycle=cycle,
            )


def _select_rdma_cable(
    node_i: NodeId,
    node_j: NodeId,
    cycle_digraph: Topology,
) -> RDMAConnection | None:
    """Deterministically pick ONE physical cable's RDMAConnection between
    two nodes, when more than one exists (dual-TB-cable hardware).

    Both directions (i->j and j->i) MUST agree on the same physical cable
    -- see the MULTI-LINK CORRECTNESS comment in
    ``get_mlx_jaccl_devices_matrix`` for why an unordered key is unsafe.
    This is the single source of truth for "which cable is RDMA" so that
    jaccl coordinator (TCP) selection can reliably pick the OTHER one.
    """
    rdma_conns = [
        conn
        for conn in cycle_digraph.get_all_connections_between(node_i, node_j)
        if isinstance(conn, RDMAConnection)
    ]
    if not rdma_conns:
        return None

    def _cable_key(
        c: RDMAConnection, *, i_is_low: bool = node_i < node_j
    ) -> tuple[str, str]:
        if i_is_low:
            return (c.source_rdma_iface, c.sink_rdma_iface)
        return (c.sink_rdma_iface, c.source_rdma_iface)

    return min(rdma_conns, key=_cable_key)


def get_mlx_jaccl_devices_matrix(
    selected_cycle: list[NodeId],
    cycle_digraph: Topology,
) -> list[list[str | None]]:
    """Build connectivity matrix mapping device i to device j via RDMA interface names.

    The matrix element [i][j] contains the interface name on device i that connects
    to device j, or None if no connection exists or no interface name is found.
    Diagonal elements are always None.
    """
    num_nodes = len(selected_cycle)
    matrix: list[list[str | None]] = [
        [None for _ in range(num_nodes)] for _ in range(num_nodes)
    ]

    for i, node_i in enumerate(selected_cycle):
        for j, node_j in enumerate(selected_cycle):
            if i == j:
                continue

            # MULTI-LINK CORRECTNESS (2026-08-16, design doc Section 116).
            # With a SINGLE cable between two nodes there was exactly one
            # RDMAConnection here and taking the first was unambiguous. With
            # TWO OR MORE cables, node i and node j each iterate their own
            # directed edges independently -- and nothing made them agree on
            # WHICH physical cable to use. If i picked link A while j picked
            # link B, jaccl would pair a QP on one wire with a QP on another:
            # every port still reads PORT_ACTIVE, ibv_devinfo looks healthy,
            # and the transport simply never connects (observed: runners
            # alive, zero segfaults, spinning on repeated
            # "IOConnectUnmapMemory failed" during RDMA bring-up).
            #
            # Fix: order the candidate links by a key both directions compute
            # IDENTICALLY, then take the first. The key must identify the
            # CABLE, and it must be computed the same way regardless of which
            # end is asking.
            #
            # An RDMAConnection carries both ends' iface names, and the
            # reverse edge j->i carries the same physical cable with the roles
            # swapped: cable A is (en3 -> en4) from i and (en4 -> en3) from j.
            # So the UNORDERED pair is NOT a usable key -- both cables here
            # reduce to {en3, en4} and become indistinguishable (this exact
            # mistake picked en4 on both ends, which is not a cable at all;
            # see the negative-control test).
            #
            # The ORDERED pair keyed by the lower-numbered ENDPOINT is stable:
            # each node sorts on (iface-at-node-with-smaller-id,
            # iface-at-the-other-node), so both ends of a given cable produce
            # the same tuple and different cables produce different tuples.
            #
            # NOTE this deliberately does NOT assume the two ends share a
            # device name -- they frequently do not (measured on this cluster:
            # node1 rdma_en3 <-> node2 rdma_en4). Discovery already pairs by
            # Thunderbolt domain_uuid in shared/apply.py and RDMAConnection
            # already models the two ends separately; only this selection step
            # was link-ambiguous.
            chosen = _select_rdma_cable(node_i, node_j, cycle_digraph)
            if chosen is None:
                raise ValueError(
                    "Current jaccl backend requires all-to-all RDMA connections"
                )
            matrix[i][j] = chosen.source_rdma_iface

    return matrix


def _find_connection_ip(
    node_i: NodeId,
    node_j: NodeId,
    cycle_digraph: Topology,
    node_network: Mapping[NodeId, NodeNetworkInfo] | None = None,
    *,
    excluded_rdma_ifaces: frozenset[str] = frozenset(),
) -> Generator[str, None, None]:
    """Find all IP addresses that connect node i to node j.

    Yields from SocketConnection edges first. If no SocketConnection exists,
    falls back to looking up the IP address on node_j for each RDMA interface
    (sink_rdma_iface from RDMAConnection). This enables MlxRing (TCP) to
    work on clusters that only have RDMA connections in the topology.

    ``excluded_rdma_ifaces``: node_j-local interface names that must NOT be
    yielded AT ALL. The jaccl TCP coordinator path passes the interface that
    ``_select_rdma_cable`` reserved for RDMA, so that on dual-cable hardware
    the coordinator resolves onto the OTHER physical cable instead of
    contending with RDMA traffic. On single-cable hardware this leaves
    nothing to yield, and the caller is responsible for its own loud
    fallback -- see ``get_mlx_jaccl_coordinators``.

    NOTE the exclusion is applied to SocketConnection edges too, by resolving
    the reserved interface names to their node_j IP addresses. A Thunderbolt
    cable that is BOTH RDMA-capable and carries an IP bridge shows up as an
    RDMAConnection *and* a SocketConnection; filtering only the RDMA edge
    would let the same wire back in through the socket edge -- which matters
    now that the coordinator path actively PREFERS Thunderbolt.
    """
    excluded_ips: frozenset[str] = frozenset()
    if excluded_rdma_ifaces and node_network is not None:
        excluded_ips = frozenset(
            iface.ip_address
            for iface in node_network.get(node_j, NodeNetworkInfo()).interfaces
            if iface.name in excluded_rdma_ifaces and iface.ip_address
        )

    rdma_ifaces: list[str] = []
    for connection in cycle_digraph.get_all_connections_between(node_i, node_j):
        if isinstance(connection, SocketConnection):
            if connection.sink_multiaddr.ip_address not in excluded_ips:
                yield connection.sink_multiaddr.ip_address
        elif isinstance(connection, RDMAConnection) and (
            connection.sink_rdma_iface not in excluded_rdma_ifaces
        ):
            rdma_ifaces.append(connection.sink_rdma_iface)

    # Fallback: if we only have RDMA connections, derive the IP from the
    # RDMA interface name(s) on node_j.
    if rdma_ifaces and node_network is not None:
        other_network = node_network.get(node_j, NodeNetworkInfo())
        for iface in other_network.interfaces:
            if iface.name in rdma_ifaces and iface.ip_address:
                yield iface.ip_address


def is_link_local_ipv4(ip_address: str) -> bool:
    """Is this an IPv4 link-local (APIPA, 169.254.0.0/16) address?

    macOS self-assigns a 169.254.x.x address to an interface that came up
    physically but never negotiated with a peer (no DHCP, no manual config).
    On Thunderbolt bridges this is exactly what a HALF-UP cable looks like:
    the interface reads active and profiles as a real link, but nothing on
    the far side ever answers on that subnet. Handing such an address to
    jaccl as the TCP coordinator yields a connect() that hangs instead of
    failing, so these addresses must lose to any routable alternative.

    Non-IPv4 / unparsable inputs are treated as NOT link-local: they are
    handled by the existing type-priority path and must not be demoted on
    the strength of a parse failure.
    """
    try:
        parsed = ipaddress.ip_address(ip_address)
    except ValueError:
        return False
    return isinstance(parsed, ipaddress.IPv4Address) and parsed.is_link_local


def find_ip_prioritised(
    node_id: NodeId,
    other_node_id: NodeId,
    cycle_digraph: Topology,
    node_network: Mapping[NodeId, NodeNetworkInfo],
    ring: bool,
    *,
    excluded_rdma_ifaces: frozenset[str] = frozenset(),
    prefer_thunderbolt: bool = False,
) -> str | None:
    """Find an IP address between nodes with prioritization.

    Priority: ethernet > wifi > unknown > thunderbolt

    ``excluded_rdma_ifaces``: see ``_find_connection_ip``. jaccl's TCP
    coordinator selection passes the interface reserved for RDMA so the
    RDMA cable is never picked as a fallback -- that would silently share
    the RDMA link with TCP traffic, exactly the contention this split is
    meant to avoid. Callers that hit this returning None must fall back to
    a different (non-RDMA) resolution path themselves, loudly.

    ``prefer_thunderbolt``: use the Thunderbolt-first table (the same one
    ``ring=True`` uses) while keeping ``ring=False`` semantics elsewhere.
    The jaccl TCP coordinator sets this: once the RDMA-reserved cable has
    been excluded, any REMAINING direct Thunderbolt link is a dedicated
    point-to-point wire and is strictly better for the bootstrap/rendezvous
    side channel than the shared home LAN (lower latency, no switch, no
    contention with household traffic). Without it the ``ring=False`` table
    ranks thunderbolt/maybe_ethernet BELOW ethernet and the coordinator
    lands on the LAN even when a dedicated cable is sitting idle.

    macOS gotcha this has to survive: ``_get_interface_types_from_networksetup``
    re-tags any ``enX`` device other than en0/en1 as ``maybe_ethernet``, so a
    real Thunderbolt cable usually arrives typed ``maybe_ethernet`` rather
    than ``thunderbolt``. Both must therefore outrank ``ethernet`` here --
    matching what the ring table already does.

    LINK-LOCAL DEMOTION (measured on the live cluster): a Thunderbolt
    interface whose IPv4 address is APIPA/link-local (169.254.0.0/16) has no
    negotiated peer address -- macOS self-assigned it because the bridge
    never came up. Advertising such an address as the jaccl coordinator
    produces a bind/connect that can never succeed from the peer, and the
    failure mode is a silent hang rather than a clean error. Interface TYPE
    preference is therefore only a *secondary* key: ANY interface holding a
    real, routable address outranks EVERY link-local one, even when the
    link-local interface is the "faster" Thunderbolt cable and the routable
    one is the shared home LAN. A dead fast path is worth less than a live
    slow path. Link-local candidates are still ranked among themselves (by
    the same type table) and still returned when they are the ONLY option,
    so single-cable/no-LAN topologies keep working.
    """
    ips = list(
        _find_connection_ip(
            node_id,
            other_node_id,
            cycle_digraph,
            node_network,
            excluded_rdma_ifaces=excluded_rdma_ifaces,
        )
    )
    if not ips:
        return None
    other_network = node_network.get(other_node_id, NodeNetworkInfo())
    ip_to_type = {
        iface.ip_address: iface.interface_type for iface in other_network.interfaces
    }

    # Ring should prioritise fastest connection. As a best-effort, we prioritise TB.
    # TODO: Profile and get actual connection speeds.
    if ring or prefer_thunderbolt:
        priority = {
            "thunderbolt": 0,
            "maybe_ethernet": 1,
            "ethernet": 2,
            "wifi": 3,
            "unknown": 4,
        }

    # RDMA prefers ethernet coordinator
    else:
        priority = {
            "ethernet": 0,
            "wifi": 1,
            "unknown": 2,
            "maybe_ethernet": 3,
            "thunderbolt": 4,
        }
    # Tie-break on the address itself so a node with two equally-ranked
    # interfaces resolves identically on every evaluation.
    #
    # Link-locality is the PRIMARY key: a 169.254.0.0/16 address means the
    # interface never negotiated a peer, so it is unreachable no matter how
    # fast its cable is. Only among candidates of equal link-locality does
    # interface type decide.
    return min(
        ips,
        key=lambda ip: (
            is_link_local_ipv4(ip),
            priority.get(ip_to_type.get(ip, "unknown"), 2),
            ip,
        ),
    )


def get_mlx_ring_hosts_by_node(
    selected_cycle: Cycle,
    cycle_digraph: Topology,
    ephemeral_port: int,
    node_network: Mapping[NodeId, NodeNetworkInfo],
) -> dict[NodeId, list[Host]]:
    """Generate per-node host lists for MLX ring backend.

    Each node gets a list where:
    - Self position: Host(ip="0.0.0.0", port=ephemeral_port)
    - Left/right neighbors: actual connection IPs
    - Non-neighbors: Host(ip="198.51.100.1", port=0) placeholder (RFC 5737 TEST-NET-2)
    """
    world_size = len(selected_cycle)
    if world_size == 0:
        return {}

    hosts_by_node: dict[NodeId, list[Host]] = {}

    for rank, node_id in enumerate(selected_cycle):
        left_rank = (rank - 1) % world_size
        right_rank = (rank + 1) % world_size

        hosts_for_node: list[Host] = []

        for idx, other_node_id in enumerate(selected_cycle):
            if idx == rank:
                hosts_for_node.append(Host(ip="0.0.0.0", port=ephemeral_port))
                continue

            if idx not in {left_rank, right_rank}:
                # Placeholder IP from RFC 5737 TEST-NET-2
                hosts_for_node.append(Host(ip="198.51.100.1", port=0))
                continue

            connection_ip = find_ip_prioritised(
                node_id, other_node_id, cycle_digraph, node_network, ring=True
            )
            if connection_ip is None:
                raise ValueError(
                    "MLX ring backend requires connectivity between neighbouring nodes"
                )

            hosts_for_node.append(Host(ip=connection_ip, port=ephemeral_port))

        hosts_by_node[node_id] = hosts_for_node

    return hosts_by_node


def get_mlx_jaccl_coordinators(
    coordinator: NodeId,
    coordinator_port: int,
    cycle_digraph: Topology,
    node_network: Mapping[NodeId, NodeNetworkInfo],
) -> dict[NodeId, str]:
    """Get the coordinator addresses for MLX JACCL (rank 0 device).

    Select an IP address that each node can reach for the rank 0 node. Returns
    address in format "X.X.X.X:PORT" per node.

    DUAL-CABLE TOPOLOGY SPLIT: jaccl's TCP side channel (the bootstrap
    coordinator that exchanges ``Destination`` QP info, and the rendezvous
    channel ``reliable_all_reduce`` uses) must not contend with RDMA traffic
    on the same physical Thunderbolt cable. ``_select_rdma_cable`` is the
    single source of truth for which cable ``get_mlx_jaccl_devices_matrix``
    reserved for RDMA; we exclude that cable's coordinator-local interface
    here so the resolver picks the OTHER cable.

    CABLE-BEATS-LAN (this fix): among what remains, a dedicated
    point-to-point Thunderbolt cable is preferred over the general home LAN.
    The default ``ring=False`` table ranks ethernet FIRST, which is the right
    instinct when the only Thunderbolt candidate IS the RDMA wire -- but once
    the RDMA cable has been excluded, any surviving direct cable is a
    private, switch-free, contention-free link and is strictly better for
    jaccl's bootstrap/rendezvous side channel than a LAN shared with the rest
    of the house. So this call passes ``prefer_thunderbolt=True``. Note the
    exclusion is enforced on socket edges too (by IP), so "prefer
    Thunderbolt" can never quietly re-select the RDMA cable via its IP
    bridge.

    On single-cable hardware the exclusion leaves no candidate at all. That
    is expected, not an error: we fall back to the unrestricted resolution
    (which may legitimately return the RDMA cable's own IP) and log a
    WARNING, because sharing the one cable is the correct behaviour there --
    but it is also exactly the contention profile that made this split worth
    doing, so it must be visible in the logs rather than silent.
    """
    logger.debug(f"Selecting coordinator: {coordinator}")

    def get_ip_for_node(n: NodeId) -> str:
        if n == coordinator:
            return "0.0.0.0"

        # The coordinator-local interface that RDMA has claimed for this pair.
        rdma_cable = _select_rdma_cable(n, coordinator, cycle_digraph)
        reserved: frozenset[str] = (
            frozenset({rdma_cable.sink_rdma_iface})
            if rdma_cable is not None
            else frozenset[str]()
        )

        ip = find_ip_prioritised(
            n,
            coordinator,
            cycle_digraph,
            node_network,
            ring=False,
            excluded_rdma_ifaces=reserved,
            prefer_thunderbolt=True,
        )
        # Opt-in override (2026-12-15): EXO_JACCL_COORD_IP_PREFIX="100." makes the TCP side channel use the coordinator's
        # Tailscale address when one is reachable. On that night every connection a Studio started over the home LAN
        # (including jaccl's bootstrap and its coord group) stalled for 30+ s while the same connections over Tailscale
        # were stable, and the control channel is tiny (RDMA still carries every tensor). Unset = unchanged behaviour.
        _prefixes = tuple(
            p.strip()
            for p in os.environ.get("EXO_JACCL_COORD_IP_PREFIX", "").split(",")
            if p.strip()
        )
        if _prefixes:
            _cands = {
                c
                for c in _find_connection_ip(
                    n,
                    coordinator,
                    cycle_digraph,
                    node_network,
                    excluded_rdma_ifaces=reserved,
                )
                if c.startswith(_prefixes)
            }
            # EXO_JACCL_COORD_FROM_IFACES=1: also take addresses straight from the coordinator's own interface list. The reachability
            # probe runs in the exo process, which (detached) cannot reach the Thunderbolt subnet, so that edge may be absent
            # even though the runner (started from a held ssh session) can use it.
            if os.environ.get("EXO_JACCL_COORD_FROM_IFACES") == "1":
                _cands |= {
                    i.ip_address
                    for i in node_network.get(coordinator, NodeNetworkInfo()).interfaces
                    if i.ip_address and i.ip_address.startswith(_prefixes)
                }
            _preferred = sorted(_cands)
            if _preferred:
                logger.warning(
                    f"jaccl coordinator for {n}: EXO_JACCL_COORD_IP_PREFIX={_prefixes} "
                    f"overrides {ip} -> {_preferred[0]}"
                )
                return _preferred[0]
        if ip is not None:
            if is_link_local_ipv4(ip):
                logger.warning(
                    f"jaccl coordinator for {n} resolved to link-local {ip}: "
                    "every candidate interface is APIPA-addressed "
                    "(169.254.0.0/16), meaning no cable negotiated a peer "
                    "address and no routable path to the coordinator exists. "
                    "The TCP side channel will most likely hang. Check the "
                    "Thunderbolt bridge / LAN configuration on both nodes."
                )
            logger.debug(
                f"jaccl coordinator for {n}: {ip} "
                f"(RDMA-reserved iface on coordinator: {reserved or 'none'})"
            )
            return ip

        if reserved:
            # Only the RDMA cable connects these two nodes. Share it, loudly.
            shared = find_ip_prioritised(
                n, coordinator, cycle_digraph, node_network, ring=False
            )
            if shared is not None:
                logger.warning(
                    f"jaccl coordinator for {n} falling back onto the "
                    f"RDMA-reserved cable ({sorted(reserved)}) at {shared}: no "
                    "separate TCP path to the coordinator exists. TCP "
                    "side-channel traffic will contend with RDMA on this "
                    "link. Add a second Thunderbolt cable or a LAN route "
                    "between these nodes to get the dedicated-cable split."
                )
                return shared

        raise ValueError(
            "Current jaccl backend requires all participating devices to be able to communicate"
        )

    return {
        n: f"{get_ip_for_node(n)}:{coordinator_port}"
        for n in cycle_digraph.list_nodes()
    }
