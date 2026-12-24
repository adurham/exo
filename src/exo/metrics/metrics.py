"""Prometheus-compatible metrics for exo.

Each node's API exposes a `/metrics` endpoint rendered from the default
registry. To avoid double-counting when VictoriaMetrics scrapes every node:

* Per-generation metrics (counters, histograms) are recorded by the node whose
  API the request came to: its output streams there and nowhere else (upstream
  #2597 took requests off the master, which recorded them before). The sum over
  the nodes is the cluster's; a node's own series are its own requests.
* Per-node system metrics are recorded only when the event's `node_id`
  matches the observer — each node reports its own macmon/memory/disk.
* Cluster gauges are refreshed on scrape against the master's view of state.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, final

from exo_rs import NodeLink
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from prometheus_client.exposition import CONTENT_TYPE_LATEST as _PROM_CONTENT_TYPE

from exo.api.types import GenerationStats, ToolCallParseFailureKind
from exo.shared.types.chunks import GenerationChunk
from exo.shared.types.common import NodeId
from exo.shared.types.profiling import MemoryUsage
from exo.shared.types.worker.instances import Instance, InstanceId
from exo.shared.types.worker.runners import RunnerId, RunnerStatus
from exo.utils.info_gatherer.info_gatherer import (
    GatheredInfo,
    NodeDiskUsage,
    RdmaCtlStatus,
)
from exo.utils.info_gatherer.macmon import MacmonMetrics

CONTENT_TYPE_LATEST: Final[str] = _PROM_CONTENT_TYPE

_registry: Final[CollectorRegistry] = CollectorRegistry()

_INF: Final[float] = float("inf")
_TPS_BUCKETS_PROMPT: Final[tuple[float, ...]] = (
    50.0,
    100.0,
    200.0,
    400.0,
    800.0,
    1600.0,
    3200.0,
    6400.0,
    _INF,
)
_TPS_BUCKETS_GEN: Final[tuple[float, ...]] = (
    5.0,
    10.0,
    20.0,
    40.0,
    60.0,
    80.0,
    120.0,
    200.0,
    _INF,
)

# --- Process / election ---

_up: Final[Gauge] = Gauge(
    "exo_up",
    "1 when the exo node process is serving metrics.",
    ["node_id"],
    registry=_registry,
)

_is_master_gauge: Final[Gauge] = Gauge(
    "exo_is_master",
    "1 if this node is the currently elected master.",
    ["node_id"],
    registry=_registry,
)

# --- Per-generation (the node whose API the request came to) ---

_generation_requests: Final[Counter] = Counter(
    "exo_generation_requests_total",
    "Text-generation requests that reached a finish state.",
    ["instance_id", "model_id", "finish_reason"],
    registry=_registry,
)

_prompt_tokens: Final[Counter] = Counter(
    "exo_prompt_tokens_total",
    "Total prompt (prefill) tokens processed.",
    ["instance_id", "model_id"],
    registry=_registry,
)

_generation_tokens: Final[Counter] = Counter(
    "exo_generation_tokens_total",
    "Total tokens generated (decode output).",
    ["instance_id", "model_id"],
    registry=_registry,
)

_prompt_tps: Final[Histogram] = Histogram(
    "exo_prompt_tps",
    "Prompt (prefill) tokens per second observed at completion.",
    ["instance_id", "model_id"],
    buckets=_TPS_BUCKETS_PROMPT,
    registry=_registry,
)

_generation_tps: Final[Histogram] = Histogram(
    "exo_generation_tps",
    "Decode tokens per second observed at completion.",
    ["instance_id", "model_id"],
    buckets=_TPS_BUCKETS_GEN,
    registry=_registry,
)

_prefix_cache_hits: Final[Counter] = Counter(
    "exo_prefix_cache_hits_total",
    "Text-generation requests bucketed by prefix-cache outcome.",
    ["instance_id", "model_id", "hit_kind"],
    registry=_registry,
)

# --- MTP self-speculative decode ---
# Recorded by the worker generator (rank-0 of the TP shard), not the
# master — only one node ever runs MTP cycles per inference, so no
# double-count risk across nodes when Prometheus scrapes everywhere.

_mtp_cycles: Final[Counter] = Counter(
    "exo_mtp_cycles_total",
    "MTP self-speculative cycles processed (one verify forward + γ drafts).",
    ["model_id"],
    registry=_registry,
)

_mtp_accepted_drafts: Final[Counter] = Counter(
    "exo_mtp_accepted_drafts_total",
    "Cumulative draft tokens accepted across MTP cycles. "
    "Divide by exo_mtp_cycles_total for mean acceptance per cycle.",
    ["model_id"],
    registry=_registry,
)

_mtp_acceptance_bucket: Final[Counter] = Counter(
    "exo_mtp_acceptance_bucket_total",
    "MTP cycles bucketed by accepted-draft count (0..γ).",
    ["model_id", "accepted"],
    registry=_registry,
)

_peak_memory: Final[Gauge] = Gauge(
    "exo_peak_memory_bytes",
    "Peak memory reported at completion of the most recent request.",
    ["instance_id", "model_id"],
    registry=_registry,
)

_chunk_events: Final[Counter] = Counter(
    "exo_chunk_events_total",
    "Count of chunks streamed to this node's clients, bucketed by chunk kind.",
    ["kind"],
    registry=_registry,
)

_tool_call_parse_failures: Final[Counter] = Counter(
    "exo_tool_call_parse_failures_total",
    "Tool-call generations that failed to parse (cleanly failed the turn for "
    "retry), bucketed by failure kind. Divide by the tool_calls + this to get "
    "the tool-call parse-failure rate. ``failure_kind`` is one of malformed / "
    "unterminated / sentinelless.",
    ["instance_id", "model_id", "failure_kind"],
    registry=_registry,
)

# --- System (per node) ---

_gpu_usage: Final[Gauge] = Gauge(
    "exo_gpu_usage_ratio",
    "GPU usage fraction (0.0–1.0).",
    ["node_id"],
    registry=_registry,
)
_gpu_temp: Final[Gauge] = Gauge(
    "exo_gpu_temp_celsius",
    "Average GPU temperature in Celsius.",
    ["node_id"],
    registry=_registry,
)
_sys_power: Final[Gauge] = Gauge(
    "exo_system_power_watts",
    "Total system power draw in watts.",
    ["node_id"],
    registry=_registry,
)
_pcpu_usage: Final[Gauge] = Gauge(
    "exo_pcpu_usage_ratio",
    "Performance-core CPU usage fraction (0.0–1.0).",
    ["node_id"],
    registry=_registry,
)
_ecpu_usage: Final[Gauge] = Gauge(
    "exo_ecpu_usage_ratio",
    "Efficiency-core CPU usage fraction (0.0–1.0).",
    ["node_id"],
    registry=_registry,
)
_ram_used: Final[Gauge] = Gauge(
    "exo_memory_ram_used_bytes",
    "RAM bytes in use.",
    ["node_id"],
    registry=_registry,
)
_ram_total: Final[Gauge] = Gauge(
    "exo_memory_ram_total_bytes",
    "Total RAM bytes.",
    ["node_id"],
    registry=_registry,
)
_swap_used: Final[Gauge] = Gauge(
    "exo_memory_swap_used_bytes",
    "Swap bytes in use.",
    ["node_id"],
    registry=_registry,
)
_swap_total: Final[Gauge] = Gauge(
    "exo_memory_swap_total_bytes",
    "Total swap bytes.",
    ["node_id"],
    registry=_registry,
)
_disk_available: Final[Gauge] = Gauge(
    "exo_disk_available_bytes",
    "Available bytes on the models directory filesystem.",
    ["node_id"],
    registry=_registry,
)
_disk_total: Final[Gauge] = Gauge(
    "exo_disk_total_bytes",
    "Total bytes on the models directory filesystem.",
    ["node_id"],
    registry=_registry,
)
_rdma_enabled: Final[Gauge] = Gauge(
    "exo_rdma_enabled",
    "1 if rdma_ctl reports enabled on this node, 0 if disabled.",
    ["node_id"],
    registry=_registry,
)

# --- Requests now (refreshed on scrape) ---

_requests_in_flight: Final[Gauge] = Gauge(
    "exo_requests_in_flight",
    "Requests this node's API is serving now (accepted by an instance, not finished).",
    ["node_id"],
    registry=_registry,
)

# --- Cluster gauges (refreshed on scrape; master only) ---

_instances_by_model: Final[Gauge] = Gauge(
    "exo_instances",
    "Number of instances registered in the cluster, by model.",
    ["model_id"],
    registry=_registry,
)

_runners_by_status: Final[Gauge] = Gauge(
    "exo_runners",
    "Number of runners in the cluster, by status tag.",
    ["status"],
    registry=_registry,
)


def set_up(node_id: NodeId) -> None:
    _up.labels(node_id=str(node_id)).set(1.0)


def set_is_master(node_id: NodeId, is_master: bool) -> None:
    _is_master_gauge.labels(node_id=str(node_id)).set(1.0 if is_master else 0.0)


# adurham fork: models loaded and unloaded on demand (exo.api.residency)
_residency_loaded: Final[Gauge] = Gauge(
    "exo_residency_loaded",
    "1 for the model that serves now",
    ["role", "model_id"],
    registry=_registry,
)
_residency_waiting: Final[Gauge] = Gauge(
    "exo_residency_waiting",
    "Requests held until their model is loaded",
    ["role"],
    registry=_registry,
)
_residency_refusals: Final[Gauge] = Gauge(
    "exo_residency_refusals",
    "Requests answered 503 since the start, by reason; policy=1 for the rules at work",
    ["role", "reason", "policy"],
    registry=_registry,
)
_residency_state: Final[Gauge] = Gauge(
    "exo_residency_state",
    "1 for what the controller is doing: starting, standby (another node's API acts), steady, "
    "moving, paused or leaving (exo is stopping)",
    ["state"],
    registry=_registry,
)
_residency_numbers: Final[Gauge] = Gauge(
    "exo_residency_number",
    "alerts raised since the start, seconds swaps are still stopped for, seconds since the "
    "controller's last round, and each model's crashes within the last half hour",
    ["what"],
    registry=_registry,
)


@final
@dataclass(frozen=True)
class ResidencyNumbers:
    """What the residency controller says of itself here"""

    state: str
    # By role: the model, whether it serves now, and how many requests wait for it
    models: Mapping[str, tuple[str, bool, int]]
    # By role, reason, and whether that is the rules at work
    refusals: Mapping[tuple[str, str, bool], int]
    crashes: Mapping[str, int]
    # Whether the home model runs split over several nodes; None: it isn't meant to
    home_split: bool | None
    # How long it has run whole though the nodes for that are there
    home_whole_s: float
    # Requests that started again after their instance went away
    started_again: int
    alerts: int
    frozen_s: float
    beat_age_s: float


_RESIDENCY_STATES: Final = (
    "starting",
    "standby",
    "steady",
    "moving",
    "paused",
    "leaving",
)


def set_residency(numbers: ResidencyNumbers) -> None:
    for role, (model_id, serves, waiting) in numbers.models.items():
        _residency_loaded.labels(role=role, model_id=model_id).set(float(serves))
        _residency_waiting.labels(role=role).set(waiting)
    for state in _RESIDENCY_STATES:
        _residency_state.labels(state=state).set(float(numbers.state == state))
    for (role, reason, by_policy), count in numbers.refusals.items():
        _residency_refusals.labels(
            role=role, reason=reason, policy=str(int(by_policy))
        ).set(count)
    for what, value in (
        ("alerts", numbers.alerts),
        ("frozen_s", numbers.frozen_s),
        ("beat_age_s", numbers.beat_age_s),
        ("home_whole_s", numbers.home_whole_s),
        ("started_again", numbers.started_again),
        *((f"{role}_crashes", count) for role, count in numbers.crashes.items()),
        *(
            [("home_split", int(numbers.home_split))]
            if numbers.home_split is not None
            else []
        ),
    ):
        _residency_numbers.labels(what=what).set(value)


# adurham fork: the links between the nodes (exo.routing.links)
_link_paths: Final[Gauge] = Gauge(
    "exo_link_path",
    "For each network the link to another node can run over: whether it is used, whether a "
    "connection over it works, and whether both nodes have an address on it",
    ["peer", "path", "what"],
    registry=_registry,
)
_link_round_trip: Final[Gauge] = Gauge(
    "exo_link_round_trip_seconds",
    "How long a word takes to the other node and back",
    ["peer", "path"],
    registry=_registry,
)
_link_numbers: Final[Gauge] = Gauge(
    "exo_link_number",
    "up: 1 while the two are linked. Since the other node started: moves, how often the link "
    "went over to another network; drops, how often none worked",
    ["peer", "what"],
    registry=_registry,
)


def set_links(links: Mapping[str, NodeLink]) -> None:
    """`links`: by the name of the node each goes to"""
    for gauge in (_link_paths, _link_round_trip, _link_numbers):
        # A node that is gone isn't shown as it last was
        gauge.clear()
    for peer, link in links.items():
        for path in link.paths:
            for what, value in (
                ("used", path.name == link.path),
                ("works", path.works),
                ("connected", path.here and path.there),
            ):
                _link_paths.labels(peer=peer, path=path.name, what=what).set(value)
            if path.round_trip is not None:
                _link_round_trip.labels(peer=peer, path=path.name).set(path.round_trip)
        for what, value in (
            ("up", link.up),
            ("moves", link.moves),
            ("drops", link.drops),
        ):
            _link_numbers.labels(peer=peer, what=what).set(value)


def set_requests_in_flight(node_id: NodeId, count: int) -> None:
    """The requests in flight are no longer in the cluster's state (`/state` tasks): this is
    where monitoring reads how many there are."""
    _requests_in_flight.labels(node_id=str(node_id)).set(float(count))


def record_chunk_generated(chunk: GenerationChunk) -> None:
    """Cheap counter on every chunk of a request's output."""
    _chunk_events.labels(kind=type(chunk).__name__).inc()


def record_tool_call_parse_failure(
    instance_id: InstanceId,
    model_id: str,
    failure_kind: ToolCallParseFailureKind,
) -> None:
    """Record a tool-call generation that failed to parse and cleanly failed
    the turn (for hermes-side retry).

    These failures do NOT show up in ``exo_generation_requests_total`` (an
    ErrorChunk carries no GenerationStats, so ``record_generation_complete`` is
    never reached for them) — this counter is the only place they are observable.
    """
    _tool_call_parse_failures.labels(
        instance_id=str(instance_id),
        model_id=model_id,
        failure_kind=failure_kind,
    ).inc()


def record_generation_complete(
    instance_id: InstanceId,
    model_id: str,
    stats: GenerationStats,
    finish_reason: str,
) -> None:
    """Record completion of a text-generation request."""
    iid = str(instance_id)
    _generation_requests.labels(
        instance_id=iid, model_id=model_id, finish_reason=finish_reason
    ).inc()
    _prompt_tokens.labels(instance_id=iid, model_id=model_id).inc(stats.prompt_tokens)
    _generation_tokens.labels(instance_id=iid, model_id=model_id).inc(
        stats.generation_tokens
    )
    if stats.prompt_tps > 0.0:
        _prompt_tps.labels(instance_id=iid, model_id=model_id).observe(stats.prompt_tps)
    if stats.generation_tps > 0.0:
        _generation_tps.labels(instance_id=iid, model_id=model_id).observe(
            stats.generation_tps
        )
    _prefix_cache_hits.labels(
        instance_id=iid, model_id=model_id, hit_kind=stats.prefix_cache_hit
    ).inc()
    _peak_memory.labels(instance_id=iid, model_id=model_id).set(
        float(stats.peak_memory_usage.in_bytes)
    )
    _record_mtp_delta_from_stats(iid, model_id, stats)


def record_mtp_cycle(model_id: str, n_accepted: int) -> None:
    """Record one MTP self-speculative cycle.

    A cycle×stream sample = one stream's view of one MTP cycle (γ
    MTP draft forwards + 1 verify forward through the target).
    ``n_accepted`` is the number of drafts the verify pass committed
    for that stream (0..γ).

    At BS=1 there's one sample per cycle. At BS>1 there are B samples
    per cycle (one per concurrent stream). Mean acceptance per stream
    per cycle = ``exo_mtp_accepted_drafts_total / exo_mtp_cycles_total``
    regardless of B.
    """
    _mtp_cycles.labels(model_id=model_id).inc()
    if n_accepted > 0:
        _mtp_accepted_drafts.labels(model_id=model_id).inc(n_accepted)
    _mtp_acceptance_bucket.labels(model_id=model_id, accepted=str(n_accepted)).inc()


# Per-instance state: last seen MTP cumulative counters from each
# worker's GenerationStats. The API node diffs across successive completions
# to derive per-completion deltas without double-counting on restart.
# (With requests coming in through several nodes' APIs, each sees part of a
# worker's completions, and the cycles between two of its own are counted by
# each: use one API node, as we do, for these counters.)
_mtp_last_seen: dict[tuple[str, str], tuple[int, int]] = {}


def _record_mtp_delta_from_stats(
    instance_id: str, model_id: str, stats: GenerationStats
) -> None:
    """Increment MTP Prometheus counters from a worker's cumulative
    snapshot in ``GenerationStats``. Computes the delta against the
    previous snapshot from the same (instance_id, model_id), so each
    cycle×stream sample counts exactly once.

    A worker process restart resets cumulative back to 0 — when delta
    would be negative, we treat the new value as a fresh start (no
    backfill) rather than emit a negative delta.
    """
    cur_cycles = int(stats.mtp_cycles_cumulative)
    cur_accepted = int(stats.mtp_accepted_drafts_cumulative)
    if cur_cycles == 0 and cur_accepted == 0:
        return  # not an MTP path, or worker just started
    key = (instance_id, model_id)
    last_cycles, last_accepted = _mtp_last_seen.get(key, (0, 0))
    if cur_cycles < last_cycles or cur_accepted < last_accepted:
        # Worker restart — fresh baseline, no Prometheus increment.
        _mtp_last_seen[key] = (cur_cycles, cur_accepted)
        return
    d_cycles = cur_cycles - last_cycles
    d_accepted = cur_accepted - last_accepted
    if d_cycles > 0:
        _mtp_cycles.labels(model_id=model_id).inc(d_cycles)
    if d_accepted > 0:
        _mtp_accepted_drafts.labels(model_id=model_id).inc(d_accepted)
    _mtp_last_seen[key] = (cur_cycles, cur_accepted)


def record_node_gathered_info(node_id: NodeId, info: GatheredInfo) -> None:
    """Update per-node gauges from a NodeGatheredInfo event. Call only when
    `node_id == self.node_id` on the observer so each node reports its own.
    """
    nid = str(node_id)
    if isinstance(info, MacmonMetrics):
        profile = info.system_profile
        _gpu_usage.labels(node_id=nid).set(float(profile.gpu_usage))
        _gpu_temp.labels(node_id=nid).set(float(profile.temp))
        _sys_power.labels(node_id=nid).set(float(profile.sys_power))
        _pcpu_usage.labels(node_id=nid).set(float(profile.pcpu_usage))
        _ecpu_usage.labels(node_id=nid).set(float(profile.ecpu_usage))
        _update_memory(nid, info.memory)
    elif isinstance(info, MemoryUsage):
        _update_memory(nid, info)
    elif isinstance(info, NodeDiskUsage):
        usage = info.disk_usage
        _disk_available.labels(node_id=nid).set(float(usage.available.in_bytes))
        _disk_total.labels(node_id=nid).set(float(usage.total.in_bytes))
    elif isinstance(info, RdmaCtlStatus):
        _rdma_enabled.labels(node_id=nid).set(1.0 if info.enabled else 0.0)
    # Other GatheredInfo variants are static inventory; nothing to export.


def _update_memory(node_id: str, mem: MemoryUsage) -> None:
    _ram_total.labels(node_id=node_id).set(float(mem.ram_total.in_bytes))
    _ram_used.labels(node_id=node_id).set(
        float(mem.ram_total.in_bytes - mem.ram_available.in_bytes)
    )
    _swap_total.labels(node_id=node_id).set(float(mem.swap_total.in_bytes))
    _swap_used.labels(node_id=node_id).set(
        float(mem.swap_total.in_bytes - mem.swap_available.in_bytes)
    )


def refresh_cluster_gauges(
    instances: Mapping[InstanceId, Instance],
    runners: Mapping[RunnerId, RunnerStatus],
) -> None:
    """Refresh scrape-time cluster gauges from master state."""
    _instances_by_model.clear()
    per_model: dict[str, int] = {}
    for inst in instances.values():
        mid = str(inst.shard_assignments.model_id)
        per_model[mid] = per_model.get(mid, 0) + 1
    for mid, count in per_model.items():
        _instances_by_model.labels(model_id=mid).set(float(count))

    _runners_by_status.clear()
    per_status: dict[str, int] = {}
    for status in runners.values():
        tag = type(status).__name__
        per_status[tag] = per_status.get(tag, 0) + 1
    for tag, count in per_status.items():
        _runners_by_status.labels(status=tag).set(float(count))


def render_latest() -> bytes:
    """Render current registry state as Prometheus text exposition."""
    return generate_latest(_registry)
