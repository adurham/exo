"""EXO_STABLE_RANK_ORDER: the same Studio is the same tensor-parallel rank on every launch (the per-rank DSv4.1 expert repack lives on one Studio's SSD)."""

from __future__ import annotations

import pytest

from exo.master.placement import (
    place_instance,
    shard_beyond_memory,
    stable_rank_order,
)
from exo.master.tests.conftest import create_node_memory, create_rdma_connection
from exo.shared.models.model_cards import (
    ModelCard,
    ModelEngine,
    ModelId,
    ModelTask,
)
from exo.shared.topology import Topology
from exo.shared.types.backends import Backend
from exo.shared.types.common import NodeId
from exo.shared.types.memory import Memory
from exo.shared.types.multiaddr import Multiaddr
from exo.shared.types.placement import PlacementRequest
from exo.shared.types.profiling import (
    NetworkInterfaceInfo,
    NodeIdentity,
    NodeNetworkInfo,
    NodeRdmaCtlStatus,
)
from exo.shared.types.topology import Connection, Cycle, SocketConnection
from exo.shared.types.worker.instances import InstanceMeta, MlxJacclInstance
from exo.shared.types.worker.runners import RunnerId, ShardAssignments
from exo.shared.types.worker.shards import Sharding, TensorShardMetadata


def _card() -> ModelCard:
    return ModelCard(
        model_id=ModelId("test-model"),
        storage_size=Memory.from_bytes(1000),
        n_layers=12,
        hidden_size=30,
        supports_tensor=True,
        tasks=[ModelTask.TextGeneration],
        backends=[Backend.MlxMetal],
    )


def _rank_zero(
    names: tuple[str, str], insert: tuple[int, int], *, identities: bool = True
) -> str:
    """Place a two-node tensor-parallel instance; return the friendly name of the node that got rank 0."""
    nodes = [NodeId(), NodeId()]
    ident = {n: NodeIdentity(friendly_name=names[i]) for i, n in enumerate(nodes)}
    topology = Topology()
    for i in insert:  # the order the graph learns about the nodes decides where the cycle search starts
        topology.add_node(nodes[i])
    iface = NetworkInterfaceInfo(name="en0", ip_address="10.0.0.1")
    sock = SocketConnection(sink_multiaddr=Multiaddr(address="/ip4/10.0.0.1/tcp/8000"))
    for src, sink in ((nodes[0], nodes[1]), (nodes[1], nodes[0])):
        topology.add_connection(
            Connection(source=src, sink=sink, edge=create_rdma_connection(3))
        )
        topology.add_connection(Connection(source=src, sink=sink, edge=sock))
    memory = {n: create_node_memory(600) for n in nodes}
    placements = place_instance(
        PlacementRequest(
            sharding=Sharding.Tensor,
            instance_meta=InstanceMeta.MlxJaccl,
            model_card=_card(),
            min_nodes=2,
        ),
        topology,
        {},
        memory,
        {n: NodeNetworkInfo(interfaces=[iface]) for n in nodes},
        {n: [Backend.MlxMetal] for n in nodes},
        node_rdma_ctl={n: NodeRdmaCtlStatus(enabled=True) for n in nodes},
        node_identities=ident if identities else None,
    )
    inst = next(iter(placements.values()))
    assert isinstance(inst, MlxJacclInstance)
    sa = inst.shard_assignments
    zero = [
        n for n in nodes if sa.runner_to_shard[sa.node_to_runner[n]].device_rank == 0
    ]
    assert len(zero) == 1
    return ident[zero[0]].friendly_name


@pytest.mark.parametrize(
    "names",
    [
        ("Adam's Mac Studio M4 Max 1", "Adam's Mac Studio M4 Max 2"),
        ("Adam's Mac Studio M4 Max 2", "Adam's Mac Studio M4 Max 1"),
    ],
)
@pytest.mark.parametrize("insert", [(0, 1), (1, 0)])
def test_rank_zero_is_the_smallest_name_whatever_order_the_graph_learned_the_nodes(
    monkeypatch, names, insert
):
    monkeypatch.setenv("EXO_STABLE_RANK_ORDER", "1")
    assert _rank_zero(names, insert) == "Adam's Mac Studio M4 Max 1"


@pytest.mark.parametrize("insert", [(0, 1), (1, 0)])
def test_off_by_default_the_placement_is_exactly_what_it_was(monkeypatch, insert):
    monkeypatch.delenv("EXO_STABLE_RANK_ORDER", raising=False)
    names = ("b-node", "a-node")
    assert _rank_zero(names, insert, identities=True) == _rank_zero(
        names, insert, identities=False
    )
    monkeypatch.setenv("EXO_STABLE_RANK_ORDER", "0")
    assert _rank_zero(names, insert, identities=True) == _rank_zero(
        names, insert, identities=False
    )


def test_a_node_without_a_name_is_an_error_not_a_guess(monkeypatch):
    monkeypatch.setenv("EXO_STABLE_RANK_ORDER", "1")
    a, b = NodeId(), NodeId()
    cyc = Cycle(node_ids=[b, a])
    for identities in (None, {}, {a: NodeIdentity(friendly_name="alpha")}):
        with pytest.raises(ValueError, match="friendly name"):
            stable_rank_order(cyc, identities)
    # off, or a single node: nothing is asked of the identities
    monkeypatch.delenv("EXO_STABLE_RANK_ORDER")
    assert stable_rank_order(cyc, None) is cyc
    monkeypatch.setenv("EXO_STABLE_RANK_ORDER", "1")
    assert stable_rank_order(Cycle(node_ids=[a]), None).node_ids == [a]


def test_a_rotation_keeps_the_ring(monkeypatch):
    monkeypatch.setenv("EXO_STABLE_RANK_ORDER", "1")
    a, b, c = NodeId(), NodeId(), NodeId()
    names = {
        a: NodeIdentity(friendly_name="alpha"),
        b: NodeIdentity(friendly_name="beta"),
        c: NodeIdentity(friendly_name="gamma"),
    }
    # the cycle c -> a -> b -> c starts at c; rotated it starts at a and goes a -> b -> c (the same ring)
    assert stable_rank_order(Cycle(node_ids=[c, a, b]), names).node_ids == [a, b, c]
    assert stable_rank_order(Cycle(node_ids=[a, b, c]), names).node_ids == [a, b, c]
    assert stable_rank_order(Cycle(node_ids=[b, c, a]), names).node_ids == [a, b, c]


def test_the_placement_waits_for_a_name_that_has_not_arrived(monkeypatch):
    monkeypatch.setenv("EXO_STABLE_RANK_ORDER", "1")
    with pytest.raises(ValueError, match="friendly name"):
        _rank_zero(("a", "b"), (0, 1), identities=False)


def test_every_api_placement_call_passes_the_node_names():
    """The API dry-runs ``place_instance`` before it hands the command to the master (preview, validation, growth reserve); a call without ``node_identities`` fails with
    EXO_STABLE_RANK_ORDER on, and the launcher then retries until its placement attempts run out (found on the first beside window)."""
    import ast
    from pathlib import Path

    import exo.api.main as api_main

    tree = ast.parse(Path(api_main.__file__).read_text())
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "get_instance_placements"
    ]
    assert len(calls) >= 3
    for call in calls:
        assert "node_identities" in {k.arg for k in call.keywords}, (
            f"line {call.lineno}"
        )


def test_creating_an_instance_asks_for_the_placement_storage_not_the_whole_checkpoint(
    monkeypatch,
):
    """``POST /instance`` and the master re-check a launch's memory themselves; with the whole checkpoint a streaming DSv4.1 lane (196.5 GB checkpoint, ~115 GB placed) was refused with HTTP 400
    'Insufficient memory to create instance' even though ``place_instance`` had accepted it (found on the first beside window: no instance was ever created)."""
    card = ModelCard(
        model_id=ModelId("test-dsv41"),
        storage_size=Memory.from_gb(196.5),
        n_layers=40,
        hidden_size=5120,
        supports_tensor=True,
        tasks=[ModelTask.TextGeneration],
        backends=[Backend.MlxMetal],
        engine=ModelEngine.Dsv41,
    )
    nodes = [NodeId("a"), NodeId("b")]
    runners = [RunnerId("ra"), RunnerId("rb")]
    assignments = ShardAssignments(
        model_id=card.model_id,
        node_to_runner=dict(zip(nodes, runners, strict=True)),
        runner_to_shard={
            runner: TensorShardMetadata(
                model_card=card,
                device_rank=rank,
                world_size=2,
                start_layer=0,
                end_layer=40,
                n_layers=40,
            )
            for rank, runner in enumerate(runners)
        },
    )
    free = {node: create_node_memory(60 * 1024**3) for node in nodes}

    monkeypatch.delenv("EXO_DSV41_STREAM_SLOTS", raising=False)
    refusal = shard_beyond_memory(assignments, free, {})
    assert refusal is not None and "98.2 GB" in refusal
    monkeypatch.setenv("EXO_DSV41_STREAM_SLOTS", "140")  # 22 + 140 x 0.2485 = 56.8 GB
    assert shard_beyond_memory(assignments, free, {}) is None
