"""EXO_STABLE_RANK_ORDER: the same Studio is the same tensor-parallel rank on every launch (the per-rank DSv4.1 expert repack lives on one Studio's SSD)."""

from __future__ import annotations

import pytest

from exo.master.placement import place_instance, stable_rank_order
from exo.master.tests.conftest import create_node_memory, create_rdma_connection
from exo.shared.models.model_cards import ModelCard, ModelId, ModelTask
from exo.shared.topology import Topology
from exo.shared.types.backends import Backend
from exo.shared.types.commands import PlaceInstance
from exo.shared.types.common import CommandId, NodeId
from exo.shared.types.memory import Memory
from exo.shared.types.multiaddr import Multiaddr
from exo.shared.types.profiling import (
    NetworkInterfaceInfo,
    NodeIdentity,
    NodeNetworkInfo,
    NodeRdmaCtlStatus,
)
from exo.shared.types.topology import Connection, Cycle, SocketConnection
from exo.shared.types.worker.instances import InstanceMeta, MlxJacclInstance
from exo.shared.types.worker.shards import Sharding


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
        PlaceInstance(
            sharding=Sharding.Tensor,
            instance_meta=InstanceMeta.MlxJaccl,
            command_id=CommandId(),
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


def test_without_names_nothing_is_reordered(monkeypatch):
    monkeypatch.setenv("EXO_STABLE_RANK_ORDER", "1")
    a, b = NodeId(), NodeId()
    cyc = Cycle(node_ids=[b, a])
    assert stable_rank_order(cyc, None) is cyc and stable_rank_order(cyc, {}) is cyc


def test_a_rotation_keeps_the_ring_and_a_node_without_a_name_goes_last(monkeypatch):
    monkeypatch.setenv("EXO_STABLE_RANK_ORDER", "1")
    a, b, c, d = NodeId(), NodeId(), NodeId(), NodeId()
    names = {
        a: NodeIdentity(friendly_name="alpha"),
        b: NodeIdentity(friendly_name="beta"),
        c: NodeIdentity(friendly_name="gamma"),
    }
    # the cycle c -> a -> b -> c starts at c; rotated it starts at a and goes a -> b -> c (the same ring)
    assert stable_rank_order(Cycle(node_ids=[c, a, b]), names).node_ids == [a, b, c]
    assert stable_rank_order(Cycle(node_ids=[a, b, c]), names).node_ids == [a, b, c]
    assert stable_rank_order(Cycle(node_ids=[b, c, a]), names).node_ids == [a, b, c]
    # d has no identity: it sorts after every named node, so it never becomes rank 0 while a named node exists
    assert stable_rank_order(Cycle(node_ids=[d, b, a]), names).node_ids == [a, d, b]
    assert stable_rank_order(Cycle(node_ids=[a]), names).node_ids == [a]
