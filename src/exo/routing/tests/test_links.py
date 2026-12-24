"""What exo makes of its links: where a node's API is reached, and which models' ranks have lost the
cable between them. (The links themselves are tested in rust/networking/src/link, and with whole
nodes in exo.testkit.tests.test_links)"""

from exo_rs import NodeLink, PathLink

from exo.routing.links import NO_LINKS, Links
from exo.shared.types.common import Host, ModelId, NodeId
from exo.shared.types.worker.instances import (
    Instance,
    InstanceId,
    MlxJacclInstance,
    MlxRingInstance,
)
from exo.shared.types.worker.runners import RunnerId, ShardAssignments
from exo.worker.tests.unittests.conftest import (
    get_pipeline_shard_metadata,
    get_shard_assignments,
)

ONE, TWO, THREE = NodeId("one"), NodeId("two"), NodeId("three")
MODEL = ModelId("test/model")


def path(name: str, interface: str, address: str, **changes: bool) -> PathLink:
    return PathLink(
        name,
        changes.get("works", True),
        here=changes.get("here", True),
        there=changes.get("there", True),
        interface=interface,
        addresses=["fe80::2", address],
    )


def link(
    *, up: bool = True, api_port: int | None = 4711, **thunderbolt: bool
) -> NodeLink:
    return NodeLink(
        TWO,
        up,
        "lan" if up else None,
        0.0,
        [
            path("thunderbolt", "en4", "10.0.1.2", **thunderbolt),
            path("lan", "en0", "10.0.86.27"),
        ],
        api_port=api_port,
    )


def links(*found: NodeLink) -> Links:
    return Links(ONE, lambda: found)


def _assignments(nodes: tuple[NodeId, ...]) -> ShardAssignments:
    return get_shard_assignments(
        MODEL,
        {node: RunnerId(f"runner-{node}") for node in nodes},
        {
            RunnerId(f"runner-{node}"): get_pipeline_shard_metadata(
                MODEL, device_rank=rank, world_size=len(nodes)
            )
            for rank, node in enumerate(nodes)
        },
    )


def over_rdma(*nodes: NodeId) -> Instance:
    return MlxJacclInstance(
        instance_id=InstanceId("rdma"),
        shard_assignments=_assignments(nodes),
        jaccl_devices=[[None, "rdma_en4"], ["rdma_en3", None]],
        jaccl_coordinators={},
    )


def over_a_ring(address: str) -> Instance:
    return MlxRingInstance(
        instance_id=InstanceId("ring"),
        shard_assignments=_assignments((ONE, TWO)),
        hosts_by_node={
            ONE: [Host(ip="0.0.0.0", port=1), Host(ip=address, port=1)],
            TWO: [Host(ip="10.0.1.1", port=1), Host(ip="0.0.0.0", port=1)],
        },
        ephemeral_port=1,
    )


def test_a_nodes_api_is_reached_over_the_link_while_there_is_one() -> None:
    assert links(link()).api_urls(TWO) == ["http://127.0.0.1:4711"]
    assert links(link(api_port=None)).api_urls(TWO) == []
    assert links(link()).api_urls(THREE) == []
    assert NO_LINKS.api_urls(TWO) == []


def test_ranks_over_rdma_need_the_cable_of_their_device() -> None:
    instance = over_rdma(ONE, TWO)
    assert links(link()).cable_out(instance) is None
    assert links(link(here=False)).cable_out(instance) == "thunderbolt"
    assert links(link(there=False)).cable_out(instance) == "thunderbolt"
    # The rank order decides which of the matrix's devices is this node's
    assert links(link(here=False)).cable_out(over_rdma(TWO, ONE)) is None


def test_ranks_over_a_ring_need_the_network_of_their_neighbours_address() -> None:
    out = links(link(here=False))
    assert out.cable_out(over_a_ring("10.0.1.2")) == "thunderbolt"
    assert out.cable_out(over_a_ring("10.0.86.27")) is None
    assert out.cable_out(over_a_ring("192.0.2.1")) is None


def test_silence_is_no_lost_cable() -> None:
    """macOS cuts a background process's own connections, and the ranks' go on"""
    assert links(link(works=False)).cable_out(over_rdma(ONE, TWO)) is None


def test_what_isnt_known_is_no_lost_cable() -> None:
    instance = over_rdma(ONE, TWO)
    assert NO_LINKS.cable_out(instance) is None
    # The node itself is gone: that is the membership's to say
    assert links(link(up=False, here=False)).cable_out(instance) is None
    # Another node's model
    assert (
        Links(THREE, lambda: [link(here=False)]).cable_out(over_rdma(ONE, TWO)) is None
    )
