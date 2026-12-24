"""This node's links to the others, and what they mean for the models that run over several nodes
(adurham fork).

With EXO_LINK_PATHS set, the nodes talk over a link that uses the best of several networks, and
outlives the loss of any one of them, and a drop of all (rust/networking/src/link). This is what the
rest of exo reads of it. Without that setting no link is known here, and everything is as it was.
"""

from collections.abc import Callable, Sequence
from typing import Final, final

from exo_rs import NodeLink, PathLink

from exo.shared.types.common import NodeId
from exo.shared.types.worker.instances import (
    Instance,
    MlxJacclInstance,
    MlxRingInstance,
)

# What a runner calls the RDMA device of a network interface: this, then the interface
_RDMA_PREFIX: Final = "rdma_"


@final
class Links:
    def __init__(
        self, node_id: NodeId, read: Callable[[], Sequence[NodeLink] | None]
    ) -> None:
        self._node_id = node_id
        self._read = read

    def all(self) -> Sequence[NodeLink]:
        return self._read() or ()

    def to(self, node: NodeId) -> NodeLink | None:
        return next((link for link in self.all() if link.node == node), None)

    def api_urls(self, node: NodeId) -> list[str]:
        """Where this node reaches the other's API over the link, if it does. A request that is
        under way when the link drops waits with it, and goes on."""
        link = self.to(node)
        if link is None or link.api_port is None:
            return []
        return [f"http://127.0.0.1:{link.api_port}"]

    def cable_out(self, instance: Instance) -> str | None:
        """The path over which the instance's ranks work together, if one of its ends has no
        address on it: its cable is out, say. Their step can't end then, and nothing they do
        shows it: it ends when they give up waiting.

        A path on which only nothing is heard isn't one: that can be exo's own connections, which
        the system may cut (macOS does), and not the ranks'."""
        for node in instance.shard_assignments.node_to_runner:
            if node == self._node_id or (link := self.to(node)) is None or not link.up:
                continue
            path = _path_of_ranks(instance, self._node_id, node, link.paths)
            if path is not None and not (path.here and path.there):
                return path.name
        return None


NO_LINKS: Final = Links(NodeId(), lambda: None)


def _path_of_ranks(
    instance: Instance, here: NodeId, there: NodeId, paths: Sequence[PathLink]
) -> PathLink | None:
    """The path between the ranks on these two nodes; None if there is none, or it isn't known"""
    assignments = instance.shard_assignments
    ranks = {
        node: assignments.runner_to_shard[runner].device_rank
        for node, runner in assignments.node_to_runner.items()
    }
    if here not in ranks:
        return None
    match instance:
        case MlxJacclInstance(jaccl_devices=devices):
            device = devices[ranks[here]][ranks[there]]
            if device is None:
                return None
            interface = device.removeprefix(_RDMA_PREFIX)
            return next((it for it in paths if it.interface == interface), None)
        case MlxRingInstance(hosts_by_node=hosts):
            address = hosts[here][ranks[there]].ip
            return next((it for it in paths if address in it.addresses), None)
