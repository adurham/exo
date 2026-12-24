"""What the residency controller sees of the cluster, and the only things it does to it: launch an
instance, and stop one. Behind a protocol, so the controller's rules can be tested without nodes.
"""

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Protocol, final

from fastapi import HTTPException

from exo.api.types import CreateInstanceParams, CreateInstanceResponse
from exo.api.types import DeleteInstanceResponse as Deleted
from exo.master.deployments import nodes_with_files
from exo.master.placement import place_instance
from exo.routing.links import NO_LINKS, Links
from exo.routing.membership import (
    Reachability,
    instance_is_reachable,
    reachable_topology,
)
from exo.shared.model_readiness import instance_is_ready
from exo.shared.models.model_cards import ModelCard
from exo.shared.residency_config import ManagedModel
from exo.shared.types.common import DeploymentId, ModelId, NodeId
from exo.shared.types.placement import PlacementRequest
from exo.shared.types.state import State
from exo.shared.types.worker.instances import (
    Instance,
    InstanceId,
    InstanceSettings,
    MlxJacclInstance,
)
from exo.shared.types.worker.runners import RunnerFailed

_GIB = 1024**3
# The coordinator's own entry: it listens on every address
_ANY_ADDRESS = "0.0.0.0"  # noqa: S104 - compared with, never bound


class CannotPlaceError(Exception):
    """The model can't be placed as it has to be. The message says why, for the user."""


class LaunchError(Exception):
    """A launch or a stop the cluster didn't carry out."""


@final
@dataclass(frozen=True)
class LinkNow:
    """How the link from this node to another one is doing (exo.routing.links)"""

    # What the user calls the node
    name: str
    # The two are linked; a short drop doesn't change that
    up: bool
    # The path in use, None while none works; and the one that should be
    path: str | None
    first: str
    # Why the first isn't used, for the user
    why_not_first: str
    # The node is gone, though nothing said that its exo stopped
    lost: bool


@final
@dataclass(frozen=True)
class Launch:
    """A model the cluster runs, or is about to: a deployment, and its instance if it has one"""

    deployment_id: DeploymentId
    model_id: ModelId
    settings: InstanceSettings
    instance: Instance | None

    @property
    def nodes(self) -> frozenset[NodeId]:
        if self.instance is None:
            return frozenset()
        return frozenset(self.instance.shard_assignments.node_to_runner)

    @property
    def runners(self) -> Mapping[NodeId, str]:
        if self.instance is None:
            return {}
        return {
            node: str(runner)
            for node, runner in self.instance.shard_assignments.node_to_runner.items()
        }


class Cluster(Protocol):
    @property
    def node_id(self) -> NodeId:
        """This node: the API's"""
        ...

    def in_charge(self) -> bool:
        """Whether this node decides what is loaded. Several nodes may have an API and the same
        file: the master's is the one that acts"""
        ...

    def launches(self) -> list[Launch]: ...
    def usable(self, launch: Launch) -> bool:
        """Ready to serve, on nodes this one reaches now"""
        ...

    def reachable(self, launch: Launch) -> bool:
        """This node reaches every one of its nodes, and they each other as it needs"""
        ...

    def failure(self, launch: Launch) -> str | None:
        """What a runner of it that failed says"""
        ...

    def nodes(self) -> list[NodeId]:
        """The nodes this one reaches now, itself first"""
        ...

    def reports(self) -> bool:
        """Whether this node is in the cluster's state with what a placement needs to know"""
        ...

    def free_gib(self, node: NodeId) -> float | None: ...
    def name_of(self, node: NodeId) -> str: ...
    async def plan(
        self, model: ManagedModel, node: NodeId | None, *, as_if_empty: bool
    ) -> Instance:
        """Where the model would go (on `node`, if given). With `as_if_empty`, as if nothing were
        loaded: whether it can be placed at all. Raises CannotPlaceError."""
        ...

    async def launch(self, instance: Instance) -> DeploymentId: ...
    async def stop(self, launch: Launch) -> None: ...
    async def processes_on(self, node: NodeId) -> AbstractSet[str] | None:
        """The runners whose process exists there, or None if the node doesn't answer"""
        ...

    def links(self) -> Mapping[NodeId, LinkNow]:
        """The links to the other nodes; none without the link layer"""
        ...


class _Api(Protocol):
    """What this uses of exo.api.main.API"""

    state: State
    node_id: NodeId

    @property
    def membership(self) -> Reachability: ...
    @property
    def is_master(self) -> bool: ...
    async def create_instance(
        self, payload: CreateInstanceParams
    ) -> CreateInstanceResponse: ...
    async def delete_instance(self, instance_id: InstanceId) -> Deleted: ...
    async def runners_on(self, node_id: NodeId) -> set[str] | None: ...


@final
class ApiCluster(Cluster):
    def __init__(self, api: _Api, links: Links = NO_LINKS) -> None:
        self._api = api
        self._links = links

    @property
    def _state(self) -> State:
        return self._api.state

    @property
    def node_id(self) -> NodeId:
        return self._api.node_id

    def in_charge(self) -> bool:
        return self._api.is_master

    def launches(self) -> list[Launch]:
        found: dict[DeploymentId, Launch] = {
            deployment_id: Launch(
                deployment_id, deployment.spec.model_id, deployment.spec.settings, None
            )
            for deployment_id, deployment in self._state.deployments.items()
        }
        for instance in self._state.instances.values():
            found[instance.deployment_id] = Launch(
                instance.deployment_id,
                instance.shard_assignments.model_id,
                instance.settings,
                instance,
            )
        return list(found.values())

    def reachable(self, launch: Launch) -> bool:
        return (
            launch.instance is not None
            and instance_is_reachable(self._api.membership, launch.instance)
            and self._links.cable_out(launch.instance) is None
        )

    def usable(self, launch: Launch) -> bool:
        return (
            launch.instance is not None
            and self.reachable(launch)
            and instance_is_ready(launch.instance, self._state.runners)
        )

    def failure(self, launch: Launch) -> str | None:
        if launch.instance is None:
            return None
        for runner_id in launch.instance.shard_assignments.runner_to_shard:
            status = self._state.runners.get(runner_id)
            if isinstance(status, RunnerFailed):
                return status.error_message or "its runner failed"
        return None

    def nodes(self) -> list[NodeId]:
        others = sorted(
            node
            for node in self._state.topology.list_nodes()
            if node != self.node_id and self._api.membership.is_reachable(node)
        )
        here = (
            [self.node_id] if self._state.topology.contains_node(self.node_id) else []
        )
        return [*here, *others]

    def reports(self) -> bool:
        return (
            self._state.topology.contains_node(self.node_id)
            and self.node_id in self._state.node_memory
            and bool(self._state.downloads.get(self.node_id))
            and self.node_id in self._state.node_backends
        )

    def free_gib(self, node: NodeId) -> float | None:
        usage = self._state.node_memory.get(node)
        return None if usage is None else usage.ram_available.in_bytes / _GIB

    def name_of(self, node: NodeId) -> str:
        names = {
            it: identity.friendly_name
            for it, identity in self._state.node_identities.items()
        }
        name = names.get(node, str(node))
        # Two devices can go by the same name
        return name if list(names.values()).count(name) < 2 else f"{name} {node[:6]}"

    async def plan(
        self, model: ManagedModel, node: NodeId | None, *, as_if_empty: bool
    ) -> Instance:
        try:
            card = await ModelCard.load(model.model_id)
        except Exception as error:
            raise CannotPlaceError(
                f"its model card can't be read ({type(error).__name__})"
            ) from error
        state = self._state
        with_files = nodes_with_files(model.model_id, state.downloads) & set(
            self.nodes()
        )
        if len(with_files) < model.nodes:
            raise CannotPlaceError(
                f"it needs {model.nodes} devices that have its files, and "
                f"{len(with_files)} {'is' if len(with_files) == 1 else 'are'} connected"
            )
        memory = state.node_memory
        if as_if_empty:
            memory = {
                node_id: usage.model_copy(update={"ram_available": usage.ram_total})
                for node_id, usage in memory.items()
            }
        current: Mapping[InstanceId, Instance] = {} if as_if_empty else state.instances
        try:
            placed = place_instance(
                PlacementRequest(
                    model_card=card,
                    sharding=model.sharding,
                    instance_meta=model.instance_meta,
                    min_nodes=model.nodes,
                ),
                reachable_topology(self._api.membership, state.topology),
                current,
                memory,
                state.node_network,
                state.node_backends,
                required_nodes={node} if node is not None else None,
                allowed_nodes=with_files if node is None else with_files & {node},
                download_status=state.downloads,
                node_rdma_ctl=state.node_rdma_ctl,
                runners=state.runners,
                node_identities=state.node_identities,
            )
        except ValueError as error:
            raise CannotPlaceError(str(error)) from error
        (instance,) = (
            instance for key, instance in placed.items() if key not in current
        )
        if len(instance.shard_assignments.node_to_runner) != model.nodes:
            raise CannotPlaceError(
                f"it would run on {len(instance.shard_assignments.node_to_runner)} "
                f"device(s), not on {model.nodes}"
            )
        _check_coordinator(instance, model.coordinator_prefix)
        # The nodes report their connections to each other every few seconds only
        if (path := self._links.cable_out(instance)) is not None:
            raise CannotPlaceError(f"{path} between the devices has no cable now")
        return instance.with_settings(model.settings)

    async def launch(self, instance: Instance) -> DeploymentId:
        try:
            # Without constraints it stays on the nodes it names (create_instance)
            created = await self._api.create_instance(
                CreateInstanceParams(instance=instance)
            )
        except HTTPException as error:
            raise LaunchError(str(error.detail)) from error
        assert created.deployment_id is not None
        return created.deployment_id

    async def stop(self, launch: Launch) -> None:
        try:
            await self._api.delete_instance(InstanceId(launch.deployment_id))
        except HTTPException as error:
            # Gone meanwhile (it lost a node) is what was wanted
            if error.status_code != 404:
                raise LaunchError(str(error.detail)) from error

    async def processes_on(self, node: NodeId) -> AbstractSet[str] | None:
        return await self._api.runners_on(node)

    def links(self) -> Mapping[NodeId, LinkNow]:
        found: dict[NodeId, LinkNow] = {}
        for link in self._links.all():
            node, first = NodeId(link.node), link.paths[0]
            if not first.here:
                why = f"{self.name_of(self.node_id)} has no address on it"
            elif not first.there:
                why = f"{self.name_of(node)} has no address on it"
            else:
                why = "nothing comes over it"
            found[node] = LinkNow(
                name=self.name_of(node),
                up=link.up,
                path=link.path,
                first=first.name,
                why_not_first=why,
                lost=link.ended in ("silent", "given_up"),
            )
        return found


def _check_coordinator(instance: Instance, prefix: str | None) -> None:
    """The control channel of an RDMA instance works over any network, but slowly over some:
    placement takes another address when the wanted one isn't there."""
    if prefix is None or not isinstance(instance, MlxJacclInstance):
        return
    reached: Sequence[str] = [
        address
        for address in instance.jaccl_coordinators.values()
        if not address.startswith(_ANY_ADDRESS)
    ]
    if not all(address.startswith(prefix) for address in reached):
        raise CannotPlaceError(
            f"the devices reach each other at {', '.join(reached)}, not at {prefix}*"
        )
