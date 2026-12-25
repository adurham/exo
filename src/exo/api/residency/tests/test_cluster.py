"""Where the controller's launches go and what they are launched with, by exo's own placement and
with the real cards of the two models it was made for, on two Macs like the Studios: 128 GB each,
one Thunderbolt cable between them."""

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import final

import pytest

from exo.api.residency.cluster import ApiCluster, CannotPlaceError
from exo.api.types import (
    CreateInstanceParams,
    CreateInstanceResponse,
    DeleteInstanceResponse,
)
from exo.shared.constants import RESOURCES_DIR
from exo.shared.models.model_cards import ModelCard
from exo.shared.residency_config import ManagedModel
from exo.shared.topology import Topology
from exo.shared.types.backends import Backend
from exo.shared.types.common import CommandId, DeploymentId, ModelId, NodeId
from exo.shared.types.memory import Memory
from exo.shared.types.multiaddr import Multiaddr
from exo.shared.types.profiling import (
    MemoryUsage,
    NodeIdentity,
    NodeNetworkInfo,
    NodeRdmaCtlStatus,
)
from exo.shared.types.state import State
from exo.shared.types.topology import Connection, RDMAConnection, SocketConnection
from exo.shared.types.worker.downloads import DownloadCompleted, DownloadProgress
from exo.shared.types.worker.instances import (
    InstanceId,
    InstanceMeta,
    InstanceSettings,
    MlxJacclInstance,
    MlxRingInstance,
)
from exo.shared.types.worker.shards import (
    PipelineShardMetadata,
    Sharding,
    TensorShardMetadata,
)
from exo.utils.channels import Receiver

QWEN = ModelId("mlx-community/Huihui-Qwen4-35B-A3B-abliterated-oQ8e-mtp.REAL")
DEEPSEEK = ModelId("LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw")
ONE, TWO = NodeId("one"), NodeId("two")
CABLE = "192.0.2."
GIB = 1024**3

HOME = ManagedModel(
    model_id=QWEN,
    sharding=Sharding.Pipeline,
    instance_meta=InstanceMeta.MlxRing,
    nodes=1,
    max_replicas=2,
    settings=InstanceSettings(max_prefix_sessions=8),
    min_free_gib=62,
)
HOME_SPLIT = ManagedModel(
    model_id=QWEN,
    sharding=Sharding.Tensor,
    instance_meta=InstanceMeta.MlxJaccl,
    nodes=2,
    settings=InstanceSettings(max_prefix_sessions=8),
    min_free_gib=62,
    coordinator_prefix=CABLE,
)
HOME_IN_LAYERS = HOME_SPLIT.model_copy(update={"sharding": Sharding.Pipeline})
GUEST = ManagedModel(
    model_id=DEEPSEEK,
    sharding=Sharding.Tensor,
    instance_meta=InstanceMeta.MlxJaccl,
    nodes=2,
    settings=InstanceSettings(
        max_kv_tokens=1048576,
        max_prefix_sessions=4,
        max_prefix_bytes=12 * GIB,
        kv_cache_bits=0,
        default_repetition_penalty=1.0,
    ),
    min_free_gib=110,
    coordinator_prefix=CABLE,
)


def card(model_id: ModelId) -> ModelCard:
    file = f"{model_id.replace('/', '--')}.toml"
    path = Path(RESOURCES_DIR) / "inference_model_cards" / file
    return ModelCard.model_validate(tomllib.loads(path.read_text()))


def _has(model_id: ModelId, node_id: NodeId) -> DownloadProgress:
    model = card(model_id)
    return DownloadCompleted(
        node_id=node_id,
        shard_metadata=PipelineShardMetadata(
            model_card=model,
            device_rank=0,
            world_size=1,
            start_layer=0,
            end_layer=model.n_layers,
            n_layers=model.n_layers,
        ),
        total=model.storage_size,
    )


def studios(
    *,
    free_gib: float = 122,
    cable: bool = True,
    files: Mapping[ModelId, tuple[NodeId, ...]] | None = None,
) -> State:
    topology = Topology()
    nodes = (ONE, TWO)
    for node in nodes:
        topology.add_node(node)
    for source, sink, last in ((ONE, TWO, 2), (TWO, ONE, 1)):
        for prefix in ("198.51.100.", CABLE):
            address = Multiaddr(address=f"/ip4/{prefix}{last}/tcp/52600")
            topology.add_connection(
                Connection(
                    source=source,
                    sink=sink,
                    edge=SocketConnection(sink_multiaddr=address),
                )
            )
        if cable:
            topology.add_connection(
                Connection(
                    source=source,
                    sink=sink,
                    edge=RDMAConnection(
                        source_rdma_iface="rdma_en3", sink_rdma_iface="rdma_en3"
                    ),
                )
            )
    files = files or {QWEN: nodes, DEEPSEEK: nodes}
    memory = MemoryUsage.from_bytes(
        ram_total=128 * GIB,
        ram_available=int(free_gib * GIB),
        swap_total=0,
        swap_available=0,
        gpu_working_set=Memory.from_bytes(int(117.2 * GIB)),
    )
    return State(
        topology=topology,
        node_identities={
            node: NodeIdentity(friendly_name=f"Studio {n}")
            for n, node in enumerate(nodes, 1)
        },
        node_memory=dict.fromkeys(nodes, memory),
        node_network=dict.fromkeys(nodes, NodeNetworkInfo()),
        node_backends={node: [Backend.MlxMetal] for node in nodes},
        node_rdma_ctl=dict.fromkeys(nodes, NodeRdmaCtlStatus(enabled=True)),
        downloads={
            node: [_has(model, node) for model, there in files.items() if node in there]
            for node in nodes
        },
    )


@final
class Reached:
    def __init__(self, away: set[NodeId]) -> None:
        self.away = away

    def is_reachable(self, node: NodeId) -> bool:
        return node not in self.away

    def watch(self) -> Receiver[NodeId]:
        raise AssertionError


@final
class FakeApi:
    node_id = ONE
    is_master = True

    def __init__(self, state: State, away: set[NodeId]) -> None:
        self.state = state
        self.membership = Reached(away)
        self.launched: list[CreateInstanceParams] = []

    async def create_instance(
        self, payload: CreateInstanceParams
    ) -> CreateInstanceResponse:
        self.launched.append(payload)
        return CreateInstanceResponse(
            message="",
            command_id=CommandId(),
            model_card=card(QWEN),
            deployment_id=DeploymentId("d"),
        )

    async def delete_instance(self, instance_id: InstanceId) -> DeleteInstanceResponse:
        raise AssertionError(instance_id)

    async def runners_on(self, node_id: NodeId) -> set[str] | None:
        raise AssertionError(node_id)


def cluster(state: State, away: set[NodeId] | None = None) -> ApiCluster:
    return ApiCluster(FakeApi(state, away or set()))


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """As the Studios' exo has it"""
    monkeypatch.setenv("EXO_STABLE_RANK_ORDER", "1")
    monkeypatch.setenv("EXO_JACCL_COORD_IP_PREFIX", CABLE)


@pytest.mark.parametrize("node", [ONE, TWO])
async def test_the_home_model_is_placed_whole_on_the_node_it_is_meant_for(
    node: NodeId,
) -> None:
    """Its card allows splitting it over both, both are free, and RDMA links them: placement on
    demand (exo.api.jit) would do that first"""
    assert card(QWEN).supports_tensor
    instance = await cluster(studios()).plan(HOME, node, as_if_empty=False)
    assert isinstance(instance, MlxRingInstance)
    assert set(instance.shard_assignments.node_to_runner) == {node}
    (shard,) = instance.shard_assignments.runner_to_shard.values()
    assert isinstance(shard, PipelineShardMetadata)
    assert (shard.start_layer, shard.end_layer) == (0, shard.n_layers)
    assert instance.settings == InstanceSettings(max_prefix_sessions=8)


@pytest.mark.parametrize("model", [HOME_SPLIT, GUEST], ids=["home", "guest"])
async def test_a_model_is_split_over_both_with_its_control_channel_on_the_cable(
    model: ManagedModel,
) -> None:
    instance = await cluster(studios()).plan(model, None, as_if_empty=False)
    assert isinstance(instance, MlxJacclInstance)
    assignments = instance.shard_assignments
    ranks: dict[NodeId, int] = {}
    for node, runner in assignments.node_to_runner.items():
        shard = assignments.runner_to_shard[runner]
        assert isinstance(shard, TensorShardMetadata)
        # Each has a part of every layer
        assert (shard.start_layer, shard.end_layer) == (0, shard.n_layers)
        ranks[node] = shard.device_rank
    assert ranks == {ONE: 0, TWO: 1}
    assert instance.jaccl_coordinators[TWO].startswith(f"{CABLE}1:")
    assert instance.settings == model.settings


@pytest.mark.parametrize("free_gib", [122, 45])
async def test_the_home_model_split_by_layers_has_half_of_them_on_each(
    free_gib: float,
) -> None:
    """However much is free on each: right after another model was unloaded that differs a lot"""
    state = studios()
    memory = dict(state.node_memory)
    memory[ONE] = memory[ONE].model_copy(
        update={"ram_available": Memory.from_bytes(int(free_gib * GIB))}
    )
    state = state.model_copy(update={"node_memory": memory})
    instance = await cluster(state).plan(HOME_IN_LAYERS, None, as_if_empty=False)
    assert isinstance(instance, MlxJacclInstance)
    assignments = instance.shard_assignments
    for node, rank, layers in ((ONE, 0, (0, 20)), (TWO, 1, (20, 40))):
        shard = assignments.runner_to_shard[assignments.node_to_runner[node]]
        assert isinstance(shard, PipelineShardMetadata)
        assert (shard.device_rank, shard.world_size) == (rank, 2)
        assert (shard.start_layer, shard.end_layer) == layers
    assert instance.jaccl_coordinators[TWO].startswith(f"{CABLE}1:")


def test_two_devices_of_one_name_are_told_apart() -> None:
    state = studios()
    assert cluster(state).name_of(ONE) == "Studio 1"
    same = dict.fromkeys((ONE, TWO), NodeIdentity(friendly_name="Mac"))
    both = cluster(state.model_copy(update={"node_identities": same}))
    assert [both.name_of(node) for node in (ONE, TWO)] == ["Mac one", "Mac two"]


async def test_the_settings_reach_the_launch() -> None:
    api = FakeApi(studios(), set())
    plans = ApiCluster(api)
    for model, node in ((HOME, ONE), (GUEST, None)):
        await plans.launch(await plans.plan(model, node, as_if_empty=False))
    assert [it.instance.settings.max_prefix_sessions for it in api.launched] == [8, 4]
    assert [it.instance.settings for it in api.launched] == [
        HOME.settings,
        GUEST.settings,
    ]


async def test_the_split_home_model_fits_where_the_guest_does_not() -> None:
    """What a game left on the other device may keep the guest away, and not the home model"""
    plans = cluster(studios(free_gib=70))
    await plans.plan(HOME_SPLIT, None, as_if_empty=False)
    with pytest.raises(CannotPlaceError, match="memory"):
        await plans.plan(GUEST, None, as_if_empty=False)


async def test_the_guest_beside_a_loaded_model() -> None:
    """It doesn't fit now, and would with nothing else there"""
    plans = cluster(studios(free_gib=61.8))
    with pytest.raises(CannotPlaceError, match="memory"):
        await plans.plan(GUEST, None, as_if_empty=False)
    await plans.plan(GUEST, None, as_if_empty=True)


@pytest.mark.parametrize(
    ("state", "away", "said"),
    [
        (studios(), {TWO}, "2 devices that have its files, and 1 is connected"),
        (studios(cable=False), set[NodeId](), "RDMA"),
        (
            studios(files={QWEN: (ONE,), DEEPSEEK: (ONE,)}),
            set[NodeId](),
            "2 devices that have its files, and 1 is connected",
        ),
    ],
)
@pytest.mark.parametrize(
    "model", [HOME_SPLIT, HOME_IN_LAYERS, GUEST], ids=["home", "in-layers", "guest"]
)
async def test_what_stands_in_the_way_of_a_split_model(
    state: State, away: set[NodeId], said: str, model: ManagedModel
) -> None:
    """Never on fewer nodes, never without RDMA instead"""
    with pytest.raises(CannotPlaceError, match=said):
        await cluster(state, away).plan(model, None, as_if_empty=True)


async def test_a_control_channel_on_another_network_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EXO_JACCL_COORD_IP_PREFIX", "198.51.100.")
    with pytest.raises(CannotPlaceError, match=f"not at {CABLE}"):
        await cluster(studios()).plan(GUEST, None, as_if_empty=True)
