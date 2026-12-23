"""The Qwen4-MoE model cards must remain placeable with speculative enabled."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from exo.master.placement import place_instance
from exo.master.tests.conftest import create_node_memory, create_node_network
from exo.shared.constants import RESOURCES_DIR
from exo.shared.models.model_cards import ModelCard, ModelId
from exo.shared.topology import Topology
from exo.shared.types.backends import Backend
from exo.shared.types.common import NodeId
from exo.shared.types.placement import PlacementRequest
from exo.shared.types.worker.instances import InstanceMeta
from exo.shared.types.worker.shards import Sharding

QWEN4_MODELS = [
    "mlx-community/Qwen4-35B-A3B-oQ8e-mtp.REAL",
    "mlx-community/Huihui-Qwen4-35B-A3B-abliterated-oQ8e-mtp.REAL",
]


@pytest.mark.parametrize("model_id", QWEN4_MODELS)
def test_qwen4_card_is_placeable_with_speculative_enabled(
    monkeypatch, model_id: str
) -> None:
    monkeypatch.setenv("EXO_SPECULATIVE", "1")
    path = (
        Path(RESOURCES_DIR)
        / "inference_model_cards"
        / f"{model_id.replace('/', '--')}.toml"
    )
    card = ModelCard.model_validate(tomllib.loads(path.read_text()))
    assert card.model_id == ModelId(model_id)
    assert card.model_type == "qwen4_moe"
    assert card.n_layers == 40
    assert card.hidden_size == 2048

    topology = Topology()
    node_id = NodeId()
    topology.add_node(node_id)
    available = int(card.storage_size.in_bytes) + 16 * 1024**3
    node_memory = {node_id: create_node_memory(available)}
    node_network = {node_id: create_node_network()}
    command = PlacementRequest(
        model_card=card,
        sharding=Sharding.Pipeline,
        instance_meta=InstanceMeta.MlxRing,
        min_nodes=1,
    )
    placements = place_instance(
        command,
        topology,
        {},
        node_memory,
        node_network,
        {node_id: [Backend.MlxMetal]},
    )
    assert len(placements) == 1
    instance = next(iter(placements.values()))
    assert instance.shard_assignments.model_id == card.model_id
    assert len(instance.shard_assignments.node_to_runner) == 1
