"""NemoChonk pipeline shard: the mask anchors (fa_idx / ssm_idx) are re-found in the shard."""

from types import SimpleNamespace

from exo.worker.engines.mlx.models.nemochonk.model import NemoChonkModel
from exo.worker.engines.mlx.models.nemochonk.sharding import fix_pipeline_shard


def _inner() -> NemoChonkModel:
    # __init__ builds 72 layers and a 262k vocabulary; the fixup only touches the indexes.
    return NemoChonkModel.__new__(NemoChonkModel)


def _layers(*kinds: bool) -> list:
    return [SimpleNamespace(is_linear=kind) for kind in kinds]


def test_fix_pipeline_shard_refinds_both_anchors() -> None:
    inner = _inner()
    inner.fa_idx = 9
    inner.ssm_idx = 0
    fix_pipeline_shard(inner, inner, _layers(True, True, False, True), 36, 40)  # type: ignore[arg-type]
    assert inner.fa_idx == 2
    assert inner.ssm_idx == 0


def test_fix_pipeline_shard_handles_a_shard_without_one_kind() -> None:
    inner = _inner()
    fix_pipeline_shard(inner, inner, _layers(True, True), 0, 2)  # type: ignore[arg-type]
    assert inner.fa_idx is None
    assert inner.ssm_idx == 0

    inner = _inner()
    fix_pipeline_shard(inner, inner, _layers(False, False), 70, 72)  # type: ignore[arg-type]
    assert inner.fa_idx == 0
    assert inner.ssm_idx is None
