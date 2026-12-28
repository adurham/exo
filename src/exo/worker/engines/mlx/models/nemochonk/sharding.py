"""NemoChonk on a pipeline (adurham fork): the mask anchors of a shard.

The model builds its full-attention mask and its linear-attention (SSM) mask once per call
from the cache entries of the FIRST layer of each kind in its own layer list (``fa_idx`` /
``ssm_idx``), which ``__init__`` computes over the whole 72-layer stack.  A pipeline shard
only keeps its own layers, so those indexes must be found again in the shard's list — or be
None when the shard has no layer of that kind, because ``cache[fa_idx]`` would otherwise
point at another layer's cache (or past the end).  Same fix Flint and GPT-OSS use.
"""

import mlx.nn as nn

from exo.worker.engines.mlx.models.nemochonk.model import NemoChonkModel
from exo.worker.engines.mlx.sharding.blocks import LayerCallable


def fix_pipeline_shard(
    model: nn.Module,
    inner_model_instance: nn.Module,
    layers: list[LayerCallable],
    start_layer: int,
    end_layer: int,
) -> None:
    """Re-find the first full-attention and first linear layer among this shard's layers."""
    if isinstance(inner_model_instance, NemoChonkModel):
        linear = [bool(getattr(layer, "is_linear", False)) for layer in layers]
        inner_model_instance.fa_idx = linear.index(False) if False in linear else None
        inner_model_instance.ssm_idx = linear.index(True) if True in linear else None
