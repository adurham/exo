from collections.abc import Generator
from typing import cast

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen4_moe import Model as Qwen4MoeModel

from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.worker.engines.mlx.sharding.tensor import TensorParallelShardingStrategy


class Qwen4MoeShardingStrategy(TensorParallelShardingStrategy):
    """Qwen4-MoE: Model.shard() owns the tensor sharding plan.

    The sharding logic (hybrid linear attention, QSA indexer/attention, MoE with
    shared expert, replicated norms/PLE/QSA state) lives in
    mlx_lm/models/qwen4_moe.py Model.shard(group); exo only drives progress and
    materializes lazy weights layer-by-layer before sharding, like the other
    strategies, to avoid FAST_SYNCH load-order deadlocks.
    """

    # adurham fork. The ranks build the same graph at every step and evaluate the same parts of
    # it, so what nobody reads can stay uncomputed on both, as it does on one device. For 4,096
    # tokens of a prompt the logits are 2 GB, half of which each rank would get from the other
    cache_waits_for_logits = False

    def shard_model(
        self,
        model: nn.Module,
    ) -> Generator[ModelLoadingResponse, None, nn.Module]:
        model = cast(Qwen4MoeModel, model)
        total = len(model.layers)
        for i, layer in enumerate(model.layers):
            mx.eval(layer.parameters())
            yield ModelLoadingResponse(layers_loaded=i, total=total)
        model.shard(self.group)
        mx.eval(model.parameters())
        return model
