from collections.abc import Generator
from typing import cast

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.distributed import shard_inplace
from mlx_lm.models.qwen4_moe import Model as Qwen4MoeModel

from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.worker.engines.mlx.sharding.tensor import TensorParallelShardingStrategy


class OfAllRanks(nn.Module):
    """A projection that every rank has whole, of an input of which each rank has a part.

    The parts come together in a sum in which the other ranks have zeros: x + 0 is x in any type.
    (mlx's all_gather would send half as much, but over RDMA only sums survive a lost frame.)"""

    def __init__(self, projection: nn.Module, group: mx.distributed.Group) -> None:
        super().__init__()
        self.projection = projection
        self.group = group

    def __call__(self, x: mx.array, *args: mx.array, **kwargs: bool) -> mx.array:
        parts = [mx.zeros_like(x)] * self.group.size()
        parts[self.group.rank()] = x
        x = mx.distributed.all_sum(mx.concatenate(parts, axis=-1), group=self.group)
        return cast(mx.array, self.projection(x, *args, **kwargs))


class Qwen4MoeShardingStrategy(TensorParallelShardingStrategy):
    """Qwen4-MoE over several ranks, with one device's answers to the last bit.

    The model computes in bfloat16: 80 times a token its residual streams are rounded to 8 bits.
    One number that is rounded differently anywhere becomes other rounding everywhere within a
    few layers, and other words. So no rank adds up a part of a product, as mlx-lm's Model.shard
    has it, and only what comes out the same in parts is split:

    - Each rank computes its part of the rows of the experts' two projections up. A row of these
      is the same however many there are, on Metal, too. It isn't for the other projections and
      for the attention: there mlx chooses the order in which it adds up by the number of rows
      and of heads (qmm_splitk, sdpa_split).
    - The ranks exchange what the experts made of that, and each does the projection down whole.
    - All else is whole on every rank: 2.8 of 34.7 GiB, not counting the n-gram table.
    """

    # adurham fork. The ranks build the same graph at every step and evaluate the same parts of
    # it, so what nobody reads can stay uncomputed on both, as it does on one device: the logits
    # for 4,096 tokens of a prompt are 2 GB
    cache_waits_for_logits = False

    def shard_model(
        self,
        model: nn.Module,
    ) -> Generator[ModelLoadingResponse, None, nn.Module]:
        model = cast(Qwen4MoeModel, model)
        total = len(model.layers)
        # Layer by layer, like the other strategies, to avoid FAST_SYNCH load-order deadlocks
        for i, layer in enumerate(model.layers):
            mx.eval(layer.parameters())
            yield ModelLoadingResponse(layers_loaded=i, total=total)
        if self.N > 1:
            for layer in model.layers:
                experts = layer.mlp.switch_mlp
                for up in (experts.gate_proj, experts.up_proj):
                    shard_inplace(up, "all-to-sharded", group=self.group)
                experts.down_proj = OfAllRanks(experts.down_proj, self.group)
                mx.eval(layer.parameters())
        mx.eval(model.parameters())
        return model
