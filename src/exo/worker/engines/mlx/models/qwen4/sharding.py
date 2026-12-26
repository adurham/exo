import zlib
from collections.abc import Generator
from typing import cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.nn.layers.distributed import shard_inplace
from mlx_lm.layers.moe import SwitchGLU
from mlx_lm.models.qwen4_moe import Model as Qwen4MoeModel

from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.worker.engines.mlx.sharding.tensor import TensorParallelShardingStrategy

# Tokens at once for which a split is tried: some replies, and parts of a prompt that give an
# expert so few or so many tokens that mlx takes another kernel (from 2 on, and from 6)
_TRIED = (1, 2, 8, 24, 96, 200, 400, 1000)


class OfAllRanks(nn.Module):
    """A projection that every rank has whole, of an input of which each rank has a part.

    The parts come together in a sum in which the other ranks have zeros, as raw words of 32 bits:
    nothing is rounded, and a -0 stays one. (mlx's all_gather would send half as much, but over
    RDMA only sums survive a lost frame.)"""

    def __init__(self, projection: nn.Module, group: mx.distributed.Group) -> None:
        super().__init__()
        self.projection = projection
        self.group = group

    def __call__(self, x: mx.array, *args: mx.array, **kwargs: bool) -> mx.array:
        mine = x.view(mx.uint32)
        nothing = mx.broadcast_to(mx.array(0, dtype=mx.uint32), mine.shape)
        parts = [nothing] * self.group.size()
        parts[self.group.rank()] = mine
        words = mx.distributed.all_sum(mx.concatenate(parts, axis=-1), group=self.group)
        return cast(mx.array, self.projection(words.view(x.dtype), *args, **kwargs))


def _projections_up(experts: SwitchGLU, tokens: int) -> list[mx.array]:
    """Of so many tokens, as SwitchGLU has it: from 64 pairs of a token and an expert on they are
    sorted by expert"""
    pairs, count = tokens * 8, experts.gate_proj.num_experts
    key = mx.random.key(tokens)
    x = mx.random.normal((pairs, 1, experts.gate_proj.input_dims), key=key)
    chosen = mx.random.randint(0, count, (pairs,), key=key)
    if by_expert := pairs >= 64:
        chosen = mx.sort(chosen)
    return [
        cast(mx.array, up(x.astype(mx.bfloat16), chosen, sorted_indices=by_expert))
        for up in (experts.gate_proj, experts.up_proj)
    ]


class Qwen4MoeShardingStrategy(TensorParallelShardingStrategy):
    """Qwen4-MoE over several ranks, with one device's answers to the last bit.

    The model computes in bfloat16: 80 times a token its residual streams are rounded to 8 bits.
    One number that is rounded differently anywhere becomes other rounding everywhere within a
    few layers, and other words. So no rank adds up a part of a product, as mlx-lm's Model.shard
    has it, and only what comes out the same in parts is split:

    - Each rank computes its part of the rows of the experts' two projections up. A row of these
      is the same however many there are, on Metal, too, for any number of tokens. Other parts of
      the model aren't, for some numbers of them: there mlx chooses the order in which it adds up
      by the number of rows and of heads (qmm_splitk, sdpa_split).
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
        # Layer by layer, like the other strategies, to avoid FAST_SYNCH load-order deadlocks, and
        # so that never more than one of them is here whole
        for i, layer in enumerate(model.layers):
            mx.eval(layer.parameters())
            if self.N > 1:
                self._split(layer.mlp.switch_mlp, tries=i == 0)
                mx.eval(layer.parameters())
                mx.clear_cache()
            yield ModelLoadingResponse(layers_loaded=i, total=total)
        mx.eval(model.parameters())
        return model

    def _split(self, experts: SwitchGLU, *, tries: bool) -> None:
        rows = experts.gate_proj.output_dims
        if rows % (2 * self.N) or experts.up_proj.output_dims != rows:
            raise ValueError(f"{rows} rows can't be split evenly over {self.N} ranks")
        whole = [_projections_up(experts, count) for count in _TRIED] if tries else []
        if tries and not self._agrees(whole):
            raise RuntimeError(
                "the nodes compute different numbers from the same ones (another mlx, another "
                "macOS, or a file that differs): they can't share a model"
            )
        for up in (experts.gate_proj, experts.up_proj):
            shard_inplace(up, "all-to-sharded", group=self.group)
        for count, right in zip(_TRIED, whole, strict=False):
            # A later mlx may choose its kernels in another way
            for part, all_rows in zip(
                _projections_up(experts, count), right, strict=True
            ):
                mine = mx.split(all_rows, self.N, axis=-1)[self.group.rank()]
                # Bit by bit: to array_equal a -0 is a 0
                if not mx.array_equal(part.view(mx.uint32), mine.view(mx.uint32)):
                    raise RuntimeError(
                        f"this mlx computes a part of the experts' rows otherwise than all of "
                        f"them ({count} tokens): split like this, Qwen4 would answer differently"
                    )
        cast(nn.Module, experts).down_proj = OfAllRanks(experts.down_proj, self.group)

    def _agrees(self, results: list[list[mx.array]]) -> bool:
        """Whether every rank has these very bits"""
        # utils_mlx imports the registry of the model families, and with it this module
        from exo.worker.engines.mlx.utils_mlx import get_coord_group, mx_all_same_int

        checksum = 0
        for result in (it for those in results for it in those):
            words = np.array(result.view(mx.uint32))
            checksum = zlib.crc32(words.tobytes(), checksum)
        return mx_all_same_int(checksum & 0x7FFFFFFF, get_coord_group(self.group))
