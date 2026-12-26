# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportAny=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Qwen4 split by layers over two nodes: the first one has the layers up to the cut, the second one
the rest (pipeline parallelism; adurham fork).

A step of the replies has two hand-overs: the hidden state at the cut goes to the second node, and
the tokens that this one chooses come back (`_step_of_split` in patches/opt_batch_gen.py). So both
nodes have the same tokens and do everything else in step, as tensor parallel ranks do
(`ranks_compute_together`): to exo's engine this is one more model whose ranks compute every token
together. Only the layers, and with them the caches, are different ones on each node.

Whoever else calls the model gets the logits on both nodes, as from any other model: then the final
hidden state, before the LM head, comes back.

exo's generic split (PipelineFirstLayer and PipelineLastLayer around a node's layers) doesn't fit:

- Qwen4 knows by position in its list of layers which cache its masks come from, and which layer
  has the n-gram table. In a part of that list those are other layers, or none.
- It reads a batch of prompts with padding row by row.
- The generic ranks each go by their own requests, cancellations and cached prompts.

Hand-overs are sums over the ranks, to which the one that only receives adds zeros. Over RDMA
that is what the links are set up, tested and tuned for (MLX_JACCL_SHARDING_MODE=Tensor). But a
tensor parallel model's ranks come to each sum at the same moment. Here a node waits for as long as
the other one takes for its layers, up to seconds for a part of a prompt. Therefore:

- A sum is never larger than what a rank sends before it hears from the other one (_AT_ONCE). JACCL
  has eight receives ready. What a rank that comes early sends beyond that is lost, and sent again
  only after half a second without a sign of it.
- Each is started by itself, not as a part of what is computed with it. The GPU then waits for it by
  an event, for as long as it takes. Within one evaluation, with MLX_METAL_FAST_SYNCH, it would
  spin, and after a number of turns go on with whatever is there (fence_wait in fence.metal).

Sums are matched by their order, so that has to be the same on both nodes: they are started within
the pass, one after the other, whether or not anybody ever reads what comes of them, and only after
what the pass's tokens depend on. A pass that reads a part of a prompt has no logits (None): nobody
reads them, and what they are made of stays on the second node.
"""

import math
import zlib
from collections.abc import Generator
from functools import lru_cache
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models import qwen4_moe  # pyright: ignore[reportAttributeAccessIssue]
from mlx_lm.models.qwen4_moe import Model as Qwen4MoeModel
from mlx_lm.models.qwen4_moe import Qwen4DecoderLayer, Qwen4Model, Qwen4TextModel
from mlx_lm.models.qwen4_qsa import (  # pyright: ignore[reportMissingImports]
    BatchQSAKVCache,
)

from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.shared.types.worker.shards import PipelineShardMetadata
from exo.worker.engines.mlx.generator.turns import groups_of_split

_NODES = 2
# The bytes of three of JACCL's frames, 16 KiB with a header of 12 bytes. Up to that a sum is one
# message each way (MLX_JACCL_RELIABLE_MAX_SZ=2, MLX_JACCL_RELIABLE_SMALL_CHUNKS)
_AT_ONCE = 3 * (16 * 1024 - 12)


@lru_cache(maxsize=64)
def _zeros(shape: tuple[int, ...], dtype: mx.Dtype) -> mx.array:
    """On the CPU, where the sum is: on the GPU they would wait for what that has to do first"""
    with mx.stream(mx.Device(mx.cpu)):
        zeros = mx.contiguous(mx.zeros(shape, dtype))
    mx.eval(zeros)
    return zeros


def _is_step(inputs: mx.array) -> bool:
    """Whether a pass writes answers, or reads the end of a prompt: a few tokens. Else it reads a
    part of a prompt."""
    return inputs.shape[1] <= qwen4_moe._EVAL_MAX_TOKENS


class StagedTextModel(Qwen4TextModel):
    """The LM head, which both nodes have, behind the layers of a `Stage`"""

    def __call__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
        mask: mx.array | None = None,
        position_ids: mx.array | None = None,
    ) -> mx.array | None:
        stage = cast(Stage, self.model)
        if _is_step(inputs) and (stage.comes_back or not stage.is_first):
            return super().__call__(inputs, cache, input_embeddings, mask, position_ids)
        stage(inputs, input_embeddings, mask, cache, position_ids)
        return None


class Stage(Qwen4Model):
    """One node's layers. `pipeline_parallel` makes it of a whole Qwen4Model."""

    group: mx.distributed.Group
    is_first: bool
    # Of the hidden state at the cut and of the final one: a sum needs them on both nodes
    cut_dtype: mx.Dtype
    final_dtype: mx.Dtype
    # While it reads a padded batch, for which it calls itself with each row
    in_a_row: bool
    # Whether the final hidden state goes to the first node, and with it the logits
    comes_back: bool
    # On the first node: whether it keeps its half for itself, and the last one that it has made
    keeps_half: bool
    last_half: mx.array | None

    def write(
        self, model: nn.Module, rows: mx.array, cache: list[Any], *, on_both: bool
    ) -> mx.array | None:
        """As turns.SplitByLayers has it"""
        self.comes_back = on_both
        try:
            return cast(mx.array | None, model(rows, cache=cache))
        finally:
            self.comes_back = True

    def from_the_second(self, tokens: mx.array | None, count: int) -> mx.array:
        """As turns.SplitByLayers has it"""
        return self._on_both(tokens, (count,), mx.uint32)

    def half_ahead(self, rows: mx.array, cache: list[Any]) -> mx.array:
        """As turns.SplitByLayers has it"""
        assert self.is_first
        self.keeps_half = True
        try:
            half = self._run(rows, self.embed_tokens(rows), None, cache, None)
        finally:
            self.keeps_half = False
        mx.async_eval(half)
        self.last_half = half
        return half

    def hand_over(self, half: mx.array) -> None:
        """As turns.SplitByLayers has it"""
        self._on_both(half, half.shape, self.cut_dtype)
        self.last_half = half

    def wait_for_own_half(self) -> None:
        """As turns.SplitByLayers has it"""
        if self.last_half is not None:
            mx.eval(self.last_half)

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: mx.array | None = None,
        mask: mx.array | None = None,
        cache: list[Any] | None = None,
        position_ids: mx.array | None = None,
    ) -> mx.array:
        if cache is None:
            cache = [None] * len(self.layers)
        embeds = self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        if self.in_a_row:
            return self._run(inputs, embeds, mask, cache, position_ids)

        # The tokens of the step before may still depend on its second hand-over: that comes
        # first, on both nodes. And a step that is queued behind a running one would copy all
        # keys and values: MLX writes them in place only if nothing uses the buffers any more.
        # (The n-gram layer waits for the tokens, too, but only one node has that.)
        mx.eval(inputs)
        of_batch = cache[self.fa_idx]
        if isinstance(of_batch, BatchQSAKVCache) and of_batch.padded:
            self.in_a_row = True
            try:
                final = self._read_rows(inputs, embeds, mask, cache, position_ids)
            finally:
                self.in_a_row = False
        else:
            final = self._run(inputs, embeds, mask, cache, position_ids)
        if not (_is_step(inputs) and self.comes_back):
            return final
        both = self._on_both(
            None if self.is_first else final, final.shape, self.final_dtype
        )
        mx.async_eval(both)
        return both

    def _run(
        self,
        inputs: mx.array,
        embeds: mx.array,
        mask: mx.array | None,
        cache: list[Any],
        position_ids: mx.array | None,
    ) -> mx.array:
        """This node's layers, and the hand-over at the cut. As Qwen4Model.__call__ otherwise.
        On the first node what it returns has the shape of the final hidden state only."""
        hidden = mx.tile(embeds, (1, 1, self.args.hc_count))
        fa_mask = create_attention_mask(hidden, cache[self.fa_idx])
        ssm_mask = qwen4_moe._create_qwen3_5_ssm_mask(hidden, cache[self.ssm_idx])
        if isinstance(mask, mx.array) and mask.ndim == 2:
            ssm_mask = mask

        is_step = _is_step(inputs)
        if not self.is_first:
            hidden = self._on_both(None, hidden.shape, self.cut_dtype)
            # The first node may take seconds for its part of a prompt. The GPU must not be kept
            # waiting for that long: macOS ends work that seems to hang
            (mx.async_eval if is_step else mx.eval)(hidden)

        # In a step, give the GPU the first layers while Python builds the next ones. On the
        # first node it has nothing to do until then, if this is the only group: it gets the
        # very first one alone, while the host looks up the n-grams for the second
        every = qwen4_moe._EVAL_EVERY if is_step else 0
        begin = self.ple_idx if self.is_first else 0
        for index, layer in enumerate(self.layers):
            hidden = layer(
                hidden,
                inputs,
                mask=ssm_mask if layer.is_linear else fa_mask,  # pyright: ignore[reportArgumentType]
                cache=cache[index],
                position_ids=position_ids,
            )
            if every and (
                index == 0 or index >= begin and (index - begin) % every == 0
            ):
                mx.async_eval(hidden)

        if self.is_first:
            if self.keeps_half:
                return hidden
            self.hand_over(hidden)
            return embeds
        return cast(mx.array, self.hyper_connection_mixer(hidden))

    def _on_both(
        self, mine: mx.array | None, shape: tuple[int, ...], dtype: mx.Dtype
    ) -> mx.array:
        """What one node has, on both; the other one has nothing to add (None). When this returns
        all of it is on its way, but not there yet."""
        if mine is not None and mine.dtype != dtype:
            raise TypeError(
                f"a hidden state is {mine.dtype}, the other node has {dtype}"
            )
        count, most = math.prod(shape), _AT_ONCE // dtype.size
        if count <= most:
            return self._start(_zeros(tuple(shape), dtype) if mine is None else mine)
        with mx.stream(mx.Device(mx.cpu)):
            flat = None if mine is None else mine.reshape(-1)
            parts = [
                self._start(
                    _zeros((min(most, count - start),), dtype)
                    if flat is None
                    else flat[start : start + most]
                )
                for start in range(0, count, most)
            ]
            return mx.concatenate(parts).reshape(*shape)

    def _start(self, part: mx.array) -> mx.array:
        both = mx.distributed.all_sum(part, group=self.group)
        mx.async_eval(both)
        return both


def _dtypes(model: Qwen4Model, cut: int) -> tuple[mx.Dtype, mx.Dtype]:
    """Of the hidden state at the cut and of the final one, from a pass of one token through all
    layers that is built and never computed: no weights are loaded for it."""
    token = mx.zeros((1, 1), dtype=mx.int32)
    hidden = mx.tile(model.embed_tokens(token), (1, 1, model.args.hc_count))
    at_cut = hidden.dtype
    for index, layer in enumerate(model.layers):
        if index == cut:
            at_cut = hidden.dtype
        hidden = layer(hidden, token, mask=None, cache=None, position_ids=None)
    return at_cut, cast(mx.array, model.hyper_connection_mixer(hidden)).dtype


def _position(layers: list[Qwen4DecoderLayer], *, linear: bool) -> int:
    return next(i for i, layer in enumerate(layers) if layer.is_linear == linear)


def _layers_of(
    model: Qwen4Model, shard: PipelineShardMetadata, ranks: int
) -> tuple[int, list[Qwen4DecoderLayer]]:
    """Where the cut is, and this node's layers. Raises on both nodes if either can't run."""
    layers = model.layers
    if not shard.world_size == ranks == _NODES:
        raise ValueError(
            f"Qwen4 can be split by layers over {_NODES} nodes, not over {shard.world_size}"
        )
    cut = shard.end_layer if shard.device_rank == 0 else shard.start_layer
    parts = layers[:cut], layers[cut:]
    for part in parts:
        # What the engine decides by the kinds of caches there are, such as which prompt goes
        # when memory gets short, must come out the same on both
        if {bool(layer.is_linear) for layer in part} != {True, False}:
            raise ValueError(
                f"Qwen4 can't be split after {cut} of its {len(layers)} layers: each part "
                "needs layers with linear and with full attention"
            )
    return cut, parts[shard.device_rank]


def pipeline_parallel(
    model: nn.Module,
    group: mx.distributed.Group,
    model_shard_meta: PipelineShardMetadata,
) -> Generator[ModelLoadingResponse, None, nn.Module]:
    # utils_mlx imports the registry of the model families, and with it this module
    from exo.worker.engines.mlx.utils_mlx import (
        get_coord_group,
        mx_all_same_int,
        mx_barrier,
    )

    assert isinstance(model, Qwen4MoeModel)
    inner = model.model
    cut, layers = _layers_of(inner, model_shard_meta, group.size())
    cut_dtype, final_dtype = _dtypes(inner, cut)
    # Made here, where both nodes come at about the same time
    control = get_coord_group(group)
    setup = repr((cut, cut_dtype, final_dtype, groups_of_split()))
    if not mx_all_same_int(zlib.crc32(setup.encode()) & 0x7FFFFFFF, control):
        raise RuntimeError(f"the two nodes aren't set up alike: this one has {setup}")

    for index, layer in enumerate(layers):
        mx.eval(layer.parameters())
        mx.clear_cache()
        yield ModelLoadingResponse(layers_loaded=index, total=len(layers))

    model.language_model.__class__ = StagedTextModel
    inner.__class__ = Stage
    stage = cast(Stage, inner)
    stage.layers = layers
    stage.group = group
    stage.is_first = model_shard_meta.device_rank == 0
    stage.cut_dtype, stage.final_dtype = cut_dtype, final_dtype
    stage.in_a_row, stage.comes_back = False, True
    stage.keeps_half, stage.last_half = False, None
    stage.fa_idx = _position(layers, linear=False)
    stage.ssm_idx = _position(layers, linear=True)
    stage.ple_idx = next((i for i, layer in enumerate(layers) if "ple" in layer), 0)
    mx.eval(model.parameters())

    # The node with the n-gram table has twice as much to load. A sum over RDMA gives up after
    # 15 s, the control channel after some minutes
    mx_barrier(control)
    return model
