import os
from collections.abc import Generator
from typing import TYPE_CHECKING, cast

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.attention import scaled_dot_product_attention
from mlx_lm.models.minimax import Model as MiniMaxModel
from mlx_lm.models.minimax.layers import MiniMaxAttention, ShardedRMSNorm
from mlx_lm.models.minimax_m3_vl import Model as MiniMaxM3Model
from mlx_lm.profiler import finalize, span

from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.worker.engines.mlx.patches.minimax.fused_qkv import (
    fused_qkv_is_installed,
    fused_qkv_proj,
    install_fused_qkv,
)
from exo.worker.engines.mlx.sharding.blocks import (
    NOOP_ALLSUM,
    CustomMlxLayer,
    LayerCallable,
    ShardedMoE,
)
from exo.worker.engines.mlx.sharding.switch_glu import install_fused_gate_up
from exo.worker.engines.mlx.sharding.tensor import TensorParallelShardingStrategy
from exo.worker.runner.bootstrap import logger

if TYPE_CHECKING:
    from mlx_lm.models.cache import Cache

# Diagnostic gates, never set in production (see sharding/blocks.py). NOOP_ATTN skips the
# attention kernel; NOOP_SDPA is narrower: only scaled_dot_product_attention itself, so that
# projections, RoPE, norms and the KV cache update still run.
_NOOP_ATTN: bool = os.environ.get("EXO_MINIMAX_NOOP_ATTN", "0") == "1"
_NOOP_SDPA: bool = os.environ.get("EXO_MINIMAX_NOOP_SDPA", "0") == "1"

# When set, the attention wrapper uses one pre-merged Q/K/V weight matmul instead of three
# projections: 2 dispatches less per layer on the bf16 path (patches/minimax/fused_qkv.py).
# Off by default: quantized projections aren't supported by it and would silently skip.
_FUSED_ATTN: bool = os.environ.get("EXO_MINIMAX_FUSED_ATTN", "0") == "1"


def _fused_sharded_qk_norm(
    queries: mx.array,
    keys: mx.array,
    q_norm: ShardedRMSNorm,
    k_norm: ShardedRMSNorm,
    group: mx.distributed.Group,
) -> tuple[mx.array, mx.array]:
    """Sharded RMSNorm over both Q and K in a single cross-rank all_sum.

    Two separate ``ShardedRMSNorm`` invocations each fire their own
    ``all_sum``; at the fence-dominated ~800 µs/call cost that doubles the
    collective count vs the ``all_gather`` it replaced. This packs both
    partial sum-of-squares into a (B, L, 2) tensor, all_sums once, then
    applies the per-norm rsqrt + weight locally.
    """
    q_ss = queries.astype(mx.float32).square().sum(-1, keepdims=True)
    k_ss = keys.astype(mx.float32).square().sum(-1, keepdims=True)
    combined_ss = mx.concatenate([q_ss, k_ss], axis=-1)
    # EXONOOP_ALLSUM gate (mirrors the MoE-side gate in
    # ShardedMoE): pure measurement affordance. Skips the RDMA collective
    # and leaves each rank working off its own partial sum-of-squares —
    # answers are mathematically wrong, but decode wall time reflects the
    # "what if collectives were free" ceiling. Pair with the MoE-side
    # noop to get a full no-RDMA reference run.
    if not NOOP_ALLSUM:
        combined_ss = mx.distributed.all_sum(combined_ss, group=group)
    else:
        combined_ss = combined_ss * float(
            group.size()
        )  # crude pretend-sum so magnitudes stay comparable

    dim_q = queries.shape[-1] * group.size()
    dim_k = keys.shape[-1] * group.size()

    q_factor = mx.rsqrt(combined_ss[..., 0:1] / dim_q + q_norm.eps)
    k_factor = mx.rsqrt(combined_ss[..., 1:2] / dim_k + k_norm.eps)

    queries = (queries.astype(mx.float32) * q_factor * q_norm["weight"]).astype(
        queries.dtype
    )
    keys = (keys.astype(mx.float32) * k_factor * k_norm["weight"]).astype(keys.dtype)

    return queries, keys


class WrappedMiniMaxAttention(CustomMlxLayer):
    def __init__(self, layer: LayerCallable, group: mx.distributed.Group):
        super().__init__(layer)
        self.group = group

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: "Cache | None" = None,
    ) -> mx.array:
        with span("attn"):
            batch_dim, seq_dim, _ = x.shape

            self._original_layer = cast(MiniMaxAttention, self.original_layer)  # type: ignore

            with span("attn.qkv_proj"):
                if fused_qkv_is_installed(self._original_layer):
                    queries, keys, values = fused_qkv_proj(self._original_layer, x)
                else:
                    queries = self._original_layer.q_proj(x)
                    keys = self._original_layer.k_proj(x)
                    values = self._original_layer.v_proj(x)
                queries = finalize(queries)
                keys = finalize(keys)
                values = finalize(values)

            # qk_norm is mathematically an RMSNorm over the joined
            # head-stack. q_norm / k_norm have been rewritten to
            # ShardedRMSNorm at shard time (see MiniMaxShardingStrategy),
            # and here we pack both partial sum-of-squares into a single
            # cross-rank all_sum — matching the pre-sharded-norm baseline's
            # collective count (1 per layer) instead of the 2 that separate
            # norm calls would fire.
            if getattr(self, "use_qk_norm", False):
                with span("attn.qk_norm"):
                    queries, keys = _fused_sharded_qk_norm(
                        queries,
                        keys,
                        self._original_layer.q_norm,  # type: ignore[arg-type]
                        self._original_layer.k_norm,  # type: ignore[arg-type]
                        self.group,
                    )
                    queries = finalize(queries)
                    keys = finalize(keys)

            with span("attn.reshape_rope_cache"):
                n_q_heads = self._original_layer.num_attention_heads
                n_kv_heads = self._original_layer.num_key_value_heads
                queries = queries.reshape(batch_dim, seq_dim, n_q_heads, -1).transpose(
                    0, 2, 1, 3
                )
                keys = keys.reshape(batch_dim, seq_dim, n_kv_heads, -1).transpose(
                    0, 2, 1, 3
                )
                values = values.reshape(batch_dim, seq_dim, n_kv_heads, -1).transpose(
                    0, 2, 1, 3
                )

                offset = cache.offset if cache is not None else 0
                if _FUSED_ATTN:
                    # Concat Q and K along the head axis and run a single RoPE
                    # call across both. The concat costs 1 dispatch and
                    # replaces 2 separate RoPE calls (2 dispatches each) with
                    # one (2 dispatches), saving 1 dispatch per layer at zero
                    # numerical cost — RoPE rotates each head independently
                    # in the last dim. Splitting back is a free view.
                    qk_joined = mx.concatenate([queries, keys], axis=1)
                    qk_rotated = self._original_layer.rope(qk_joined, offset=offset)
                    queries = qk_rotated[:, :n_q_heads]
                    keys = qk_rotated[:, n_q_heads:]
                else:
                    queries = self._original_layer.rope(queries, offset=offset)
                    keys = self._original_layer.rope(keys, offset=offset)

                if cache is not None:
                    keys, values = cache.update_and_fetch(keys, values)
                queries = finalize(queries)
                keys = finalize(keys)
                values = finalize(values)

            with span("attn.sdpa"):
                if _NOOP_ATTN:
                    # Diagnostic noop: replace SDPA output with zeros of the same
                    # shape / dtype. Wall time with this flag set reveals how much
                    # of decode was spent inside attention (kernel + KV cache
                    # update + the Q/K/V projection reads feeding it).
                    output = mx.zeros(queries.shape, dtype=queries.dtype)
                elif _NOOP_SDPA:
                    # Narrower diagnostic: skip only the SDPA call itself. Q/K/V
                    # projections, RoPE, KV cache update all still run. Difference
                    # vs NOOP_ATTN reveals the SDPA kernel's isolated share of the
                    # attention budget.
                    output = mx.zeros(queries.shape, dtype=queries.dtype)
                else:
                    output = scaled_dot_product_attention(
                        queries,
                        keys,
                        values,
                        cache=cache,
                        scale=self._original_layer.scale,  # type: ignore
                        mask=mask,
                    )
                output = finalize(output)

            with span("attn.o_proj"):
                output = output.transpose(0, 2, 1, 3).reshape(batch_dim, seq_dim, -1)
                return finalize(self._original_layer.o_proj(output))


class MiniMaxShardingStrategy(TensorParallelShardingStrategy):
    def shard_model(
        self,
        model: nn.Module,
    ) -> Generator[ModelLoadingResponse, None, nn.Module]:
        model = cast(MiniMaxModel, model)
        total = len(model.layers)
        fused_qkv_layers = 0
        for i, layer in enumerate(model.layers):
            mx.eval(layer.parameters())
            # Shard the self attention
            layer.self_attn.q_proj = self.all_to_sharded_linear(layer.self_attn.q_proj)
            layer.self_attn.k_proj = self.all_to_sharded_linear(layer.self_attn.k_proj)
            layer.self_attn.v_proj = self.all_to_sharded_linear(layer.self_attn.v_proj)
            layer.self_attn.o_proj = self.sharded_to_all_linear(layer.self_attn.o_proj)

            layer.self_attn.num_attention_heads //= self.N
            layer.self_attn.num_key_value_heads //= self.N

            # Replace the full-width q_norm/k_norm with a sharded-RMSNorm
            # so the norm operates on this rank's local Q/K slice and
            # cross-rank coupling is a single fp32 scalar all_sum instead
            # of the full Q+K all_gather that the wrapper used to do.
            if getattr(layer.self_attn, "use_qk_norm", False):
                layer.self_attn.q_norm = ShardedRMSNorm.from_rms_norm(
                    layer.self_attn.q_norm, group=self.group
                )
                layer.self_attn.k_norm = ShardedRMSNorm.from_rms_norm(
                    layer.self_attn.k_norm, group=self.group
                )

            if _FUSED_ATTN and install_fused_qkv(layer.self_attn):
                fused_qkv_layers += 1

            layer.self_attn = WrappedMiniMaxAttention(layer.self_attn, self.group)  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]

            # Shard the MoE.
            self.all_to_sharded_linear_in_place(
                layer.block_sparse_moe.switch_mlp.gate_proj
            )
            self.sharded_to_all_linear_in_place(
                layer.block_sparse_moe.switch_mlp.down_proj
            )
            self.all_to_sharded_linear_in_place(
                layer.block_sparse_moe.switch_mlp.up_proj
            )

            # Fuse gate + up into a single gather_qmm dispatch. Saves one
            # Metal dispatch per decoder layer per decode token (62 per
            # MiniMax forward pass). Must happen after sharding so the
            # concatenated weight has the post-shard output-dim width.
            install_fused_gate_up(layer.block_sparse_moe.switch_mlp)

            layer.block_sparse_moe = ShardedMoE(layer.block_sparse_moe)  # pyright: ignore[reportAttributeAccessIssue, reportArgumentType]
            layer.block_sparse_moe.sharding_group = self.group  # pyright: ignore[reportAttributeAccessIssue]
            mx.eval(layer)
            mx.clear_cache()

            yield ModelLoadingResponse(layers_loaded=i, total=total)
        if _FUSED_ATTN:
            logger.info(
                f"MiniMax fused QKV: {fused_qkv_layers}/{total} layers "
                f"installed (rank {self.group.rank()}/{self.N})"
            )
        return model


class MiniMaxM3ShardingStrategy(TensorParallelShardingStrategy):
    """MiniMax M3 / M3.1 (minimax_m3_vl), like mlx-lm's own ``Model.shard``.

    - Attention: query, key and value heads. The QK norms are per head, so they need no
      communication.
    - Sparse attention: the lightning indexer has one index head per KV group, so each
      rank keeps the index heads of its own KV heads. Its key projection is a single head
      that every group shares, so it stays whole.
    - MLPs: the dense MLPs, and the routed experts and the shared expert along their
      intermediate dimension. The router stays whole on every rank; the MoE block sums the
      routed and shared outputs across ranks once (its own ``sharding_group``).
    """

    def shard_model(
        self,
        model: nn.Module,
    ) -> Generator[ModelLoadingResponse, None, nn.Module]:
        model = cast(MiniMaxM3Model, model)
        total = len(model.layers)
        for i, layer in enumerate(model.layers):
            attention = layer.self_attn
            # Check before the first change, so that a failure leaves no layer half split.
            heads = [attention.num_attention_heads, attention.num_key_value_heads]
            if attention.is_sparse_attn:
                heads.append(attention.index_n_heads)
            if any(count % self.N != 0 for count in heads):
                raise ValueError(
                    f"MiniMax M3 head counts {heads} don't divide by {self.N} ranks"
                )

            mx.eval(layer.parameters())

            attention.q_proj = self.all_to_sharded_linear(attention.q_proj)
            attention.k_proj = self.all_to_sharded_linear(attention.k_proj)
            attention.v_proj = self.all_to_sharded_linear(attention.v_proj)
            attention.o_proj = self.sharded_to_all_linear(attention.o_proj)
            attention.num_attention_heads //= self.N
            attention.num_key_value_heads //= self.N
            if attention.is_sparse_attn:
                attention.index_q_proj = self.all_to_sharded_linear(
                    attention.index_q_proj
                )
                attention.index_n_heads //= self.N

            if layer.is_moe:
                moe = layer.block_sparse_moe
                for experts in (moe.switch_mlp, moe.shared_experts):
                    self.all_to_sharded_linear_in_place(experts.gate_proj)
                    self.all_to_sharded_linear_in_place(experts.up_proj)
                    self.sharded_to_all_linear_in_place(experts.down_proj)
                moe.sharding_group = self.group
            else:
                layer.mlp.gate_proj = self.all_to_sharded_linear(layer.mlp.gate_proj)
                layer.mlp.up_proj = self.all_to_sharded_linear(layer.mlp.up_proj)
                layer.mlp.down_proj = self.sharded_to_all_linear(layer.mlp.down_proj)

            mx.eval(layer)
            mx.clear_cache()

            yield ModelLoadingResponse(layers_loaded=i, total=total)
        return model
