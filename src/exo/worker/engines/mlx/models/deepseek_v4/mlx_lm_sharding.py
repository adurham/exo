"""Tensor parallelism for mlx-lm's DeepSeek V4 (adurham/mlx-lm ``mlx_lm.models.deepseek_v4``),
the model that this fork's speculative decoding (MTP, DSpark) and pipeline code are built on.
Upstream exo's own model (``model.py``) has its own strategy, in ``sharding.py``.
"""

import importlib
import os
from collections.abc import Callable, Generator
from typing import cast

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.deepseek_v4 import Model as DeepseekV4Model

from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.worker.engines.mlx.sharding.switch_glu import install_fused_gate_up
from exo.worker.engines.mlx.sharding.tensor import TensorParallelShardingStrategy
from exo.worker.runner.bootstrap import logger

# DSv4 MoE/layer FUSION + mx.compile paths — REMOVED 2026-06-18.
# EXO_DSV4_FUSED_MOE / EXO_DSV4_COMPILE_FFN / EXO_DSV4_COMPILE_LAYER all
# batch-mis-specialized at batch_size>1: any of them ON made a concurrent
# (BS>1) MTP verify forward produce repetition-biased logits, collapsing a
# stream into a deterministic period-6 prompt-echo loop (degeneration
# kill-switch → HTTP 500 on concurrent requests). Combined they bought only
# ~3-4% throughput, so the wiring is removed entirely (not just defaulted off)
# to guarantee fusion can never install. The fused/compiled method bodies in
# mlx-lm deepseek_v4.py are likewise removed; redo batch-correctly later.
# Full diagnosis: skills/.../references/dsv4-mtp-batch-degeneration-and-
# diagnosis-2026-06-17.md (UPDATE9).

# OPT-3: sequence-split attention. When set, the DSv4 sharding strategy also
# assigns layer.attn.sharding_group so SparseCompressedAttention.__call__ takes
# the prefill query-row-split + all_gather path. The model-side gate
# (EXO_DSV4_SEQ_SPLIT) must match.
_DSV4_SEQ_SPLIT: bool = os.environ.get("EXO_DSV4_SEQ_SPLIT", "1") == "1"


class MlxLmDeepseekV4ShardingStrategy(TensorParallelShardingStrategy):
    """Sharding for DeepSeek V4 Flash / Pro — MoE-only.

    Replicates attention on every rank; shards only the MoE block. DSv4's
    V4Attention uses a LoRA-decomposed Q/output projection plus a
    `_grouped_output_projection` that manually reshapes
    `wo_a.weight/.scales/.biases` — sharding wq_b across heads makes that
    manual reshape see half the per-group input dim and crashes inside
    `mx.quantized_matmul`. Memory-wise the attention block is ~700 MB/layer
    at 4-bit (≈30 GB across 43 layers, replicated on both ranks); the MoE
    is the bulk of the model (~130 GB), so MoE-only sharding still leaves
    comfortable headroom on 128 GB nodes (~95 GB/rank).

    The MoE handles its own cross-rank reduction via `sum_gradients` inside
    `DeepseekV4MoE.__call__` once `sharding_group` is set; no ShardedMoE
    wrapper is needed.
    """

    def shard_model(
        self,
        model: nn.Module,
    ) -> Generator[ModelLoadingResponse, None, nn.Module]:
        model = cast(DeepseekV4Model, model)
        layers = model.model.layers
        # Optional MTP heads (present only when checkpoint contains
        # mtp.* weights and num_nextn_predict_layers > 0). Each MTP
        # block has the same DeepseekV4MoE ffn structure as a regular
        # layer, so identical sharding applies.
        mtp_blocks = list(getattr(model.model, "mtp", []) or [])
        total = len(layers) + len(mtp_blocks)

        for i, layer in enumerate(layers):
            mx.eval(layer.parameters())

            # DSv4 wq_a+wkv fusion (env-gated EXO_DSV4_QA_KV_FUSED=1,
            # 2026-08-21). Both projections consume the SAME input x and are
            # NOT sharded (unlike ffn.switch_mlp above) — per-rank duplicated
            # q_lora_rank/head_dim — so this applies directly to layer.attn,
            # no sharding-aware wrapper needed (contrast
            # install_fused_gate_up, which must unwrap the post-shard
            # QuantizedSwitchLinear). Bit-equivalent math, validated at c=1
            # only 2026-08-21 (real hardware A/B + needle correctness); the
            # ORIGINAL bundle removal (2026-06-18) that included this fusion
            # never isolated whether wq_a+wkv specifically caused the B>1
            # degeneration or whether it was purely the MoE/mx.compile paths
            # — do not assume B>1-safe until separately re-tested.
            if os.environ.get("EXO_DSV4_QA_KV_FUSED", "0") == "1":
                try:
                    if hasattr(layer.attn, "fuse_qa_kv_weights"):
                        layer.attn.fuse_qa_kv_weights()  # pyright: ignore[reportAttributeAccessIssue]
                except Exception as e:  # noqa: BLE001
                    logger.warning(
                        f"DSv4 wq_a+wkv fusion failed on layer {i}: {e}; "
                        f"keeping unfused _project_qa_kv path."
                    )

            layer.ffn.sharding_group = self.group  # pyright: ignore[reportAttributeAccessIssue]
            # OPT-3: enable prefill sequence-split in attention. Setting attn's
            # sharding_group activates the query-row-split + all_gather path —
            # but ONLY SparseCompressedAttention implements that path. The other
            # two attention classes (LocalAttention ratio==0, CompressedAttention
            # ratio==128) still have the legacy all_sum-on-sharding_group branch,
            # which would WRONGLY all_sum their REPLICATED output (doubling it).
            # So gate strictly on the sparse class. Prefill L>1 only; decode is
            # length-gated inside the attention. Default off (EXO_DSV4_SEQ_SPLIT).
            # OPT-3 (Sparse) + OPT-3b (Compressed): both classes implement the
            # query-split + all_gather path. LocalAttention (ratio 0) does NOT —
            # it keeps the legacy all_sum branch, so never set its sharding_group.
            if _DSV4_SEQ_SPLIT and type(layer.attn).__name__ in (
                "SparseCompressedAttention",
                "CompressedAttention",
            ):
                layer.attn.sharding_group = self.group  # pyright: ignore[reportAttributeAccessIssue]
            self.all_to_sharded_linear_in_place(layer.ffn.shared_experts.gate_proj)
            self.sharded_to_all_linear_in_place(layer.ffn.shared_experts.down_proj)
            self.all_to_sharded_linear_in_place(layer.ffn.shared_experts.up_proj)
            self.all_to_sharded_linear_in_place(layer.ffn.switch_mlp.gate_proj)
            self.sharded_to_all_linear_in_place(layer.ffn.switch_mlp.down_proj)
            self.all_to_sharded_linear_in_place(layer.ffn.switch_mlp.up_proj)

            # DSv4 MoE gate+up fusion (env-gated EXO_DSV4_MOE_FUSED_GATE_UP=1).
            # Concatenate the (post-shard) gate_proj + up_proj weights so the
            # routed-expert path uses one gather_qmm instead of two. Sharding-
            # aware via install_fused_gate_up (accesses gp['weight'] on the
            # sharded wrapper). Bit-equivalent math. NOTE: a prior DSv4-specific
            # fusion (FusedDeepseekV4SwitchGLU) was removed 2026-06-18 for B>1
            # batch-mis-specialization degeneration; this uses the generic
            # FusedSwitchGLU (Qwen's path) and is A/B-tested at B>1 before trust.
            if os.environ.get("EXO_DSV4_MOE_FUSED_GATE_UP", "0") == "1":
                try:
                    install_fused_gate_up(layer.ffn.switch_mlp)
                except Exception as e:  # noqa: BLE001
                    logger.warning(
                        f"DSv4 MoE gate+up fusion failed on layer {i}: {e}; "
                        f"keeping vanilla 3-dispatch switch_mlp."
                    )

            # DSv4 MoE/layer fusion + mx.compile install REMOVED 2026-06-18
            # (batch-mis-specialization → BS>1 degeneration; see module header).

            mx.eval(layer)
            mx.clear_cache()
            yield ModelLoadingResponse(layers_loaded=i, total=total)

        # MTP-quality bisect 2026-05-06 (revert of 4e87391 + de10431):
        # the unshard caused MTP=1 γ=2 temp=0 decode to produce broken
        # English. Restore the same MoE-only sharding pattern as main
        # layers — sum_gradients on input + all_sum on output. This is the
        # pre-Phase-G state.
        #
        # CORRECTION 2026-08-16: this comment previously said "each rank
        # holds half the experts". That is WRONG and it misled an
        # investigation. `all_to_sharded` slices axis `max(ndim-2, 0)`
        # (see _all_to_sharded above), and SwitchLinear.weight is
        # (num_experts, output_dims, input_dims) — so axis 1, the
        # INTERMEDIATE WIDTH. Both ranks hold ALL 256 experts at HALF
        # width; experts are never partitioned by identity. Consequently
        # the MoE all_sum reduces a fixed (B, L, hidden) tensor every
        # layer regardless of which experts fired, and there is no
        # token gather/scatter to expert-owning ranks — so "co-locate an
        # expert on a node" has nothing to bind to. See
        # bench/section108_tp_expert_locality_analysis.md.
        for j, mtp in enumerate(mtp_blocks):
            mx.eval(mtp.parameters())

            mtp.ffn.sharding_group = self.group  # pyright: ignore[reportAttributeAccessIssue]
            self.all_to_sharded_linear_in_place(mtp.ffn.shared_experts.gate_proj)
            self.sharded_to_all_linear_in_place(mtp.ffn.shared_experts.down_proj)
            self.all_to_sharded_linear_in_place(mtp.ffn.shared_experts.up_proj)
            self.all_to_sharded_linear_in_place(mtp.ffn.switch_mlp.gate_proj)
            self.sharded_to_all_linear_in_place(mtp.ffn.switch_mlp.down_proj)
            self.all_to_sharded_linear_in_place(mtp.ffn.switch_mlp.up_proj)

            if os.environ.get("EXO_DSV4_MOE_FUSED_GATE_UP", "0") == "1":
                try:
                    install_fused_gate_up(mtp.ffn.switch_mlp)
                except Exception as e:  # noqa: BLE001
                    logger.warning(
                        f"DSv4 MoE gate+up fusion failed on MTP block {j}: {e}; "
                        f"keeping vanilla 3-dispatch switch_mlp."
                    )

            # DSv4 MoE fusion + mx.compile install REMOVED 2026-06-18
            # (batch-mis-specialization → BS>1 degeneration; see module header).

            mx.eval(mtp)
            mx.clear_cache()
            yield ModelLoadingResponse(layers_loaded=len(layers) + j, total=total)

        # DSpark draft head (env-gated, EXO_DSV4_DSPARK_TP_SHARD=1, default
        # OFF). Attached earlier in the load flow by
        # ``_overlay_dsv4_dspark[_native]`` in ``utils_mlx.py``: the overlay
        # runs at ``utils_mlx.py:439-472`` (inside ``shard_and_load``), and
        # ``tensor_auto_parallel`` — which invokes this strategy — is called
        # at ``utils_mlx.py:500``, i.e. AFTER the overlay. So when this
        # strategy runs, ``model.model.dspark`` (if the user opted in and
        # the overlay succeeded on every rank) is already attached and its
        # QuantizedLinear weights are materialized.
        #
        # Each DSpark stage's ``.ffn`` is a ``DeepseekV4MoE`` — the exact
        # same class the ``layers`` and ``mtp_blocks`` loops above shard —
        # with ``shared_experts`` (dense DeepseekV4MLP) and ``switch_mlp``
        # (SwitchGLU) sub-modules and a ``sharding_group`` attribute
        # consumed by ``DeepseekV4MoE.__call__`` (see
        # ``mlx-lm/mlx_lm/models/deepseek_v4.py`` ``DeepseekV4MoE.__call__``:
        # ``sum_gradients`` on input, ``all_sum`` on output). The mlx
        # ``QuantizedAllToShardedLinear`` / ``QuantizedShardedToAllLinear``
        # helpers preserve ``mode`` (``mxfp4``/``mxfp8``) via
        # ``from_quantized_linear``, and the shard axes align with the
        # DSpark head's actual quant group boundaries
        # (``moe_intermediate_size=2048`` / 2 ranks = 1024; group_size 32
        # divides evenly under both mxfp4 and mxfp8 packing).
        #
        # Runtime execution on both ranks: TP-mode
        # ``DSv4MTPBatchGenerator._speculative_next`` reads
        # ``model.model.dspark`` and calls ``.draft()`` unconditionally on
        # every rank, so the added ``sum_gradients``/``all_sum`` collectives
        # pair correctly.
        #
        # Failure policy: wrap the whole loop in try/except and, on failure,
        # DETACH the dspark module across ranks (mirroring the load-time
        # rank-consistency guard in ``utils_mlx.py:452-472``). Leaving a
        # partially-sharded head attached would desync collectives on the
        # first draft cycle — worse than falling back to the MTP-1 draft
        # path. This never crashes model load.
        _dspark_tp_shard = os.environ.get("EXO_DSV4_DSPARK_TP_SHARD", "0") == "1"
        _dspark: object = (
            getattr(model.model, "dspark", None) if _dspark_tp_shard else None
        )
        if _dspark is not None:
            _fuse_gate_up = os.environ.get("EXO_DSV4_MOE_FUSED_GATE_UP", "0") == "1"

            def _shard_stage(stage: object, idx: int) -> None:
                # Local helper: attribute chains reach into mlx_lm modules
                # that basedpyright can't see through. Cast each hop to
                # the concrete `nn.Module`/`nn.Linear` shape via untyped
                # ``getattr`` -> ``cast``, mirroring the strict-typing
                # style used elsewhere in this file (see ``_shard`` /
                # ``_all_to_sharded`` at the top). Same *runtime* attribute
                # pattern the mtp loop above uses, but expressed so
                # basedpyright doesn't report reportAny on every hop.
                mx.eval(cast(nn.Module, stage).parameters())
                ffn: nn.Module = cast(nn.Module, getattr(stage, "ffn"))  # noqa: B009
                _shared: nn.Module = cast(
                    nn.Module,
                    getattr(ffn, "shared_experts"),  # noqa: B009
                )
                _switch: nn.Module = cast(
                    nn.Module,
                    getattr(ffn, "switch_mlp"),  # noqa: B009
                )
                # Assign the sharding_group used by DeepseekV4MoE.__call__
                # for its sum_gradients/all_sum collectives.
                setattr(ffn, "sharding_group", self.group)  # noqa: B010
                self.all_to_sharded_linear_in_place(
                    cast(nn.Linear, getattr(_shared, "gate_proj"))  # noqa: B009
                )
                self.sharded_to_all_linear_in_place(
                    cast(nn.Linear, getattr(_shared, "down_proj"))  # noqa: B009
                )
                self.all_to_sharded_linear_in_place(
                    cast(nn.Linear, getattr(_shared, "up_proj"))  # noqa: B009
                )
                self.all_to_sharded_linear_in_place(
                    cast(nn.Linear, getattr(_switch, "gate_proj"))  # noqa: B009
                )
                self.sharded_to_all_linear_in_place(
                    cast(nn.Linear, getattr(_switch, "down_proj"))  # noqa: B009
                )
                self.all_to_sharded_linear_in_place(
                    cast(nn.Linear, getattr(_switch, "up_proj"))  # noqa: B009
                )
                if _fuse_gate_up:
                    try:
                        install_fused_gate_up(_switch)
                    except Exception as e:  # noqa: BLE001
                        logger.warning(
                            f"DSv4 MoE gate+up fusion failed on DSpark "
                            f"stage {idx}: {e}; keeping vanilla "
                            f"3-dispatch switch_mlp."
                        )
                mx.eval(cast(nn.Module, stage))
                mx.clear_cache()

            try:
                _stages_seq: list[object] = list(
                    cast("list[object]", getattr(_dspark, "stages", []) or [])
                )
                _n_stages = len(_stages_seq)
                for _si, _stage_o in enumerate(_stages_seq):
                    _shard_stage(_stage_o, _si)
                logger.info(
                    f"DSv4 DSpark draft head TP-sharded across "
                    f"{self.group.size()} ranks "
                    f"(EXO_DSV4_DSPARK_TP_SHARD=1, {_n_stages} stages)."
                )
            except Exception as e:  # noqa: BLE001
                # Sharding failed mid-loop — the head may now be partially
                # sharded, which would desync collectives at draft time.
                # Detach it here so the runtime falls back to the MTP-1
                # draft path (or to no speculation, depending on flags).
                # Mirrors the utils_mlx.py load-time rank-consistency guard.
                logger.warning(
                    f"DSv4 DSpark TP sharding failed ({e}); detaching "
                    f"DSpark head — falling back to MTP-1 draft path."
                )
                try:
                    _set_taps: Callable[[list[int]], None] = cast(
                        "Callable[[list[int]], None]",
                        importlib.import_module(
                            "mlx_lm.models.deepseek_v4"
                        ).set_dspark_taps,
                    )
                    _inner_mod: nn.Module = cast(nn.Module, model.model)
                    if hasattr(_inner_mod, "dspark"):
                        delattr(_inner_mod, "dspark")
                    _set_taps([])
                except Exception as _e:  # noqa: BLE001
                    logger.warning(
                        f"DSpark detach cleanup itself failed ({_e}); "
                        f"draft state may be inconsistent — expect "
                        f"first-cycle desync."
                    )

        return model
