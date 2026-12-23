# pyright: reportAny=false
"""Models split over two ranks compute what one device does, whatever their layout in mlx-lm.

mlx-lm keeps the text transformer of its multimodal models at ``model.language_model`` and the
others' at ``model`` (exo.worker.engines.mlx.model_layout). exo cuts the layers of the module a
forward pass runs, so taking the wrong one leaves every rank with the whole model, or none of it.
The families with a sharding test of their own aren't repeated here.
"""

import json
import multiprocessing as mp
import os
import tempfile
from collections.abc import Callable, Generator
from typing import Any, Final, cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models import gemma4, kimi_k25, llama, qwen3_5, qwen3_moe, qwen3_vl

from exo.shared.models.model_cards import ModelCard, ModelId, ModelTask
from exo.shared.types.backends import Backend
from exo.shared.types.memory import Memory
from exo.shared.types.worker.shards import PipelineShardMetadata
from exo.worker.engines.mlx.auto_parallel import (
    pipeline_auto_parallel,
    tensor_auto_parallel,
)
from exo.worker.engines.mlx.model_layout import lm_head_owner, text_transformer
from exo.worker.engines.mlx.sharding.pipeline import get_inner_model

_N_LAYERS: Final = 4
_PROMPT: Final = [(7 * i + 3) % 128 for i in range(13)]
_DECODE_STEPS: Final = 3

_TEXT: Final[dict[str, Any]] = {
    "hidden_size": 64,
    "num_hidden_layers": _N_LAYERS,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "rms_norm_eps": 1e-6,
    "vocab_size": 128,
    "max_position_embeddings": 1000,
}
_EXPERTS: Final[dict[str, Any]] = {
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 64,
}


def _llama() -> nn.Module:
    return llama.Model(llama.ModelArgs.from_dict({"model_type": "llama", **_TEXT}))


def _qwen3_moe() -> nn.Module:
    return qwen3_moe.Model(
        qwen3_moe.ModelArgs.from_dict(
            {
                "model_type": "qwen3_moe",
                **_TEXT,
                **_EXPERTS,
                "decoder_sparse_step": 1,
                "norm_topk_prob": True,
                "mlp_only_layers": [],
                "rope_theta": 10000.0,
                "tie_word_embeddings": False,
            }
        )
    )


def _qwen3_5(experts: bool) -> nn.Module:
    """Gated DeltaNet layers, and a full-attention one every second layer"""
    text = {
        **_TEXT,
        "linear_num_value_heads": 4,
        "linear_num_key_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 2,
    }
    if experts:
        text |= {**_EXPERTS, "shared_expert_intermediate_size": 64}
    return qwen3_5.Model(
        qwen3_5.ModelArgs.from_dict(
            {
                "model_type": "qwen3_5_moe" if experts else "qwen3_5",
                "text_config": text,
            }
        )
    )


def _qwen3_5_dense() -> nn.Module:
    return _qwen3_5(experts=False)


def _qwen3_5_moe() -> nn.Module:
    return _qwen3_5(experts=True)


def _qwen3_vl() -> nn.Module:
    return qwen3_vl.Model(
        qwen3_vl.ModelArgs.from_dict(
            {
                "model_type": "qwen3_vl",
                "text_config": {
                    "model_type": "qwen3_vl_text",
                    **_TEXT,
                    "rope_theta": 10000.0,
                },
            }
        )
    )


def _gemma4() -> nn.Module:
    return gemma4.Model(
        gemma4.ModelArgs.from_dict(
            {
                "model_type": "gemma4",
                "vocab_size": _TEXT["vocab_size"],
                "text_config": {
                    "model_type": "gemma4_text",
                    **_TEXT,
                    "num_global_key_value_heads": 2,
                    "global_head_dim": 16,
                    "sliding_window": 8,
                    "layer_types": ["sliding_attention", "full_attention"] * 2,
                    "hidden_size_per_layer_input": 0,
                    "vocab_size_per_layer_input": 128,
                    "num_kv_shared_layers": 0,
                    "tie_word_embeddings": True,
                },
            }
        )
    )


def _kimi_k25() -> nn.Module:
    return kimi_k25.Model(
        kimi_k25.ModelArgs.from_dict(
            {
                "model_type": "kimi_k25",
                "text_config": {
                    "model_type": "deepseek_v3",
                    **_TEXT,
                    "num_key_value_heads": 4,
                    "moe_intermediate_size": 64,
                    "n_shared_experts": 1,
                    "n_routed_experts": 4,
                    "num_experts_per_tok": 2,
                    "n_group": 1,
                    "topk_group": 1,
                    "topk_method": "noaux_tc",
                    "routed_scaling_factor": 1.0,
                    "first_k_dense_replace": 1,
                    "moe_layer_freq": 1,
                    "norm_topk_prob": True,
                    "scoring_func": "sigmoid",
                    "kv_lora_rank": 16,
                    "q_lora_rank": 32,
                    "qk_rope_head_dim": 8,
                    "qk_nope_head_dim": 8,
                    "v_head_dim": 16,
                    "rope_theta": 10000.0,
                    "attention_bias": False,
                },
            }
        )
    )


_MODELS: Final[dict[str, Callable[[], nn.Module]]] = {
    "llama": _llama,
    "qwen3_moe": _qwen3_moe,
    "qwen3_5": _qwen3_5_dense,
    "qwen3_5_moe": _qwen3_5_moe,
    "qwen3_vl": _qwen3_vl,
    "gemma4": _gemma4,
    "kimi_k25": _kimi_k25,
}
# (model, None: tensor split, or the first layer of the second stage)
_CASES: Final[list[tuple[str, int | None]]] = [
    *((name, None) for name in _MODELS),
    ("llama", 2),
    ("qwen3_moe", 2),
    ("qwen3_5", 2),
    # A first stage without a full-attention layer
    ("qwen3_5", 1),
    ("qwen3_5_moe", 2),
    ("qwen3_vl", 2),
    ("kimi_k25", 2),
]
_IDS: Final = [
    f"{name}-{'tensor' if split is None else f'pipeline-{split}'}"
    for name, split in _CASES
]


def _model(name: str) -> nn.Module:
    mx.random.seed(0)
    model = _MODELS[name]()
    mx.eval(model.parameters())
    return model


def _generate(model: nn.Module) -> np.ndarray:
    """Logits of the last prompt position and of each greedy decode step."""
    cache = (
        cast(Any, model).make_cache()
        if hasattr(model, "make_cache")
        else _default_cache(model)
    )
    logits = model(mx.array([_PROMPT]), cache=cache)[:, -1, :]
    steps = [logits]
    for _ in range(_DECODE_STEPS):
        logits = model(mx.argmax(logits, axis=-1, keepdims=True), cache=cache)[:, -1, :]
        steps.append(logits)
    return np.array(mx.concatenate(steps).astype(mx.float32))


def _default_cache(model: nn.Module) -> list[Any]:
    from mlx_lm.models.cache import make_prompt_cache

    return make_prompt_cache(model)


def _shard(rank: int, split: int) -> PipelineShardMetadata:
    return PipelineShardMetadata(
        model_card=ModelCard(
            model_id=ModelId("test/tiny"),
            storage_size=Memory.from_mb(1),
            n_layers=_N_LAYERS,
            hidden_size=_TEXT["hidden_size"],
            supports_tensor=True,
            tasks=[ModelTask.TextGeneration],
            backends=[Backend.MlxMetal],
        ),
        device_rank=rank,
        world_size=2,
        start_layer=0 if rank == 0 else split,
        end_layer=split if rank == 0 else _N_LAYERS,
        n_layers=_N_LAYERS,
    )


def _loaded(loader: Generator[Any, None, nn.Module]) -> nn.Module:
    while True:
        try:
            next(loader)
        except StopIteration as stop:
            return cast(nn.Module, stop.value)


def _run_rank(rank: int, hostfile: str, results: Any) -> None:
    os.environ["MLX_HOSTFILE"] = hostfile
    os.environ["MLX_RANK"] = str(rank)
    group = mx.distributed.init(backend="ring", strict=True)
    for case in _CASES:
        name, split = case
        try:
            model = _model(name)
            if split is None:
                model = _loaded(tensor_auto_parallel(model, group))
            else:
                model = _loaded(
                    pipeline_auto_parallel(model, group, _shard(rank, split))
                )
            results.put((case, rank, _generate(model)))
        except Exception as error:
            results.put((case, rank, repr(error)))
            # The other rank may be waiting for this one: nothing after this can be trusted
            return


@pytest.fixture(scope="module")
def split_logits() -> dict[tuple[tuple[str, int | None], int], np.ndarray | str]:
    """Every case's logits on both ranks (or a rank's error), from one pair of processes"""
    context = mp.get_context("spawn")
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump([f"127.0.0.1:{29900 + rank}" for rank in range(2)], f)
    results: Any = context.Queue()
    processes = [
        context.Process(target=_run_rank, args=(rank, f.name, results))
        for rank in range(2)
    ]
    found: dict[tuple[tuple[str, int | None], int], np.ndarray | str] = {}
    try:
        for process in processes:
            process.start()
        while len(found) < 2 * len(_CASES):
            case, rank, logits = results.get(timeout=60)
            found[(case, rank)] = logits
            if isinstance(logits, str):
                break
    finally:
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
        os.unlink(f.name)
    return found


@pytest.mark.parametrize("case", _CASES, ids=_IDS)
def test_a_split_model_matches_a_single_device(
    case: tuple[str, int | None],
    split_logits: dict[tuple[tuple[str, int | None], int], np.ndarray | str],
) -> None:
    whole = _generate(_model(case[0]))
    for rank in range(2):
        split = split_logits.get((case, rank))
        assert isinstance(split, np.ndarray), f"rank {rank}: {split}"
        np.testing.assert_allclose(split, whole, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("name", _MODELS)
def test_the_transformer_a_forward_pass_runs_is_found(name: str) -> None:
    model = _model(name)
    inner = cast(Any, text_transformer(model))
    assert inner is get_inner_model(model)
    # Its own list, not a property that makes a new one: exo replaces the layers in it
    assert isinstance(inner["layers"], list) and len(inner["layers"]) == _N_LAYERS
    assert hasattr(inner, "embed_tokens") and hasattr(inner, "norm")

    tokens = mx.array([_PROMPT])
    hidden = inner(tokens)
    head = lm_head_owner(model)
    logits = (
        head.lm_head(hidden)
        if hasattr(head, "lm_head")
        else inner.embed_tokens.as_linear(hidden)
    )
    if name != "gemma4":  # caps its logits after the head
        assert mx.allclose(logits, model(tokens), atol=1e-5)
