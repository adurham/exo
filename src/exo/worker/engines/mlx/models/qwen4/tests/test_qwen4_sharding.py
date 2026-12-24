# pyright: reportAny=false, reportUnknownVariableType=false, reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false, reportArgumentType=false
"""Qwen4 split over two ranks on one machine (ring backend) with exo's tensor parallelism: the
answers are one device's, and what each rank holds is what the memory plan of the split home
model is made with (see docs in exo.shared.residency_config)."""

import json
import multiprocessing as mp
import os
import socket
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.qwen4_moe import Model, ModelArgs

VOCAB = 96
# Two chunks of prompt, then token by token; past the first chunk the sparse attention's index
# has more blocks than its budget lets it read
SPLITS = (150, 210)
LENGTH = 224


def _model(*, quantized: bool, vocab: int = VOCAB) -> Model:
    """The same random weights on every call and every rank. Quantized as the real checkpoint is:
    8 bits, and the n-gram table in groups of 32."""
    mx.random.seed(11)
    model = Model(
        ModelArgs(
            model_type="qwen4_moe",
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=64,
            linear_value_head_dim=64,
            num_experts=8,
            num_experts_per_tok=2,
            shared_expert_intermediate_size=128,
            moe_intermediate_size=128,
            vocab_size=vocab,
            hc_lowrank=64,
            full_attention_interval=2,
            ple_layer_ids=[1],
            ple_embed_dim=128,
            heads_per_ngram=2,
            ngram_vocab_size_base=2048,
            make_ngram_vocab_size_divisible_by=16,
            split_ngram_parts=4,
            indexer_n_heads=4,
            indexer_head_dim=64,
            indexer_budget=64,
            indexer_compress_ratio=4,
            eos_token_id=0,
            rope_parameters={
                "type": "default",
                "mrope_section": [3, 3, 2],
                "rope_theta": 10000,
                "partial_rotary_factor": 0.25,
            },
        )
    )
    params: list[tuple[str, mx.array]] = tree_flatten(model.parameters())
    model.load_weights(
        [
            (name, mx.random.normal(value.shape) * 0.1)
            if mx.issubdtype(value.dtype, mx.floating) and value.ndim > 1
            else (name, value)
            for name, value in params
        ]
    )
    if quantized:
        predicate = model.quant_predicate

        def how(path: str, module: nn.Module) -> bool | dict[str, Any]:
            return hasattr(module, "to_quantized") and predicate(path, module)

        nn.quantize(model, group_size=64, bits=8, class_predicate=how)
    mx.eval(model.parameters())
    return model


def _logits(model: Model, cache: list[Any]) -> mx.array:
    prompt = mx.array(np.random.default_rng(5).integers(1, VOCAB, size=(1, LENGTH)))
    pieces: list[mx.array] = []
    start = 0
    for end in (*SPLITS, *range(SPLITS[-1] + 1, LENGTH + 1)):
        pieces.append(model(prompt[:, start:end], cache=cache))
        start = end
        mx.eval(pieces[-1], [entry.state for entry in cache])
    return mx.concatenate(pieces, axis=1)


def _held(model: Model, cache: list[Any]) -> dict[str, int]:
    """Bytes of the parts of the model, and of its state after a prompt"""
    held = dict.fromkeys(("table", "experts", "rest", "kv", "index", "state"), 0)
    params: list[tuple[str, mx.array]] = tree_flatten(model.parameters())
    for name, value in params:
        part = (
            "table"
            if ".ngram_embedding." in name
            else "experts"
            if ".switch_mlp." in name
            else "rest"
        )
        held[part] += value.nbytes
    for entry in cache:
        if not hasattr(entry, "index_keys"):
            held["state"] += entry.nbytes
            continue
        # As many rows as there are tokens; the buffers have room for more
        tokens = entry.offset
        held["kv"] += sum(
            array.nbytes // array.shape[2] * tokens
            for array in (entry.keys, entry.values)
        )
        held["index"] += entry.index_keys.nbytes // entry.index_keys.shape[1] * tokens
    return held


def _loaded(model: Model, group: mx.distributed.Group) -> tuple[Model, int]:
    """As exo loads it: its registry knows the model, and takes progress from the generator.
    And how often it reported some"""
    from exo.worker.engines.mlx.auto_parallel import tensor_auto_parallel

    loading = tensor_auto_parallel(model, group)
    layers = 0
    while True:
        try:
            next(loading)
            layers += 1
        except StopIteration as stop:
            return stop.value, layers


def _rank(rank: int, hostfile: str, quantized: bool, results: Any) -> None:
    os.environ["MLX_HOSTFILE"] = hostfile
    os.environ["MLX_RANK"] = str(rank)
    try:
        group = mx.distributed.init(backend="ring", strict=True)
        model, layers = _loaded(_model(quantized=quantized), group)
        cache = model.make_cache()
        logits = np.array(_logits(model, cache).astype(mx.float32))
        results.put((rank, None, (logits, layers, _held(model, cache))))
    except BaseException as error:
        results.put((rank, repr(error), None))
        raise


def _free_ports(count: int) -> list[int]:
    sockets = [socket.socket() for _ in range(count)]
    for it in sockets:
        it.bind(("127.0.0.1", 0))
    ports = [it.getsockname()[1] for it in sockets]
    for it in sockets:
        it.close()
    return ports


@pytest.mark.parametrize("quantized", [False, True])
def test_two_ranks_answer_as_one_device_and_hold_what_the_plan_says(
    tmp_path: Path, quantized: bool
) -> None:
    alone = _model(quantized=quantized)
    cache: list[Any] = alone.make_cache()
    expected = np.array(_logits(alone, cache).astype(mx.float32))
    whole = _held(alone, cache)
    # Of nothing at all, half is nothing, too
    assert all(whole.values()), whole

    hostfile = tmp_path / "hosts.json"
    hostfile.write_text(json.dumps([f"127.0.0.1:{port}" for port in _free_ports(2)]))
    context = mp.get_context("spawn")
    results: Any = context.Queue()
    ranks = [
        context.Process(target=_rank, args=(rank, str(hostfile), quantized, results))
        for rank in range(2)
    ]
    for it in ranks:
        it.start()
    outcomes: dict[int, tuple[Any, int, dict[str, int]]] = {}
    try:
        for _ in ranks:
            rank, error, outcome = results.get(timeout=180)
            assert error is None, f"rank {rank}: {error}"
            outcomes[rank] = outcome
    finally:
        for it in ranks:
            it.join(timeout=20)
            it.kill()

    # Both compute the same numbers to the last bit, or they would choose different tokens
    np.testing.assert_array_equal(outcomes[0][0], outcomes[1][0])
    np.testing.assert_allclose(outcomes[0][0], expected, rtol=2e-3, atol=2e-3)
    for _, layers, held in outcomes.values():
        assert layers == len(alone.layers)  # the watchdog of a load hears of each
        # Half of the experts and of the conversations' keys and values
        assert held["experts"] * 2 == whole["experts"]
        assert held["kv"] * 2 == whole["kv"]
        # The n-gram table and the sparse attention's index are on every rank
        assert held["table"] == whole["table"]
        assert held["index"] == whole["index"]
        # Of the state a conversation has whatever its length, all but the n-gram layer's window
        assert held["state"] < 0.6 * whole["state"]
        assert held["rest"] < whole["rest"]


def test_reading_a_prompt_computes_no_logits() -> None:
    """Nobody reads those of a prompt, and they are large: 2 GB for a chunk of 4,096 tokens of the
    real model, half of which each rank would send to the other one"""
    words, chunk = 100_000, 256
    model, _ = _loaded(_model(quantized=False, vocab=words), mx.distributed.init())
    cache: list[Any] = model.make_cache()
    prompt = mx.array(np.random.default_rng(5).integers(1, VOCAB, size=(1, 2 * chunk)))
    model(prompt[:, :chunk], cache=cache)
    mx.eval(prompt, [entry.state for entry in cache])

    before = mx.get_active_memory()
    mx.reset_peak_memory()
    logits = model(prompt[:, chunk:], cache=cache)
    mx.eval([entry.state for entry in cache])
    size = chunk * words * 4
    assert mx.get_peak_memory() - before < size / 2
    # It would show
    mx.eval(logits)
    assert mx.get_peak_memory() - before > size
