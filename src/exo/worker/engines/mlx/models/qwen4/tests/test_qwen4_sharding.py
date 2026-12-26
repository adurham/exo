# pyright: reportAny=false, reportUnknownVariableType=false, reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false, reportArgumentType=false
"""Qwen4 split over two ranks on one machine (ring backend) with exo's tensor parallelism: the
answers are one device's to the last bit, and what each rank holds is what the memory plan of the
split home model is made with (homelab's role studio_llm).

On 2026-12-25 the split that adds up parts of products across the ranks (mlx-lm's Model.shard)
gave other answers than one device to 8 of 10 prompts on the real pair, with log-probabilities up
to 0.69 apart. With float32 weights nothing of that shows; with the real checkpoint's types and
the GPU's rounding it does (test_parts_of_products_added_up_give_other_answers)."""

import json
import multiprocessing as mp
import os
import socket
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Any, Literal, final

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.qwen4_moe import Model, ModelArgs

from exo.worker.engines.mlx import utils_mlx
from exo.worker.engines.mlx.models.qwen4.sharding import (
    OfAllRanks,
    Qwen4MoeShardingStrategy,
)

VOCAB = 96
# Two chunks of prompt, then token by token; past the first chunk the sparse attention's index
# has more blocks than its budget lets it read
SPLITS = (150, 210)
LENGTH = 224

Weights = Literal["float32", "checkpoint"]
Plan = Literal["exo", "sums"]


def _as_the_checkpoint(path: str, module: nn.Module) -> bool | dict[str, Any]:
    """How the tensors of mlx-community/Huihui-Qwen4-35B-A3B-abliterated-oQ8e-mtp are quantized,
    by its config.json and the headers of its files: 8 bits in groups of 64, but for these. The
    router isn't quantized, and all that isn't is bfloat16, like the scales and biases."""
    if not hasattr(module, "to_quantized") or path.endswith("mlp.gate"):
        return False
    groups = {
        ".ngram_embedding.shards.": 32,
        ".shared_expert.": 128,
        ".linear_attn.out_proj": 128,
        ".linear_attn.in_proj_z": 128,
        ".linear_attn.in_proj_a": 128,
        ".linear_attn.in_proj_b": 128,
        # In 9 layers of 30
        ".layers.0.linear_attn.in_proj_qkv": 128,
        "lm_head": 128,
    }
    size = next((size for part, size in groups.items() if part in path), 64)
    return {"group_size": size, "bits": 8, "mode": "affine"}


def _model(weights: Weights, *, vocab: int = VOCAB, layers: int = 4) -> Model:
    """The same random weights on every call and every rank"""
    mx.random.seed(11)
    model = Model(
        ModelArgs(
            model_type="qwen4_moe",
            hidden_size=128,
            num_hidden_layers=layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=64,
            linear_value_head_dim=64,
            num_experts=8,
            num_experts_per_tok=2,
            shared_expert_intermediate_size=256,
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
            # With these sizes, 40 layers make as much of a rounding as the real model's do
            (name, mx.random.normal(value.shape) * (0.3 if "lm_head" in name else 0.05))
            if mx.issubdtype(value.dtype, mx.floating) and value.ndim > 1
            else (name, value)
            for name, value in params
        ]
    )
    if weights == "checkpoint":
        nn.quantize(model, class_predicate=_as_the_checkpoint)
        model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    return model


def _round_as_the_gpu() -> None:
    """mlx's kernels for the CPU add up in the type of the numbers they get. Those for the GPU
    add up in float32, and round each result once. (In a process of its own: it stays.)"""

    def in_float32(operation: Callable[..., mx.array]) -> Callable[..., mx.array]:
        def wide(value: object) -> object:
            if isinstance(value, mx.array) and value.dtype == mx.bfloat16:
                return value.astype(mx.float32)
            return value

        @wraps(operation)
        def rounded_once(*args: Any, **kwargs: Any) -> mx.array:
            halves = [it for it in args if isinstance(it, mx.array)]
            result = operation(
                *map(wide, args), **{name: wide(it) for name, it in kwargs.items()}
            )
            return result.astype(halves[0].dtype)

        return rounded_once

    for where, name in (
        (mx, "quantized_matmul"),
        (mx, "gather_qmm"),
        (mx, "addmm"),
        (mx, "matmul"),
        (mx.fast, "scaled_dot_product_attention"),
    ):
        setattr(where, name, in_float32(getattr(where, name)))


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
    parts = ("table", "up", "down", "rest", "kv", "index", "state")
    held: dict[str, int] = dict.fromkeys(parts, 0)
    params: list[tuple[str, mx.array]] = tree_flatten(model.parameters())
    for name, value in params:
        part = (
            "table"
            if ".ngram_embedding." in name
            else "rest"
            if ".switch_mlp." not in name
            else "down"
            if ".down_proj." in name
            else "up"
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


def _rank(
    rank: int | None,
    hostfile: str,
    weights: Weights,
    plan: Plan,
    layers: int,
    results: Any,
) -> None:
    """One of the ranks, or one device with all of the model (None)"""
    try:
        _round_as_the_gpu()
        model, reported = _model(weights, layers=layers), 0
        if rank is not None:
            os.environ["MLX_HOSTFILE"] = hostfile
            os.environ["MLX_RANK"] = str(rank)
            group = mx.distributed.init(backend="ring", strict=True)
            # The ring has no control channel of its own, as JACCL has
            utils_mlx._COORD_GROUP_CACHE[id(group)] = group  # pyright: ignore[reportPrivateUsage]
            if plan == "exo":
                model, reported = _loaded(model, group)
            else:
                model.shard(group)
        cache = model.make_cache()
        logits = np.array(_logits(model, cache).astype(mx.float32))
        results.put((rank, None, (logits, reported, _held(model, cache))))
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


Outcome = tuple[Any, int, dict[str, int]]


def _alone_and_split(
    tmp_path: Path, weights: Weights, plan: Plan, layers: int = 4
) -> tuple[Outcome, Outcome, Outcome]:
    """What one device computes, and each of two ranks"""
    hostfile = tmp_path / "hosts.json"
    hostfile.write_text(json.dumps([f"127.0.0.1:{port}" for port in _free_ports(2)]))
    context = mp.get_context("spawn")
    results: Any = context.Queue()
    processes = [
        context.Process(
            target=_rank, args=(rank, str(hostfile), weights, plan, layers, results)
        )
        for rank in (None, 0, 1)
    ]
    for it in processes:
        it.start()
    outcomes: dict[int | None, Outcome] = {}
    try:
        for _ in processes:
            rank, error, outcome = results.get(timeout=180)
            assert error is None, f"rank {rank}: {error}"
            outcomes[rank] = outcome
    finally:
        for it in processes:
            it.join(timeout=20)
            it.kill()
    # The ranks compute the same numbers to the last bit, or they would choose different tokens
    np.testing.assert_array_equal(outcomes[0][0], outcomes[1][0])
    return outcomes[None], outcomes[0], outcomes[1]


@pytest.mark.parametrize("weights", ["float32", "checkpoint"])
def test_two_ranks_answer_as_one_device_and_hold_what_the_plan_says(
    tmp_path: Path, weights: Weights
) -> None:
    (expected, _, whole), *ranks = _alone_and_split(tmp_path, weights, "exo")
    # Of nothing at all, half is nothing, too
    assert all(whole.values()), whole
    for logits, reported, held in ranks:
        np.testing.assert_array_equal(logits, expected)
        assert reported == 4  # the watchdog of a load hears of each layer
        # Half of what two of the experts' three projections are. All else is on every rank, a
        # conversation's keys and values, too
        assert held.pop("up") * 2 == whole["up"]
        assert held == {part: size for part, size in whole.items() if part != "up"}


def _log_probabilities(logits: Any) -> Any:
    wide = logits.astype(np.float64)
    wide -= wide.max(axis=-1, keepdims=True)
    return wide - np.log(np.exp(wide).sum(axis=-1, keepdims=True))


def test_parts_of_products_added_up_give_other_answers(tmp_path: Path) -> None:
    """Why exo has a plan of its own: with mlx-lm's, as many layers as the real model has and the
    checkpoint's types, two ranks are as far from one device as the real pair was on 2026-12-25
    (0.69 apart, and other words where one device was up to 1.5 surer of its own). With exo's
    nothing is left of that."""
    apart: dict[Plan, float] = {}
    surer: dict[Plan, float] = {}
    for plan in ("sums", "exo"):
        alone, split, _ = _alone_and_split(tmp_path, "checkpoint", plan, layers=40)
        assert np.array_equal(alone[0], split[0]) == (plan == "exo")
        one, two = _log_probabilities(alone[0][0]), _log_probabilities(split[0][0])
        rows, first, second = np.arange(len(one)), one.argmax(-1), two.argmax(-1)
        # Of one device's word, and how much likelier it was to it than the one the ranks take
        apart[plan] = float(np.abs(one[rows, first] - two[rows, first]).max())
        surer[plan] = float((one[rows, first] - one[rows, second]).max())
    print(f"log-probabilities apart: {apart}; surer of its own word: {surer}")
    # A split goes live with less than 0.25 of either
    assert apart["sums"] > 0.5 and surer["sums"] > 0.5
    assert apart["exo"] == surer["exo"] == 0


@final
class _OneOf:
    """A rank of a group of two, for what doesn't need the other one"""

    def __init__(self, rank: int) -> None:
        self._rank = rank

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return 2


def _strategy(rank: int, *, agrees: bool = True) -> Qwen4MoeShardingStrategy:
    """One rank's, without the other one, which says that it has the same numbers, or not"""

    class Alone(Qwen4MoeShardingStrategy):
        def _agrees(self, results: list[list[mx.array]]) -> bool:
            return agrees and bool(results)

    unused: Any = None
    group: Any = _OneOf(rank)
    return Alone(group, unused, unused, unused, unused)


def test_two_macs_that_compute_different_numbers_share_no_model() -> None:
    with pytest.raises(RuntimeError, match="they can't share a model"):
        for _ in _strategy(0, agrees=False).shard_model(_model("checkpoint")):
            pass


def test_what_the_ranks_exchange_arrives_bit_by_bit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A -0 plus the other rank's 0 would be a 0, and a NaN another one"""
    odd = mx.array([0x8000, 0x0000, 0x7FC1, 0xFF80, 0x0001, 0x8001, 0x3F80, 0xBF81])
    whole = mx.tile(odd.astype(mx.uint16), (3, 1, 2)).view(mx.bfloat16)
    said: list[mx.array] = []

    def says(x: mx.array, *, group: object) -> mx.array:
        said.append(x)
        return x

    monkeypatch.setattr(mx.distributed, "all_sum", says)
    for rank, part in enumerate(mx.split(whole, 2, axis=-1)):
        group: Any = _OneOf(rank)
        OfAllRanks(nn.Identity(), group)(part)
    both = (said[0] + said[1]).view(mx.bfloat16)
    assert both.shape == whole.shape
    assert mx.array_equal(both.view(mx.uint16), whole.view(mx.uint16))


@pytest.mark.parametrize("rank", [0, 1])
def test_each_rank_has_its_rows_of_every_expert(rank: int) -> None:
    whole = _model("checkpoint").layers[0].mlp.switch_mlp
    model = _model("checkpoint")
    for _ in _strategy(rank).shard_model(model):
        pass
    for layer in model.layers:
        experts = layer.mlp.switch_mlp
        for name in ("gate_proj", "up_proj"):
            for of in ("weight", "scales", "biases"):
                # Experts, rows, columns: an axis of 8, one of 128
                mine, everything = experts[name][of], whole[name][of]
                assert mine.shape == (8, 64, everything.shape[-1])
                if layer is model.layers[0]:
                    rows = everything[:, 64 * rank : 64 * (rank + 1)]
                    assert mx.array_equal(mine, rows)
        down: Any = experts.down_proj
        assert down.projection.weight.shape == whole.down_proj.weight.shape


def test_an_mlx_that_computes_rows_otherwise_in_parts_is_noticed_as_it_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plain = mx.gather_qmm

    def by_number_of_rows(x: mx.array, weight: mx.array, *more: Any, **how: Any):
        result = plain(x, weight, *more, **how)
        if weight.shape[1] == 64 and result.size > 64 * 8 * 2 * 100:
            # Only for a long part of a prompt, and in one number's last bit
            words = result.view(mx.uint16).reshape(-1)
            words = mx.concatenate([words[:-1], mx.bitwise_xor(words[-1:], 1)])
            result = words.astype(mx.uint16).view(mx.bfloat16).reshape(result.shape)
        return result

    monkeypatch.setattr(mx, "gather_qmm", by_number_of_rows)
    with pytest.raises(RuntimeError, match="would answer differently"):
        for _ in _strategy(0).shard_model(_model("checkpoint")):
            pass


def test_rows_that_cant_be_halved_are_refused() -> None:
    model = _model("float32")
    for up in ("gate_proj", "up_proj"):
        projection = model.layers[0].mlp.switch_mlp[up]
        projection.weight = projection.weight[:, :-1]
    with pytest.raises(ValueError, match="127 rows can't be split evenly"):
        for _ in _strategy(0).shard_model(model):
            pass


def test_reading_a_prompt_computes_no_logits() -> None:
    """Nobody reads those of a prompt, and they are large: 2 GB for a chunk of 4,096 tokens of the
    real model"""
    words, chunk = 100_000, 256
    model, _ = _loaded(_model("float32", vocab=words), mx.distributed.init())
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
