# pyright: reportAny=false, reportUnknownVariableType=false, reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false, reportArgumentType=false, reportPrivateUsage=false
"""Qwen4 split by layers over two ranks on one machine (a process each, ring backend): the logits and
the caches are one device's, whichever layers are on which side of the cut and however the engine
uses the caches.
(What exo's engine does with such a model, request by request, is in test_qwen4_two_ranks.py.)"""

import multiprocessing as mp
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.qwen4_moe import Model, ModelArgs

from exo.worker.engines.mlx.models.qwen4 import exchanges, pipeline
from exo.worker.engines.mlx.models.qwen4.tests import ranks as instance

VOCAB = 96
Numbers = dict[str, np.ndarray]


@dataclass(frozen=True)
class Shape:
    """A small Qwen4: how many layers, every which one has full attention, and which ones (from
    1) have an n-gram table"""

    layers: int
    interval: int
    tables: tuple[int, ...]


# Full attention in every fourth layer and the table in the second one, as in the real model
LIKE_THE_REAL_ONE = Shape(12, 4, (2,))
TABLES_ON_BOTH_SIDES = Shape(8, 4, (2, 6))
# (model, the first layer of the second rank)
CUTS = [
    (LIKE_THE_REAL_ONE, 4),
    (LIKE_THE_REAL_ONE, 6),
    (LIKE_THE_REAL_ONE, 8),
    (TABLES_ON_BOTH_SIDES, 4),
    # The first table on the second rank, too
    (Shape(8, 2, (3,)), 2),
]
IDS = [
    f"{it.layers}-every-{it.interval}-table-{'-'.join(map(str, it.tables))}-cut-{cut}"
    for it, cut in CUTS
]


def small_model(shape: Shape, *, quantized: bool) -> Model:
    """The same random weights on every call and every rank. Quantized as the real checkpoint is:
    8 bits, and the n-gram table in groups of 32."""
    mx.random.seed(11)
    model = Model(
        ModelArgs(
            model_type="qwen4_moe",
            hidden_size=128,
            num_hidden_layers=shape.layers,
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
            vocab_size=VOCAB,
            hc_lowrank=64,
            full_attention_interval=shape.interval,
            ple_layer_ids=list(shape.tables),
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
    params = cast(list[tuple[str, mx.array]], tree_flatten(model.parameters()))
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
    model.eval()
    mx.eval(model.parameters())
    return model


def tokens(count: int, seed: int) -> list[int]:
    return np.random.default_rng(seed).integers(1, VOCAB, size=count).tolist()


class Reader:
    """Uses a model and its caches as exo's engine and mlx-lm's batches do, and keeps the logits,
    and what is in the caches. `first_layer`: of the model's layers, that of the first cache."""

    def __init__(self, model: Model, first_layer: int = 0) -> None:
        self.model = model
        self.first_layer = first_layer
        self.logits: Numbers = {}
        self.cached: Numbers = {}

    def read(self, cache: list[Any], rows: Sequence[Sequence[int]]) -> None:
        """A chunk of prompt: what the engine evaluates are the caches, never its logits"""
        self.model(mx.array(rows), cache=cache)
        mx.eval([entry.state for entry in cache])

    def write(self, name: str, cache: list[Any], rows: Sequence[Sequence[int]]) -> None:
        logits = self.model(mx.array(rows), cache=cache)
        mx.eval(logits, [entry.state for entry in cache])
        self.logits[name] = np.array(logits.astype(mx.float32))

    def look_at(self, name: str, cache: list[Any]) -> None:
        for index, entry in enumerate(cache, self.first_layer):
            # Arrays, numbers of rows, and nothing (None) where a layer has none
            state = cast(list[tuple[str, Any]], tree_flatten(entry.state))
            for part, it in state:
                self.cached[f"{name}, layer {index}, {part}"] = np.array(
                    it.astype(mx.float32) if isinstance(it, mx.array) else it or 0
                )


def chunks_and_steps(it: Reader) -> None:
    """A prompt in chunks, then token by token. Past the first chunk the sparse attention's index
    has more blocks than its budget lets it read."""
    prompt, cache = tokens(320, 5), it.model.make_cache()
    it.read(cache, [prompt[:150]])
    it.read(cache, [prompt[150:300]])
    it.look_at("two chunks", cache)
    for at in range(300, 320):
        it.write(f"token {at}", cache, [prompt[at : at + 1]])
    it.look_at("all", cache)


def a_batch_of_different_lengths(it: Reader) -> None:
    """Prompts of one batch are padded and read row by row, one of them has nothing in the last
    chunk; then the rows are written together, one leaves, and another one joins."""
    from mlx_lm.generate import (
        _extend_cache,  # pyright: ignore[reportAttributeAccessIssue]
        _merge_caches,
    )

    prompts = [tokens(260, 1), tokens(90, 2), tokens(171, 3)]
    lengths = [len(prompt) for prompt in prompts]
    longest = max(lengths)
    padded = [prompt + [0] * (longest - len(prompt)) for prompt in prompts]
    batch = _merge_caches([it.model.make_cache() for _ in prompts])
    for entry in batch:
        entry.prepare(
            lengths=lengths, right_padding=[longest - length for length in lengths]
        )
    for start in (0, 130):
        it.read(batch, [row[start : start + 130] for row in padded])
    for entry in batch:
        entry.finalize()
    mx.eval([entry.state for entry in batch])
    it.look_at("read", batch)
    for step in range(4):
        it.write(f"three {step}", batch, [[7 + step], [40 + step], [81 - step]])
    for entry in batch:
        entry.filter([0, 2])
    it.write("two", batch, [[5], [6]])
    late = it.model.make_cache()
    it.read(late, [tokens(33, 4)])
    batch = _extend_cache(batch, _merge_caches([late]))
    for step in range(3):
        it.write(f"with the late one {step}", batch, [[9], [10 + step], [11]])
    it.look_at("written", batch)


def back_to_a_snapshot(it: Reader) -> None:
    """The next turn of a chat starts from what is cached of the last one: from a snapshot, which
    is before the end of what has been read since. The prompt's last token is read twice."""
    from exo.worker.engines.mlx.cache import copy_snapshot_entry, snapshot_ssm_states

    def restored(states: Sequence[Any]) -> list[Any]:
        return [copy_snapshot_entry(state) for state in states]

    prompt, cache = tokens(280, 8), it.model.make_cache()
    it.read(cache, [prompt[:200]])
    early = snapshot_ssm_states(cache, 200)
    it.read(cache, [prompt[200:279]])
    late = snapshot_ssm_states(cache, 279)
    it.read(cache, [prompt[279:]])
    again = restored(late.states)
    it.write("the last token again", again, [prompt[279:]])
    other = restored(early.states)
    it.read(other, [tokens(60, 9)])
    it.write("another way from there", other, [[12]])
    # The first one goes on, too, on buffers that the others share with it
    it.write("on from the end", again, [[13]])
    it.write("and once more", restored(late.states), [[14]])


SCENARIOS: list[Callable[[Reader], None]] = [
    chunks_and_steps,
    a_batch_of_different_lengths,
    back_to_a_snapshot,
]


@dataclass
class Outcome:
    logits: Numbers
    cached: Numbers
    reports: int
    # Bytes of the n-gram tables, and of everything else
    table: int
    rest: int


def _unknown(_: object) -> None:
    """The registry of a build that has no split of Qwen4's own"""


def _bytes(model: Model) -> tuple[int, int]:
    params = cast(list[tuple[str, mx.array]], tree_flatten(model.parameters()))
    table = sum(it.nbytes for name, it in params if ".ngram_embedding." in name)
    return table, sum(it.nbytes for _, it in params) - table


def _rank(rank: int, ring: tuple[str, int], how: dict[str, Any], results: Any) -> None:
    try:
        from exo.worker.engines.mlx import auto_parallel

        group = instance.start_rank(rank, *ring)
        exchanges.AT_ONCE = how["at_once"]
        if how["generic"]:
            auto_parallel.architecture_for_model = _unknown
        model = small_model(how["shape"], quantized=how["quantized"])
        model, reports = instance.split(model, group, how["cut"])
        reader = Reader(model, first_layer=rank * how["cut"])
        for scenario in how["scenarios"]:
            scenario(reader)
        outcome = Outcome(reader.logits, reader.cached, reports, *_bytes(model))
        results.put((rank, None, outcome))
    except BaseException as error:
        results.put((rank, repr(error), None))
        raise


@contextmanager
def _ranks(tmp_path: Path, how: dict[str, Any]) -> Iterator[Any]:
    context = mp.get_context("spawn")
    results: Any = context.Queue()
    ring = instance.write_hostfile(tmp_path)
    ranks = [
        context.Process(target=_rank, args=(rank, ring, how, results))
        for rank in range(2)
    ]
    for it in ranks:
        it.start()
    try:
        yield results
    finally:
        for it in ranks:
            it.join(timeout=5)
            it.kill()


def split(
    tmp_path: Path,
    shape: Shape,
    cut: int,
    *,
    quantized: bool = False,
    generic: bool = False,
    at_once: int = exchanges.AT_ONCE,
    scenarios: Sequence[Callable[[Reader], None]] = SCENARIOS,
    within: float = 180.0,
) -> list[Outcome]:
    how = {
        "shape": shape,
        "cut": cut,
        "quantized": quantized,
        "generic": generic,
        "at_once": at_once,
        "scenarios": list(scenarios),
    }
    outcomes: dict[int, Outcome] = {}
    with _ranks(tmp_path, how) as results:
        for _ in range(2):
            rank, error, outcome = results.get(timeout=within)
            assert error is None, f"rank {rank}: {error}"
            outcomes[rank] = outcome
    return [outcomes[0], outcomes[1]]


def alone(shape: Shape, *, quantized: bool = False) -> Reader:
    reader = Reader(small_model(shape, quantized=quantized))
    for scenario in SCENARIOS:
        scenario(reader)
    return reader


@pytest.mark.parametrize("quantized", [False, True], ids=["float", "8-bit"])
@pytest.mark.parametrize(("shape", "cut"), CUTS, ids=IDS)
def test_two_ranks_answer_as_one_device(
    tmp_path: Path, shape: Shape, cut: int, quantized: bool
) -> None:
    expected = alone(shape, quantized=quantized)
    whole = _bytes(small_model(shape, quantized=quantized))
    # What goes over at once: as over RDMA, or less than a token of each reply
    at_once = 3_000 if quantized else exchanges.AT_ONCE
    first, second = split(tmp_path, shape, cut, quantized=quantized, at_once=at_once)

    # To the last bit: each layer computes what it does on one device, from the same numbers
    assert list(first.logits) == list(second.logits) == list(expected.logits)
    for name, right in expected.logits.items():
        np.testing.assert_array_equal(first.logits[name], right, err_msg=name)
        np.testing.assert_array_equal(second.logits[name], right, err_msg=name)
    # Each layer's cache is on one of the two
    assert not first.cached.keys() & second.cached.keys()
    cached = first.cached | second.cached
    assert cached.keys() == expected.cached.keys()
    for name, right in expected.cached.items():
        np.testing.assert_array_equal(cached[name], right, err_msg=name)

    # The watchdog of a load hears of each layer
    assert (first.reports, second.reports) == (cut, shape.layers - cut)
    # Every table is on one of the two, with its layer; the rest is what the layers are
    assert first.table + second.table == whole[0]
    assert (first.table > 0) == (min(shape.tables) <= cut)
    assert max(first.rest, second.rest) < whole[1]


def test_exos_generic_split_does_not_run_it(tmp_path: Path) -> None:
    """Why Qwen4 has one of its own. If this fails, that may have become unnecessary."""
    with pytest.raises(AssertionError, match="has no setter"):
        split(tmp_path, TABLES_ON_BOTH_SIDES, 4, generic=True)


class _Sums:
    """A group of two, as one node of it sees it: every sum of a pass has to be started at once, by
    itself, and before the next one is made. `log` has what is started and waited for."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.log: list[str] = []
        # The one that was made last and isn't started
        self.lazy: mx.array | None = None
        monkeypatch.setattr(mx.distributed, "all_sum", self._sum)
        for name, how in (("async_eval", "start"), ("eval", "wait")):
            monkeypatch.setattr(mx, name, self._noted(how, getattr(mx, name)))

    def _sum(self, x: mx.array, *, group: object) -> mx.array:
        assert group is self and self.lazy is None
        self.lazy = mx.stop_gradient(x)
        return self.lazy

    def _noted(self, how: str, go: Callable[..., None]) -> Callable[..., None]:
        def call(*arrays: Any) -> None:
            if self.lazy is not None:
                # Either it, or what is made of it: the CPU does that, like the sum itself
                assert how == "start"
                assert self.lazy.nbytes <= exchanges.AT_ONCE
                how_much, self.lazy = f"sum of {self.lazy.nbytes}", None
                self.log.append(how_much)
            else:
                self.log.append(how)
            go(*arrays)

        return call

    def rank(self) -> int:
        raise AssertionError("the shard says which one it is")

    def size(self) -> int:
        return 2


def _itself(group: object) -> object:
    return group


@pytest.mark.parametrize("rank", [0, 1])
def test_what_a_node_sends_unheard_is_little_and_started_by_itself(
    monkeypatch: pytest.MonkeyPatch, rank: int
) -> None:
    """Over RDMA: more than that is lost if the other node isn't there yet. And in one evaluation
    with what is computed from it, the GPU would spin for some time, and then go on without it."""
    from exo.worker.engines.mlx import utils_mlx

    def alike(*_: object) -> bool:
        return True

    monkeypatch.setattr(utils_mlx, "get_coord_group", _itself)
    monkeypatch.setattr(utils_mlx, "mx_all_same_int", alike)
    monkeypatch.setattr(utils_mlx, "mx_barrier", alike)
    model = small_model(LIKE_THE_REAL_ONE, quantized=False)
    sums = _Sums(monkeypatch)
    # There is no other node to compare with: test_exchanges.py
    monkeypatch.setattr(exchanges.Exchanges, "check", alike)
    model, _ = instance.split(model, cast(Any, sums), 8, rank=rank)

    def what_starts(ids: list[int], cache: list[Any]) -> list[str]:
        sums.log.clear()
        logits = model(mx.array([ids]), cache=cache)
        # Nobody reads those of a prompt: what they are made of is on one node only
        assert (logits is None) == (len(ids) > 16)
        assert sums.lazy is None
        return list(sums.log)

    prompt = tokens(100, 1)
    # The first time the zeros are made, too
    what_starts(prompt, model.make_cache())
    cache = model.make_cache()
    # 100 tokens of 4 * 128 float32: 204,800 bytes at the cut, and 32 of the two tags. Then what
    # is made of the sums on the CPU, for the GPU
    parts = [f"sum of {size}" for size in (49_116, 49_116, 49_116, 49_116, 8_368)]
    assert what_starts(prompt, cache) == (
        ["wait", *parts, "start"] if rank == 0 else ["wait", *parts, "start", "wait"]
    )

    what_starts([5], cache)
    # The first node's GPU gets the very first layer alone, then those from the n-gram table's on
    layers, cut = ["start"] * (3 if rank == 0 else 1), ["sum of 2080"]
    final = ["sum of 544"]
    assert what_starts([5], cache) == (
        ["wait", *layers, *cut, *final]
        if rank == 0
        else ["wait", *cut, *layers, *final]
    )

    # A step of the replies: the final state stays where it is, and the tokens come back
    stage = cast(pipeline.Stage, model.model)
    stage.from_the_second(None if rank == 0 else mx.zeros(1, mx.uint32), 1)
    sums.log.clear()
    logits = stage.write(model, mx.array([[5]]), cache, on_both=False)
    assert (logits is None) == (rank == 0)
    assert sums.log == (
        ["wait", *layers, *cut] if rank == 0 else ["wait", *cut, *layers]
    )
    sums.log.clear()
    chosen = None if rank == 0 else mx.array([7, 9], mx.uint32)
    stage.from_the_second(None if rank == 0 else mx.array([1, 1], mx.uint32), 2)
    sums.log.clear()
    said, number = stage.from_the_second(chosen, 2)
    assert sums.log == ["sum of 40"] and number == stage.exchanges.count
    assert rank == 0 or said.tolist() == [7, 9]
    # Whoever else asks the model still gets the logits on both
    assert what_starts([5], cache)[-1:] == final


@pytest.mark.parametrize(
    "name", ["the cut", "settings", "mlx", "exo", "mlx-lm", "the model's files"]
)
def test_two_nodes_that_are_not_set_up_alike_do_not_start(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    from exo.worker.engines.mlx import utils_mlx

    asked: list[int] = []

    def alike(value: int, _: object) -> bool:
        asked.append(value)
        return len(asked) != 1 + list(about).index(name)

    monkeypatch.setattr(utils_mlx, "get_coord_group", _itself)
    monkeypatch.setattr(utils_mlx, "mx_all_same_int", alike)
    model = small_model(LIKE_THE_REAL_ONE, quantized=False)
    shard = instance._shard(model, 0, 8)
    about = pipeline._set_up(shard, 8, (mx.float32, mx.float32))
    with pytest.raises(RuntimeError, match=f"aren't set up alike.* other {name}: "):
        instance.split(model, cast(Any, _Sums(monkeypatch)), 8, rank=0)
    assert len(set(asked)) == len(about)
    monkeypatch.setenv("EXO_DECODE_PER_PREFILL", "7")
    changed = pipeline._set_up(shard, 8, (mx.float32, mx.float32))
    assert [it for it in about if about[it] != changed[it]] == ["settings"]


def test_a_file_that_differs_is_seen(tmp_path: Path) -> None:
    """In its name, its size, or what it starts with. (Weights: the names, types and places of
    all that is in the file.)"""

    def checksum(most: int | None = None) -> int:
        return pipeline._checksum(tmp_path.rglob("*"), tmp_path, most=most)

    def files() -> list[int]:
        return [checksum(), checksum(most=4)]

    (tmp_path / "a").write_bytes(b"name12345")
    seen = [files()]
    (tmp_path / "a").write_bytes(b"name12346")
    seen.append(files())
    assert seen[0][0] != seen[1][0] and seen[0][1] == seen[1][1]
    (tmp_path / "a").write_bytes(b"nome12345")
    seen.append(files())
    (tmp_path / "a").write_bytes(b"nome123456")
    seen.append(files())
    (tmp_path / "a").rename(tmp_path / "b")
    seen.append(files())
    assert len({it[1] for it in seen[1:]}) == 4


@pytest.mark.parametrize(
    ("cut", "said"),
    [(2, "after 2 of its 12"), (3, "after 3 of its"), (11, "after 11 of")],
)
@pytest.mark.parametrize("rank", [0, 1])
def test_a_cut_that_leaves_one_kind_of_layer_is_refused_on_both(
    monkeypatch: pytest.MonkeyPatch, cut: int, said: str, rank: int
) -> None:
    model = small_model(LIKE_THE_REAL_ONE, quantized=False)
    with pytest.raises(ValueError, match=said):
        instance.split(model, cast(Any, _Sums(monkeypatch)), cut, rank=rank)
