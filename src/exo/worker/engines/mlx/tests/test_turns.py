# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false, reportAttributeAccessIssue=false, reportAny=false
"""Replies in groups that take turns: mlx-lm's BatchGenerator can't tell them from one batch, whoever
joins or leaves, and every reply is the same. (That two ranks then work at the same time is for
the models that are split by layers: models/qwen4/tests/test_qwen4_two_ranks.py.)"""

import random
from collections.abc import Callable
from functools import partial
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.qwen4_moe import Model

from exo.worker.engines.mlx.generator import turns
from exo.worker.engines.mlx.generator.turns import Turns
from exo.worker.engines.mlx.model_layout import text_transformer
from exo.worker.engines.mlx.models.qwen4.tests.ranks import VOCAB, small_qwen4
from exo.worker.engines.mlx.patches import opt_batch_gen
from exo.worker.engines.mlx.patches.opt_batch_gen import ShowsLogprobs


def tree_leaves(tree: Any) -> list[Any]:
    return [it for _, it in tree_flatten(tree)]


@pytest.fixture(scope="module")
def model() -> Model:
    return small_qwen4()


@pytest.fixture(autouse=True)
def exos_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """The decode step as exo's runners have it"""
    cls = opt_batch_gen.GenerationBatch
    for name in ("_step", "extend"):
        monkeypatch.setattr(cls, name, getattr(cls, name))
    opt_batch_gen.apply_batch_gen_patch()


def _generator(model: Model, groups: int) -> BatchGenerator:
    generator = BatchGenerator(model)
    if groups > 1:
        generator._generation_batch = Turns(model, generator.sampler, groups)
    return generator


def _prompt(seed: int) -> list[int]:
    draw = random.Random(seed)
    return [draw.randrange(1, VOCAB) for _ in range(draw.randrange(2, 90))]


def _sizes(generator: BatchGenerator) -> list[int]:
    return [len(group) for group in generator._generation_batch.groups]


@pytest.mark.parametrize("groups", [2, 3])
@pytest.mark.parametrize("seed", range(4))
def test_replies_are_those_of_one_batch(model: Model, groups: int, seed: int) -> None:
    """Random prompts join at random steps, are of random length, and some are cancelled"""

    def written(count: int) -> tuple[dict[int, list[int]], list[list[int]]]:
        draw = random.Random(seed)
        generator = _generator(model, count)
        replies: dict[int, list[int]] = {}
        sizes: list[list[int]] = []
        for step in range(60):
            if step < 40 and draw.random() < 0.4:
                (uid,) = generator.insert([_prompt(step)], [draw.randrange(1, 40)])
                replies[uid] = []
            busy = list(generator._generation_batch.uids)
            if busy and draw.random() < 0.05:
                generator.remove([busy[0] if count == 1 else min(busy)])
            for reply in generator.next()[1]:
                replies[reply.uid].append(reply.token)
            if count > 1:
                sizes.append(_sizes(generator))
        return replies, sizes

    expected, _ = written(1)
    replies, sizes = written(groups)
    assert replies == expected
    assert max(sum(it) for it in sizes) > groups, "too few at once: this tests nothing"
    assert all(max(it) - min(it) < 2 for it in sizes)


def test_its_groups_look_like_one_batch(model: Model) -> None:
    generator = _generator(model, 2)
    uids = generator.insert([_prompt(it) for it in range(5)], [50] * 5)
    while len(generator._generation_batch) < 5:
        generator.next()
    batch = generator._generation_batch
    assert sorted(batch.uids) == uids and _sizes(generator) == [3, 2]
    for index, uid in enumerate(batch.uids):
        # Its own prompt, and what was written since
        assert batch.tokens[index][: len(_prompt(uid))] == _prompt(uid)
        cache = batch.extract_cache(index)
        assert cache[1].offset == len(batch.tokens[index])
    with pytest.raises(IndexError):
        batch.extract_cache(5)
    assert len(batch.prompt_cache) == 2 * len(model.layers)

    generator.remove([uid for uid in batch.uids if uid != 3])
    assert batch.uids == [3] and sorted(_sizes(generator)) == [0, 1]
    generator.remove([3])
    assert len(batch) == 0 and batch.next() == []


class _Half:
    """The one node of a split whose layers are all there: what the other one would send is made
    here, when it is due. `log` has what the step starts and waits for, in order."""

    def __init__(
        self, model: Model, monkeypatch: pytest.MonkeyPatch, *, is_first: bool
    ) -> None:
        self.is_first = is_first
        self.log: list[str] = []
        self.asked_on_both: list[bool] = []
        # What the second node has chosen, for the first one
        self._theirs: mx.array | None = None
        self._names: list[tuple[mx.array, str]] = []
        self._limits = {"max_ops_per_buffer": 50, "max_mb_per_buffer": 60}

        def half(it: nn.Module) -> object:
            return self if it is model else text_transformer(it)

        monkeypatch.setattr(turns, "text_transformer", half)
        for name in self._limits:
            for how in ("get", "set"):
                monkeypatch.setattr(
                    mx.metal,
                    f"{how}_{name}",
                    partial(getattr(self, f"_{how}"), name),
                    raising=False,
                )
        for name, verb in (("async_eval", "start"), ("eval", "wait for")):
            monkeypatch.setattr(mx, name, self._noted(verb, getattr(mx, name)))

    def _get(self, name: str) -> int:
        return self._limits[name]

    def _set(self, name: str, limit: int) -> None:
        self._limits[name] = limit

    def _noted(self, verb: str, go: Callable[..., None]) -> Callable[..., None]:
        def call(*arrays: Any) -> None:
            flat = [it for some in arrays for it in tree_leaves(some)]
            self.log += [
                f"{verb} {name}"
                for it in flat
                for known, name in self._names
                if it is known
            ]
            go(*arrays)

        return call

    def write(
        self, model: Model, rows: mx.array, cache: list[Any], *, on_both: bool
    ) -> mx.array | None:
        assert self._limits["max_ops_per_buffer"] > 10_000, "its buffers are cut"
        assert self._limits["max_mb_per_buffer"] > 10_000, "its buffers are cut"
        self.asked_on_both.append(on_both)
        logits = model(rows, cache=cache)
        self._theirs = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.uint32)
        return logits if on_both or not self.is_first else None

    def from_the_second(self, tokens: mx.array | None, count: int) -> mx.array:
        assert (tokens is None) == self.is_first
        both = self._theirs if tokens is None else tokens + 0
        assert both is not None and both.shape == (count,) and both.dtype == mx.uint32
        self._names.append((both, f"tokens {len(self._names)}"))
        mx.async_eval(both)
        return both

    @property
    def limits(self) -> list[int]:
        return list(self._limits.values())


@pytest.mark.parametrize("is_first", [True, False])
def test_a_node_waits_for_the_tokens_and_nothing_else(
    model: Model, monkeypatch: pytest.MonkeyPatch, is_first: bool
) -> None:
    """Not even for a reshape of them: that ends when all the GPU has been given has ended. And
    its command buffers aren't cut: MLX would let it go on only when the first of them has ended.
    Each has made both nodes wait for each other's half, step by step."""
    prompts = [_prompt(1), _prompt(2), _prompt(3)]
    plain = _generator(model, 1)
    plain.insert(prompts, [12] * 3)
    expected: dict[int, list[int]] = {}
    for _ in range(20):
        for reply in plain.next()[1]:
            expected.setdefault(reply.uid, []).append(reply.token)
    assert [len(it) for it in expected.values()] == [12] * 3

    generator = _generator(model, 2)
    half = _Half(model, monkeypatch, is_first=is_first)
    generator.insert(prompts, [12] * 3)
    replies: dict[int, list[int]] = {}
    # The groups before each turn: a reply that has just moved brings its token along
    turns_of_both, sizes = 0, [[], _sizes(generator)]
    for _ in range(20):
        before = len(half.log)
        for reply in generator.next()[1]:
            replies.setdefault(reply.uid, []).append(reply.token)
            assert reply.logprobs is None
        sizes.append(_sizes(generator))
        if sizes[-3:] == [[2, 1]] * 3:
            # Of each group: the tokens of its last step, and at once the next one
            turns_of_both += 1
            did = [it.split(" tokens ")[0] for it in half.log[before:]]
            assert did == ["wait for", "start"] * 2
    assert turns_of_both > 5
    assert replies == expected
    assert half.limits == [50, 60], "a prompt needs the limits"
    assert set(half.asked_on_both) == {False}


@pytest.mark.parametrize("is_first", [True, False])
def test_both_nodes_have_the_logits_while_a_client_wants_to_see_them(
    model: Model, monkeypatch: pytest.MonkeyPatch, is_first: bool
) -> None:
    prompts = [_prompt(1), _prompt(2)]
    samplers: list[Any] = [
        None,
        ShowsLogprobs(lambda logprobs: mx.argmax(logprobs, axis=-1)),
    ]
    plain = _generator(model, 1)
    plain.insert(prompts, [20, 9], samplers=samplers)
    expected = [reply for _ in range(24) for reply in plain.next()[1]]

    generator = _generator(model, 2)
    half = _Half(model, monkeypatch, is_first=is_first)
    generator.insert(prompts, [20, 9], samplers=samplers)
    replies = [reply for _ in range(24) for reply in generator.next()[1]]
    for uid, count in ((0, 20), (1, 9)):
        ours = [reply for reply in replies if reply.uid == uid]
        theirs = [reply for reply in expected if reply.uid == uid]
        assert [it.token for it in ours] == [it.token for it in theirs]
        assert len(ours) == count
        if uid == 1:
            for mine, right in zip(ours, theirs, strict=True):
                assert mx.allclose(mine.logprobs, right.logprobs, atol=1e-5)
    # The other one's group goes without
    assert set(half.asked_on_both) == {True, False}
    assert half.asked_on_both[-5:] == [False] * 5


def test_only_a_split_model_has_groups(
    model: Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert turns.groups_of(model) == 1
    for name in ("is_first", "write", "from_the_second"):
        monkeypatch.setattr(model.model, name, True, raising=False)
    assert turns.groups_of(model) == 2
    monkeypatch.setenv(turns.GROUPS, "1")
    assert turns.groups_of(model) == 1
