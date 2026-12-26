# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false, reportAttributeAccessIssue=false, reportAny=false
"""Replies in groups that take turns: mlx-lm's BatchGenerator can't tell them from one batch, whoever
joins or leaves, and every reply is the same. (That two ranks then work at the same time is for
the models that are split by layers: models/qwen4/tests/test_qwen4_two_ranks.py.)"""

import random
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace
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
    monkeypatch.setattr(BatchGenerator, "remove", BatchGenerator.remove)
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


def _what_is_left_in(group: Any, model: Model) -> dict[str, Any]:
    """What a group has that a new one doesn't have"""
    new = vars(turns.GenerationBatch.empty(model, group.fallback_sampler))
    return {
        name: it
        for name, it in vars(group).items()
        if not (
            it.tolist() == new[name].tolist()
            if isinstance(it, mx.array) and isinstance(new.get(name), mx.array)
            else name in new and it is new[name] or it == new.get(name, ...)
        )
    }


@pytest.mark.parametrize("how", ["done", "cancelled", "all of them"])
@pytest.mark.parametrize("is_first", [None, True, False])
def test_nobody_gets_anything_of_those_who_were_in_a_group_before(
    model: Model, monkeypatch: pytest.MonkeyPatch, how: str, is_first: bool | None
) -> None:
    """Whether they were done or cancelled, on one node and on each of two"""
    limits = {"done": [60, 7], "cancelled": [60, 60], "all of them": [7, 7]}[how]
    left: list[dict[str, Any]] = []
    joined: list[tuple[int, int]] = []

    def written(count: int) -> dict[int, list[int]]:
        generator = _generator(model, count)
        batch = generator._generation_batch
        uids = generator.insert(
            [_prompt(1), _prompt(2)], limits, samplers=[_greedy] * 2
        )
        replies: dict[int, list[int]] = {uid: [] for uid in uids}
        for step in range(45):
            if step == 10 and how == "cancelled":
                generator.remove(uids[1:])
            if step == 12:
                if count > 1:
                    left.extend(
                        _what_is_left_in(it, model)
                        for it in batch.groups
                        if not it.uids
                    )
                (uid,) = generator.insert([_prompt(3)], [30], samplers=[_greedy])
                replies[uid] = []
            for reply in generator.next()[1]:
                replies[reply.uid].append(reply.token)
            if count > 1 and step > 11 and not joined:
                joined.extend(
                    (len(it._current_tokens), len(it._current_logprobs))
                    for it in batch.groups
                    if it.uids == [2]
                )
        return replies

    expected = written(1)
    if is_first is not None:
        _Half(model, monkeypatch, is_first=is_first)
    assert written(2) == expected
    assert left == [{}] * (2 if how == "all of them" else 1)
    assert joined == [(1, 0)], "there is more than the newcomer's own prompt"


@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("is_first", [True, False])
def test_who_is_cancelled_is_taken_out_in_the_stream_of_the_steps(
    model: Model, monkeypatch: pytest.MonkeyPatch, is_first: bool, groups: int
) -> None:
    """Else the GPU has two queues, which waited for each other on the Studios: nothing here can
    show that, but where it was computed"""
    seen: dict[str, list[str]] = {"step": [], "filter": []}

    def noted(name: str, go: Callable[..., Any]) -> Callable[..., Any]:
        def call(*of: Any) -> Any:
            seen[name].append(str(mx.default_stream(mx.default_device())))
            return go(*of)

        return call

    batch = turns.GenerationBatch
    monkeypatch.setattr(batch, "_step", noted("step", batch._step))
    monkeypatch.setattr(batch, "filter", noted("filter", batch.filter))
    _Half(model, monkeypatch, is_first=is_first)
    generator = _generator(model, groups)
    uids = generator.insert([_prompt(it) for it in range(6)], [50] * 6)
    for _ in range(5):
        generator.next()
    seen["filter"].clear()  # those of the prompts' batches
    generator.remove([uids[0], uids[3]])
    assert seen["filter"] and {*seen["filter"]} == {*seen["step"]}
    assert seen["step"][0] != str(mx.default_stream(mx.default_device()))
    assert len(generator.next()[1]) == 4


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


_greedy = ShowsLogprobs(lambda logprobs: mx.argmax(logprobs, axis=-1))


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
        # In whose scope a command buffer isn't cut, and whether a step is under way
        self._uncut, self._in_step = 0, False
        self.checked: list[int] = []

        def half(it: nn.Module) -> object:
            return self if it is model else text_transformer(it)

        monkeypatch.setattr(turns, "text_transformer", half)
        config = SimpleNamespace(scoped_update=self._scope)
        monkeypatch.setattr(mx, "config", config, raising=False)
        step = opt_batch_gen._step_of_split
        monkeypatch.setattr(opt_batch_gen, "_step_of_split", partial(self._step, step))
        for name, verb in (("async_eval", "start"), ("eval", "wait for")):
            monkeypatch.setattr(mx, name, self._noted(verb, getattr(mx, name)))

    @contextmanager
    def _scope(self, **limits: int) -> Iterator[None]:
        assert limits.keys() == {"MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER"}
        assert min(limits.values()) > 10_000
        self._uncut += 1
        yield
        self._uncut -= 1

    def _step(self, step: Callable[..., Any], *of: Any) -> Any:
        self._in_step = True
        try:
            return step(*of)
        finally:
            self._in_step = False

    def _noted(self, verb: str, go: Callable[..., None]) -> Callable[..., None]:
        def call(*arrays: Any) -> None:
            # What a step computes, also of what the last one has made
            assert self._uncut == self._in_step, (
                "its buffers are cut, or a prompt's aren't"
            )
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
        assert self._uncut == 1, "its buffers are cut"
        self.asked_on_both.append(on_both)
        logits = model(rows, cache=cache)
        self._theirs = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.uint32)
        return logits if on_both or not self.is_first else None

    def check(self, exchange: int) -> None:
        """Only of what is there: a later one may be the other group's, which isn't waited for"""
        assert exchange <= len(self._names)
        self.checked.append(exchange)

    def from_the_second(
        self, tokens: mx.array | None, count: int
    ) -> tuple[mx.array, int]:
        assert (tokens is None) == self.is_first
        both = self._theirs if tokens is None else tokens + 0
        assert both is not None and both.shape == (count,) and both.dtype == mx.uint32
        self._names.append((both, f"tokens {len(self._names)}"))
        mx.async_eval(both)
        return both, len(self._names)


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
    assert set(half.asked_on_both) == {False}
    # Each exchange is checked, by the group that waits for its tokens, and in their order
    checked = [it for it in half.checked if it]
    assert checked == sorted(checked) and len(set(checked)) > 20


@pytest.mark.parametrize("is_first", [True, False])
@pytest.mark.parametrize("seed", range(6))
def test_whoever_joins_and_leaves_a_node_of_a_split_writes_the_same(
    model: Model, monkeypatch: pytest.MonkeyPatch, is_first: bool, seed: int
) -> None:
    """Also when a group has just been emptied, when a reply ends with its first token, and when
    some want to see log-probabilities. Never is an exchange waited for that is to come."""

    def written(count: int) -> tuple[dict[int, list[int]], list[list[int]]]:
        draw = random.Random(seed)
        generator = _generator(model, count)
        replies: dict[int, list[int]] = {}
        sizes: list[list[int]] = []
        for _turn in range(90):
            for _joins in range(draw.choice([0, 0, 0, 0, 1, 2, 3])):
                sampler: Any = _greedy if draw.random() < 0.3 else None
                length = draw.choice([1, 1, 2, 9, 30])
                (uid,) = generator.insert(
                    [_prompt(draw.randrange(99))], [length], samplers=[sampler]
                )
                replies[uid] = []
            busy = sorted(generator._generation_batch.uids)
            if busy and draw.random() < 0.15:
                # Now and then all of them at once
                gone = busy if draw.random() < 0.3 else busy[:1]
                generator.remove(gone)
            for reply in generator.next()[1]:
                replies[reply.uid].append(reply.token)
            if count > 1:
                sizes.append(_sizes(generator))
        return replies, sizes

    expected, _ = written(1)
    half = _Half(model, monkeypatch, is_first=is_first)
    replies, sizes = written(2)
    assert replies == expected
    assert set(half.asked_on_both) == {True, False}
    emptied = sum(
        max(before) > 0 and min(before) > 0 and min(after) == 0 and max(after) > 0
        for before, after in zip(sizes, sizes[1:], strict=False)
    )
    assert emptied and max(sum(it) for it in sizes) > 3, "this tests too little"


@pytest.mark.parametrize("is_first", [True, False])
def test_both_nodes_have_the_logits_while_a_client_wants_to_see_them(
    model: Model, monkeypatch: pytest.MonkeyPatch, is_first: bool
) -> None:
    prompts = [_prompt(1), _prompt(2)]
    samplers: list[Any] = [None, _greedy]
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
    for name in ("is_first", "write", "from_the_second", "check"):
        monkeypatch.setattr(model.model, name, True, raising=False)
    assert turns.groups_of(model) == 2
    monkeypatch.setenv(turns.GROUPS, "1")
    assert turns.groups_of(model) == 1
