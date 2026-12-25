# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false, reportAttributeAccessIssue=false, reportAny=false
"""Replies in groups that take turns: mlx-lm's BatchGenerator can't tell them from one batch, whoever
joins or leaves, and every reply is the same. (That two ranks then work at the same time is for
the models that are split by layers: models/qwen4/tests/test_qwen4_two_ranks.py.)"""

import random
from collections.abc import Callable

import mlx.core as mx
import pytest
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.qwen4_moe import Model

from exo.worker.engines.mlx.generator import turns
from exo.worker.engines.mlx.generator.turns import Turns, gives_way
from exo.worker.engines.mlx.models.qwen4.tests.ranks import VOCAB, small_qwen4
from exo.worker.engines.mlx.patches import opt_batch_gen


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


@pytest.mark.parametrize("is_first", [True, False])
def test_the_first_node_starts_nothing_that_waits_for_the_other(
    model: Model, monkeypatch: pytest.MonkeyPatch, is_first: bool
) -> None:
    """While there is another group whose next step its GPU can compute"""

    class Half:
        def __init__(self) -> None:
            self.is_first = is_first

    def half(_: object) -> Half:
        return Half()

    monkeypatch.setattr(turns, "text_transformer", half)
    started: list[int] = []

    def counted(start: Callable[..., None]) -> Callable[..., None]:
        def call(*arrays: mx.array | list[mx.array]) -> None:
            started.append(
                sum(isinstance(it, mx.array) and it.ndim > 1 for it in arrays)
            )
            start(*arrays)

        return call

    generator = _generator(model, 2)
    first, second = generator.insert([_prompt(1), _prompt(2)], [50, 50])
    while len(generator._generation_batch) < 2:
        generator.next()
    generator.next()
    monkeypatch.setattr(opt_batch_gen.mx, "async_eval", counted(mx.async_eval))
    generator.next()
    groups = generator._generation_batch.groups
    assert [gives_way(group) for group in groups] == [is_first] * 2
    # The step's log-probabilities, of [replies, words]
    assert [it for it in started if it] == ([] if is_first else [1, 1])

    generator.remove([second])
    started.clear()
    generator.next()
    assert generator._generation_batch.uids == [first]
    assert [it for it in started if it] == [1]


def test_only_a_split_model_has_groups(
    model: Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert turns.groups_of(model) == 1
    monkeypatch.setattr(model.model, "is_first", True, raising=False)
    assert turns.groups_of(model) == 2
    monkeypatch.setenv(turns.GROUPS, "1")
    assert turns.groups_of(model) == 1
