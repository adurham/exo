# pyright: reportAny=false, reportUnknownVariableType=false, reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false, reportPrivateUsage=false, reportArgumentType=false
"""Replies that are written with drafts say what they say without, alone, and by mlx-lm's own code:
to the last bit of their log-probabilities and of the caches that they leave."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.generate import BatchGenerator, GenerationBatch, PromptProcessingBatch
from mlx_lm.models.qwen4_moe import Model
from mlx_lm.sample_utils import make_sampler

from exo.worker.engines.mlx.generator.drafting import (
    Costs,
    Drafted,
    Luck,
    News,
    Seeded,
    _confirmed,
)
from exo.worker.engines.mlx.generator.generate import make_reasoning_budget_limiter
from exo.worker.engines.mlx.models.qwen4.draft import LastCache
from exo.worker.engines.mlx.models.qwen4.tests.ranks import END, VOCAB, small_qwen4
from exo.worker.engines.mlx.models.qwen4.writer import WholeWriter
from exo.worker.engines.mlx.patches import opt_batch_gen
from exo.worker.engines.mlx.patches.opt_batch_gen import WRITES_DRAFTED

STOPS = [[END], [7]]


@pytest.fixture(scope="module")
def model() -> Model:
    return small_qwen4(quantized=True)


@pytest.fixture(autouse=True)
def exos_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    for of, name, new in (
        (BatchGenerator, "remove", opt_batch_gen._remove_in_its_stream),
        (GenerationBatch, "_step", opt_batch_gen._patched_step),
        (GenerationBatch, "extend", opt_batch_gen._extend_with_array_logprobs),
        (PromptProcessingBatch, "prompt", opt_batch_gen._prompt_after_decode_step),
        (PromptProcessingBatch, "generate", opt_batch_gen._generate_or_board),
    ):
        monkeypatch.setattr(of, name, new)


@dataclass
class Ask:
    prompt: list[int]
    limit: int = 40
    at: int = 0
    # The step before which it is cancelled
    leaves: int | None = None
    sampler: Callable[[mx.array], mx.array] | None = None
    processors: Callable[[], list[Any]] = list


@dataclass
class Reply:
    tokens: list[int] = field(default_factory=list)
    rows: list[bytes] = field(default_factory=list)
    why: str | None = None
    cache: list[bytes] | None = None
    fed: list[int] | None = None


def _prompt(seed: int, length: int | None = None) -> list[int]:
    rng = np.random.default_rng(seed)
    return rng.integers(8, VOCAB, size=length or int(rng.integers(3, 90))).tolist()


def _bits(cache: Sequence[Any]) -> list[bytes]:
    """What is in one reply's caches of the model"""
    parts = [it.state if hasattr(it, "history") else it.cache for it in cache]
    return [
        np.array(it).tobytes()
        for _, it in tree_flatten(parts)
        if isinstance(it, mx.array)
    ]


def _written(gen: BatchGenerator, asks: Sequence[Ask], model: Model) -> list[Reply]:
    """The replies to `asks`, whose prompts are read but for the last two tokens"""
    replies, uids = [Reply() for _ in asks], dict[int, int]()
    step = 0
    while (
        step <= max(it.at for it in asks)
        or len(gen._generation_batch)
        or gen._unprocessed_sequences
        or len(gen._prompt_batch)
    ):
        gone = [
            uid
            for uid, n in uids.items()
            if asks[n].leaves == step and replies[n].why is None
        ]
        if gone:
            gen.remove(gone)
            for uid in gone:
                replies[uids[uid]].why = "cancelled"
        for n, ask in enumerate(asks):
            if ask.at != step:
                continue
            cache = model.make_cache()
            if len(ask.prompt) > 2:
                model(mx.array([ask.prompt[:-2]]), cache=cache)
                mx.eval([it.state for it in cache])
            for entry in cache:
                if isinstance(entry, LastCache):
                    entry.__dict__["name"] = n
            (uid,) = gen.insert(
                [ask.prompt[-2:]],
                max_tokens=[ask.limit],
                caches=[cache],
                samplers=[ask.sampler] if ask.sampler else None,
                logits_processors=[ask.processors()],
            )
            uids[uid] = n
        for it in gen.next()[1]:
            reply = replies[uids[it.uid]]
            assert reply.why is None, "a token behind the end"
            reply.tokens.append(it.token)
            reply.rows.append(np.array(it.logprobs).tobytes())
            if it.finish_reason is not None:
                reply.why = it.finish_reason
                assert it.prompt_cache is not None and it.all_tokens is not None
                reply.cache, reply.fed = _bits(it.prompt_cache), list(it.all_tokens)
        step += 1
        assert step < 2000
    return replies


def _alone(model: Model, asks: Sequence[Ask]) -> list[Reply]:
    """By mlx-lm's own step, one after the other"""
    found: list[Reply] = []
    for ask in asks:
        gen = BatchGenerator(model, stop_tokens=STOPS)
        only = Ask(
            ask.prompt, ask.limit, sampler=ask.sampler, processors=ask.processors
        )
        found += _written(gen, [only], model)
    return found


class Oracle:
    """In place of the head: knows the replies, and is wrong now and then"""

    def __init__(self, known: list[Reply], right: float, seed: int) -> None:
        self._known, self._right = known, right
        self._rng = np.random.default_rng(seed)
        self._seen = [0] * len(known)
        self.asked = 0

    def __call__(self, news: Sequence[News], count: int) -> tuple[mx.array, mx.array]:
        guesses, chances = [], []
        for it in news:
            n = int(it.cache[-1].__dict__["name"])
            for hidden, tokens in it.parts:
                if hidden is not None:
                    assert hidden.shape[1] == len(tokens)
                    at = self._seen[n]
                    assert self._known[n].tokens[at : at + len(tokens)] == tokens
                    self._seen[n] += len(tokens)
            rest = self._known[n].tokens[self._seen[n] :]
            own = [*rest, *([9] * count)][:count]
            wrong = self._rng.random(count) > self._right
            guesses.append(
                [
                    (token + 1) % VOCAB if bad else token
                    for bad, token in zip(wrong, own, strict=True)
                ]
            )
            chances.append([0.9] * count)
            self.asked += 1
        return mx.array(guesses, dtype=mx.uint32), mx.array(chances)


def _drafted(
    model: Model,
    asks: Sequence[Ask],
    known: list[Reply],
    groups: int,
    most: int,
    right: float = 0.7,
) -> tuple[list[Reply], Drafted]:
    class Text(type(model.language_model)):
        def make_cache(self) -> list[Any]:
            caches = super().make_cache()
            last = max(n for n, it in enumerate(caches) if hasattr(it, "history"))
            caches[last] = LastCache()
            return caches

    text, before = model.language_model, type(model.language_model)
    writer = WholeWriter(model, None)
    cast(Any, writer).guess = Oracle(known, right, seed=groups + most)
    gen = BatchGenerator(model, stop_tokens=STOPS)
    drafted = Drafted(writer, groups, most)
    gen._generation_batch = drafted
    object.__setattr__(model, WRITES_DRAFTED, True)
    text.__class__ = Text
    try:
        return _written(gen, asks, model), drafted
    finally:
        text.__class__ = before
        object.__delattr__(model, WRITES_DRAFTED)


def _same(replies: list[Reply], alone: list[Reply], asks: Sequence[Ask]) -> None:
    for n, (one, right, ask) in enumerate(zip(replies, alone, asks, strict=True)):
        if one.why == "cancelled":
            assert ask.leaves is not None
            assert one.tokens == right.tokens[: len(one.tokens)], n
            assert one.rows == right.rows[: len(one.rows)], n
            continue
        assert one.tokens == right.tokens, n
        assert one.why == right.why, n
        assert one.rows == right.rows, n
        assert one.fed == right.fed, n
        assert one.cache == right.cache, n


@pytest.mark.parametrize("most", [0, 1, 3])
@pytest.mark.parametrize("groups", [1, 2])
def test_replies_are_what_they_are_alone(model: Model, groups: int, most: int) -> None:
    asks = [
        Ask(_prompt(1), 60),
        Ask(_prompt(2), 25),
        Ask(_prompt(3), 1, at=3),
        Ask(_prompt(4), 2, at=4),
        Ask(_prompt(5), 50, at=5, leaves=9),
        # Two that join at once, two that leave at once, and one that comes when all are gone
        Ask(_prompt(6), 40, at=6),
        Ask(_prompt(7), 70, at=6, leaves=14),
        Ask(_prompt(8), 70, at=8, leaves=14),
        Ask(_prompt(9, 70), 33, at=120),
    ]
    alone = _alone(model, asks)
    assert {"stop", "length"} <= {it.why for it in alone}
    replies, drafted = _drafted(model, asks, alone, groups, most)
    _same(replies, alone, asks)
    tally = drafted.tally
    assert (tally.checked > tally.right > 10) if most else not tally.checked
    assert not len(drafted) and drafted.uids == []


@pytest.mark.parametrize("right", [0.0, 1.0])
def test_a_head_that_is_never_or_always_right(model: Model, right: float) -> None:
    asks = [Ask(_prompt(seed), 60 + seed) for seed in range(20, 24)]
    asks += [Ask(_prompt(8), 120, at=90), Ask(_prompt(7), 120, at=90)]
    alone = _alone(model, asks)
    replies, drafted = _drafted(model, asks, alone, 2, 3, right)
    _same(replies, alone, asks)
    tally = drafted.tally
    if right:
        # Behind the end of a reply the head knows nothing
        assert tally.right > 0.9 * tally.checked
    else:
        assert tally.right == 0
        assert tally.checked


@pytest.mark.parametrize("groups", [1, 2])
def test_sampled_replies_are_the_same_with_and_without_drafts(
    model: Model, groups: int
) -> None:
    sampler = make_sampler(temp=1.0, top_p=0.95, top_k=20)
    asks = [
        Ask(_prompt(3), 40, at=seed % 3, sampler=Seeded(sampler, seed))
        for seed in (7, 8, 9, 7)
    ]
    asks.append(Ask(_prompt(3), 40, at=2))
    without, _ = _drafted(model, asks, [Reply() for _ in asks], groups, 0)
    again, _ = _drafted(model, asks, without, groups, 3)
    _same(again, without, asks)
    # The same seed, the same answer; another one, another one
    assert without[0].tokens == without[3].tokens
    assert len({tuple(it.tokens) for it in without}) == 4


def test_the_same_question_at_the_same_time_gets_other_answers(model: Model) -> None:
    """If it is sampled, and comes without a seed. Alone it gets the same one again."""
    sampler = make_sampler(temp=1.0, top_p=0.95, top_k=20)
    one = Ask(_prompt(3), 40, sampler=sampler)
    many, _ = _drafted(model, [one] * 4, [Reply() for _ in range(4)], 2, 0)
    assert len({tuple(it.tokens) for it in many}) == 4
    alone, _ = _drafted(model, [one], [Reply()], 2, 0)
    assert alone[0].tokens == many[0].tokens


def test_a_thought_ends_at_the_same_token(model: Model) -> None:
    """The processor that ends a thought looks at the tokens so far, also at drafted ones"""

    def limiter() -> list[Any]:
        found = make_reasoning_budget_limiter(
            5, 6, 17, starts_in_thinking=True, prompt_token_count=2
        )
        assert found is not None
        return [found]

    asks = [Ask(_prompt(seed), 45, processors=limiter) for seed in range(40, 43)]
    alone = _alone(model, asks)
    assert all(it.tokens[17:19].count(6) or 6 in it.tokens for it in alone)
    for right in (0.3, 0.7, 1.0):
        replies, _ = _drafted(model, asks, alone, 1, 3, right)
        _same(replies, alone, asks)


def test_only_likely_guesses_are_checked_and_fewer_of_many_replies() -> None:
    costs = Costs()
    assert costs.worth([[0.99, 0.99, 0.99]]) == [3]
    assert costs.worth([[0.05, 0.99, 0.99]]) == [0]
    assert costs.worth([[0.99, 0.05, 0.99]]) == [1]
    assert costs.worth([[0.6, 0.9, 0.9]]) == [3]
    assert costs.worth([[0.5, 0.9, 0.9]] * 8) == [0] * 8
    assert costs.worth([[0.99, 0.98], [], [0.3]] + [[0.97]] * 5) == [
        2,
        0,
        0,
        1,
        1,
        1,
        1,
        1,
    ]
    assert costs.worth([]) == []


def test_a_head_that_guesses_badly_gets_some_rest() -> None:
    costs, luck = Costs(), Luck()

    def asked(steps: int, checked: int, right: Callable[[int], int]) -> list[bool]:
        found: list[bool] = []
        for n in range(steps):
            found.append(not luck.rests(costs, 1))
            if found[-1]:
                luck.saw(checked, right(n))
        return found

    assert all(asked(40, 3, lambda _: 2)), "two of three right pay"
    bad = asked(200, 2, lambda _: 0)
    assert all(bad[:3]), "one bad guess says nothing"
    assert sum(bad) < 50, "but many do, and the rests get longer"
    assert any(bad[100:]), "it is tried again all the same"
    # The text changes: from the next try on it guesses again
    good = asked(200, 3, lambda _: 3)
    assert sum(good) > 100 and all(good[-80:])
    assert costs.pays(1.0, 0.7) and not costs.pays(1.0, 0.3)
    # Beside others the head is asked in any case
    assert sum(asked(60, 3, lambda _: 0)) < 60
    assert not luck.rests(costs, 2)


def test_both_groups_get_about_as_many_rows() -> None:
    """Of two that take turns on two nodes the larger one sets the pace"""
    costs, sure, unsure = Costs(), [0.95] * 3, [0.4, 0.5, 0.5]

    def rows(chances: list[list[float]], beside: int | None) -> int:
        return len(chances) + sum(costs.worth(chances, beside))

    assert rows([sure] * 4, None) == 16 > rows([sure] * 4, 8) >= 8
    assert rows([unsure] * 4, None) == 4 < rows([unsure] * 4, 12) <= 8
    # What can't be right isn't checked even where it costs little
    assert rows([[0.05] * 3] * 4, 16) == 4
    # One reply beside two
    assert rows([sure], 7) == 4


def test_what_is_confirmed() -> None:
    assert _confirmed([5, 1, 2, 3], [1, 2, 3, 4]) == [1, 2, 3, 4]
    assert _confirmed([5, 1, 2, 3], [1, 9, 3, 4]) == [1, 9]
    assert _confirmed([5, 1, 2, 3], [8, 2, 3, 4]) == [8]
    assert _confirmed([5], [8]) == [8]
