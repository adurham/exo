# pyright: reportAny=false, reportUnknownVariableType=false, reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false, reportPrivateUsage=false
"""The draft head guesses several tokens without writing these into a reply's rows."""

import dataclasses

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.qwen4_exp_mtp import ModelArgs, Qwen4ExpMTPDraftModel
from mlx_lm.models.qwen4_moe import Model

from exo.worker.engines.mlx.models.qwen4.draft import DraftHead, DraftRows, News
from exo.worker.engines.mlx.models.qwen4.rows import Layout
from exo.worker.engines.mlx.models.qwen4.tests.ranks import VOCAB, small_qwen4


@pytest.fixture(scope="module")
def model() -> Model:
    return small_qwen4()


@pytest.fixture(scope="module")
def head(model: Model) -> DraftHead:
    args = {
        it.name: getattr(model.args, it.name) for it in dataclasses.fields(model.args)
    }
    small = Qwen4ExpMTPDraftModel(ModelArgs(**args | {"model_type": "qwen4_exp_mtp"}))
    mx.random.seed(12)
    small.load_weights(
        [
            (name, mx.random.normal(value.shape) * 0.1 if value.ndim > 1 else value)
            for name, value in tree_flatten(small.parameters())
        ]
    )
    return DraftHead(small, model)


def _hidden(model: Model, count: int, seed: int) -> mx.array:
    size = model.args.hc_count * model.args.hidden_size
    return mx.random.normal((1, count, size), key=mx.random.key(seed))


def _tokens(count: int, seed: int) -> list[int]:
    return np.random.default_rng(seed).integers(5, VOCAB, size=count).tolist()


def _news(head: DraftHead, model: Model, counts: tuple[int, ...]) -> list[News]:
    """Replies whose heads have read so many tokens, and then got three more"""
    found: list[News] = []
    for n, count in enumerate(counts):
        cache = DraftRows()
        head.read(cache, _hidden(model, count, n), mx.array([_tokens(count, n)]))
        assert cache.offset == count - 1
        more = _hidden(model, 3, 50 + n)
        found.append(News(cache, more, _tokens(3, 50 + n)))
    return found


def _written_down(
    head: DraftHead, news: list[News], count: int
) -> tuple[mx.array, mx.array]:
    """The same guesses, each written into the reply's rows before the next one"""
    layout = Layout(tuple(len(it.tokens) for it in news))
    caches = [it.cache for it in news]
    tokens = mx.array([[token for it in news for token in it.tokens]])
    hidden = mx.concatenate([it.hidden for it in news], axis=1)
    chosen: list[mx.array] = []
    likely: list[mx.array] = []
    for _ in range(count):
        hidden = head._layer(head._fuse(tokens, hidden), caches, layout)
        best, chance = head._choose(hidden)
        chosen.append(best)
        likely.append(chance)
        tokens, layout = best[None], Layout((1,) * len(caches))
    return mx.stack(chosen, axis=1), mx.stack(likely, axis=1)


# The attention reads up to 64 rows as they are, and of more the best blocks of four. (A block that
# a guess completes would only be one of many in the cache; beside it, it is always read. So: ends at
# which no guess completes one)
@pytest.mark.parametrize("counts", [(6,), (21, 9), (150,), (150, 34, 202)])
def test_guesses_are_what_they_were_in_the_cache(
    head: DraftHead, model: Model, counts: tuple[int, ...]
) -> None:
    best, likely = head.guess(_news(head, model, counts), 3)
    right, chances = _written_down(head, _news(head, model, counts), 3)
    assert best.shape == (len(counts), 3)
    assert best.tolist() == right.tolist()
    assert np.allclose(np.array(likely), np.array(chances), rtol=1e-4)


@pytest.mark.parametrize("count", [40, 151, 152, 153, 154])
def test_guesses_leave_a_reply_as_it_was(
    head: DraftHead, model: Model, count: int
) -> None:
    """Only the pairs that are certain are written, whatever comes of the guesses: a row written
    while the GPU still reads the others costs a copy of all of them"""
    (one,) = _news(head, model, (count,))
    history, before = one.cache.history, one.cache.offset
    best, _ = head.guess([one], 3)
    mx.eval(best)
    assert one.cache.history is history
    assert one.cache.offset == one.cache.index_offset == before + 3
    assert history.kv_rows == history.index_rows == before + 3
    # And so the next ones are the same whether or not there were others
    (other,) = _news(head, model, (count,))
    head.guess([other], 1)
    more = _hidden(model, 1, 99), _tokens(1, 99)
    again, _ = head.guess([News(one.cache, *more)], 3)
    without, _ = head.guess([News(other.cache, *more)], 3)
    assert again.tolist() == without.tolist()
