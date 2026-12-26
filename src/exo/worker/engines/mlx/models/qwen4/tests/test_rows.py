# pyright: reportAny=false, reportUnknownVariableType=false, reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false, reportPrivateUsage=false
"""A pass of several rows computes each as a pass of its own would, and leaves the caches as they
would be had only the rows that stand been written."""

from collections.abc import Sequence
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.generate import _merge_caches
from mlx_lm.models.qwen4_moe import Model

from exo.worker.engines.mlx.models.qwen4 import rows
from exo.worker.engines.mlx.models.qwen4.rows import Layout
from exo.worker.engines.mlx.models.qwen4.tests.ranks import VOCAB, small_qwen4


@pytest.fixture(scope="module", params=[False, True], ids=["plain", "quantized"])
def model(request: pytest.FixtureRequest) -> Model:
    return small_qwen4(quantized=bool(request.param))


def _tokens(count: int, seed: int) -> list[int]:
    return np.random.default_rng(seed).integers(5, VOCAB, size=count).tolist()


def _read(model: Model, tokens: list[int]) -> list[Any]:
    """The caches after a prompt"""
    cache = model.make_cache()
    mx.eval(model(mx.array([tokens]), cache=cache), [it.state for it in cache])
    return cache


def _bits(tree: Any) -> list[bytes]:
    found = [
        np.array(it.view(mx.uint16) if it.dtype == mx.bfloat16 else it).tobytes()
        for _, it in tree_flatten(tree)
        if isinstance(it, mx.array)
    ]
    return found


def _content(cache: Sequence[Any]) -> list[Any]:
    """Of one reply: what is in its caches, not how they keep it"""
    return [it.state if hasattr(it, "history") else it.cache for it in cache]


def _pass(
    model: Model, tokens: list[list[int]], caches: list[Any]
) -> tuple[mx.array, rows.Pass]:
    inner = model.model
    flat = mx.array([[it for of in tokens for it in of]])
    hidden = mx.tile(inner.embed_tokens(flat), (1, 1, inner.args.hc_count))
    hidden, went, _ = rows.run_layers(inner.layers, hidden, tokens, caches)
    return hidden, went


def _logits(model: Model, hidden: mx.array) -> mx.array:
    final = rows.mix_down(model.model.hyper_connection_mixer, hidden)
    return rows.project(model.language_model.lm_head, final)


def test_a_layout_and_back() -> None:
    x = mx.arange(12).reshape(1, 6, 2)
    for counts in ((6,), (3, 3), (1, 4, 1), (2, 3, 1)):
        layout = Layout(counts)
        apart = layout.apart(x)
        assert apart.shape == (len(counts), max(counts), 2)
        for reply, (start, stop) in enumerate(layout.spans()):
            assert mx.array_equal(apart[reply, : stop - start], x[0, start:stop])
        assert mx.array_equal(layout.together(apart), x)


# Prompts that are shorter than what the sparse attention reads (64 tokens), at its edge, and longer
PROMPTS = ([61, 90, 130], [62, 63, 200], [3, 64, 65])


@pytest.mark.parametrize("lengths", PROMPTS)
@pytest.mark.parametrize("counts", [(1, 1, 1), (4, 4, 4), (1, 4, 2), (3, 1, 4)])
def test_every_row_is_what_it_is_alone(
    model: Model, lengths: list[int], counts: tuple[int, ...]
) -> None:
    prompts = [_tokens(length, seed) for seed, length in enumerate(lengths)]
    after = [_tokens(9, 100 + seed) for seed in range(len(prompts))]

    # Each token by itself, with mlx-lm's own code
    logits: list[list[bytes]] = []
    contents: list[list[list[bytes]]] = []
    for prompt, own in zip(prompts, after, strict=True):
        cache = _read(model, prompt)
        logits.append([])
        contents.append([])
        for token in own:
            logits[-1] += _bits([model(mx.array([[token]]), cache=cache)[0, -1]])
            contents[-1].append(
                _bits(
                    _content(
                        [
                            it.extract(0) if not hasattr(it, "history") else it.share()
                            for it in cache
                        ]
                    )
                )
            )

    caches = _merge_caches([_read(model, prompt) for prompt in prompts])
    done = [0] * len(prompts)
    # How many rows stand of each pass: all, one, all but one
    for stands in (lambda n: n, lambda _: 1, lambda n: max(1, n - 1)):
        tokens = [
            own[at : at + count]
            for own, at, count in zip(after, done, counts, strict=True)
        ]
        hidden, went = _pass(model, tokens, caches)
        written = _logits(model, hidden)[0]
        for reply, (start, stop) in enumerate(Layout(counts).spans()):
            assert (
                _bits([written[r] for r in range(start, stop)])
                == logits[reply][done[reply] : done[reply] + stop - start]
            ), f"reply {reply}"
        full = [
            _bits(_content(went.extract(reply, count)))
            for reply, count in enumerate(counts)
        ]
        for reply, count in enumerate(counts):
            assert full[reply] == contents[reply][done[reply] + count - 1]
        taken = [stands(count) for count in counts]
        went.settle(taken)
        done = [at + n for at, n in zip(done, taken, strict=True)]
        for reply in range(len(prompts)):
            left = _content([it.extract(reply) for it in caches])
            assert _bits(left) == contents[reply][done[reply] - 1], f"reply {reply}"
