# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportAny=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Qwen4 as drafting.py wants it (adurham fork): whole, or one node's layers. How it writes is in
rows.py, how it guesses in draft.py, and what goes from one node to the other in pipeline.py."""

import os
import zlib
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, Final, cast, final

import mlx.core as mx
import mlx.nn as nn
from loguru import logger
from mlx_lm.models import qwen4_moe  # pyright: ignore[reportAttributeAccessIssue]
from mlx_lm.models.qwen4_moe import Model as Qwen4MoeModel
from mlx_lm.models.qwen4_moe import Qwen4GatedResidual, Qwen4Model, Qwen4TextModel

from exo.worker.engines.mlx.generator.awake import Awake, keep_busy
from exo.worker.engines.mlx.generator.drafting import News, Writer, Written
from exo.worker.engines.mlx.generator.turns import split_by_layers
from exo.worker.engines.mlx.models.qwen4 import draft, rows
from exo.worker.engines.mlx.models.qwen4.draft import DraftHead, LastCache
from exo.worker.engines.mlx.models.qwen4.exchanges import What
from exo.worker.engines.mlx.models.qwen4.pipeline import Stage, StagedTextModel
from exo.worker.engines.mlx.patches.opt_batch_gen import uncut_command_buffers

# How many tokens it may guess for each reply and step, 0 to 3. 0: replies are written one token a
# step, but still so that nobody's depend on who is written beside him
DRAFTS: Final = "EXO_QWEN4_DRAFTS"
MOST: Final = 3


def drafts() -> int:
    return min(MOST, max(0, int(os.environ.get(DRAFTS, str(MOST)))))


# --- Prompts, which the head reads, too


def head_rows(cache: Sequence[Any] | None) -> LastCache | None:
    """The cache of one prompt that has the head's rows"""
    for entry in reversed(cache or ()):
        of_one = cast(list[Any], getattr(entry, "rows", [entry]))
        if len(of_one) == 1 and isinstance(of_one[0], LastCache):
            return of_one[0]
    return None


def read_prompt(
    head: DraftHead, hidden: mx.array, tokens: mx.array, cache: Sequence[Any] | None
) -> None:
    """What the model's last layer made of `tokens`, for the head"""
    last = head_rows(cache)
    if last is None:
        return
    head.read(last.draft, hidden, tokens)
    # Whoever has the model's rows computed gets the head's, too
    kv = cast(list[mx.array], last.history.kv)
    kv[0] = mx.depends(kv[0], last.draft.arrays())


def _with_last(caches: list[Any]) -> list[Any]:
    """A new prompt's caches, with a place for the head's rows"""
    for index in reversed(range(len(caches))):
        if hasattr(caches[index], "history"):
            caches[index] = LastCache()
            break
    return caches


class _TextModel(Qwen4TextModel):
    def make_cache(self) -> list[Any]:
        return _with_last(super().make_cache())


class _StagedTextModel(StagedTextModel):
    def make_cache(self) -> list[Any]:
        return _with_last(super().make_cache())


class _Mixer(Qwen4GatedResidual):
    """Behind the last layer. Remembers what it has got"""

    def __call__(self, hyper_input: mx.array) -> mx.array:
        self.__dict__["seen"] = hyper_input
        return super().__call__(hyper_input)


class _Model(Qwen4Model):
    head: DraftHead

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: mx.array | None = None,
        mask: mx.array | None = None,
        cache: list[Any] | None = None,
        position_ids: mx.array | None = None,
    ) -> mx.array:
        out = super().__call__(inputs, inputs_embeds, mask, cache, position_ids)
        # A padded batch is read one prompt after the other: those calls have taken it
        hidden = cast(mx.array | None, self.hyper_connection_mixer.__dict__.pop("seen", None))
        if hidden is not None:
            read_prompt(self.head, hidden, inputs, cache)
        return out


# --- Writing


def _start(inner: Qwen4Model, tokens: Sequence[Sequence[int]]) -> mx.array:
    flat = mx.array([[token for own in tokens for token in own]], dtype=mx.int32)
    return mx.tile(inner.embed_tokens(flat), (1, 1, inner.args.hc_count))


def _guess(head: DraftHead, news: Sequence[News], count: int) -> tuple[mx.array, mx.array]:
    found: list[draft.News] = []
    for it in news:
        own = cast(LastCache, it.cache[-1]).draft
        parts = [
            (own.open if hidden is None else hidden, tokens)
            for hidden, tokens in it.parts
        ]
        known = [(hidden, tokens) for hidden, tokens in parts if hidden is not None]
        found.append(
            draft.News(
                own,
                mx.concatenate([hidden for hidden, _ in known], axis=1),
                [token for _, tokens in known for token in tokens],
            )
        )
    return head.guess(found, count)


@final
class WholeWriter:
    chooses = True
    is_split = False

    def __init__(self, model: Qwen4MoeModel, head: DraftHead | None) -> None:
        self.model: nn.Module = model
        self._inner = cast(Qwen4Model, model.model)
        self._lm_head = cast(nn.Module, model.language_model.lm_head)
        self._head = head
        first, every = self._inner.ple_idx, qwen4_moe._EVAL_EVERY
        self._marks = range(first, len(self._inner.layers), every) if every else ()

    def write(
        self, tokens: Sequence[Sequence[int]], caches: list[Any], *, on_both: bool
    ) -> Written:
        hidden, went, _ = rows.run_layers(
            self._inner.layers,
            _start(self._inner, tokens),
            tokens,
            caches,
            marks=self._marks,
        )
        final = rows.mix_down(self._inner.hyper_connection_mixer, hidden)
        return Written(went, rows.project(self._lm_head, final)[0], hidden)

    def tell(self, words: list[int] | None, count: int) -> list[int]:
        assert words is not None and len(words) == count
        return words

    def guess(self, news: Sequence[News], count: int) -> tuple[mx.array, mx.array]:
        assert self._head is not None
        return _guess(self._head, news, count)

    def scope(self) -> AbstractContextManager[object]:
        return nullcontext()

    def rest(self, *, alone: bool) -> None: ...


@final
class HalfWriter:
    """One node of a Qwen4 that is split by layers (pipeline.py). The second one has the logits, and
    the head."""

    is_split = True

    def __init__(self, model: Qwen4MoeModel, head: DraftHead | None) -> None:
        self.model: nn.Module = model
        self._stage = cast(Stage, model.model)
        self._lm_head = cast(nn.Module, model.language_model.lm_head)
        self._head = head
        self.chooses = not self._stage.is_first
        layers, every = len(self._stage.layers), qwen4_moe._EVAL_EVERY
        # On the first node the GPU gets the very first layer alone, while the host looks up the
        # n-grams for the second
        first = self._stage.ple_idx if self._stage.is_first else 0
        self._marks = {0, *range(first, layers, every)} if every else set[int]()
        self._awake = Awake(is_first=self._stage.is_first)
        self._about = 0

    def write(
        self, tokens: Sequence[Sequence[int]], caches: list[Any], *, on_both: bool
    ) -> Written:
        stage, exchanges = self._stage, self._stage.exchanges
        self._about = zlib.crc32(repr([list(own) for own in tokens]).encode())
        count = sum(len(own) for own in tokens)
        size = stage.args.hidden_size
        at_cut = (1, count, stage.args.hc_count * size)
        final: mx.array | None = None
        if stage.is_first:
            hidden, went, _ = rows.run_layers(
                stage.layers,
                _start(stage, tokens),
                tokens,
                caches,
                marks=sorted(self._marks),
            )
            exchanges.on_both(What.CUT, hidden, at_cut, stage.cut_dtype, self._about)
            if not on_both:
                return Written(went, None, None)
            final = exchanges.on_both(
                What.FINAL, None, (1, count, size), stage.final_dtype, self._about
            )
            return Written(went, rows.project(self._lm_head, final)[0], None)
        came = exchanges.on_both(
            What.CUT, None, at_cut, stage.cut_dtype, self._about
        )
        hidden, went, parts = rows.run_layers(
            stage.layers, came, tokens, caches, marks=sorted(self._marks), waits=True
        )
        final = rows.mix_down(stage.hyper_connection_mixer, hidden)
        if on_both:
            exchanges.on_both(
                What.FINAL, final, (1, count, size), stage.final_dtype, self._about
            )
        logits = rows.project(self._lm_head, final)[0]
        return Written(went, logits, hidden, parts)

    def tell(self, words: list[int] | None, count: int) -> list[int]:
        exchanges = self._stage.exchanges
        mine = None if words is None else mx.array(words, dtype=mx.uint32)
        both = exchanges.on_both(What.TOKENS, mine, (count,), mx.uint32, self._about)
        if words is not None:
            # It knows them. What came before has to have been meant for it, though
            exchanges.check(exchanges.count - 1)
            # Now the first node does its half
            keep_busy(self._awake.busy_for)
            return words
        mx.eval(both)
        exchanges.check(exchanges.count)
        return cast(list[int], both.tolist())

    def guess(self, news: Sequence[News], count: int) -> tuple[mx.array, mx.array]:
        assert self._head is not None
        return _guess(self._head, news, count)

    def scope(self) -> AbstractContextManager[object]:
        return uncut_command_buffers()

    def rest(self, *, alone: bool) -> None:
        self._awake.step(alone=alone)
        if self._stage.is_first:
            # Behind its half comes the second node's
            keep_busy(self._awake.busy_for)


# --- Which one


def writer_for(model: nn.Module, directory: Path, count: int) -> tuple[Writer, bool]:
    """How this Qwen4 writes replies, and whether this node has a head to guess with, if it needs
    one. From now on its prompts are read for the head, too."""
    assert isinstance(model, Qwen4MoeModel)
    is_split = split_by_layers(model) is not None
    needs_head = count > 0 and not (is_split and cast(Stage, model.model).is_first)
    head = draft.load(directory, model) if needs_head else None
    if head is not None:
        mx.eval(head.parameters())
        inner, text = model.model, model.language_model
        if is_split:
            text.__class__ = _StagedTextModel
            cast(Stage, inner).reads = lambda *it: read_prompt(head, *it)
        else:
            text.__class__ = _TextModel
            inner.__class__ = _Model
            cast(_Model, inner).head = head
            inner.hyper_connection_mixer.__class__ = _Mixer
        size = sum(it.nbytes for it in head.parameters()) / 2**30
        logger.info(f"Qwen4's draft head is loaded ({size:.1f} GiB)")
    kind = HalfWriter if is_split else WholeWriter
    return kind(model, head), head is not None or not needs_head
