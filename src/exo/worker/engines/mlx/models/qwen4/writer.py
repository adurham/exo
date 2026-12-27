# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportAny=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Qwen4 as drafting.py wants it (adurham fork): whole, or one node's layers. How it writes is in
rows.py, how it guesses in draft.py, and what goes from one node to the other in pipeline.py."""

import os
import time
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
from exo.worker.engines.mlx.generator.drafting import News, Unread, Writer, Written
from exo.worker.engines.mlx.generator.turns import split_by_layers
from exo.worker.engines.mlx.models.qwen4 import draft, rows
from exo.worker.engines.mlx.models.qwen4.draft import (
    DraftHead,
    DraftRows,
    LastCache,
)
from exo.worker.engines.mlx.models.qwen4.exchanges import What
from exo.worker.engines.mlx.models.qwen4.pipeline import Stage, StagedTextModel
from exo.worker.engines.mlx.patches.opt_batch_gen import uncut_command_buffers

# How many tokens the head may guess for each reply and step: 1 to 3. 0, or not set: none of this is
# used. (EXO_SPECULATIVE, for the drafts of other models, says nothing about these)
DRAFTS: Final = "EXO_QWEN4_DRAFTS"
MOST: Final = 3


def drafts() -> int:
    return min(MOST, max(0, int(os.environ.get(DRAFTS, "0"))))


# --- Per-stage timing of a split Qwen4 (temporary study instrument)
#
# EXO_QWEN4_STAGE_TRACE=1: each node times its own parts of a step in ms - its layers, the LM head,
# the draft head, and the waits at the hand-overs (the mx.eval of an exchange's result) - and logs
# one line every _STAGE_EVERY steps. Every timed boundary is mx.eval()'d first, so the clock covers
# the GPU work and not the graph build. Off (unset), all of it is one resolved bool test.
_STAGE_TRACE: Final = os.environ.get("EXO_QWEN4_STAGE_TRACE", "0") == "1"
_STAGE_EVERY: Final = 32


class _StageTimer:
    """Milliseconds per named part of a step on this node, one log line every _STAGE_EVERY steps."""

    __slots__ = ("rank", "totals", "steps")

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.totals: dict[str, float] = {}
        self.steps = 0

    def add(self, name: str, since: float) -> float:
        now = time.perf_counter()
        self.totals[name] = self.totals.get(name, 0.0) + (now - since) * 1000.0
        return now

    def done(self) -> None:
        self.steps += 1
        if self.steps % _STAGE_EVERY:
            return
        n = _STAGE_EVERY
        parts = " ".join(
            f"{name}={total / n:.2f}ms" for name, total in self.totals.items()
        )
        logger.info(f"[STAGE_PROF qwen4 R{self.rank} x{n}] {parts}")
        self.totals = {}


# --- Prompts, which the head reads, too


def head_rows(cache: Sequence[Any] | None) -> LastCache | None:
    """The cache of one prompt that has the head's rows"""
    for entry in reversed(cache or ()):
        of_one = cast(list[Any], getattr(entry, "rows", [entry]))
        if len(of_one) == 1 and isinstance(of_one[0], LastCache):
            return of_one[0]
    return None


def _tie(last: LastCache) -> None:
    """Whoever has the model's rows computed gets the head's, too"""
    kv = cast(list[mx.array], last.history.kv)
    kv[0] = mx.depends(kv[0], last.draft.arrays())


def read_prompt(
    head: DraftHead, hidden: mx.array, tokens: mx.array, cache: Sequence[Any] | None
) -> None:
    """What the model's last layer made of `tokens`, for the head"""
    last = head_rows(cache)
    if last is None:
        return
    head.read(last.draft, hidden, tokens)
    _tie(last)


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
        hidden = cast(
            mx.array | None, self.hyper_connection_mixer.__dict__.pop("seen", None)
        )
        if hidden is not None:
            read_prompt(self.head, hidden, inputs, cache)
        return out


# --- Writing


def _marks(layers: int, first: int) -> list[int]:
    """Behind which layers the GPU gets what there is. The very first one alone: it has something to
    do then while the host looks up the n-grams for the layer `first`"""
    every = qwen4_moe._EVAL_EVERY
    return sorted({0, *range(first, layers, every)}) if every else []


def _start(inner: Qwen4Model, tokens: Sequence[Sequence[int]]) -> mx.array:
    flat = mx.array([[token for own in tokens for token in own]], dtype=mx.int32)
    return mx.tile(inner.embed_tokens(flat), (1, 1, inner.args.hc_count))


def _pairs(
    own: DraftRows, parts: Sequence[Unread]
) -> tuple[mx.array | None, list[int]]:
    """Hidden states of the model, and the token behind each"""
    known = [
        (there, tokens)
        for hidden, tokens in parts
        if (there := own.open if hidden is None else hidden) is not None
    ]
    if not known:
        return None, []
    return (
        mx.concatenate([hidden for hidden, _ in known], axis=1),
        [token for _, tokens in known for token in tokens],
    )


def _guess(
    head: DraftHead, news: Sequence[News], count: int
) -> tuple[mx.array, mx.array]:
    found: list[draft.News] = []
    for it in news:
        own = cast(LastCache, it.cache[-1]).draft
        hidden, tokens = _pairs(own, it.parts)
        assert hidden is not None, "a guess needs a token that the model has read"
        found.append(draft.News(own, hidden, tokens))
    return head.guess(found, count)


def _complete(
    head: DraftHead | None, cache: list[Any], parts: Sequence[Unread], last: mx.array
) -> None:
    there = head_rows(cache)
    if head is None or there is None:
        return
    hidden, tokens = _pairs(there.draft, parts)
    if hidden is None:
        hidden = last[:, :0]
    head.complete(there.draft, hidden, mx.array([tokens], dtype=mx.int32), last)
    _tie(there)


@final
class WholeWriter:
    chooses = True
    is_split = False

    def __init__(self, model: Qwen4MoeModel, head: DraftHead | None) -> None:
        self.model: nn.Module = model
        self._inner = cast(Qwen4Model, model.model)
        self._lm_head = cast(nn.Module, model.language_model.lm_head)
        self._head = head
        self._marks = _marks(len(self._inner.layers), self._inner.ple_idx)

    def start(self) -> None:
        if self._head is None:
            return
        self.model.language_model.__class__ = _TextModel
        self._inner.__class__ = _Model
        cast(_Model, self._inner).head = self._head
        self._inner.hyper_connection_mixer.__class__ = _Mixer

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

    def complete(
        self, cache: list[Any], parts: Sequence[Unread], last: mx.array
    ) -> None:
        _complete(self._head, cache, parts, last)

    def guess(self, news: Sequence[News], count: int) -> tuple[mx.array, mx.array]:
        assert self._head is not None
        return _guess(self._head, news, count)

    def scope(self) -> AbstractContextManager[object]:
        return nullcontext()

    def between(self, *, rows: int, then: int, alone: bool) -> None: ...

    def rest(self) -> None: ...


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
        first = self._stage.ple_idx if self._stage.is_first else 0
        self._marks = _marks(len(self._stage.layers), first)
        self._awake = Awake(is_first=self._stage.is_first)
        self._about = 0
        self._timer = (
            _StageTimer(0 if self._stage.is_first else 1) if _STAGE_TRACE else None
        )

    def start(self) -> None:
        if (head := self._head) is not None:
            self.model.language_model.__class__ = _StagedTextModel
            self._stage.reads = lambda *it: read_prompt(head, *it)

    def write(
        self, tokens: Sequence[Sequence[int]], caches: list[Any], *, on_both: bool
    ) -> Written:
        stage, exchanges = self._stage, self._stage.exchanges
        timer = self._timer
        since = time.perf_counter() if timer is not None else 0.0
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
                marks=self._marks,
            )
            if timer is not None:
                mx.eval(hidden)
                since = timer.add("layers", since)
            exchanges.on_both(What.CUT, hidden, at_cut, stage.cut_dtype, self._about)
            if not on_both:
                if timer is not None:
                    timer.done()
                return Written(went, None, None)
            final = exchanges.on_both(
                What.FINAL, None, (1, count, size), stage.final_dtype, self._about
            )
            if timer is not None:
                mx.eval(final)
                since = timer.add("wait_final", since)
            out = rows.project(self._lm_head, final)[0]
            if timer is not None:
                mx.eval(out)
                timer.add("lm_head", since)
                timer.done()
            return Written(went, out, None)
        came = exchanges.on_both(What.CUT, None, at_cut, stage.cut_dtype, self._about)
        if timer is not None:
            mx.eval(came)
            since = timer.add("wait_cut", since)
        hidden, went, parts = rows.run_layers(
            stage.layers, came, tokens, caches, marks=self._marks, waits=True
        )
        if timer is not None:
            mx.eval(hidden)
            since = timer.add("layers", since)
        final = rows.mix_down(stage.hyper_connection_mixer, hidden)
        if on_both:
            exchanges.on_both(
                What.FINAL, final, (1, count, size), stage.final_dtype, self._about
            )
        logits = rows.project(self._lm_head, final)[0]
        if timer is not None:
            mx.eval(logits)
            timer.add("lm_head", since)
            timer.done()
        return Written(went, logits, hidden, parts)

    def tell(self, words: list[int] | None, count: int) -> list[int]:
        exchanges = self._stage.exchanges
        timer = self._timer
        since = time.perf_counter() if timer is not None else 0.0
        mine = None if words is None else mx.array(words, dtype=mx.uint32)
        both = exchanges.on_both(What.TOKENS, mine, (count,), mx.uint32, self._about)
        if words is not None:
            # It knows them. What came before has to have been meant for it, though
            exchanges.check(exchanges.count - 1)
            if timer is not None:
                timer.add("tell", since)
            return words
        mx.eval(both)
        exchanges.check(exchanges.count)
        told = cast(list[int], both.tolist())
        if timer is not None:
            timer.add("tell_wait", since)
        return told

    def complete(
        self, cache: list[Any], parts: Sequence[Unread], last: mx.array
    ) -> None:
        timer = self._timer
        if timer is None:
            _complete(self._head, cache, parts, last)
            return
        since = time.perf_counter()
        _complete(self._head, cache, parts, last)
        timer.add("complete", since)

    def guess(self, news: Sequence[News], count: int) -> tuple[mx.array, mx.array]:
        assert self._head is not None
        timer = self._timer
        if timer is None:
            return _guess(self._head, news, count)
        since = time.perf_counter()
        best, likely = _guess(self._head, news, count)
        mx.eval(best, likely)
        timer.add("draft", since)
        return best, likely

    def scope(self) -> AbstractContextManager[object]:
        return uncut_command_buffers()

    def between(self, *, rows: int, then: int, alone: bool) -> None:
        # Only between steps of one token, as without drafts. With four the loop would be 10 ms long.
        # In some texts the GPU had a lower clock then, the loop took twice as long, and the step 34
        # ms in place of 24 (2026-12-26). Without it these steps are 0.4 ms longer at most
        self._awake.step(alone=alone and rows == then == 1)
        if self.chooses:
            # The first node does its half now
            keep_busy(self._awake.busy_for)

    def rest(self) -> None:
        if not self.chooses:
            # Behind its half comes the second node's
            keep_busy(self._awake.busy_for)


# --- Which one


def writer_for(model: nn.Module, directory: Path) -> Writer | None:
    """How this Qwen4 writes replies with drafts. None: this node has to guess, and there is no
    head in the model's directory."""
    assert isinstance(model, Qwen4MoeModel)
    is_split = split_by_layers(model) is not None
    if is_split and cast(Stage, model.model).is_first:
        return HalfWriter(model, None)
    if (head := draft.load(directory, model)) is None:
        return None
    mx.eval(head.parameters())
    size = sum(it.nbytes for it in head.parameters()) / 2**30
    logger.info(f"Qwen4's draft head is loaded ({size:.1f} GiB)")
    return HalfWriter(model, head) if is_split else WholeWriter(model, head)
