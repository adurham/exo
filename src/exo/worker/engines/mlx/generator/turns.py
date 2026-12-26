# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportAny=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Replies in groups that take turns on the two halves of a model split by layers (adurham fork).

A step of a reply goes through the first node's layers, then through the second one's. With all
replies in one batch, each node therefore waits half of the time. In two groups, the first node
works on the next step of one of them while the second node ends that of the other.

That needs no more than an order: a group's step is started, and before anybody waits for what
comes of it, the other group's. Both ranks do it in the same order, as everything else."""

import copy
import os
from functools import partial
from typing import Any, Final, Protocol, cast, final, runtime_checkable

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import GenerationBatch, _merge_caches

from exo.worker.engines.mlx.model_layout import text_transformer

# How many groups. 1: all replies in one batch, as with any other model. The ranks need the same
GROUPS: Final = "EXO_PP_GROUPS"

# What a GenerationBatch has one of for each of its replies, besides the caches and arrays
_OF_EACH: Final = (
    "uids",
    "tokens",
    "samplers",
    "logits_processors",
    "max_tokens",
    "stop_sequences",
    "_token_context",
    "_num_tokens",
    "_matchers",
)


@runtime_checkable
class SplitByLayers(Protocol):
    """The text transformer of a model whose layers are on two nodes, one after the other. Both
    nodes make the same calls in the same order."""

    is_first: bool

    def write(
        self, model: nn.Module, rows: mx.array, cache: list[Any], *, on_both: bool
    ) -> mx.array | None:
        """The logits after a token of each reply: on the second node, or `on_both`, else None"""
        ...

    def from_the_second(
        self, tokens: mx.array | None, count: int
    ) -> tuple[mx.array, int]:
        """`count` tokens that the second node has chosen, on both (the first one has none), and
        the number of the exchange that they come with"""
        ...

    def check(self, exchange: int) -> None:
        """Raises if the two nodes haven't meant the same thing with each of the exchanges up to
        this one, for which it waits"""
        ...


def split_by_layers(model: nn.Module) -> SplitByLayers | None:
    inner = text_transformer(model)
    return inner if isinstance(inner, SplitByLayers) else None


def groups_of_split() -> int:
    """In how many groups the replies of a model split by layers are written"""
    return max(1, int(os.environ.get(GROUPS, "2")))


def groups_of(model: nn.Module) -> int:
    return 1 if split_by_layers(model) is None else groups_of_split()


def is_alone(batch: GenerationBatch) -> bool:
    """Whether no other group takes turns with this one"""
    return not getattr(batch, "has_company", False)


@final
class Turns(GenerationBatch):
    """The groups, as the one batch of all replies that mlx-lm's BatchGenerator takes them for. A
    reply's index in it is counted through the groups."""

    # Not GenerationBatch's __init__: what it sets are the groups' own
    def __init__(self, model: nn.Module, fallback_sampler: Any, groups: int) -> None:
        self._new_group = partial(GenerationBatch.empty, model, fallback_sampler)
        self.groups: list[GenerationBatch] = [self._new_group() for _ in range(groups)]

    def __len__(self) -> int:
        return sum(len(group) for group in self.groups)

    def __getattr__(self, name: str) -> list[Any]:
        if name not in _OF_EACH:
            raise AttributeError(name)
        return [
            it for group in self.groups for it in cast(list[Any], getattr(group, name))
        ]

    @property
    def prompt_cache(self) -> list[Any]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return [entry for group in self.groups for entry in group.prompt_cache]

    def extract_cache(self, idx: int) -> list[Any]:
        for group in self.groups:
            if idx < len(group):
                return group.extract_cache(idx)
            idx -= len(group)
        raise IndexError(idx)

    def extend(self, batch: GenerationBatch) -> None:
        min(self.groups, key=len).extend(batch)
        self._level()

    def filter(self, keep: list[int]) -> None:
        start = 0
        for group in self.groups:
            stop = start + len(group)
            stay = [idx - start for idx in keep if start <= idx < stop]
            if len(stay) < len(group):
                group.filter(stay)
            start = stop
        self._level()

    def next(self) -> list[GenerationBatch.Response]:
        """One more token of every reply"""
        busy = [group for group in self.groups if len(group)]
        responses: list[GenerationBatch.Response] = []
        for group in busy:
            group.has_company = len(busy) > 1  # pyright: ignore[reportAttributeAccessIssue]
            responses += group.next()
        self._level()
        return responses

    def _level(self) -> None:
        """Groups of one size: a node is idle for as long as the other has more to do. And one
        that its last reply has left, whether it was done or cancelled, makes room for a new one:
        mlx-lm keeps things of its last step in it, and would put the next reply's behind them."""
        self.groups = [
            self._new_group() if _is_used_up(group) else group for group in self.groups
        ]
        while True:
            least, most = min(self.groups, key=len), max(self.groups, key=len)
            if len(most) - len(least) < 2:
                return
            least.extend(_take_last(most))


def _is_used_up(group: GenerationBatch) -> bool:
    return not len(group) and group._current_tokens is not None


def _take_last(group: GenerationBatch) -> GenerationBatch:
    """Takes a group's last reply out of it, as a group of its own. Its next token may not be
    computed yet: it stays part of that step."""
    last = len(group) - 1
    one = copy.copy(group)
    one._awake = None  # pyright: ignore[reportAttributeAccessIssue]
    one.prompt_cache = _merge_caches([group.extract_cache(last)])
    for name in _OF_EACH:
        setattr(one, name, [getattr(group, name)[last]])
    one._current_tokens, one._current_logprobs = None, []
    assert group._next_tokens is not None
    one._next_tokens = group._next_tokens[last:]
    one._next_logprobs = [group._next_logprobs[last]]
    group.filter(list(range(last)))
    return one
