# pyright: reportAny=false, reportUnknownMemberType=false, reportUnknownVariableType=false
"""The first node of a model split by layers computes its half of a step before it knows the token
(adurham fork).

While a single reply is written, the first node has nothing to do for half of the time: the second
one computes its layers and chooses the next token. So the first one guesses that token, and
computes its own layers for it. If the guess was right, which it learns when the token comes, its
half of the next step is there already: that step takes half as long. If not, nothing is lost but
some electricity.

A guess can't change an answer. It is worked out with caches of its own, and the reply's own ones
don't see that; it is handed over only if it is for the very token that has been chosen, and then it
is what would have been computed otherwise, from the same numbers. And it lives no longer than one
call of the step: whatever joins, leaves or ends does so in between.
"""

import copy
import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Final, final

import mlx.core as mx

# 1: the first node guesses. (The second one needs to know nothing of it)
GUESS: Final = "EXO_PP_GUESS"
# So many of a prompt's last tokens are looked at: a dictionary of them takes some ms to make
_LOOKED_AT: Final = 16_384


def guesses() -> bool:
    return os.environ.get(GUESS, "0") == "1"


@final
class Guesser:
    """The next token of a text: the one that came the last time after the same two, or after the
    same one. Many replies repeat a lot of what they are about: code, names, JSON."""

    def __init__(self, prompt: Iterable[int]) -> None:
        self._two, self._one = -1, -1
        self._after_two: dict[tuple[int, int], int] = {}
        self._after_one: dict[int, int] = {}
        self.read(prompt)

    def read(self, tokens: Iterable[int]) -> None:
        two, one = self._two, self._one
        for token in tokens:
            self._after_two[two, one] = token
            self._after_one[one] = token
            two, one = one, token
        self._two, self._one = two, one

    def guess(self) -> int | None:
        likely = self._after_two.get((self._two, self._one))
        return self._after_one.get(self._one) if likely is None else likely


@dataclass
class Tally:
    """Of all guesses of this process"""

    right: int = 0
    wrong: int = 0


TALLY: Final = Tally()


def guesser_of(prompt: mx.array) -> Guesser:
    return Guesser(prompt[-_LOOKED_AT:].tolist())  # pyright: ignore[reportArgumentType]


@dataclass
class Ahead:
    """The first node's half of a step for a token that is a guess"""

    token: int
    half: mx.array
    cache: list[Any]


def copies(cache: list[Any]) -> list[Any]:
    """Caches with the same content, which then go their own way. Nothing big is copied: keys and
    values are shared up to here (`share` of mlx-lm's QSA caches), and the other states are arrays
    that a step replaces. But it counts in place, in arrays that are therefore needed twice."""
    return [
        entry.share() if hasattr(entry, "share") else _copy_of_arrays(entry)
        for entry in cache
    ]


def _copy_of_arrays(entry: Any) -> Any:
    other = copy.copy(entry)
    other.cache = list(entry.cache)
    for name in ("left_padding", "lengths"):
        counts = getattr(entry, name)
        setattr(other, name, None if counts is None else mx.array(counts))
    return other
