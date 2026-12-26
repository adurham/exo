# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportAny=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Replies written with drafts: several tokens a step, and the same ones as without (adurham fork).

After each step a small head guesses the next tokens of every reply. The next step computes them
beside the token that is certain, and says for each what the model would have written there. As far
as the guesses are that, they are written, and one more token with them. The rest is thrown away.

The model computes each row of a step as if it came alone (`Writer`), so what a reply says depends
neither on its guesses nor on who is written beside it: not its tokens, nor their log-probabilities,
nor what it leaves in its caches. What changes is only how many steps it takes.

A guess costs something, right or wrong: its row in the step. So only those are checked that are
likely enough to be worth it, by what the head thinks of them (`Costs`): with one reply nearly all,
with eight only the safe ones.

`Drafted` is what mlx-lm's BatchGenerator takes for its one batch of all replies. Its groups take
turns on the two halves of a model that is split by layers, as those of turns.py do. Everything that
decides what a node does next is the same on both: the second one tells the first one what has been
written and what to check next."""

import copy
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, Final, Protocol, cast, final

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.generate import (
    GenerationBatch,
    StopSequences,
    _extend_cache,
    _merge_caches,
)
from mlx_lm.sample_utils import greedy_sampler

type Sampler = Callable[[mx.array], mx.array]
type Processor = Callable[[Any, mx.array], mx.array]
# Some of a reply's tokens, with what the head needs of the token before each. None: that is still
# in the reply's caches, from its prompt
type Unread = tuple[mx.array | None, list[int]]

# What the second node tells the first one of each reply, besides the guesses: how many were right,
# the token behind these, and how many to check next
_WORDS: Final = 3
# As ExoBatchGenerator has it for a request without one
_NO_SEED: Final = 42
# How many guesses say whether they pay for a reply, how much less each older one counts, and for how
# many steps the head isn't asked if they don't
_TRIES: Final = 12
_FORGETS: Final = 0.95
_FIRST_REST: Final = 16
_LONGEST_REST: Final = 64
# What a row costs in a group that has fewer than the other one, and in one that has more
_WITH_THE_OTHER: Final = 0.5
_ALONE: Final = 1.5
# So many parts of a step keep the GPU busy until the host has told the other node what it knows
_FOR_NOW: Final = 3


@dataclass
class Token(GenerationBatch.Response):
    """One more token of a reply"""

    # Of the reply's guesses so far: how many have been checked, and how many are in its answer
    checked: int = 0
    right: int = 0


class Went(Protocol):
    """A step whose rows don't all have to stand"""

    def settle(self, taken: Sequence[int]) -> None:
        """So many rows of each reply stand: its caches are what they are after these"""
        ...

    def extract(self, reply: int, taken: int) -> list[Any]:
        """A reply's caches after so many of its rows, before `settle`"""
        ...


@dataclass(frozen=True)
class Written:
    """What a step makes. All of it may still have to be computed."""

    went: Went
    # [rows, tokens], on the node that chooses, and on both if somebody wants to see them
    logits: mx.array | None
    # Of each row, what the head needs for its guesses: only on the node that chooses
    hidden: mx.array | None
    # Parts of it, in the order in which the GPU should get them
    parts: Sequence[mx.array] = ()


@dataclass(frozen=True)
class News:
    """What a reply has got since its last guesses. `cache`: its caches of the layers that attend"""

    cache: list[Any]
    parts: Sequence[Unread]


class Writer(Protocol):
    """A model that computes each row as if it came alone, or one node's half of it. Both nodes
    make the same calls in the same order."""

    model: nn.Module
    # Whether this node has the end of the model, and with it the logits
    chooses: bool
    # Whether there is another node
    is_split: bool

    def start(self) -> None:
        """From now on prompts are read for the head, too"""
        ...

    def write(
        self, tokens: Sequence[Sequence[int]], caches: list[Any], *, on_both: bool
    ) -> Written: ...

    def tell(self, words: list[int] | None, count: int) -> list[int]:
        """`count` numbers that the node which chooses has, on both"""
        ...

    def guess(self, news: Sequence[News], count: int) -> tuple[mx.array, mx.array]:
        """The next `count` tokens of each reply [replies, count], and how likely the head finds
        each. Only on the node that chooses."""
        ...

    def complete(
        self, cache: list[Any], parts: Sequence[Unread], last: mx.array
    ) -> None:
        """A reply is over. What the head hasn't seen of it, for the caches that it leaves, and
        what it needs of the last token. Only on the node that chooses."""
        ...

    def scope(self) -> AbstractContextManager[object]:
        """What everything is computed in"""
        ...

    def between(self, *, rows: int, then: int, alone: bool) -> None:
        """A step with so many rows is over, and the next one of these replies has `then`"""
        ...

    def rest(self) -> None:
        """This node has started all that it can, before it waits for the other one"""
        ...


@final
class Luck:
    """Whether guessing pays for a reply that has its steps to itself. It costs time, right or wrong,
    and there are texts that the head can't guess. Then it stops for some steps, and tries again.
    (Beside others the head is asked anyway, and what is checked is what is likely enough)"""

    def __init__(self) -> None:
        # Of the last guesses, the older ones for less: how often, how many were checked, and right
        self._rounds = self._checked = self._right = 0.0
        self._since, self._rests, self._next_rest = 0, 0, _FIRST_REST

    def saw(self, checked: int, right: int) -> None:
        self._rounds = self._rounds * _FORGETS + 1
        self._checked = self._checked * _FORGETS + checked
        self._right = self._right * _FORGETS + right
        self._since += 1

    def rests(self, costs: "Costs", replies: int) -> bool:
        """Whether there is no guess for it now. `replies`: that are written in the same steps"""
        if replies > 1:
            return False
        if self._rests:
            self._rests -= 1
            return True
        if self._since < _TRIES:
            return False
        checked, right = self._checked / self._rounds, self._right / self._rounds
        if costs.pays(checked, right):
            self._next_rest = _FIRST_REST
            return False
        # After it, a few tries say whether that has changed
        self._rests, self._since = self._next_rest - 1, _TRIES - 3
        self._next_rest = min(_LONGEST_REST, 2 * self._next_rest)
        return True


@final
@dataclass(eq=False)
class _Reply:
    uid: int
    # Those that are in its caches, or on their way into them
    tokens: list[int]
    sampler: Sampler
    processors: list[Processor]
    stops: StopSequences
    max_tokens: int
    # The next one that goes in: the prompt's last one, or the last one written
    next: int
    # While it isn't in a group's caches
    caches: list[Any] | None = None
    # What to check in the next step
    guesses: list[int] = field(default_factory=list)
    # Tokens of its answer
    count: int = 0
    # Of its guesses: how many have been checked, and how many are among these tokens
    checked: int = 0
    right: int = 0
    seed: int = 0
    # The response to `next`, if it is over with that: only its caches still get it
    ends: GenerationBatch.Response | None = None

    def __post_init__(self) -> None:
        self.matcher = self.stops.matcher()
        # What the head hasn't seen yet
        self.unread: list[Unread] = [(None, [self.next])]
        self.luck = Luck()
        # Whether `guesses` is what the head thinks, and not nothing because it wasn't asked
        self.was_asked = False

    def takes(self, token: int) -> str | None:
        """One more token of its answer. Why it is the last one, if it is"""
        self.count += 1
        reason = "length" if self.count >= self.max_tokens else None
        return "stop" if self.matcher.advance(token) else reason

    def is_over_with(self, tokens: Sequence[int]) -> bool:
        """Whether one of these would be its last one"""
        matcher = copy.copy(self.matcher)
        if any([matcher.advance(token) for token in tokens]):
            return True
        return self.count + len(tokens) >= self.max_tokens

    def shows(self) -> bool:
        return bool(getattr(self.sampler, "shows", False))


@final
class Boarding:
    """Replies whose prompts are read but for the last token, on their way into the batch"""

    def __init__(self, batch: Any, lasts: Sequence[Sequence[int]]) -> None:
        self.uids: list[int] = list(batch.uids)
        self.replies = [
            _Reply(
                uid=uid,
                tokens=batch.tokens[n],
                sampler=(batch.samplers[n] if batch.samplers else None)
                or batch.fallback_sampler,
                processors=list(batch.logits_processors[n] or ())
                if batch.logits_processors
                else [],
                stops=batch.stop_sequences[n],
                max_tokens=batch.max_tokens[n],
                next=int(lasts[n][-1]),
                caches=[cache.extract(n) for cache in batch.prompt_cache],
            )
            for n, uid in enumerate(self.uids)
        ]


@final
@dataclass(frozen=True)
class Seeded:
    """The sampler of a request that comes with a seed"""

    sampler: Sampler
    seed: int

    def __call__(self, logprobs: mx.array) -> mx.array:
        return self.sampler(logprobs)


def _is_greedy(sampler: Sampler) -> bool:
    while (inner := getattr(sampler, "sampler", None)) is not None:
        sampler = inner
    return sampler is greedy_sampler


def _seed_of(sampler: Sampler) -> int | None:
    known: object = sampler
    while known is not None:
        if isinstance(known, Seeded):
            return known.seed
        known = getattr(known, "sampler", None)
    return None


def _seed(reply: _Reply, number: int) -> None:
    """Its own random numbers for each token of a reply: with guesses it is written in other steps
    than without, and beside others in others than alone. (mx.random.key: the two halves)"""
    mx.random.seed((reply.seed & 0xFFFFFFFF) << 32 | number)


@final
@dataclass(frozen=True)
class Costs:
    """How long things take, in ms, and what is worth checking then. On an M4 Max, Qwen4-35B
    (2026-12-26). It doesn't have to be exact, and changes nothing about what is written."""

    # A step with one row, and each more
    first: float = 13.0
    row: float = 2.8
    # Guessing, for one reply, and for each more
    guess: float = 3.5
    guess_more: float = 0.6

    def pays(self, checked: float, right: float) -> bool:
        """Whether so many right guesses a step of one reply bring what so many checked ones cost,
        or nearly"""
        return right * self.first > 0.85 * (self.guess + checked * self.row)

    def worth(
        self, chances: Sequence[Sequence[float]], beside: int | None = None
    ) -> list[int]:
        """How many guesses of each reply to check, for the most tokens in a ms. `chances`: how
        likely each is right if those before it are. The likeliest first, for as long as one more
        brings more tokens for the time of its row than the step does on average.

        `beside`: so many rows has the step of the other group, which the other node computes at the
        same time. The one with fewer rows waits for the one with more, so up to there a row costs
        less, and beyond it more: both groups get about as many. (Not nothing and twice as much, or
        they follow each other wherever one of them goes. Tried out with 900 real guesses.)"""
        found: list[tuple[float, int, int]] = []
        for reply, own in enumerate(chances):
            chance = 1.0
            for n, it in enumerate(own):
                chance *= it
                found.append((chance, n, reply))
        # Of one reply each comes behind those that it needs
        found.sort(key=lambda it: (-it[0], it[1]))
        checked = [0] * len(chances)
        tokens, rows = float(len(chances)), len(chances)
        took = self.first + self.guess + (rows - 1) * (self.row + self.guess_more)
        for chance, _, reply in found:
            price = self.row
            if beside is not None:
                price *= _WITH_THE_OTHER if rows < beside else _ALONE
            if chance * took <= price * tokens:
                break
            tokens, took, rows = tokens + chance, took + self.row, rows + 1
            checked[reply] += 1
        return checked


@final
@dataclass
class Tally:
    """How well it goes: of each reply its steps, the guesses that were checked, the right ones"""

    steps: int = 0
    checked: int = 0
    right: int = 0

    def count(self, checked: int, right: int) -> None:
        self.steps += 1
        self.checked += checked
        self.right += right


@final
@dataclass
class _Flight:
    """A step on its way"""

    replies: list[_Reply]
    tokens: list[list[int]]
    written: Written
    chosen: mx.array | None = None
    logprobs: mx.array | None = None
    launched: int = 0

    def spans(self) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        at = 0
        for own in self.tokens:
            spans.append((at, at + len(own)))
            at += len(own)
        return spans

    def launch(self, parts: int | None = None) -> None:
        """Gives it to the GPU, or only its first parts: that alone takes the host some ms"""
        last = [it for it in (self.chosen, self.written.hidden) if it is not None]
        every = [*self.written.parts, last]
        stop = len(every) if parts is None else min(parts, len(every) - 1)
        for part in every[self.launched : stop]:
            mx.async_eval(part)
        self.launched = max(self.launched, stop)


@final
class Group:
    """Some replies that are written in the same steps"""

    def __init__(self, writer: Writer, most: int, costs: Costs, tally: Tally) -> None:
        self._writer, self._most, self._costs = writer, most, costs
        self._tally = tally
        self.replies: list[_Reply] = []
        # In front of the step: with caches of their own
        self.waiting: list[_Reply] = []
        # Of those that fly
        self.caches: list[Any] = []
        self.flight: _Flight | None = None
        self._responses: list[GenerationBatch.Response] = []

    def everybody(self) -> list[_Reply]:
        """Those that go on"""
        return [it for it in self.replies + self.waiting if it.ends is None]

    def __len__(self) -> int:
        return len(self.everybody())

    def board(self, reply: _Reply) -> None:
        self.waiting.append(reply)

    def drop(self, gone: set[int]) -> None:
        """Between two steps. Their rows stay in the step that is on its way"""
        self.replies = [it for it in self.replies if it.uid not in gone]
        self.waiting = [it for it in self.waiting if it.uid not in gone]

    def extract(self, reply: _Reply) -> list[Any]:
        """Its caches with all tokens that it has"""
        if reply.caches is not None:
            return [cache.extract(0) for cache in _merge_caches([reply.caches])]
        assert self.flight is not None
        # The guesses are not certain, but the token before them is
        return self.flight.written.went.extract(self.flight.replies.index(reply), 1)

    def give_away(self) -> _Reply:
        """A reply for another group: between `land` and `take_off`"""
        reply = self.everybody()[-1]
        if reply in self.waiting:
            self.waiting.remove(reply)
            return reply
        index = self.replies.index(reply)
        reply.caches = [cache.extract(index) for cache in self.caches]
        del self.replies[index]
        self._keep([n for n in range(len(self.replies) + 1) if n != index])
        return reply

    def _keep(self, stay: list[int]) -> None:
        if not stay:
            self.caches = []
            return
        for cache in self.caches:
            cache.filter(stay)

    # --- The end of a step

    def land(self, others: Sequence["Group"]) -> None:
        """Waits for the step, and sees to it what has been written and what to check next.
        `others`: groups whose steps are launched when this one's guesses are on the GPU"""
        flight, self.flight, self._responses = self.flight, None, []
        if flight is None:
            return
        flight.launch()
        alive = [n for n, it in enumerate(flight.replies) if it in self.replies]
        if not alive:
            # Everybody has left: whatever has been chosen is for nobody
            self.caches = []
            for other in others:
                other.launch()
            return
        news, plans = self._news(flight, alive, others)
        self._writer.between(
            rows=sum(map(len, flight.tokens)),
            then=len(plans) + sum(map(len, plans)),
            alone=len(self) == 1 and not any(map(len, others)),
        )
        for other in others:
            other.launch()
        spans, taken = flight.spans(), [1] * len(flight.replies)
        over: dict[int, GenerationBatch.Response] = {}
        for n, tokens, guesses in zip(alive, news, plans, strict=True):
            reply, right = flight.replies[n], len(tokens) - 1
            taken[n] = right + 1
            reply.guesses = guesses
            reply.checked += len(flight.tokens[n]) - 1
            m = 0
            for m, token in enumerate(tokens):
                reason = reply.takes(token)
                reply.tokens.append(token)
                reply.right += m < right
                row = None
                if flight.logprobs is not None:
                    row = flight.logprobs[spans[n][0] + m]
                response = Token(
                    uid=reply.uid,
                    token=token,
                    logprobs=cast(Any, row),
                    finish_reason=reason,
                    prompt_cache=None,
                    all_tokens=None if reason is None else reply.tokens,
                    checked=reply.checked,
                    right=reply.right,
                )
                self._responses.append(response)
                if reason is None:
                    continue
                reply.guesses = []
                if m < right:
                    # It was a guess, so it is in the caches already
                    taken[n], over[n] = m + 2, response
                else:
                    reply.ends = response
                break
            self._tally.count(len(flight.tokens[n]) - 1, m)
            reply.next = tokens[-1]
        flight.written.went.settle(taken)
        for n, response in over.items():
            response.prompt_cache = [cache.extract(n) for cache in self.caches]
            if flight.written.hidden is not None:
                # Its last token was a guess, and there may have been others behind it
                *before, (hidden, tokens) = flight.replies[n].unread
                assert hidden is not None
                count, stop = taken[n] - 1, spans[n][0] + taken[n]
                self._writer.complete(
                    response.prompt_cache,
                    [*before, (hidden[:, :count], tokens[:count])],
                    flight.written.hidden[:, stop - 1 : stop],
                )
        stay = [n for n in alive if n not in over]
        self.replies = [flight.replies[n] for n in stay]
        if len(stay) < len(flight.replies):
            self._keep(stay)

    def _news(
        self, flight: _Flight, alive: list[int], others: Sequence["Group"]
    ) -> tuple[list[list[int]], list[list[int]]]:
        """The new tokens of each reply, and what to check of it next"""
        most, size = self._most, _WORDS + self._most
        words: list[int] | None = None
        if self._writer.chooses:
            assert flight.chosen is not None
            mx.eval(flight.chosen)
            chosen, spans = cast(list[int], flight.chosen.tolist()), flight.spans()
            news = [
                _confirmed(flight.tokens[n], chosen[slice(*spans[n])]) for n in alive
            ]
            for n, tokens in zip(alive, news, strict=True):
                if (reply := flight.replies[n]).was_asked:
                    reply.luck.saw(len(flight.tokens[n]) - 1, len(tokens) - 1)
            words = []
            guessed = self._guessed(flight, alive, news, others)
            for tokens, own in zip(news, guessed, strict=True):
                words += [len(tokens) - 1, tokens[-1], len(own)]
                words += own + [0] * (most - len(own))
        told = self._writer.tell(words, size * len(alive))
        found: list[list[int]] = []
        plans: list[list[int]] = []
        for at, n in enumerate(alive):
            right, token, count, *own = told[at * size : (at + 1) * size]
            found.append([*flight.tokens[n][1 : 1 + right], token])
            plans.append(own[:count])
        return found, plans

    def _guessed(
        self,
        flight: _Flight,
        alive: list[int],
        news: list[list[int]],
        others: Sequence["Group"],
    ) -> list[list[int]]:
        """On the node that chooses: what to check next of each reply"""
        spans, hidden = flight.spans(), flight.written.hidden
        guesses: list[list[int]] = [[] for _ in alive]
        asked: list[tuple[int, _Reply]] = []
        batch: list[News] = []
        if hidden is not None and self._most:
            for at, (n, tokens) in enumerate(zip(alive, news, strict=True)):
                reply, start = flight.replies[n], spans[n][0]
                reply.unread.append((hidden[:, start : start + len(tokens)], tokens))
                # The next step brings one token in any case
                reply.was_asked = not reply.is_over_with(
                    [*tokens, -1]
                ) and not reply.luck.rests(self._costs, len(alive))
                if reply.was_asked:
                    asked.append((at, reply))
                    own = [it.rows[n] for it in self.caches if hasattr(it, "rows")]
                    batch.append(News(own, reply.unread))
        if not asked:
            return guesses
        best, likely = self._writer.guess(batch, self._most)
        mx.async_eval(best, likely)
        for other in others:
            other.launch(_FOR_NOW)
        mx.eval(best, likely)
        chances: list[list[float]] = [[] for _ in alive]
        for (at, reply), own in zip(
            asked, cast(list[list[float]], likely.tolist()), strict=True
        ):
            reply.unread = []
            chances[at] = own[: reply.max_tokens - reply.count - len(news[at]) - 1]
        beside = max((it.rows() for it in others), default=0)
        counts = self._costs.worth(chances, beside or None)
        for (at, _), own in zip(
            asked, cast(list[list[int]], best.tolist()), strict=True
        ):
            guesses[at] = own[: counts[at]]
        return guesses

    # --- The start of the next one

    def launch(self, parts: int | None = None) -> None:
        if self.flight is not None:
            self.flight.launch(parts)

    def rows(self) -> int:
        """Of the step that is on its way"""
        return 0 if self.flight is None else sum(map(len, self.flight.tokens))

    def take_off(self, *, waits: bool = False) -> list[GenerationBatch.Response]:
        """Starts the next step. Returns the responses to the last one. `waits`: it is launched only
        when another group's guesses are on the GPU, or when somebody waits for it"""
        if self.waiting:
            fresh = _merge_caches([cast(list[Any], it.caches) for it in self.waiting])
            self.caches = _extend_cache(self.caches, fresh) if self.caches else fresh
            for reply in self.waiting:
                reply.caches = None
                if not reply.count:
                    reply.tokens.append(reply.next)
            self.replies += self.waiting
            self.waiting = []
        responses, self._responses = self._responses, []
        if not self.replies:
            return responses
        replies = list(self.replies)
        tokens = [[it.next, *it.guesses] for it in replies]
        on_both = any(it.shows() for it in replies)
        written = self._writer.write(tokens, self.caches, on_both=on_both)
        flight = _Flight(replies, tokens, written)
        if written.logits is not None:
            flight.logprobs = self._log_probabilities(flight, written.logits)
            if self._writer.chooses:
                flight.chosen = self._chosen(flight, flight.logprobs)
        self.flight = flight
        if on_both or not waits:
            flight.launch()
        for n, (start, _) in enumerate(flight.spans()):
            if (response := replies[n].ends) is not None:
                response.prompt_cache = written.went.extract(n, 1)
                if written.hidden is not None:
                    self._writer.complete(
                        response.prompt_cache,
                        replies[n].unread,
                        written.hidden[:, start : start + 1],
                    )
        self.replies = [it for it in replies if it.ends is None]
        return responses

    def _log_probabilities(self, flight: _Flight, logits: mx.array) -> mx.array:
        if any(it.processors for it in flight.replies):
            processed: list[mx.array] = []
            is_changed = False
            for reply, own, (start, stop) in zip(
                flight.replies, flight.tokens, flight.spans(), strict=True
            ):
                # As exo has always given it to them: without the token that is just going in
                history = np.array([*reply.tokens, *own[1:]], dtype=np.int64)
                known = len(reply.tokens) - 1
                for n, r in enumerate(range(start, stop)):
                    row = given = logits[r : r + 1]
                    for processor in reply.processors:
                        row = processor(history[: known + n], row)
                    processed.append(row)
                    is_changed = is_changed or row is not given
            if is_changed:
                logits = mx.concatenate(processed, axis=0)
        # In float32: in bfloat16 the likeliest tokens tie
        logits = logits.astype(mx.float32)
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    def _chosen(self, flight: _Flight, logprobs: mx.array) -> mx.array:
        if all(_is_greedy(it.sampler) for it in flight.replies):
            return mx.argmax(logprobs, axis=-1).astype(mx.uint32)
        rows: list[mx.array] = []
        for reply, (start, stop) in zip(flight.replies, flight.spans(), strict=True):
            for n, r in enumerate(range(start, stop)):
                _seed(reply, reply.count + n)
                rows.append(reply.sampler(logprobs[r : r + 1]).reshape(1))
        return mx.concatenate(rows, axis=0).astype(mx.uint32)


def _confirmed(fed: list[int], chosen: list[int]) -> list[int]:
    """What the model has written: the guesses that it would have written itself, and one more"""
    right = 0
    while right + 1 < len(fed) and fed[right + 1] == chosen[right]:
        right += 1
    return chosen[: right + 1]


@final
class Drafted(GenerationBatch):
    """The groups, as the one batch of all replies that mlx-lm's BatchGenerator takes them for"""

    # Not GenerationBatch's __init__: what it sets are the groups' own
    def __init__(self, writer: Writer, groups: int, most: int) -> None:
        self.model = writer.model
        self._writer = writer
        self.tally = Tally()
        self.groups = [Group(writer, most, Costs(), self.tally) for _ in range(groups)]

    def __len__(self) -> int:
        return sum(len(group) for group in self.groups)

    def _everybody(self) -> list[_Reply]:
        return [it for group in self.groups for it in group.everybody()]

    @property
    def uids(self) -> list[int]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return [it.uid for it in self._everybody()]

    @property
    def tokens(self) -> list[list[int]]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return [it.tokens for it in self._everybody()]

    @property
    def max_tokens(self) -> list[int]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return [it.max_tokens for it in self._everybody()]

    @property
    def _num_tokens(self) -> list[int]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return [it.count for it in self._everybody()]

    @property
    def prompt_cache(self) -> list[Any]:  # pyright: ignore[reportIncompatibleVariableOverride]
        return [cache for group in self.groups for cache in group.caches]

    def extract_cache(self, idx: int) -> list[Any]:
        for group in self.groups:
            if idx < len(group):
                return group.extract(group.everybody()[idx])
            idx -= len(group)
        raise IndexError(idx)

    def extend(self, batch: Any) -> None:
        assert isinstance(batch, Boarding)
        for reply in batch.replies:
            seed = _seed_of(reply.sampler)
            # Without one the same question gets the same answer as before, but not at the same time
            reply.seed = _NO_SEED + len(self) if seed is None else seed
            min(self.groups, key=len).board(reply)
        with self._writer.scope():
            for group in self.groups:
                # Whose step is for somebody takes them along when it is done
                if group.waiting and not group.replies:
                    group.land([it for it in self.groups if it is not group])
                    group.take_off()

    def filter(self, keep: list[int]) -> None:
        stay = set(keep)
        gone = {it.uid for n, it in enumerate(self._everybody()) if n not in stay}
        for group in self.groups:
            group.drop(gone)

    def next(self) -> list[GenerationBatch.Response]:
        """One step of each group: at least one more token of every reply"""
        responses: list[GenerationBatch.Response] = []
        with self._writer.scope():
            for group in self.groups:
                if group.flight is None and not group.waiting:
                    continue
                others = [it for it in self.groups if it is not group]
                group.land(others)
                # Groups of one size: a node is idle for as long as the other has more to do
                while len(group) - len(least := min(self.groups, key=len)) > 1:
                    least.board(group.give_away())
                # On the node that chooses, this group's step would keep the other one's guesses
                # waiting: the GPU does things in the order in which it gets them
                others_fly = any(it.flight is not None for it in others)
                responses += group.take_off(
                    waits=others_fly and self._writer.chooses and self._writer.is_split
                )
            self._writer.rest()
        return responses
