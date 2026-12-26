"""Qwen4 split over two nodes, each layer or by layers, served by exo's engine: every answer is the
one an instance alone gives, whatever reaches the two ranks at different moments. (See ranks.py.
The environment is what homelab's role gives the split model's runners.)"""

import random
from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import cast

import pytest

from exo.worker.engines.mlx.models.qwen4.tests.ranks import (
    THINK,
    THOUGHT,
    VOCAB,
    WRONG,
    Ask,
    Cancel,
    Forget,
    Miss,
    Ranks,
    Record,
    Script,
    Slip,
)

ENVIRONMENT = {
    # Prompts that arrive together are read one by one: only so do they use the prompt cache
    "EXO_DSV4_BATCHED_PREFILL": "0",
    # Others' answers go on while a prompt is read
    "EXO_TP_INTERLEAVED_PREFILL": "1",
    "EXO_PRIORITY_QUEUE": "1",
    "EXO_BG_MAX_WAIT_S": "25",
    "EXO_DECODE_PER_PREFILL": "4",
    "EXO_PREFILL_CAP_ACTIVE": "64",
    "EXO_BG_DECODE_PER_PREFILL": "2",
}


# None: each layer is split. Else the first layer of the second rank, of 4, and in how many
# groups the replies take turns on the two ranks. With drafts: how many are wrong, in percent
KINDS = {
    "tensor": (None, 1, None),
    "layers": (2, 1, None),
    "layers-in-turns": (2, 2, None),
    "layers-with-drafts": (2, 1, 25),
    "layers-in-turns-with-drafts": (2, 2, 25),
}


def _drafts(wrong: int) -> dict[str, str]:
    return {"EXO_QWEN4_DRAFTS": "3", WRONG: str(wrong)}


@pytest.fixture(scope="module", params=KINDS)
def split_up(request: pytest.FixtureRequest) -> Callable[..., Ranks]:
    """Makes a pair of ranks of the one kind"""
    cut, groups, wrong = KINDS[cast(str, request.param)]
    environment = ENVIRONMENT | {"EXO_PP_GROUPS": str(groups)}
    if wrong is not None:
        environment |= _drafts(wrong)

    def make(**more: str) -> Ranks:
        return Ranks(2, environment | more, cut)

    return make


@pytest.fixture(scope="module")
def pair(split_up: Callable[..., Ranks]) -> Iterator[Ranks]:
    with split_up() as ranks:
        yield ranks


@pytest.fixture(scope="module")
def alone() -> Iterator[Ranks]:
    with Ranks(1, ENVIRONMENT) as ranks:
        yield ranks


def _tokens(count: int, seed: int) -> list[int]:
    draw = random.Random(seed)
    return [draw.randrange(4, VOCAB) for _ in range(count)]


def _in_step(records: list[Record]) -> Record:
    """Both ranks did the same in every step. (Compared as a whole, so a failure shows where)"""
    first, second = records
    assert first == second
    return first


def test_answers_are_those_of_an_instance_alone(pair: Ranks, alone: Ranks) -> None:
    script = Script(
        [
            Ask("chat", _tokens(300, 1), 20),
            Ask("helper", _tokens(40, 2), 10, at=(2, 3), request_class="normal"),
            Ask("side", _tokens(90, 3), 15, at=(4, 4), request_class="background"),
            Ask("warm", _tokens(50, 4), 12, at=(5, 9), temperature=0.8, seed=7),
        ]
    )
    split = _in_step(pair.run(script))
    (whole,) = alone.run(script)
    assert set(split.ended.values()) == {"FinishedResponse"}
    # The random numbers of an answer depend on which others are written beside it at the time,
    # and that on who else's prompt is read when. The ranks draw the same ones (_in_step)
    assert len(split.answers.pop("warm")) == len(whole.answers.pop("warm"))
    assert split.answers == whole.answers


def test_a_client_that_wants_log_probabilities_gets_them(
    pair: Ranks, alone: Ranks
) -> None:
    """Also from the first of two nodes that have a half of the layers each. It has the logits
    only for such a client, whose answer is written beside others'."""
    script = Script(
        [
            Ask("chat", _tokens(300, 1), 30),
            Ask("curious", _tokens(40, 2), 10, at=(4, 4), logprobs=True),
            Ask("side", _tokens(90, 3), 25, at=(6, 6)),
        ]
    )
    split = _in_step(pair.run(script))
    (whole,) = alone.run(script)
    assert split.answers == whole.answers
    assert split.logprobs.keys() == {"curious"}
    ours, theirs = split.logprobs["curious"], whole.logprobs["curious"]
    assert [len(it) for it in ours] == [4] * 10
    for mine, right in zip(ours, theirs, strict=True):
        assert all(abs(a - b) < 1e-3 for a, b in zip(mine, right, strict=True))


def test_the_next_turn_starts_from_the_cached_prompt(pair: Ranks, alone: Ranks) -> None:
    """Of both chats, though their turns arrive together"""
    chats = {"a": _tokens(700, 5), "b": _tokens(500, 6)}
    first = [Ask(name, chat, 6) for name, chat in chats.items()]
    before = _in_step(pair.run(Script(first)))
    alone.run(Script(first))
    turns = [
        Ask(name, chat + before.answers[name] + _tokens(30, 7), 6)
        for name, chat in chats.items()
    ]
    after = _in_step(pair.run(Script(turns, keep_cache=True)))
    (whole,) = alone.run(Script(turns, keep_cache=True))
    assert after.cached == {"a": 698, "b": 498}
    assert after.answers == whole.answers


@pytest.mark.parametrize("nodes", [1, 2])
def test_drafts_make_fewer_steps_and_no_other_words(alone: Ranks, nodes: int) -> None:
    """Also if the head is asked again after a rest, for which it has to know all that was written
    meanwhile (`_with_drafts` looks at that)"""
    chats = {"a": _tokens(700, 5), "b": _tokens(500, 6), "c": _tokens(40, 9)}
    first = Script([Ask(name, chat, 90) for name, chat in chats.items()])
    (whole,) = alone.run(first)
    turns = Script(
        [
            Ask(name, [*chat, *whole.answers[name], *_tokens(30, 7)], 60)
            for name, chat in chats.items()
        ],
        keep_cache=True,
    )
    (next_,) = alone.run(turns)
    single = Script([Ask("long", _tokens(40, 1), 120)])
    (by_itself,) = alone.run(single)
    assert len(by_itself.answers["long"]) > 50
    for wrong, share in ((25, 0.4), (100, 0.0)):
        cut = 2 if nodes == 2 else None
        environment = ENVIRONMENT | {"EXO_PP_GROUPS": "2"} | _drafts(wrong)
        with Ranks(nodes, environment, cut) as ranks:
            before, after = ranks.run(first), ranks.run(turns)
            one = ranks.run(single)[-1]
        for record, right in ((before[-1], whole), (after[-1], next_)):
            assert record.answers == right.answers
            steps, checked, hits = record.drafts
            assert steps + hits == sum(map(len, right.answers.values()))
            assert checked and hits >= share * checked
            # The client is told, too. (The last token of a reply can be a drafted one, for which
            # there was no step of its own)
            assert {it: told[0] for it, told in record.usage.items()} == {
                it: len(tokens) for it, tokens in right.answers.items()
            }
            _, accepted, rejected = map(sum, zip(*record.usage.values(), strict=True))
            assert accepted + rejected == checked
            assert hits <= accepted <= hits + len(record.usage)
        assert all(it.answers == after[-1].answers for it in after)
        assert min(after[-1].cached.values()) > 0
        assert one.answers == by_itself.answers
        assert by_itself.usage == {"long": (len(by_itself.answers["long"]), 0, 0)}
        steps, checked, _ = one.drafts
        assert (checked < steps) == (wrong == 100), "with bad guesses it rests"


def test_words_that_end_an_answer_end_it_in_the_middle_of_a_step(
    pair: Ranks, alone: Ranks
) -> None:
    """With drafts a step brings several tokens. What comes behind the words is nobody's, and the
    others go on. The words can begin in one step and end in the next."""
    prompts = {name: _tokens(40, seed) for seed, name in enumerate("abcd", 1)}
    (whole,) = alone.run(Script([Ask(it, prompts[it], 40) for it in prompts]))
    for at in (4, 9, 10, 11, 12, 15):
        stops = {
            it: " ".join(f"t{token}" for token in whole.answers[it][at : at + 2])
            for it in "ab"
        }
        script = Script(
            [
                Ask(it, prompts[it], 40, stop=[stops[it]] if it in stops else ())
                for it in prompts
            ]
        )
        split, (right,) = _in_step(pair.run(script)), alone.run(script)
        assert split.answers == right.answers
        assert split.why == right.why
        assert {split.why["a"], split.why["b"]} == {"stop"}
        assert len(split.answers["a"]) <= at + 2 < len(whole.answers["a"])
        assert split.answers["c"] == whole.answers["c"]


@pytest.mark.parametrize("late", range(5))
@pytest.mark.parametrize("first", [0, 1])
def test_a_cancellation_that_reaches_one_rank_first(
    pair: Ranks, alone: Ranks, first: int, late: int
) -> None:
    """In the middle of a step, too: one rank must not drop the request before the other"""
    asks = [Ask(name, _tokens(40, seed), 24) for seed, name in enumerate("abc")]
    at = [6.5, 6.5]
    at[1 - first] += late * 0.5
    script = Script(asks, [Cancel("b", (at[0], at[1]))])
    split = _in_step(pair.run(script))
    (whole,) = alone.run(Script(asks))
    assert split.ended["b"] == "CancelledResponse"
    assert split.last_step["b"] <= 10
    for name in "ac":
        assert split.answers[name] == whole.answers[name]


def test_others_go_on_while_a_long_prompt_is_read(pair: Ranks, alone: Ranks) -> None:
    script = Script(
        [
            Ask("chat", _tokens(40, 1), 60),
            Ask("long", _tokens(1500, 2), 6, at=(3, 3), request_class="background"),
            Ask("short", _tokens(30, 3), 6, at=(8, 8)),
        ]
    )
    split = _in_step(pair.run(script))
    (whole,) = alone.run(script)
    assert split.answers == whole.answers
    # An answer has a token in every step, or some, and a short prompt doesn't wait for the long one
    chat = len(split.answers["chat"])
    steps = split.last_step["chat"] - split.first_step["chat"]
    assert (
        50 < chat - 1 == steps + split.drafts[2]
        if not split.drafts[0]
        else steps < chat
    )
    assert split.first_step["short"] < split.first_step["long"]


@pytest.mark.parametrize("nodes", [1, 2])
def test_a_client_that_leaves_while_its_prompt_is_read_costs_nobody_a_word(
    pair: Ranks, alone: Ranks, nodes: int
) -> None:
    """At a chunk of its prompt, or at a step in between"""
    asks = [
        Ask("chat", _tokens(40, 1), 60),
        Ask("side", _tokens(30, 4), 60),
        Ask("long", _tokens(1500, 2), 6, at=(3, 3)),
    ]
    lane = alone if nodes == 1 else pair
    whole = lane.run(Script(asks))[0]
    for step in range(20, 24):
        cancel = Cancel("long", (step + 0.5, step + 0.5))
        left = lane.run(Script(asks, [cancel]))[0]
        assert left.ended["long"] == "CancelledResponse"
        assert left.last_step["long"] <= step + 1
        for name in ("chat", "side"):
            assert left.answers[name] == whole.answers[name]


@pytest.mark.parametrize("nodes", [1, 2])
def test_a_client_that_leaves_while_nothing_else_runs(
    pair: Ranks, alone: Ranks, nodes: int
) -> None:
    """The same prompt again is answered as if nothing had been"""
    lane = alone if nodes == 1 else pair
    long = Ask("long", _tokens(1500, 2))
    whole = lane.run(Script([long]))[0]
    for step in range(1, 5):
        cancel = Cancel("long", (step + 0.5, step + 0.5))
        left = lane.run(Script([long], [cancel]))[0]
        assert left.ended == {"long": "CancelledResponse"}
        assert not left.answers
        assert left.last_step["long"] <= step + 1
        again = lane.run(Script([long], keep_cache=True))[0]
        assert again.answers == whole.answers


def test_two_clocks_that_differ_choose_the_same_prompt(pair: Ranks) -> None:
    """A background prompt is next once it has waited long enough, by a clock"""
    script = Script(
        [
            Ask("chat", _tokens(40, 1), 90),
            Ask("back", _tokens(700, 2), 4, at=(2, 2), request_class="background"),
            Ask("front", _tokens(900, 3), 4, at=(3, 3)),
        ],
        seconds_per_step=1.0,
        clock_rates=(1.0, 0.9),
    )
    _in_step(pair.run(script))


def test_two_clocks_that_differ_end_no_thought(pair: Ranks) -> None:
    """The limit on the time of a thought is one clock's. Two ranks would end it a token apart,
    and each go on with an answer of its own. The limit on its tokens holds."""
    script = Script(
        [Ask("thinker", [*_tokens(30, 8), THINK], 40)],
        seconds_per_step=1.0,
        clock_rates=(1.0, 0.9),
        patches={"batch_generate._REASONING_BUDGET_MAX_SECONDS": 10.0},
    )
    answer = _in_step(pair.run(script)).answers["thinker"]
    # Three quarters of its 40 tokens. (exo's step shows the limit an answer a token late)
    assert answer.index(THOUGHT) == 31


def test_a_prompt_only_one_rank_has_cached_is_read_again(
    pair: Ranks, alone: Ranks
) -> None:
    chat = _tokens(600, 9)
    before = _in_step(pair.run(Script([Ask("chat", chat)])))
    turn = Ask("chat", chat + before.answers["chat"] + _tokens(20, 10))
    after = _in_step(pair.run(Script([turn], forgets=[Forget(1, 0)], keep_cache=True)))
    (whole,) = alone.run(Script([turn]))
    assert after.cached["chat"] == 0
    assert after.answers == whole.answers


@pytest.mark.parametrize("cache_bytes", range(1_500_000, 1_580_001, 10_000))
def test_ranks_whose_caches_differ_in_size_drop_the_same_prompts(
    pair: Ranks, cache_bytes: int
) -> None:
    """Split by layers, each has other ones: two prompts take 1.52 MB on one, 1.56 on the other"""
    asks = [Ask(name, _tokens(300, seed), 4) for seed, name in enumerate("abc")]
    limited = Script(asks, cache_bytes=cache_bytes)
    assert _in_step(pair.run(limited)).forgot == 0
    again = _in_step(pair.run(replace(limited, keep_cache=True)))
    assert again.forgot == 0


def test_a_place_only_one_rank_would_mark_is_marked_by_none(
    pair: Ranks, alone: Ranks
) -> None:
    """A chat that leaves a cached one marks where, and is read in pieces that end there. A rank
    that has forgotten the cached one knows of no such place."""
    system = _tokens(1400, 11)
    first = Script([Ask("first", [*system, *_tokens(300, 12)])])
    second = Script(
        [Ask("second", [*system, *_tokens(500, 13)])],
        # A place in so short a prompt counts, too
        patches={
            "batch_generate._MARK_EVERY": 32,
            "batch_generate._MIN_MARKED_TOKENS": 64,
        },
    )
    _in_step(pair.run(first))
    forgetful = replace(second, forgets=[Forget(1, 0)], keep_cache=True)
    after = _in_step(pair.run(forgetful))
    (whole,) = alone.run(second)
    assert after.cached["second"] == 0
    assert after.answers == whole.answers


@pytest.mark.parametrize("fuller", [0, 1])
def test_ranks_whose_memory_is_not_equally_full_drop_the_same_prompts(
    pair: Ranks, alone: Ranks, fuller: int
) -> None:
    """The first Studio has the n-gram table, so its memory gets short first"""
    asks = [Ask(f"{n}", _tokens(300 + 40 * n, 50 + n), 4) for n in range(4)]
    used = (0.99, 0.2) if fuller == 0 else (0.2, 0.99)
    _in_step(pair.run(Script(asks, memory_used=used)))
    again = [replace(ask, name=f"again {ask.name}") for ask in asks]
    split = _in_step(pair.run(Script(again, keep_cache=True)))
    (whole,) = alone.run(Script(again))
    assert split.answers == whole.answers
    cached = [split.cached[ask.name] for ask in again]
    assert min(cached) == 0 < max(cached), "some prompts went, and not all of them"


def _by_layers(groups: int) -> Ranks:
    return Ranks(2, ENVIRONMENT | {"EXO_PP_GROUPS": str(groups)}, 2)


@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("rank", [0, 1])
def test_ranks_that_do_not_mean_the_same_text_both_stop(rank: int, groups: int) -> None:
    asks = [Ask("one", _tokens(30, 1), 40), Ask("two", _tokens(50, 2), 40)]
    with _by_layers(groups) as ranks:
        ends = ranks.failures(Script(asks, others=[Slip(rank, 12)]))
        assert all("OutOfStepError: the two nodes are out of step" in it for it in ends)


@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("rank", [0, 1])
def test_a_rank_that_makes_an_exchange_more_ends_both(rank: int, groups: int) -> None:
    """RDMA pairs what comes next all the same, and so does TCP here"""
    asks = [Ask("one", _tokens(30, 1), 40), Ask("two", _tokens(50, 2), 40)]
    with _by_layers(groups) as ranks:
        ends = ranks.failures(Script(asks, strays=[Slip(rank, 12)]))
        assert any("OutOfStepError: the two nodes are out of step" in it for it in ends)


def test_ranks_that_write_different_words_stop(
    split_up: Callable[..., Ranks],
) -> None:
    """Nobody would notice: the client gets the first one's, and from there on they mean nothing.
    A sampled word too, whose random numbers each rank draws for itself"""
    chat = Ask("chat", _tokens(30, 1), 40, temperature=0.8, seed=3)
    beside = Ask("beside", _tokens(50, 2), 40)
    with split_up() as ranks:
        _in_step(ranks.run(Script([chat, beside])))
        with pytest.raises(AssertionError, match="have written different tokens"):
            ranks.run(Script([chat, beside], slips=[Slip(1, 12)]))
        # They can be told not to compare
    with split_up(EXO_TP_COMPARE_TOKENS="0") as ranks:
        first, second = ranks.run(Script([chat, beside], slips=[Slip(1, 12)]))
        assert first.answers != second.answers


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(6))
def test_a_busy_hour(pair: Ranks, alone: Ranks, seed: int) -> None:
    """Chats, helpers and side work, each at its own moment on each rank, many cancelled"""
    draw = random.Random(seed)
    asks: list[Ask] = []
    cancels: list[Cancel] = []
    system = _tokens(260, 100 + seed)
    for number in range(24):
        name, at = f"{number:02d}", draw.randrange(0, 120)
        shared = system if draw.random() < 0.5 else []
        length = draw.choice([20, 60, 200, 900])
        asks.append(
            Ask(
                name,
                [*shared, *_tokens(length, 1000 * seed + number)],
                draw.randrange(1, 40),
                at=(at, at + draw.choice([0, 0, 1, 3])),
                request_class=draw.choice(["interactive", "normal", "background"]),
            )
        )
        if draw.random() < 0.35:
            heard = at + draw.randrange(4, 60) + draw.choice([0.0, 0.5])
            late = draw.choice([0.0, 0.5, 1.0, 2.5])
            both = (
                (heard, heard + late) if draw.random() < 0.5 else (heard + late, heard)
            )
            cancels.append(Cancel(name, both))
    split = _in_step(pair.run(Script(asks, cancels), within=200))
    (whole,) = alone.run(Script(asks), within=200)
    finished = [it for it, how in split.ended.items() if how == "FinishedResponse"]
    assert len(finished) >= 8, "most were cancelled: this tests too little"
    for name in finished:
        assert split.answers[name] == whole.answers[name], name


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(6))
def test_a_busy_hour_in_which_ranks_lose_prompts(
    pair: Ranks, alone: Ranks, seed: int
) -> None:
    """One of them, at any moment, while answers are written too: all that it has cached, or only
    the last one. Every answer is right all the same, each loss makes them forget at most once,
    and later turns start from the cache again."""
    draw = random.Random(500 + seed)
    system = _tokens(900, 600 + seed)
    asks: list[Ask] = []
    for number in range(16):
        shared = system if draw.random() < 0.6 else []
        own = _tokens(draw.choice([40, 200, 700]), 5000 + 100 * seed + number)
        at, tokens = draw.randrange(0, 120), draw.randrange(4, 40)
        asks.append(Ask(f"{number:02d}", [*shared, *own], tokens, at=(at, at)))
    calm = Script(
        asks,
        patches={
            "batch_generate._MARK_EVERY": 32,
            "batch_generate._MIN_MARKED_TOKENS": 64,
        },
    )
    before = _in_step(pair.run(calm, within=200))
    (whole,) = alone.run(calm, within=200)
    assert before.answers == whole.answers
    assert before.forgot == 0

    forgets = [Forget(draw.randrange(2), draw.randrange(5, 130)) for _ in range(4)]
    misses = [Miss(draw.randrange(2), step) for step in draw.sample(before.stores, 4)]
    losses = replace(calm, forgets=forgets, misses=misses)
    after = _in_step(pair.run(losses, within=200))
    assert after.answers == whole.answers
    assert 1 <= after.forgot <= len(forgets) + len(misses)

    # A last loss can show in the next turn. The one after that has the cache again
    chat, hits = [*asks[0].prompt, *whole.answers["00"]], []
    for turn in range(2):
        chat += _tokens(30, 9000 + turn)
        ask = replace(calm, asks=[Ask("turn", chat)], keep_cache=True)
        said = _in_step(pair.run(ask))
        (right,) = alone.run(replace(ask, keep_cache=False))
        assert said.answers == right.answers
        chat += said.answers["turn"]
        hits.append((said.cached["turn"], said.forgot))
    assert hits[1][0] > len(asks[0].prompt)
    assert hits[1][1] == 0
