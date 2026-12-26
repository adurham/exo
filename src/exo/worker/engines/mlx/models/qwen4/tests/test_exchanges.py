# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportAny=false
"""What goes between the two nodes of a split model arrives to the last bit, and if the nodes don't
mean the same thing with it, both know: one after the other here, on one machine. (Two ranks at
the same time: test_qwen4_two_ranks.py.)"""

from collections.abc import Callable
from typing import Any, cast

import mlx.core as mx
import numpy as np
import pytest

from exo.worker.engines.mlx.models.qwen4 import exchanges
from exo.worker.engines.mlx.models.qwen4.exchanges import (
    Exchanges,
    OutOfStepError,
    What,
)

Side = Callable[[Exchanges], mx.array]


def _of_both(
    monkeypatch: pytest.MonkeyPatch, first: list[Side], second: list[Side]
) -> tuple[list[mx.array], list[mx.array], Exchanges, Exchanges]:
    """What each node gets. Its sums are paired by their order, as RDMA does it: what the other
    one sends beyond a sum's own size is cut off, and what it lacks is zeros"""

    def sent_by(sides: list[Side], *, is_first: bool) -> list[np.ndarray]:
        sent: list[np.ndarray] = []

        def keep(part: mx.array, **_: object) -> mx.array:
            sent.append(np.array(part))
            return part

        monkeypatch.setattr(mx.distributed, "all_sum", keep)
        node = Exchanges(cast(Any, None), is_first=is_first)
        for side in sides:
            side(node)
        return sent

    sent = {True: sent_by(first, is_first=True), False: sent_by(second, is_first=False)}

    def got_by(
        sides: list[Side], *, is_first: bool
    ) -> tuple[list[mx.array], Exchanges]:
        theirs = iter(sent[not is_first])

        def add(part: mx.array, **_: object) -> mx.array:
            other = np.zeros(part.shape, dtype=np.uint32)
            came = next(theirs, other)[: len(other)]
            other[: len(came)] = came
            assert part.nbytes <= exchanges.AT_ONCE
            with mx.stream(mx.Device(mx.cpu)):
                return part + mx.array(other)

        monkeypatch.setattr(mx.distributed, "all_sum", add)
        node = Exchanges(cast(Any, None), is_first=is_first)
        return [side(node) for side in sides], node

    ones, one = got_by(first, is_first=True)
    twos, two = got_by(second, is_first=False)
    return ones, twos, one, two


def _bits(array: mx.array) -> list[int]:
    return cast(list[int], array.reshape(-1).view(mx.uint16).tolist())


@pytest.mark.parametrize("shape", [(1, 1, 8), (4, 1, 4096), (1, 37, 2048), (3, 16, 6)])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("from_first", [True, False])
def test_every_bit_arrives(
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[int, ...],
    dtype: mx.Dtype,
    from_first: bool,
) -> None:
    """A -0, the smallest numbers and those that aren't one, too: a sum of floats loses them"""
    count = int(np.prod(shape)) * dtype.size // 2
    bits = np.random.default_rng(3).integers(0, 1 << 16, size=count, dtype=np.uint16)
    bits[:4] = 0x8000, 0x0001, 0x7FC1, 0xFF80
    mine = mx.array(bits).view(dtype).reshape(*shape)

    def send(node: Exchanges) -> mx.array:
        return node.on_both(What.CUT, mine, shape, dtype, 7)

    def receive(node: Exchanges) -> mx.array:
        return node.on_both(What.CUT, None, shape, dtype, 7)

    sides = ([send], [receive]) if from_first else ([receive], [send])
    ones, twos, one, two = _of_both(monkeypatch, *sides)
    for (got,), node in ((ones, one), (twos, two)):
        assert got.dtype == dtype and got.shape == shape
        assert _bits(got) == bits.tolist()
        node.check(node.count)


def _step(
    *, tokens: int = 2, about: int = 1, width: int = 8
) -> tuple[list[Side], list[Side]]:
    """The two exchanges of a step, as the first and as the second node has them"""
    half = mx.ones((tokens, 1, width), dtype=mx.bfloat16)
    chosen = mx.arange(tokens, dtype=mx.uint32)
    return (
        [
            lambda it: it.on_both(What.CUT, half, half.shape, half.dtype, about),
            lambda it: it.on_both(What.TOKENS, None, (tokens,), mx.uint32, about),
        ],
        [
            lambda it: it.on_both(What.CUT, None, half.shape, half.dtype, about),
            lambda it: it.on_both(What.TOKENS, chosen, (tokens,), mx.uint32, about),
        ],
    )


def test_two_nodes_in_step_find_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    first, second = _step()
    more, others = _step(tokens=5, about=99, width=16_384)
    _, twos, one, two = _of_both(monkeypatch, first + more, second + others)
    assert twos[1].tolist() == [0, 1] and twos[3].tolist() == [0, 1, 2, 3, 4]
    for node in (one, two):
        # Only what is asked for: the last ones may not be there for a long time
        node.check(2)
        assert [number for number, _, _ in node._open] == [3, 4]
        node.check(4)
        assert not node._open


@pytest.mark.parametrize(
    ("how", "about"),
    [
        ("another text", {"about": 2}),
        ("another number of replies", {"tokens": 3}),
        ("a longer state", {"width": 16}),
    ],
)
def test_nodes_that_mean_different_things_both_say_so(
    monkeypatch: pytest.MonkeyPatch, how: str, about: dict[str, int]
) -> None:
    first, second = _step()[0], _step(**about)[1]
    _, _, one, two = _of_both(monkeypatch, first, second)
    for node in (one, two):
        with pytest.raises(OutOfStepError, match="exchange 1, cut"):
            node.check(2)


def test_a_node_that_makes_one_more_is_found_out_by_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its next ones are all taken for the one after, without a word from RDMA"""
    first, second = _step()
    _, _, one, two = _of_both(monkeypatch, first * 2, [second[0], *second * 2])
    with pytest.raises(
        OutOfStepError, match=r"the first\) has exchange 2, tokens.*exchange 2, cut"
    ):
        one.check(4)
    with pytest.raises(
        OutOfStepError, match=r"the second\) has exchange 2, cut.*exchange 2, tokens"
    ):
        two.check(4)


def test_a_node_that_goes_wrong_early_is_found_out_later(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the last tags are compared here, as if those before had been lost: they stand for all
    that came before them"""
    first, second = _step(about=1)
    others = _step(about=2)[1]
    _, _, one, two = _of_both(monkeypatch, first * 2, [*others, *second])
    for node in (one, two):
        for _ in range(3):
            node._open.popleft()
        with pytest.raises(OutOfStepError, match="exchange 4, tokens"):
            node.check(4)


def test_its_error_is_no_fault_of_the_link(monkeypatch: pytest.MonkeyPatch) -> None:
    """Which the runner would mend, by these words, and then go on (runner.py)"""
    _, _, one, _ = _of_both(monkeypatch, _step()[0], _step(about=2)[1])
    with pytest.raises(OutOfStepError) as error:
        one.check(2)
    for word in ("STALLED", "Timed out", "drain_acks", "all_reduce", "[jaccl]"):
        assert word not in str(error.value)


def test_both_count_anew_once_the_link_is_mended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One of them may have been further when it broke"""
    first, second = _step()

    def anew(node: Exchanges) -> mx.array:
        node.start_over()
        return mx.array(0)

    ones, twos = [first[0], anew, *first], [*second, second[0], anew, *second]

    def alone(part: mx.array, **_: object) -> mx.array:
        return part

    monkeypatch.setattr(mx.distributed, "all_sum", alone)
    nodes = [Exchanges(cast(Any, None), is_first=it) for it in (True, False)]
    for node, sides in zip(nodes, (ones, twos), strict=True):
        for side in sides:
            side(node)
    assert [node.count for node in nodes] == [2, 2]
    assert nodes[0]._digest == nodes[1]._digest


def test_what_one_node_has_must_be_what_the_other_waits_for() -> None:
    node = Exchanges(cast(Any, None), is_first=True)
    with pytest.raises(TypeError, match="float32.*waits for.*bfloat16"):
        node.on_both(What.CUT, mx.zeros((1, 4)), (1, 4), mx.bfloat16, 0)
