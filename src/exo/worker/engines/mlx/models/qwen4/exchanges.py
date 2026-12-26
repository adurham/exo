"""What goes from one node of a split model to the other, and the proof that both mean the same thing
(adurham fork).

An exchange is a sum over both nodes, to which the one that only receives adds zeros. Nothing but
its order says which sum of the other node it belongs to. If one node makes one more than the
other, or another one, RDMA pairs them all the same: it cuts the longer one short, fills the shorter
one up with zeros, and both nodes go on with numbers that mean nothing.

So each exchange starts with a tag of either node: how many there have been, what this one is, and a
checksum of all of them so far, with their shapes and the tokens that they are about. The nodes
compare them as soon as the host waits for something that came after. If they differ, both end, and
the model is loaded again (OutOfStepError). If the other node says nothing at all, the sum gives up
after 15 s (JACCL), and that ends both, too: runner.py doesn't mend the link under a split model.

(The control channel, TCP, compares such tags itself: coord_group.h of JACCL.)"""

import math
import zlib
from collections import deque
from enum import IntEnum
from functools import lru_cache
from typing import Final, cast, final

import mlx.core as mx

# The bytes of three of JACCL's frames, 16 KiB with a header of 12 bytes. Up to that a sum is one
# message each way (MLX_JACCL_RELIABLE_MAX_SZ=2, MLX_JACCL_RELIABLE_SMALL_CHUNKS)
AT_ONCE = 3 * (16 * 1024 - 12)
# All goes over as whole numbers of 32 bits, so nothing is rounded, and a -0 stays one
# Words of a node's tag, the last one of them empty: what comes behind both tags starts at a
# multiple of 32 bytes, as every array of the whole model does. MLX chooses kernels by that, too:
# behind 24 bytes, the LM head had another one from four replies on, with other rounding
_TAG: Final = 4


class What(IntEnum):
    CUT = 1  # the hidden state at the cut, from the first node
    FINAL = 2  # the final one, from the second node
    TOKENS = 3  # what the second node has chosen


class OutOfStepError(RuntimeError):
    """The two nodes don't do the same thing any more: what they have can't be used, so the model
    has to be loaded again. (Not a fault of the link: the runner knows those by words such as the
    transport's name, which this has none of.)"""


@lru_cache(maxsize=64)
def _zeros(count: int) -> mx.array:
    """On the CPU, where the sum is: on the GPU they would wait for what that has to do first"""
    with mx.stream(mx.Device(mx.cpu)):
        zeros = mx.contiguous(mx.zeros((count,), mx.uint32))
    mx.eval(zeros)
    return zeros


@final
class Exchanges:
    """One node's side of them. Both nodes make the same calls in the same order."""

    def __init__(self, group: mx.distributed.Group, *, is_first: bool) -> None:
        self._group = group
        self._is_first = is_first
        self.count = 0
        self._digest = 0
        # The number of each exchange whose tags haven't been compared, this node's, and both
        self._open: deque[tuple[int, list[int], mx.array]] = deque()

    def on_both(
        self,
        what: What,
        mine: mx.array | None,
        shape: tuple[int, ...],
        dtype: mx.Dtype,
        about: int,
    ) -> mx.array:
        """What one node has, on both; the other one has nothing to add (None). `about` stands for
        the tokens that it was made of. When this returns all of it is on its way, but not there
        yet."""
        if mine is not None and (mine.dtype != dtype or mine.shape != shape):
            raise TypeError(
                f"this node has {mine.dtype} {mine.shape}, the other one waits for {dtype} {shape}"
            )
        words, rest = divmod(math.prod(shape) * dtype.size, 4)
        assert not rest, f"no whole words: {dtype} {shape}"
        self.count += 1
        self._digest = zlib.crc32(
            repr((int(what), tuple(shape), about)).encode(), self._digest
        )
        tag, nothing = [self.count, int(what), self._digest, 0], [0] * _TAG
        tags = [*tag, *nothing] if self._is_first else [*nothing, *tag]
        with mx.stream(mx.Device(mx.cpu)):
            flat = None if mine is None else mine.reshape(-1).view(mx.uint32)

            def part(start: int, stop: int) -> mx.array:
                return _zeros(stop - start) if flat is None else flat[start:stop]

            most = AT_ONCE // 4
            head = min(words, most - len(tags))
            parts = [
                self._sum(
                    mx.concatenate([mx.array(tags, dtype=mx.uint32), part(0, head)])
                )
            ]
            if words > head:
                # Else it starts below, with what is made of it: that is on the CPU, too
                mx.async_eval(parts[0])
            for start in range(head, words, most):
                parts.append(self._sum(part(start, min(words, start + most))))
                mx.async_eval(parts[-1])
            both_tags, parts[0] = parts[0][: len(tags)], parts[0][len(tags) :]
            data = parts[0] if len(parts) == 1 else mx.concatenate(parts)
            whole = data.view(dtype).reshape(*shape)
        # By itself, not as a part of what is computed with it: see pipeline.py
        mx.async_eval(whole, both_tags)
        self._open.append((self.count, tag, both_tags))
        return whole

    def _sum(self, part: mx.array) -> mx.array:
        return mx.distributed.all_sum(part, group=self._group)

    def check(self, until: int) -> None:
        """Waits for the exchanges up to this one. Raises if the other node meant another thing."""
        while self._open and self._open[0][0] <= until:
            _, mine, both = self._open.popleft()
            tags = cast(list[int], both.tolist())
            theirs = tags[_TAG:] if self._is_first else tags[:_TAG]
            if theirs != mine:
                raise OutOfStepError(
                    f"the two nodes are out of step. This one (the {'first' if self._is_first else 'second'}) "
                    f"has {_in_words(mine)}, the other one {_in_words(theirs)}"
                )


def _in_words(tag: list[int]) -> str:
    count, what, digest, _ = tag
    name = What(what).name.lower() if what in set(What) else f"unknown ({what})"
    return f"exchange {count}, {name}, checksum {digest:08x}"
