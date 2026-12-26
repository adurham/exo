"""Request priority + decode-during-prefill knobs for the mlx serving lane.

Ported from the production ``mlx-vlm`` fork's ``mlx_vlm/generate/priority.py``
(adurham/mlx-vlm) so exo's single-node Qwen4 worker serves interactive turns
and background jobs the same way the fork lane does.  Nothing here imports
mlx: every helper is pure Python and unit-testable on its own.

Why: one GPU worker serves a few concurrent rows.  A user's streaming session
was observed waiting behind background jobs that held every slot, short
memory-extraction jobs queued behind 70-300 s review jobs, and a big prompt's
prefill monopolised the GPU so already-decoding streams froze for up to 25 s.
The fork fixes that with three ideas, mirrored here:

* **Class-aware admission** (``PriorityTaskQueue`` + ``admission_limits``):
  interactive rows are admitted before background ones, slots are reserved so
  background work cannot take every slot, long background jobs cannot take the
  slot kept for short ones, and any background request that has waited longer
  than ``bg_max_wait_s`` is served next (so a 30 s client timeout does not
  starve a job).
* **Decode-during-prefill** (``choose_chunk_budget``): while a prompt is being
  prefilled in chunks, already-decoding streams keep a share of the GPU by
  running ``decode_per_prefill`` decode steps per (capped) prefill chunk.
* **Explicit request class** (``X-MLX-Class`` header): the client says what a
  request is -- ``interactive`` (a human waits), ``normal`` (a job with a
  deadline, e.g. memory extraction, a delegated child) or ``background``
  (nobody waits, e.g. a post-turn review).  Unlabelled requests keep the old
  rule: ``stream=True`` -> interactive, else background.

Env knobs (all defaults chosen to match the fork's PRODUCTION settings so the
lane behaves the same out of the box; set the fork-stock values to disable):

  EXO_PRIORITY_QUEUE=1            1/true (default): class-aware queue + reserves.
                                  0/false: stock FIFO, reserves ignored.
  EXO_INTERACTIVE_RESERVE=1       slots background rows may not take.
  EXO_SHORT_RESERVE=1             slots LONG background rows may not take.
  EXO_SMALL_PROMPT_TOKENS=1500    an unlabelled background prompt this short
                                  is a "short job" (goes ahead of long jobs).
  EXO_BG_MAX_WAIT_S=25            a background request waiting longer is
                                  admitted ahead of interactive; 0 = never.
  EXO_DECODE_PER_PREFILL=16       decode steps per prefill chunk while an
                                  interactive row is decoding (1 = stock).
  EXO_PREFILL_CAP_ACTIVE=512      prefill chunk token cap while an interactive
                                  row is decoding.
  EXO_BG_DECODE_PER_PREFILL=4     decode steps per prefill chunk while only
                                  background rows are decoding.
  EXO_EQUALS_SHARE=0              1: that is so only while a prompt waits that is
                                  more urgent than all of these rows. Beside a
                                  prompt of their own kind they decode at the
                                  share of an interactive row. Has to be the same
                                  on every node.
  EXO_TP_INTERLEAVED_PREFILL=0    1: decode-during-prefill for a model that is
                                  split over nodes (tensor parallel), too.
                                  Has to be the same on every node.
  EXO_TP_COMPARE_TOKENS=1         such a model stops if its nodes ever write
                                  different tokens (0: they don't compare). The
                                  same on every node, too.
  EXO_UNLABELED_CLASS=stream      what an unlabelled request is:
                                  stream (old rule) | normal | interactive |
                                  background.
"""

from __future__ import annotations

import os
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from typing import Generic, TypeVar

T = TypeVar("T")

VALID_CLASSES: tuple[str, ...] = ("interactive", "normal", "background")
CLASS_HEADER = "x-mlx-class"
# The first one is the most urgent
_URGENCY = {cls: n for n, cls in enumerate(VALID_CLASSES)}

# Rank constants matching the mlx-vlm fork's PriorityRequestQueue: a pop at
# ``max_rank`` may return interactive rows (0), interactive + short background
# rows (1), or anything (2).
RANK_INTERACTIVE = 0
RANK_SHORT = 1
RANK_ANY = 2


def _env_truthy(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def priority_enabled() -> bool:
    """Whether class-aware queueing/reserves are active (EXO_PRIORITY_QUEUE)."""
    return _env_truthy("EXO_PRIORITY_QUEUE", True)


def interactive_reserve() -> int:
    return max(0, _env_int("EXO_INTERACTIVE_RESERVE", 1))


def short_reserve() -> int:
    return max(0, _env_int("EXO_SHORT_RESERVE", 1))


def small_prompt_tokens() -> int:
    return max(0, _env_int("EXO_SMALL_PROMPT_TOKENS", 1500))


def bg_max_wait_s() -> float:
    return max(0.0, _env_float("EXO_BG_MAX_WAIT_S", 25.0))


def decode_per_prefill() -> int:
    return max(1, _env_int("EXO_DECODE_PER_PREFILL", 16))


def prefill_cap_active() -> int:
    return max(1, _env_int("EXO_PREFILL_CAP_ACTIVE", 512))


def tp_interleaved_prefill() -> bool:
    return _env_truthy("EXO_TP_INTERLEAVED_PREFILL", False)


def tp_compare_tokens() -> bool:
    return _env_truthy("EXO_TP_COMPARE_TOKENS", True)


def bg_decode_per_prefill() -> int:
    return max(1, _env_int("EXO_BG_DECODE_PER_PREFILL", 4))


def equals_share() -> bool:
    return _env_truthy("EXO_EQUALS_SHARE", False)


def unlabeled_class() -> str:
    value = os.environ.get("EXO_UNLABELED_CLASS", "stream").strip().lower()
    return value if value in ("stream",) + VALID_CLASSES else "stream"


def class_from_header(value: object) -> str:
    """The class named by an ``X-MLX-Class`` header value, or "" when absent
    or not one of VALID_CLASSES.  Unknown values are ignored (the request is
    treated as unlabelled), matching the fork."""
    if not isinstance(value, str):
        return ""
    normalized = value.strip().lower()
    return normalized if normalized in VALID_CLASSES else ""


def resolve_request_class(label: str, stream: bool) -> str:
    """Resolve an explicit label ("" when the client sent none) and the
    request's ``stream`` flag into one of VALID_CLASSES.

    An explicit label always wins.  Otherwise EXO_UNLABELED_CLASS decides; its
    default ``stream`` is the fork's original rule: a streaming request is
    interactive, a non-streaming one is background."""
    if label in VALID_CLASSES:
        return label
    fallback = unlabeled_class()
    if fallback == "stream":
        return "interactive" if stream else "background"
    return fallback


def raw_request_class(task_params: object) -> str:
    """The explicit client label carried on a task_params object ("" if none)."""
    value = getattr(task_params, "request_class", "")
    return value if value in VALID_CLASSES else ""


def request_class_of(task_params: object) -> str:
    """Resolved class of a task_params object (explicit label or stream rule)."""
    return resolve_request_class(
        raw_request_class(task_params), bool(getattr(task_params, "stream", False))
    )


def is_interactive_task(task_params: object) -> bool:
    return request_class_of(task_params) == "interactive"


def classify_task(
    task_params: object, prompt_tokens: int | None = None
) -> tuple[str, bool]:
    """Return ``(resolved_class, is_short_job)`` for a task.

    ``is_short_job`` follows the fork's ``is_short_job``: an explicit
    ``normal`` label is a short job whatever its size (a job with a deadline
    gets the short lane); an explicit ``background`` (or interactive) label is
    never short; an unlabelled non-streaming request is short when its prompt
    token count is known and ``<= EXO_SMALL_PROMPT_TOKENS``.
    """
    label = raw_request_class(task_params)
    stream = bool(getattr(task_params, "stream", False))
    resolved = resolve_request_class(label, stream)
    if label == "normal":
        return resolved, True
    if label in ("background", "interactive"):
        return resolved, False
    limit = small_prompt_tokens()
    is_short = (
        limit > 0
        and prompt_tokens is not None
        and prompt_tokens <= limit
        and resolved != "interactive"
    )
    return resolved, is_short


def admission_limits(
    max_concurrent: int,
    running: Iterable[tuple[str, bool]],
) -> tuple[int, int]:
    """How many more background / long-background rows may be admitted now.

    ``running`` is ``[(resolved_class, is_short), ...]`` for the rows already
    active.  Returns ``(bg_capacity, long_capacity)`` as *remaining* counts
    (0 means that class is not admitted at this rank).  Mirrors the fork's
    ``bg_capacity`` / ``long_capacity`` computation:

    * ``bg_total = max_concurrent - interactive_reserve`` (clamped so at least
      one row can run), so background rows can never take the reserved slot(s).
    * ``long_total = max(1, bg_total - short_reserve)``, so long background
      rows can never take the slot(s) kept for short jobs.
    """
    if max_concurrent <= 0:
        return 0, 0
    running_list = list(running)
    reserve = interactive_reserve()
    if reserve > 0 and max_concurrent > 1:
        bg_total = max_concurrent - min(reserve, max_concurrent - 1)
    else:
        bg_total = max_concurrent
    bg_rows = [(c, s) for c, s in running_list if c != "interactive"]
    bg_capacity = max(0, bg_total - len(bg_rows))

    sr = short_reserve()
    if sr > 0:
        long_total = max(1, bg_total - sr)
        long_rows = [r for r in bg_rows if not r[1]]
        long_capacity = max(0, long_total - len(long_rows))
    else:
        long_capacity = bg_capacity
    return bg_capacity, long_capacity


def pop_rank_for_limits(bg_capacity: int, long_capacity: int) -> int:
    """Translate remaining capacities into the queue's ``max_rank`` for the
    next pop: 0 when no background slot is left (interactive only), 1 when
    only short background jobs may pass, 2 otherwise."""
    if bg_capacity <= 0:
        return RANK_INTERACTIVE
    if long_capacity <= 0:
        return RANK_SHORT
    return RANK_ANY


class PriorityTaskQueue(Generic[T]):
    """Drop-in priority queue for waiting generation tasks (fork's
    ``PriorityRequestQueue``, adapted).

    Three ranks: interactive, short background jobs, long background jobs.
    Pop order: a background request that has waited longer than
    ``max_bg_wait_s`` (aging, so interactive work cannot starve background
    forever), then interactive FIFO, then short jobs, then long jobs.
    ``max_rank`` limits what may be popped: 0 = interactive only, 1 = also
    short jobs, 2 = everything.  With ``enabled=False`` everything is one
    FIFO, i.e. stock behaviour.
    """

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        max_bg_wait_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._enabled = priority_enabled() if enabled is None else enabled
        self._max_bg_wait_s = (
            bg_max_wait_s() if max_bg_wait_s is None else max_bg_wait_s
        )
        self._clock = clock
        self._fifo: deque[tuple[float, T]] = deque()
        self._interactive: deque[tuple[float, T]] = deque()
        self._short: deque[tuple[float, T]] = deque()
        self._background: deque[tuple[float, T]] = deque()

    @property
    def enabled(self) -> bool:
        return self._enabled

    def _lane(self, request_class: str, is_short: bool) -> deque[tuple[float, T]]:
        if not self._enabled:
            return self._fifo
        if request_class == "interactive":
            return self._interactive
        return self._short if is_short else self._background

    def put(
        self,
        item: T,
        *,
        request_class: str = "background",
        is_short: bool = False,
        queued_at: float | None = None,
    ) -> None:
        stamp = self._clock() if queued_at is None else queued_at
        self._lane(request_class, is_short).append((stamp, item))

    def __len__(self) -> int:
        if not self._enabled:
            return len(self._fifo)
        return len(self._interactive) + len(self._short) + len(self._background)

    def __bool__(self) -> bool:
        return len(self) > 0

    def counts(self) -> tuple[int, int, int]:
        """(interactive, short, long) lane sizes (stock FIFO reports as
        (len, 0, 0))."""
        if not self._enabled:
            return len(self._fifo), 0, 0
        return len(self._interactive), len(self._short), len(self._background)

    def pop(self, max_rank: int = RANK_ANY) -> T:
        """Pop the next admissible item; raises IndexError when none."""
        if not self._enabled:
            if self._fifo:
                return self._fifo.popleft()[1]
            raise IndexError("pop from an empty queue")
        if max_rank >= RANK_SHORT and self._max_bg_wait_s > 0:
            heads: list[deque[tuple[float, T]]] = []
            if self._short and max_rank >= RANK_SHORT:
                heads.append(self._short)
            if self._background and max_rank >= RANK_ANY:
                heads.append(self._background)
            if heads:
                oldest = min(heads, key=lambda lane: lane[0][0])
                if self._clock() - oldest[0][0] > self._max_bg_wait_s:
                    return oldest.popleft()[1]
        if self._interactive:
            return self._interactive.popleft()[1]
        if max_rank >= RANK_SHORT and self._short:
            return self._short.popleft()[1]
        if max_rank >= RANK_ANY and self._background:
            return self._background.popleft()[1]
        raise IndexError("pop from an empty queue")

    def popleft(self) -> T:
        """Stock deque API: pop in priority order (rank 2)."""
        return self.pop(RANK_ANY)

    def remove(self, predicate: Callable[[T], bool]) -> int:
        """Drop every item matching ``predicate`` (e.g. a cancelled task).
        Returns the number removed."""
        removed = 0

        def _filter(lane: deque[tuple[float, T]]) -> deque[tuple[float, T]]:
            nonlocal removed
            kept: deque[tuple[float, T]] = deque()
            for stamp, item in lane:
                if predicate(item):
                    removed += 1
                else:
                    kept.append((stamp, item))
            return kept

        self._fifo = _filter(self._fifo)
        self._interactive = _filter(self._interactive)
        self._short = _filter(self._short)
        self._background = _filter(self._background)
        return removed

    def drain_items(self) -> list[T]:
        """All items in current pop order (no aging), for tests/introspection."""
        if not self._enabled:
            return [item for _, item in self._fifo]
        return (
            [item for _, item in self._interactive]
            + [item for _, item in self._short]
            + [item for _, item in self._background]
        )


def pick_pending_prefill(
    entries: Sequence[T],
    now: float,
    *,
    enabled: bool | None = None,
    max_bg_wait_s: float | None = None,
) -> int | None:
    """Index of the pending prefill to advance next, or None when empty.

    ``entries`` are objects with ``request_class``, ``is_short`` and
    ``queued_at`` attributes, in submission order.  The order is interactive,
    then short background, then long background.  With priority disabled (or
    an empty list) this is plain FIFO (index 0).

    Of the interactive entries, the one with the fewest ``remaining_tokens``
    is next: a chat turn of 3K new tokens must not wait for all of a cold 45K
    prompt (39 s).

    No entry waits longer than ``max_bg_wait_s`` for a chunk: then it is next,
    interactive ones before background ones.  It gets one chunk, and its wait
    starts again (``last_advanced``).  A background prompt that had waited once
    used to get all chunks from then on, 6 minutes for 343K tokens."""
    if not entries:
        return None
    is_enabled = priority_enabled() if enabled is None else enabled
    if not is_enabled:
        return 0
    wait_limit = bg_max_wait_s() if max_bg_wait_s is None else max_bg_wait_s
    interactive_idx: list[int] = []
    short_idx: list[int] = []
    long_idx: list[int] = []
    for i, entry in enumerate(entries):
        cls = getattr(entry, "request_class", "background")
        short = bool(getattr(entry, "is_short", False))
        if cls == "interactive":
            interactive_idx.append(i)
        elif short:
            short_idx.append(i)
        else:
            long_idx.append(i)

    def last_served(idx: int) -> float:
        queued_at = float(getattr(entries[idx], "queued_at", now))
        return max(queued_at, float(getattr(entries[idx], "last_advanced", 0.0)))

    if wait_limit > 0:
        for group in (interactive_idx, short_idx + long_idx):
            aged = [(last_served(idx), idx) for idx in group]
            aged = [(since, idx) for since, idx in aged if now - since > wait_limit]
            if aged:
                return min(aged)[1]
    if interactive_idx:
        return min(
            interactive_idx,
            key=lambda idx: int(getattr(entries[idx], "remaining_tokens", 0)),
        )
    if short_idx:
        return short_idx[0]
    if long_idx:
        return long_idx[0]
    return 0


def choose_chunk_budget(
    prefill_step_size: int,
    *,
    active_decoders: int,
    protect_decode: bool,
) -> tuple[int, int]:
    """Pick ``(chunk_tokens, decode_steps_per_chunk)`` for the next prefill
    chunk, mirroring the fork's ``_step`` / ``_prefill_chunk_size``.

    * No decoding rows: full prefill step, no interleaving (stock speed).
    * An interactive row is decoding (``protect_decode``): cap the chunk at
      ``EXO_PREFILL_CAP_ACTIVE`` and run ``EXO_DECODE_PER_PREFILL`` decode steps
      per chunk so a foreground stream keeps ~18-22 tok/s while a peer
      prefills (and the new prompt's TTFT only stretches modestly).
    * Only background rows are decoding: full chunk and fewer decode steps
      (``EXO_BG_DECODE_PER_PREFILL``) so an interactive request's cold prefill
      gets most of the GPU. (With EXO_EQUALS_SHARE only for such a request, see
      ``protect_decode_for``.)
    """
    step = max(1, int(prefill_step_size))
    if active_decoders <= 0:
        return step, 1
    if protect_decode:
        return min(step, prefill_cap_active()), decode_per_prefill()
    return step, bg_decode_per_prefill()


def protect_decode_for(
    decoder_classes: Iterable[str], waiting: Iterable[str] = ()
) -> bool:
    """Whether decoding rows need decode-speed protection: any interactive
    row among them (fork: ``protect_decode``).

    With EXO_EQUALS_SHARE (adurham fork) also any other, unless one of the prompts
    that wait to be read (``waiting``: their classes) is more urgent than all of
    them. Else a background reply came nearly to a stop, 16 tok/s in place of 88,
    for a prompt that nobody waited for either."""
    decoders, prompts = list(decoder_classes), list(waiting)
    if "interactive" in decoders:
        return True
    if not decoders or not prompts or not equals_share():
        return False
    return min(_URGENCY[it] for it in prompts) >= min(_URGENCY[it] for it in decoders)
