import copy
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import Any, ClassVar, Final, cast, final

import mlx.core as mx
from mlx_lm.generate import (
    BatchGenerator,
    GenerationBatch,
    PromptProcessingBatch,
    _merge_caches,
    generation_stream,
)

from exo.worker.engines.mlx.generator.awake import Awake, keep_busy
from exo.worker.engines.mlx.generator.drafting import Boarding
from exo.worker.engines.mlx.generator.turns import (
    SplitByLayers,
    is_alone,
    split_by_layers,
)

_PRECOMPUTE_TOP_K = 20
# More operations, and more megabytes, than any step has
_UNCUT = 1_000_000


@dataclass
class BatchTopKLogprobs:
    uids: list[int] = field(default_factory=list)
    indices: mx.array | None = None
    values: mx.array | None = None
    selected: mx.array | None = None
    _uid_to_row: dict[int, int] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._uid_to_row = {uid: i for i, uid in enumerate(self.uids)}

    def for_uid(self, uid: int) -> tuple[list[int], list[float], float] | None:
        if self.indices is None or self.values is None or self.selected is None:
            return None
        row = self._uid_to_row.get(uid)
        if row is None:
            return None
        return (
            cast(list[int], self.indices[row].tolist()),
            cast(list[float], self.values[row].tolist()),
            float(self.selected[row].item()),
        )


@dataclass
class _TopKBuffer:
    needs_topk: bool = False
    pending: BatchTopKLogprobs = field(default_factory=BatchTopKLogprobs)
    ready: BatchTopKLogprobs = field(default_factory=BatchTopKLogprobs)


def _get_buffer(batch: GenerationBatch) -> _TopKBuffer:
    buf = getattr(batch, "_topk_buffer", None)
    if buf is None:
        buf = _TopKBuffer()
        batch._topk_buffer = buf  # pyright: ignore[reportAttributeAccessIssue]
    return buf


def set_needs_topk(batch: GenerationBatch, needed: bool) -> None:
    _get_buffer(batch).needs_topk = needed


def take_ready_topk(batch: GenerationBatch) -> BatchTopKLogprobs:
    return _get_buffer(batch).ready


def _lazy_cache_metadata(cache: list[object]) -> list[mx.array]:
    """The per-sequence bookkeeping arrays a cache updates lazily at every step: an
    ArraysCache's left padding and lengths, which a linear attention layer moves on by the
    number of tokens it processed, and a batch KV cache's offsets.

    Not all of them are read during decode: a model builds its linear attention mask from
    one layer's cache, and MiniMax M3 positions the keys of its sparse-attention index cache
    with the attention cache's offsets, never reading the index cache's own. Unless they are
    evaluated, each update chains onto the last and keeps every earlier one alive, each
    holding a small Metal buffer, until the runner reaches Metal's resource limit and
    crashes: within an hour of steady generation with Qwen3.5's linear attention layers,
    and for MiniMax M3 (one buffer per layer per step) after about 8,000 decode steps of a
    batch that never empties."""
    arrays: list[mx.array] = []
    for entry in cache:
        sub_caches = cast(list[object] | None, getattr(entry, "caches", None))
        if sub_caches is not None:
            arrays.extend(_lazy_cache_metadata(sub_caches))
            continue
        for name in ("left_padding", "lengths", "offset"):
            value = cast(object, getattr(entry, name, None))
            if isinstance(value, mx.array):
                arrays.append(value)
    return arrays


def _log_probabilities(self: GenerationBatch, logits: mx.array) -> mx.array:
    if any(self.logits_processors or ()):
        processed_logits: list[mx.array] = []
        for e in range(len(self.uids)):
            sample_logits = logits[e : e + 1]
            if self.logits_processors[e]:
                history = mx.array(self.tokens[e])
                for processor in self.logits_processors[e]:
                    sample_logits = processor(history, sample_logits)
            processed_logits.append(sample_logits)
        logits = mx.concatenate(processed_logits, axis=0)

    # Normalise in float32. In bfloat16 the log-probs of the likeliest tokens are
    # rounded to steps of up to 0.125 and close candidates tie, which changes what
    # greedy and top-k sampling pick and what the API reports as log-probs.
    logits = logits.astype(mx.float32)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def _choose(self: GenerationBatch, logprobs: mx.array) -> mx.array:
    if not any(self.samplers or ()):
        return self.fallback_sampler(logprobs)
    all_samples: list[mx.array] = []
    for e in range(len(self.uids)):
        sample_sampler = self.samplers[e] or self.fallback_sampler
        all_samples.append(sample_sampler(logprobs[e : e + 1]))
    return mx.concatenate(all_samples, axis=0)


@final
@dataclass(frozen=True)
class ShowsLogprobs:
    """The sampler of a request whose client wants to see log-probabilities (adurham fork). In a
    model split by layers only the node that chooses the tokens has them, unless one asks."""

    sampler: Callable[[mx.array], mx.array]
    shows: ClassVar[bool] = True

    def __call__(self, logprobs: mx.array) -> mx.array:
        return self.sampler(logprobs)


def uncut_command_buffers() -> AbstractContextManager[object]:
    """MLX gives the GPU what it has collected for it whenever that is more than some operations
    or megabytes, and lets nobody go on who has given it more than EXO_MAX_ACTIVE_TASKS of such
    pieces. For a step of a model split by layers that is a trap: none of the second node's ends
    before the first one's half is there. Here only an evaluation ends a piece, which isn't
    counted. (A prompt's passes need the limit: it is what bounds their memory. They are out of
    this scope, and what it sets is this thread's alone: mlx/config.cpp.)"""
    config = cast(Any, getattr(mx, "config", None))
    if config is None:
        return nullcontext()  # an mlx from before that, such as the tests' one
    return cast(
        AbstractContextManager[object],
        config.scoped_update(
            MLX_MAX_OPS_PER_BUFFER=_UNCUT, MLX_MAX_MB_PER_BUFFER=_UNCUT
        ),
    )


def _awake(batch: GenerationBatch, split: SplitByLayers) -> Awake:
    awake = cast(Awake | None, getattr(batch, "_awake", None))
    if awake is None:
        awake = Awake(is_first=split.is_first)
        batch._awake = awake  # pyright: ignore[reportAttributeAccessIssue]
    return awake


def _exchange_of_tokens(batch: GenerationBatch) -> int:
    """The number of the exchange in which its next tokens come from the second node. 0: none, they
    are a prompt's last ones."""
    return cast(int, getattr(batch, "_exchange_of_tokens", 0))


def _step_of_split(
    self: GenerationBatch, split: SplitByLayers
) -> tuple[list[int], list[mx.array | None]]:
    """A step of a model split by layers over two nodes (adurham fork). Each node does it for a
    group of replies while the other one is at work on another group (turns.py), or waits.

    The second node chooses the tokens, for both. Only it has the logits, which saves the first
    one an LM head: that is a seventh of a step. If a client wants to see log-probabilities, both
    have them.

    Nobody waits for anything but the tokens, and for them, not for an operation on them, be it a
    reshape: that would be new work for the GPU, and end after everything the GPU was given
    before. On the second node this is the other group's step, which waits for the first node."""
    tokens, shown = cast(mx.array, self._next_tokens), self._next_logprobs
    self._current_tokens, self._current_logprobs = tokens, shown
    count = len(self.uids)
    alone, awake = count == 1 and is_alone(self), _awake(self, split)
    if split.is_first and alone:
        # Its GPU has done its half, or is about to, and the token takes as long again
        keep_busy(awake.busy_for)
    # All of it, and what is made here and computed in a later step, such as the first node's
    # log-probabilities, too
    with uncut_command_buffers():
        mx.eval(tokens)
        # What came with them, and before them, was meant for this step?
        split.check(_exchange_of_tokens(self))
        written = cast(list[int], tokens.tolist())

        awake.step(alone=alone)
        if not split.is_first:
            keep_busy(awake.busy_for)
        on_both = any(isinstance(it, ShowsLogprobs) for it in self.samplers or ())
        rows = mx.array([[token] for token in written], dtype=mx.uint32)
        logits = split.write(self.model, rows, self.prompt_cache, on_both=on_both)
        chosen: mx.array | None = None
        next_shown: mx.array | list[None] = [None] * count
        if logits is not None:
            logprobs = _log_probabilities(self, logits[:, -1, :])
            if not split.is_first:
                chosen = _choose(self, logprobs).astype(mx.uint32)
            if on_both:
                next_shown = logprobs
        self._next_tokens, exchange = split.from_the_second(chosen, count)
        self._exchange_of_tokens = exchange  # pyright: ignore[reportAttributeAccessIssue]
        self._next_logprobs = next_shown  # pyright: ignore[reportAttributeAccessIssue]
        # The first node computes them when they are due. Now they would keep its GPU waiting
        # for the second node, and the other group's step with it
        if isinstance(next_shown, mx.array) and not split.is_first:
            mx.async_eval(next_shown)
        mx.async_eval(*_lazy_cache_metadata(self.prompt_cache))

        if isinstance(shown, mx.array):
            mx.eval(shown)
        else:
            rows = cast(list[mx.array | None], shown)
            mx.eval([row for row in rows if row is not None])
    for text, token in zip(self.tokens, written, strict=True):
        text.append(token)
    return written, list(shown)


def _patched_step(
    self: GenerationBatch,
) -> tuple[list[int], list[mx.array] | list[mx.array | None]]:
    split = split_by_layers(self.model)
    if split is not None:
        return _step_of_split(self, split)

    # GPU-utilization probe (optional). Same pattern as the upstream mlx-lm
    # probe in mlx_lm/generate.py:GenerationBatch._step, copied here because
    # this monkey-patch replaces _step at import time so the upstream probe
    # never runs. Env-gated (MLX_GPU_TIME=1) — fast no-op when unset.
    import os as _os
    import sys as _sys
    import time as _time

    _gpu_probe = bool(_os.environ.get("MLX_GPU_TIME"))
    if _gpu_probe:
        _gpu_log_every = int(_os.environ.get("MLX_GPU_TIME_LOG_EVERY", "32"))
        _wall_start = _time.perf_counter()
        _gpu_ns_start = mx.metal.gpu_time_ns()

    self._current_tokens = self._next_tokens
    self._current_logprobs = self._next_logprobs
    inputs = self._current_tokens
    assert inputs is not None, "_step requires initialized _next_tokens"

    buf = _get_buffer(self)
    buf.ready = buf.pending
    buf.pending = BatchTopKLogprobs()

    if _gpu_probe:
        _t_pre_forward = _time.perf_counter()
    logits = self.model(inputs[:, None], cache=self.prompt_cache)
    logits = logits[:, -1, :]
    if _gpu_probe:
        _t_post_forward = _time.perf_counter()

    logprobs = _log_probabilities(self, logits)
    sampled = _choose(self, logprobs)

    self._next_tokens = sampled
    self._next_logprobs = logprobs

    if _gpu_probe:
        _t_pre_async_eval = _time.perf_counter()
    if buf.needs_topk:
        batch_size = len(self.uids)
        k = min(_PRECOMPUTE_TOP_K, logprobs.shape[1])
        pending_indices = mx.argpartition(-logprobs, k, axis=1)[:, :k]
        pending_values = mx.take_along_axis(logprobs, pending_indices, axis=1)
        sort_order = mx.argsort(-pending_values, axis=1)
        pending_indices = mx.take_along_axis(pending_indices, sort_order, axis=1)
        pending_values = mx.take_along_axis(pending_values, sort_order, axis=1)
        pending_selected = logprobs[mx.arange(batch_size), sampled]
        buf.pending = BatchTopKLogprobs(
            uids=list(self.uids),
            indices=pending_indices,
            values=pending_values,
            selected=pending_selected,
        )
        mx.async_eval(
            self._next_tokens,
            self._next_logprobs,
            pending_indices,
            pending_values,
            pending_selected,
            *_lazy_cache_metadata(self.prompt_cache),
        )
    else:
        mx.async_eval(
            self._next_tokens,
            self._next_logprobs,
            *_lazy_cache_metadata(self.prompt_cache),
        )

    if _gpu_probe:
        _t_post_async_eval = _time.perf_counter()

    current_lp = self._current_logprobs
    if isinstance(current_lp, mx.array):
        mx.eval(inputs, current_lp)
    elif current_lp:
        mx.eval(inputs, *current_lp)
    else:
        mx.eval(inputs)
    if _gpu_probe:
        _t_post_eval = _time.perf_counter()

    # NOTE: previous attempts to bound the per-step ArrayDesc leak via
    # mx.detach (single-node + recursive subgraph), mx.synchronize, and
    # gc.collect all failed (the leaked ArrayDescs aren't held by the
    # array graph, the worker queue, or Python ref cycles). Compile
    # cache clearing is a candidate but mx.clear_compile_cache crashes
    # the runner ("PyThreadState_Get: GIL released") — even after
    # holding the GIL the per-thread cache lifetime model is fragile.
    # Use MLX_DISABLE_COMPILE=1 at startup to test the compile-cache
    # hypothesis safely (paid for by re-tracing on every call).

    token_list = cast(list[int], inputs.tolist())
    for sti, ti in zip(self.tokens, token_list, strict=True):
        sti.append(ti)

    if isinstance(current_lp, mx.array):
        current_lp = list(current_lp)

    if _gpu_probe:
        _t_step_end = _time.perf_counter()
        _wall_ns = int((_t_step_end - _wall_start) * 1e9)
        _gpu_ns_delta = mx.metal.gpu_time_ns() - _gpu_ns_start

        def _ns(a: float, b: float) -> int:
            return int((b - a) * 1e9)

        _pre_fwd_ns = _ns(_wall_start, _t_pre_forward)
        _fwd_build_ns = _ns(_t_pre_forward, _t_post_forward)
        _sample_build_ns = _ns(_t_post_forward, _t_pre_async_eval)
        _async_ns = _ns(_t_pre_async_eval, _t_post_async_eval)
        _eval_block_ns = _ns(_t_post_async_eval, _t_post_eval)
        _post_eval_ns = _ns(_t_post_eval, _t_step_end)

        cnt = getattr(self, "_gpu_probe_cnt", 0) + 1
        self._gpu_probe_cnt = cnt
        self._gpu_probe_sum_wall = getattr(self, "_gpu_probe_sum_wall", 0) + _wall_ns
        self._gpu_probe_sum_gpu = getattr(self, "_gpu_probe_sum_gpu", 0) + _gpu_ns_delta
        self._gpu_probe_sum_pre_fwd = (
            getattr(self, "_gpu_probe_sum_pre_fwd", 0) + _pre_fwd_ns
        )
        self._gpu_probe_sum_fwd_build = (
            getattr(self, "_gpu_probe_sum_fwd_build", 0) + _fwd_build_ns
        )
        self._gpu_probe_sum_sample = (
            getattr(self, "_gpu_probe_sum_sample", 0) + _sample_build_ns
        )
        self._gpu_probe_sum_async = getattr(self, "_gpu_probe_sum_async", 0) + _async_ns
        self._gpu_probe_sum_eval = (
            getattr(self, "_gpu_probe_sum_eval", 0) + _eval_block_ns
        )
        self._gpu_probe_sum_post = (
            getattr(self, "_gpu_probe_sum_post", 0) + _post_eval_ns
        )
        if cnt % _gpu_log_every == 0:

            def avg(x: float) -> float:
                return x / cnt / 1e6

            B = inputs.shape[0] if hasattr(inputs, "shape") else len(inputs)
            pct = (
                (self._gpu_probe_sum_gpu / self._gpu_probe_sum_wall * 100.0)
                if self._gpu_probe_sum_wall > 0
                else 0.0
            )
            _sys.stderr.write(
                f"[GPU_TIME pid={_os.getpid()}] "
                f"steps={cnt} B={B} "
                f"wall={avg(self._gpu_probe_sum_wall):.2f} "
                f"gpu={avg(self._gpu_probe_sum_gpu):.2f} "
                f"pct={pct:.1f} "
                f"pre_fwd={avg(self._gpu_probe_sum_pre_fwd):.3f} "
                f"fwd_build={avg(self._gpu_probe_sum_fwd_build):.2f} "
                f"sample={avg(self._gpu_probe_sum_sample):.3f} "
                f"async={avg(self._gpu_probe_sum_async):.3f} "
                f"eval={avg(self._gpu_probe_sum_eval):.2f} "
                f"post={avg(self._gpu_probe_sum_post):.2f}\n"
            )
            _sys.stderr.flush()

    return token_list, current_lp


_original_extend = cast(
    Callable[[GenerationBatch, GenerationBatch], None],
    GenerationBatch.extend,
)


def _logprob_rows(logprobs: mx.array | list[mx.array]) -> list[mx.array]:
    return list(logprobs) if isinstance(logprobs, mx.array) else logprobs


def _extend_with_array_logprobs(self: GenerationBatch, batch: GenerationBatch) -> None:
    """The patched step keeps a step's log-probs as one [batch, vocab] array, where
    mlx-lm keeps a list of rows, so that it can take the top-k of every row at once.
    mlx-lm's extend appends to those lists: give it lists."""
    for generation_batch in (self, batch):
        generation_batch._current_logprobs = _logprob_rows(
            generation_batch._current_logprobs
        )
        generation_batch._next_logprobs = _logprob_rows(generation_batch._next_logprobs)
    # Of a split model: its next tokens are there when the later ones are
    exchange = max(_exchange_of_tokens(self), _exchange_of_tokens(batch))
    self._exchange_of_tokens = exchange  # pyright: ignore[reportAttributeAccessIssue]
    _original_extend(self, batch)


_original_prompt = cast(
    Callable[[PromptProcessingBatch, list[list[int]]], None],
    PromptProcessingBatch.prompt,
)


def _prompt_after_decode_step(
    self: PromptProcessingBatch, tokens: list[list[int]]
) -> None:
    """BatchGenerator._next async-evaluates the batch's next decode step and then processes new
    prompts. Wait for that step first. With MLX_METAL_FAST_SYNCH, a tensor-parallel prompt eval
    started while the step's collectives are still running can deadlock: its GPU work spins
    waiting for the communication stream, which is still waiting for the step's GPU work."""
    if tokens:
        mx.synchronize(generation_stream)
    if len(tokens) > 1 and _writes_drafted(self):
        # In one batch each would get a little of the others' rounding, and whether two prompts end
        # in the same step is a matter of chance
        apart = [_only(self, n) for n in range(len(tokens))]
        for one, own in zip(apart, tokens, strict=True):
            _original_prompt(one, [own])
        for index, entry in enumerate(self.prompt_cache):
            self.prompt_cache[index] = entry.merge(
                [one.prompt_cache[index].extract(0) for one in apart]
            )
        return
    _original_prompt(self, tokens)


def _writes_drafted(batch: PromptProcessingBatch) -> bool:
    """Whether its replies go on in generator/drafting.py"""
    return bool(getattr(batch.model, WRITES_DRAFTED, False))


# On a model whose replies are written by drafting.Drafted
WRITES_DRAFTED: Final = "_writes_drafted"


def _only(batch: PromptProcessingBatch, index: int) -> PromptProcessingBatch:
    """One of its prompts, with the same list of tokens"""
    one = copy.copy(batch)
    one.uids = [batch.uids[index]]
    one.tokens = [batch.tokens[index]]
    one.prompt_cache = _merge_caches([batch.extract_cache(index)])
    return one


_original_generate = cast(
    Callable[[PromptProcessingBatch, list[list[int]]], Any],
    PromptProcessingBatch.generate,
)


def _generate_or_board(self: PromptProcessingBatch, tokens: list[list[int]]) -> Any:
    if not _writes_drafted(self):
        return _original_generate(self, tokens)
    if any(len(own) > 1 for own in tokens):
        self.prompt([own[:-1] for own in tokens])
    return Boarding(self, tokens)


_original_remove = cast(
    Callable[[BatchGenerator, list[int], bool], dict[int, object]],
    BatchGenerator.remove,
)


def _remove_in_its_stream(
    self: BatchGenerator, uids: list[int], return_prompt_caches: bool = False
) -> dict[int, object]:
    """mlx-lm takes replies out (cancelled ones, and those that a stop sequence ends) in whatever
    stream is the current one, and not in the steps' own. To the GPU that is another queue. In a
    model split by layers, where a step waits for the other node, the two queues then waited for
    each other: on the Studios, whenever a group kept some of its replies and lost others."""
    if split_by_layers(self.model) is None:
        return _original_remove(self, uids, return_prompt_caches)
    with mx.stream(self.stream):
        return _original_remove(self, uids, return_prompt_caches)


def apply_batch_gen_patch() -> None:
    BatchGenerator.remove = _remove_in_its_stream
    GenerationBatch._step = _patched_step  # pyright: ignore[reportAttributeAccessIssue]
    GenerationBatch.extend = _extend_with_array_logprobs
    PromptProcessingBatch.prompt = _prompt_after_decode_step
    PromptProcessingBatch.generate = _generate_or_board
