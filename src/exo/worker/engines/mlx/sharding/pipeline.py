import os
import sys
import time
from collections.abc import Generator
from inspect import signature
from typing import Any, Literal, Protocol, cast

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import ArraysCache, KVCache

from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.shared.types.worker.shards import PipelineShardMetadata
from exo.worker.engines.mlx.model_layout import text_transformer
from exo.worker.engines.mlx.sharding.blocks import CustomMlxLayer, LayerCallable

_pending_prefill_sends: list[tuple[mx.array, int, mx.distributed.Group]] = []


def flush_prefill_sends() -> None:
    for output, dst, group in _pending_prefill_sends:
        sent = mx.distributed.send(output, dst, group=group)
        mx.async_eval(sent)
    _pending_prefill_sends.clear()


def clear_prefill_sends() -> None:
    # Discard pending sends (e.g. on cancellation).
    _pending_prefill_sends.clear()


# 2026-08-07 (chunk-drive wire-ordering bug fix): a SEPARATE queue
# from ``_pending_prefill_sends`` above, specifically for a caller
# that needs BOTH the metaframe header AND the activation tensor
# fully deferred together (``ForwardStepInfo.defer_header=True`` --
# see that field's own docstring in ``pp_metaframe.py``). Kept
# structurally separate, not merged into ``_pending_prefill_sends``,
# for two reasons found via a `consult` review of this fix: (1)
# ``_pending_prefill_sends`` holds bare activation tensors with an
# implicit "the header for this was already sent eagerly" contract --
# mixing in entries that ALSO carry their own not-yet-sent header
# would silently break that invariant for every EXISTING caller of
# ``flush_prefill_sends()``; (2) keeping them separate makes "can a
# decode-queued send and a chunk-drive deferred pair ever coexist in
# the same list" trivially false by construction, rather than a fact
# that has to be reasoned about from call-site discipline alone.
_pending_prefill_metaframe_sends: list[
    tuple[mx.array, mx.array, mx.array, int, mx.distributed.Group]
] = []


def flush_prefill_metaframe_sends() -> None:
    """Send every queued (header, table, activation) triple, in the
    exact order they were queued, header-then-table-then-activation
    per entry -- restores the wire order rank 1's ``tick()`` dispatcher
    actually expects (metaframe bytes only ever flow while both sides
    are inside a handler dispatched by an announced control message;
    see ``Rank0BatchedDecodeGlue.tick()``'s RANK1_DRAINING phase,
    which calls this only AFTER ``send_prefill_advance_message`` has
    already put the announcing control header on the wire). Caller's
    responsibility to call this at the correct point in its own
    protocol -- this function has no opinion about WHEN is correct,
    only that queued entries are sent in FIFO order relative to each
    other."""
    for header, table, output, dst, group in _pending_prefill_metaframe_sends:
        sent_header = mx.distributed.send(header, dst, group=group)
        mx.eval(sent_header)
        sent_table = mx.distributed.send(table, dst, group=group)
        mx.eval(sent_table)
        sent_output = mx.distributed.send(output, dst, group=group)
        mx.eval(sent_output)
    _pending_prefill_metaframe_sends.clear()


def clear_prefill_metaframe_sends() -> None:
    # Discard queued (header, table, activation) triples (e.g. on
    # cancellation) -- mirrors clear_prefill_sends()'s own contract.
    _pending_prefill_metaframe_sends.clear()


def _pp_debug(event: str, rank: int, x: mx.array | None = None) -> None:
    """EXO_PP_DEBUG=1: one stderr line per pipeline hand-over (forces an eval of ``x``)."""
    if os.environ.get("EXO_PP_DEBUG") != "1":
        return
    detail = ""
    if x is not None:
        detail = (
            f" shape={x.shape} sum={float(cast(float, mx.abs(x).sum().item())):.4f}"
        )
    sys.stderr.write(f"[PP {event} r={rank} t={time.perf_counter():.3f}{detail}]\n")
    sys.stderr.flush()


def _to_wire(x: mx.array) -> mx.array:
    """A hidden state as it goes between pipeline ranks: JACCL's send/recv hung on float16
    tensors, so those travel as bfloat16 (each rank still computes in float16). Every other
    dtype goes as it is."""
    return x.astype(mx.bfloat16) if x.dtype == mx.float16 else x


def _indexed_keys(x: mx.array, cache: object) -> int:
    """Key slots a sparse-attention layer scores in this call (cached plus new), i.e. the
    length of the keys its cache returns, which decides whether its indexer selects."""
    if cache is None:
        return x.shape[1]
    first = cast(Any, cache)[0] if hasattr(cache, "caches") else cache
    # Batched caches hold one shared key buffer (`_idx` slots) and per-sequence offsets.
    shared_slots = cast(object, getattr(first, "_idx", None))
    if isinstance(shared_slots, int):
        return shared_slots + x.shape[1]
    offset = cast(object, getattr(first, "offset", 0))
    if isinstance(offset, int):
        return offset + x.shape[1]
    return int(cast(mx.array, offset).max().item()) + x.shape[1]


class PipelineFirstLayer(CustomMlxLayer):
    def __init__(
        self,
        original_layer: LayerCallable,
        r: int,
        group: mx.distributed.Group,
    ):
        super().__init__(original_layer)
        self.r: int = r
        self.group = group
        self.is_prefill: bool = False
        # Set (to index_topk) for DeepSeek-sparse-attention models whose layers share
        # the indexer's top-k selection across layers (GLM-5.2+). Their layers are called
        # as layer(x, mask, cache, prev_topk) and return (x, topk); the previous rank
        # sends the selection its last layer used once the context exceeds index_topk.
        self.shared_topk_size: int | None = None

    def __call__(self, x: mx.array, *args: object, **kwargs: object) -> mx.array:
        if self.r != 0:
            # We want to avoid GPU timeout errors by evalling the distributed operation
            # so that it stays on CPU, which does not have a timeout.
            x_dtype = x.dtype
            template = _to_wire(x)
            mx.eval(template)
            _pp_debug("FIRST-RECV-PRE", self.r)
            x = mx.distributed.recv_like(template, (self.r - 1), group=self.group)
            mx.eval(x)
            _pp_debug("FIRST-RECV-POST", self.r, x)
            if x.dtype != x_dtype:
                x = x.astype(x_dtype)
            if self.shared_topk_size is not None and len(args) >= 2:
                mask, cache = args[0], args[1]
                if _indexed_keys(x, cache) > self.shared_topk_size:
                    topk_template = mx.zeros(
                        (x.shape[0], 1, x.shape[1], self.shared_topk_size), mx.int32
                    )
                    prev_topk = mx.distributed.recv_like(
                        topk_template, (self.r - 1), group=self.group
                    )
                    mx.eval(prev_topk)
                    args = (mask, cache, prev_topk, *args[3:])
        return self.original_layer(x, *args, **kwargs)


class PipelineLastLayer(CustomMlxLayer):
    def __init__(
        self,
        original_layer: LayerCallable,
        r: int,
        s: int,
        group: mx.distributed.Group,
    ):
        super().__init__(original_layer)
        self.r: int = r
        self.s: int = s
        self.group = group
        self.original_layer_signature = signature(self.original_layer.__call__)
        self.is_prefill: bool = False
        self.queue_sends: bool = False
        # See PipelineFirstLayer.shared_topk_size.
        self.shared_topk_size: int | None = None

    def __call__(self, x: mx.array, *args: object, **kwargs: object) -> mx.array:
        cache = self.original_layer_signature.bind_partial(
            x, *args, **kwargs
        ).arguments.get("cache", None)

        result = cast(object, self.original_layer(x, *args, **kwargs))
        # GLM MoE DSA layers return (hidden state, indexer top-k). The hidden state goes
        # to the next rank, and so does the top-k when the model shares it across layers
        # (shared_topk_size): otherwise a shared layer at the start of the next rank
        # would attend densely instead of over the selected keys.
        extra: tuple[object, ...] = ()
        if isinstance(result, tuple):
            hidden, *rest = cast(tuple[object, ...], result)
            output = cast(mx.array, hidden)
            extra = tuple(rest)
        else:
            output = cast(mx.array, result)

        # Eval layer output to materialize it before send — this splits the graph
        # so the send is isolated and the receiving rank's recv can complete.
        mx.eval(output)
        # Taken before the send, whose result has the wire's dtype: all ranks must go on
        # with the same one, or their logits differ.
        output_dtype = output.dtype

        if self.r != self.s - 1:
            topk = extra[0] if extra else None
            send_topk = (
                cast(mx.array, topk).astype(mx.int32)
                if self.shared_topk_size is not None and topk is not None
                else None
            )
            if send_topk is not None:
                mx.eval(send_topk)
            output_to_send = _to_wire(output)
            if self.queue_sends:
                _pending_prefill_sends.append(
                    (output_to_send, (self.r + 1) % self.s, self.group)
                )
                if send_topk is not None:
                    _pending_prefill_sends.append(
                        (send_topk, (self.r + 1) % self.s, self.group)
                    )
            else:
                output = mx.distributed.send(
                    output_to_send, (self.r + 1) % self.s, group=self.group
                )
                if send_topk is not None:
                    # The next rank receives the hidden state first, then the top-k.
                    mx.eval(output)
                    mx.eval(
                        mx.distributed.send(
                            send_topk, (self.r + 1) % self.s, group=self.group
                        )
                    )
            if cache is not None:
                # CacheList (used by MLA models like DeepSeekV32, GLM MoE DSA)
                # doesn't have .keys directly; access via first sub-cache.
                _cache = cache[0] if hasattr(cache, "caches") else cache  # type: ignore
                if hasattr(_cache, "keys"):  # pyright: ignore[reportAny]
                    _cache.keys = mx.depends(_cache.keys, output)  # type: ignore
            mx.eval(output)
            if cache is not None and hasattr(_cache, "keys"):  # type: ignore
                mx.eval(_cache.keys)  # type: ignore

        # Every rank samples the next token itself, so each one needs the last rank's hidden
        # state. DECODE ONLY: pipeline_parallel_prefill orchestrates its own sends and
        # receives (queue_sends + flush_prefill_sends) and discards the output; a hand-over
        # in the middle of a pipelined prefill deadlocks it.
        if not self.is_prefill and self.s > 1:
            output = _to_wire(output)
            if self.s == 2:
                # Point to point: rank 1 has the hidden state, rank 0 receives it. An
                # all_gather on JACCL's ring can interleave with the point-to-point traffic
                # of the split itself.
                if self.r == self.s - 1:
                    mx.eval(output)
                    _pp_debug("SEND", self.r, output)
                    mx.eval(mx.distributed.send(output, 0, group=self.group))
                    _pp_debug("SEND-DONE", self.r)
                else:
                    _pp_debug("RECV-PRE", self.r)
                    output = mx.distributed.recv_like(
                        output, self.s - 1, group=self.group
                    )
                    mx.eval(output)
                    _pp_debug("RECV-POST", self.r, output)
            else:
                # More than two ranks: the middle ranks need it as well. Wait for the other
                # ranks on the CPU, as for the send and the receive: a GPU command buffer
                # that waited for the gather (the slice below) would wait for the slowest
                # rank, and the GPU watchdog fails command buffers that wait too long (a
                # later stage still compiling its kernels, or computing a long chunk).
                gathered = mx.distributed.all_gather(output, group=self.group)
                mx.eval(gathered)
                output = gathered[-output.shape[0] :]
                mx.eval(output)
            if output.dtype != output_dtype:
                output = output.astype(output_dtype)

        if extra:
            return cast(mx.array, cast(object, (output, *extra)))
        return output


def set_pipeline_prefill(model: nn.Module, is_prefill: bool) -> None:
    for layer in model.layers:  # type: ignore
        if isinstance(layer, (PipelineFirstLayer, PipelineLastLayer)):
            layer.is_prefill = is_prefill
    # Metaframe-layer counterpart (EXO_PP_METAFRAME=1 opt-in path,
    # pp_metaframe.py). Lazy import to avoid a module-load-time circular
    # import (pp_metaframe imports several names FROM this module) —
    # safe here since this only executes once both modules are already
    # fully loaded. A model either has legacy OR metaframe layers
    # installed, never both, so this is a no-op scan when the metaframe
    # path isn't in use (the isinstance check below simply matches
    # nothing).
    #
    # 2026-08-06 (regression fix): the OLD ambient
    # ``layer.is_prefill = is_prefill`` write here is now a DEAD WRITE
    # for MetaFramedPipelineLastLayer -- that layer's __call__ was
    # migrated (same session) to read phase/queue_sends from a
    # ForwardStepInfo contextvar instead of an ambient instance flag.
    # Calling set_forward_step_phase(...) here is the REAL fix,
    # restoring this call site's actual effect -- see
    # ForwardStepInfo's own "_FORWARD_STEP_INFO_DEFAULT" docstring in
    # pp_metaframe.py for the full incident (a guaranteed LookupError
    # on every metaframe forward) this closes.
    #
    # is_prefill=True maps to ForwardPhase.PREFILL_FINAL, not
    # PREFILL_CONTINUE: every REAL caller of set_pipeline_prefill
    # today (generate.py's prefill()/prefill_batched()) runs a
    # single, complete, non-interrupted prefill from this layer's own
    # perspective -- chunked INTERRUPTION (the only case that would
    # ever need PREFILL_CONTINUE) is driven exclusively through
    # ResumablePrefillSession.advance(), which calls
    # set_forward_step_info() directly with the correct phase itself,
    # never through this function.
    from exo.worker.engines.mlx.pp_metaframe import (
        ForwardPhase,
        MetaFramedPipelineLastLayer,
        set_forward_step_phase,
    )

    has_metaframe_layer = False
    for layer in model.layers:  # type: ignore
        if isinstance(layer, MetaFramedPipelineLastLayer):
            layer.is_prefill = is_prefill
            has_metaframe_layer = True
    if has_metaframe_layer:
        set_forward_step_phase(
            ForwardPhase.PREFILL_FINAL if is_prefill else ForwardPhase.DECODE
        )


def set_pipeline_queue_sends(model: nn.Module, queue_sends: bool) -> None:
    for layer in model.layers:  # type: ignore
        if isinstance(layer, PipelineLastLayer):
            layer.queue_sends = queue_sends
    # 2026-08-06 (regression fix, same rationale as
    # set_pipeline_prefill above): the ambient ``layer.queue_sends =
    # queue_sends`` write below is likewise dead for
    # MetaFramedPipelineLastLayer; set_forward_step_queue_sends(...)
    # is the real fix.
    from exo.worker.engines.mlx.pp_metaframe import (
        MetaFramedPipelineLastLayer,
        set_forward_step_queue_sends,
    )

    has_metaframe_layer = False
    for layer in model.layers:  # type: ignore
        if isinstance(layer, MetaFramedPipelineLastLayer):
            layer.queue_sends = queue_sends
            has_metaframe_layer = True
    if has_metaframe_layer:
        set_forward_step_queue_sends(queue_sends)


def get_inner_model(model: nn.Module) -> nn.Module:
    inner = text_transformer(model)
    if inner is None:
        raise ValueError(
            "Model must either have a 'model', 'transformer', or 'backbone' attribute"
        )
    return inner


def get_layers(inner_model_instance: nn.Module) -> list[LayerCallable]:
    # Handle both model.layers and model.h cases
    layers: list[LayerCallable]
    if hasattr(inner_model_instance, "layers"):
        layers = cast(list[LayerCallable], inner_model_instance.layers)
    elif hasattr(inner_model_instance, "h"):
        layers = cast(list[LayerCallable], inner_model_instance.h)
    else:
        raise ValueError("Model must have either a 'layers' or 'h' attribute")

    return layers


class PipelineShardFixup(Protocol):
    """A model family's adjustments after its layers were cut to [start_layer, end_layer):
    e.g. recomputing which cache entry its attention mask is built from."""

    def __call__(
        self,
        model: nn.Module,
        inner_model_instance: nn.Module,
        layers: list[LayerCallable],
        start_layer: int,
        end_layer: int,
    ) -> None: ...


class PipelineParallel(Protocol):
    """A model family's own pipeline split, for models whose stages exchange more than the
    one hidden-state tensor PipelineFirstLayer / PipelineLastLayer carry (e.g. state that
    later layers read from earlier ones). It keeps the node's layers
    [start_layer, end_layer), sets up the model's own sends and receives, evaluates the
    node's layers yielding ModelLoadingResponse progress as the generic split does, and
    returns the model."""

    def __call__(
        self,
        model: nn.Module,
        group: mx.distributed.Group,
        model_shard_meta: PipelineShardMetadata,
    ) -> Generator[ModelLoadingResponse, None, nn.Module]: ...


class HybridCacheModel(Protocol):
    """A model whose cache mixes attention (KV) and linear-attention/SSM entries."""

    def make_cache(self) -> list[ArraysCache | KVCache]: ...


_arrays_cache_make_mask = ArraysCache.make_mask


def _arrays_cache_make_mask_for_attention(
    self: ArraysCache,
    n: int,
    return_array: bool = False,
    window_size: int | None = None,
) -> mx.array | None:
    return _arrays_cache_make_mask(self, n)


def accept_attention_mask_options_on_arrays_caches() -> None:
    """Let ArraysCache.make_mask take create_attention_mask's keyword options.

    A hybrid model builds its attention mask from the cache entry at `fa_idx`. In a
    pipeline shard without attention layers that entry is an ArraysCache, whose make_mask
    takes only N; the mask goes unused there. This is set on the class rather than on the
    shard's cache objects: exo's prefill restores SSM states into new ArraysCache objects,
    and batching merges caches into new ones, so a per-object patch is lost after the
    first prefill.
    """
    setattr(ArraysCache, "make_mask", _arrays_cache_make_mask_for_attention)  # noqa: B010


def patch_hybrid_cache(
    model: HybridCacheModel,
    has_full_attn: bool,
    ssm_idx: int,
    has_linear: bool,
) -> None:
    """For a pipeline shard of a hybrid model that holds only one kind of layer, keep
    make_mask working on the cache entry the model reads its mask from."""
    if not has_full_attn:
        accept_attention_mask_options_on_arrays_caches()
    if has_linear:
        return
    original = model.make_cache

    def patched() -> list[ArraysCache | KVCache]:
        # No SSM layer: the SSM mask is built from an attention cache entry. Make it None.
        cache = original()
        orig_ssm_make_mask = cache[ssm_idx].make_mask

        def _ssm_mask(
            n: int, **kw: bool | int | None
        ) -> mx.array | Literal["causal"] | None:
            return orig_ssm_make_mask(n, **kw) if kw else None

        cache[ssm_idx].make_mask = _ssm_mask  # type: ignore
        return cache

    model.make_cache = patched


def patch_pipeline_model[T](model: T, group: mx.distributed.Group) -> T:
    # Patch __call__ on the model's class
    cls = model.__class__
    original_call = cls.__call__  # type :ignore
    call_signature = signature(original_call)  # type :ignore

    def patched_call(
        self: T,
        *args: object,
        **kwargs: object,
    ) -> mx.array:
        logits: mx.array = original_call(self, *args, **kwargs)  # type: ignore
        cache = call_signature.bind_partial(self, *args, **kwargs).arguments.get(
            "cache", None
        )

        # Add dependency to last cache entry to ensure distributed ops are evaluated
        if cache is not None and len(cache) > 0:  # type: ignore
            last = cache[-1]  # type: ignore
            dep_cache = last[0] if hasattr(last, "caches") else last  # type: ignore
            if hasattr(dep_cache, "keys") and dep_cache.keys is not None:  # type: ignore
                dep_cache.keys = mx.depends(dep_cache.keys, logits)  # type: ignore

        return logits

    cls.__call__ = patched_call
    return model
