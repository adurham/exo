# pyright: reportPrivateUsage=false
"""Metadata-framed PP transport (Phase 0.5 of the batched-PP sharding
design — see ``docs/hybrid-pp-prefill-tp-decode-design-2026-08-04.md``
Section 9).

Scope, per the doc's own Phase 0.5 isolation rationale: replace ONLY the
ambient-mutable-per-layer-state mechanism (``is_prefill``/``queue_sends``
instance flags toggled externally via ``set_pipeline_prefill``/
``set_pipeline_queue_sends``) with an explicit, wire-carried metadata
frame sent immediately before each activation tensor — NO scheduler, NO
batching, concurrency stays =1. That isolation is deliberate: a
transport bug found here, at concurrency=1, is vastly easier to localize
than the same bug discovered later under concurrency=2 batched load
(Risk #11 in the design doc).

Reviewed via `consult` before writing code (2026-08-05). Design points
directly informed by that review:

1. **Frame is header + per-request table, not a single flat tuple.**
   At concurrency=1 the table has exactly one row, but the SHAPE of the
   protocol (fixed header + a `(num_requests, ROW_WIDTH)` table) is the
   one that has to hold at Phase 1+ once multiple requests share one
   step. Building the flat concurrency=1-only version now would force a
   SECOND protocol change at Phase 1 — reintroducing the exact
   "transport bug or batching bug?" ambiguity Phase 0.5 exists to
   eliminate. The header/table split lets Phase 1's scheduler add rows
   without touching the frame's on-wire shape/dtype contract.
2. **A `version` field in the header.** Near-free now, saves a painful
   coordination problem later if the frame layout ever needs to change
   after real code depends on it.
3. **A startup handshake, not just an env var.** If rank 0 runs with
   ``EXO_PP_METAFRAME=1`` and rank 1 doesn't (or vice versa — a
   plausible operator mistake given ``start_cluster.sh``'s per-node
   launch), rank 1 does a plain-activation-shaped ``recv_like`` against
   a 4-int32 header frame (or the reverse) — a silent hang or garbage
   read, NOT a clean error. ``handshake_metaframe_protocol`` exchanges
   and asserts agreement on ``(enabled, version)`` between ranks before
   any real traffic flows, so a config mismatch fails loudly and fast
   at startup instead of wedging mid-request.
4. **Token-parity alone doesn't validate ``queue_sends`` timing.**
   ``queue_sends`` controls WHEN the underlying ``mx.distributed.send``
   actually fires (deferred to a batched flush during chunked prefill,
   vs immediate) — not just shape/metadata. A byte-identical-output test
   would NOT catch a regression here (the model is deterministic
   regardless of send timing, only wall-clock/deadlock risk changes).
   ``MetaFramedPipelineLastLayer`` preserves the exact same
   queue/flush semantics as today's ``PipelineLastLayer`` (reuses
   ``_pending_prefill_sends``/``flush_prefill_sends`` from
   ``auto_parallel.py`` rather than reimplementing queuing) so this
   class of regression is structurally impossible, not just untested.
5. **New classes, not in-place flag-gating.** ``MetaFramedPipelineFirstLayer``/
   ``MetaFramedPipelineLastLayer`` are new, separate classes (thin
   wrappers reusing ``CustomMlxLayer`` and the same send/recv
   primitives) rather than a flag inside the existing
   ``PipelineFirstLayer``/``PipelineLastLayer``. Today's shipped
   transport is completely untouched — the new path can be A/B'd for
   exact parity against it before ever becoming default, with zero risk
   of an in-place change regressing the trusted baseline.

Explicitly NOT addressed here (deferred to Phase 1+, per the doc's own
scoping): a rank-0 scheduler, batching multiple requests into one step,
or cancellation-by-eviction. The frame's ``num_requests``/table
structure is FORWARD-COMPATIBLE with that future work, not an
implementation of it.
"""

from __future__ import annotations

from contextvars import ContextVar
from enum import Enum, auto
from typing import Any, Final, cast

import mlx.core as mx
import mlx.nn as nn

from exo.worker.engines.mlx.sharding.blocks import CustomMlxLayer, LayerCallable
from exo.worker.engines.mlx.sharding.pipeline import (
    _pending_prefill_metaframe_sends,
    _pending_prefill_sends,
)


class ForwardPhase(Enum):
    """Which phase-transition state THIS specific forward-pass call is
    in -- 2026-08-06, Phase 2 (chunked-prefill interruption) scoping
    session. Replaces the old ``is_prefill: bool`` ambient instance
    flag (see ``MetaFramedPipelineLastLayer``'s own docstring for the
    reentrancy hazard that motivated removing it) AND fixes a second,
    independent bug found auditing that removal: the old
    ``is_last_chunk = not is_prefill`` derivation collapsed two
    genuinely distinct facts -- "is this call still prefilling" and
    "is THIS call the one where a chunk/phase boundary lands" -- into
    one boolean. That collapse was harmless in the original single-
    shot-prefill-then-decode world (there was never more than one
    prefill/decode transition to represent per request, so the two
    facts always agreed), but silently WRONG the moment prefill can
    span multiple chunks: a mid-prefill chunk (more chunks follow) and
    the request's FINAL prefill chunk (decode follows) both have
    ``is_prefill=True`` under the old boolean, yet need DIFFERENT
    ``is_last_chunk`` wire values.

    Per a `consult` review (2026-08-06): a 3-valued enum makes the
    invalid 4th combination two independent booleans would allow
    (``is_prefill=False, is_last_chunk=False`` -- meaningless) simply
    unrepresentable, rather than merely undocumented.

    - ``PREFILL_CONTINUE``: this chunk's forward pass just completed,
      but more chunks remain for this request's prefill. Wire:
      ``phase_flag=0, is_last_chunk=False`` -- a genuinely NEW
      combination this enum introduces; never emitted before chunked
      prefill existed.
    - ``PREFILL_FINAL``: this is the LAST prefill chunk for this
      request -- the next forward pass for this request will be a real
      decode step. Wire: ``phase_flag=0, is_last_chunk=True`` -- same
      bytes the old single-shot prefill call always sent for its one
      (only) chunk, so this variant is exact backward-compatible wire
      behavior for the non-chunked case.
    - ``DECODE``: an ordinary decode step. Wire: ``phase_flag=1,
      is_last_chunk=True`` -- identical to today's ``not is_prefill``
      derivation when ``is_prefill=False``, so this variant is also
      exact backward-compatible wire behavior.
    """

    PREFILL_CONTINUE = auto()
    PREFILL_FINAL = auto()
    DECODE = auto()

    @property
    def phase_flag(self) -> int:
        """0 = prefill (either PREFILL_CONTINUE or PREFILL_FINAL), 1 =
        decode -- matches ``encode_metaframe``'s existing wire
        contract exactly."""
        return 0 if self is not ForwardPhase.DECODE else 1

    @property
    def is_last_chunk(self) -> bool:
        """True for PREFILL_FINAL and DECODE (both were the OLD
        ``not is_prefill`` derivation's only two reachable outcomes);
        False ONLY for PREFILL_CONTINUE, the genuinely new state this
        enum makes representable."""
        return self is not ForwardPhase.PREFILL_CONTINUE


class ForwardStepInfo:
    """Bundles the two per-forward-pass facts
    ``MetaFramedPipelineLastLayer``/``BatchedMetaFramedPipelineLastLayer``
    need but the generic model layer loop (vendored, provider-agnostic
    ``deepseek_v4.py`` -- cannot import exo's own wrapper types, so
    cannot special-case which layers want extra kwargs) has no way to
    pass explicitly. Mirrors ``pp_batched_decode_layers.py``'s
    ALREADY-PROVEN ``_batch_step_context`` pattern for the structurally
    identical problem (per-step metadata a wrapper layer needs,
    invisible to the generic loop) -- deliberately the SAME mechanism,
    not a new one.

    Bundled into ONE object (not two independent contextvars) so
    ``phase``/``queue_sends`` can never be set out of sync with each
    other via two separate calls racing or one being forgotten --
    confirmed via a direct code audit that these two facts are
    genuinely ORTHOGONAL, not derivable from one another: the
    non-pipelined small-prompt prefill path (``generate.py``'s
    ``prefill()``, when ``num_tokens < prefill_step_size``, falls
    through to ``stream_generate`` rather than
    ``pipeline_parallel_prefill``) sets ``is_prefill=True`` but NEVER
    sets ``queue_sends=True`` -- so ``queue_sends`` cannot be derived
    as "``phase != DECODE``" the way it might naively look from the
    chunked-interruption case alone (which always uses
    ``pipeline_parallel_prefill``, where the two facts DO happen to
    coincide).

    REENTRANCY WARNING (2026-08-06, consult-reviewed): plain
    contextvars do NOT give a suspended Python generator its own
    isolated context (PEP 567 dropped PEP 550's generator-context-
    isolation). A prefill chunk's forward pass, paused mid-layer-loop
    via a generator, and an INTERLEAVED decode step's own forward pass
    run in the SAME context on the SAME thread -- if the decode step
    calls ``set_forward_step_info(...)`` for its own pass, that write
    is visible to the paused prefill generator's LATER reads after it
    resumes, corrupting its phase/queue_sends info. The FIX (not yet
    wired -- this is the primitive, not the caller discipline):
    whoever DRIVES an interruptible prefill generator MUST capture its
    own isolated context via ``contextvars.copy_context()`` at
    generator-creation time (with the info already set in that
    captured context) and resume the generator via that captured
    context's ``.run(...)``, never via a bare ``next()``/``send()`` on
    the ambient context. This makes the suspended generator's reads
    immune to whatever the interleaving decode step does to the
    ambient context in between. See the (not-yet-built) generate.py
    chunk-driving integration for where this discipline must be
    applied.
    """

    __slots__ = ("phase", "queue_sends", "defer_header")

    def __init__(
        self,
        *,
        phase: ForwardPhase,
        queue_sends: bool,
        defer_header: bool = False,
    ) -> None:
        self.phase = phase
        self.queue_sends = queue_sends
        # 2026-08-07 (chunk-drive wire-ordering bug fix, see
        # MetaFramedPipelineLastLayer.__call__'s own comment at its
        # queue_sends branch for the full incident). Additive,
        # defaults to False everywhere it isn't explicitly set to
        # True -- every EXISTING caller (decode's own per-step queued
        # send, which this whole mechanism was originally built for)
        # is completely unaffected; only ResumablePrefillSession's
        # chunk-drive advance() call opts in. Meaningful ONLY when
        # queue_sends is also True (mirrors a 3-state policy --
        # queue_sends=False: send immediately; queue_sends=True,
        # defer_header=False: header eager/activation deferred
        # (decode's existing, unchanged behavior); queue_sends=True,
        # defer_header=True: BOTH header and activation deferred,
        # for a caller that itself controls exactly when the deferred
        # pair is allowed to hit the wire -- see
        # flush_prefill_metaframe_sends() in auto_parallel.py).
        self.defer_header = defer_header


_forward_step_info_context: ContextVar["ForwardStepInfo"] = ContextVar(
    "forward_step_info_context"
)

# 2026-08-06 (regression fix, found auditing generate.py's REAL prefill
# call path before wiring pipeline_parallel_prefill's own generator-
# core split): the pre-migration ambient instance flags this whole
# mechanism replaced had SAFE PER-INSTANCE DEFAULTS --
# ``self.is_prefill: bool = False`` / ``self.queue_sends: bool =
# False`` at construction (git history: commit 199646566, before this
# session's ForwardStepInfo refactor). ``generate.py``'s real
# prefill()/prefill_batched() call sites set these two facts
# SEPARATELY and CONDITIONALLY (``set_pipeline_prefill(is_prefill=
# True)`` first, ``set_pipeline_queue_sends(queue_sends=True)`` only
# sometimes, later, depending on chunking) -- never atomically, the
# way ``ResumablePrefillSession``/``set_forward_step_info`` above
# assumes. A "no default, fail loud" contextvar was correct for
# CATCHING a caller that forgot to set anything, but it also broke
# every ALREADY-CORRECT non-atomic caller that relied on the old
# per-instance defaults to cover the gap between its two separate
# calls -- confirmed via consult review: this was a real regression
# (a guaranteed, unconditional LookupError on EVERY metaframe forward
# pass, since ``MetaFramedPipelineLastLayer.__call__`` calls
# ``get_forward_step_info()`` unconditionally, first thing), not a
# caller bug.
#
# Fix: restore the OLD safe default (``phase=DECODE,
# queue_sends=False`` -- exactly what a freshly-constructed
# pre-migration layer instance held) as this contextvar's floor, and
# add ``set_forward_step_phase``/``set_forward_step_queue_sends``
# below as PARTIAL, read-modify-write setters mirroring
# ``set_pipeline_prefill``/``set_pipeline_queue_sends``'s own existing
# two-separate-calls shape exactly -- so ``auto_parallel.py``'s real
# call sites can keep calling them independently, unchanged, and the
# metaframe layers underneath now actually track the real state again
# instead of silently no-oping. ``set_forward_step_info`` (the atomic,
# no-default setter) stays exactly as-is for ``ResumablePrefillSession``,
# which always knows both facts at once and should keep failing loud
# if it doesn't.
_FORWARD_STEP_INFO_DEFAULT = ForwardStepInfo(
    phase=ForwardPhase.DECODE, queue_sends=False
)


def set_forward_step_info(
    *, phase: ForwardPhase, queue_sends: bool, defer_header: bool = False
) -> None:
    """Set the current forward pass's phase/queue_sends for
    ``MetaFramedPipelineLastLayer``/``BatchedMetaFramedPipelineLastLayer``
    to read. Caller's responsibility to use ``copy_context().run(...)``
    around any interruptible (multi-yield) forward pass -- see
    ``ForwardStepInfo``'s docstring above for why a bare call here is
    unsafe for a paused generator sharing a thread with interleaved
    work."""
    _forward_step_info_context.set(
        ForwardStepInfo(phase=phase, queue_sends=queue_sends, defer_header=defer_header)
    )


def set_forward_step_phase(phase: ForwardPhase) -> None:
    """Partial setter: update ONLY ``phase``, preserving whatever
    ``queue_sends`` value (or the safe default) is already current.
    Mirrors ``set_pipeline_prefill``'s own call shape exactly -- see
    ``_FORWARD_STEP_INFO_DEFAULT``'s docstring above for why this
    exists alongside the atomic ``set_forward_step_info``."""
    current = _forward_step_info_context.get(_FORWARD_STEP_INFO_DEFAULT)
    _forward_step_info_context.set(
        ForwardStepInfo(phase=phase, queue_sends=current.queue_sends)
    )


def set_forward_step_queue_sends(queue_sends: bool) -> None:
    """Partial setter: update ONLY ``queue_sends``, preserving whatever
    ``phase`` value (or the safe default) is already current. Mirrors
    ``set_pipeline_queue_sends``'s own call shape exactly -- see
    ``_FORWARD_STEP_INFO_DEFAULT``'s docstring above for why this
    exists alongside the atomic ``set_forward_step_info``."""
    current = _forward_step_info_context.get(_FORWARD_STEP_INFO_DEFAULT)
    _forward_step_info_context.set(
        ForwardStepInfo(phase=current.phase, queue_sends=queue_sends)
    )


def get_forward_step_info() -> ForwardStepInfo:
    """Read the current forward pass's phase/queue_sends. Returns the
    safe default (``phase=DECODE, queue_sends=False`` --
    ``_FORWARD_STEP_INFO_DEFAULT``, matching the pre-migration ambient
    instance flags' own construction-time defaults) if no caller has
    set anything for this context yet -- restored 2026-08-06 as a
    regression fix; see ``_FORWARD_STEP_INFO_DEFAULT``'s docstring for
    the full incident this closes. NOT a silent-guess-at-random-phase
    default: DECODE/False is the SAME value every metaframe layer
    instance held before ANY caller ever touched it, so this restores
    old behavior exactly rather than inventing new semantics."""
    return _forward_step_info_context.get(_FORWARD_STEP_INFO_DEFAULT)


# The startup handshake asserts both ranks agree on this before any
# real traffic flows — see ``handshake_metaframe_protocol``.
#
# v2 (2026-08-05): added the ``extra_dim`` header field after the FIRST
# real cluster run surfaced a genuine correctness bug in v1 — DSv4-Flash
# broadcasts its residual stream to 4D ``(B, L, hc_mult, D)`` right
# after embedding (hyper-connections, see ``HyperHead``/
# ``mlx_lm.models.hyper_connection``) and keeps it that way through
# EVERY layer, only collapsing back to 3D at the final ``hc_head``/
# ``norm``. v1's ``activation_template_shape()`` hardcoded a 3D
# ``(batch, total_tokens, hidden_dim)`` template — silently wrong for
# any model using hyper-connections, since ``mx.distributed.recv_like``
# needs a template matching the ACTUAL sent tensor rank, not just its
# last-dim size. Never caught locally because the Phase 0.5 test suite
# (test_pp_metaframe.py) uses mlx-lm's plain Llama, which has no
# hyper-connections and stays 3D throughout — the gap was invisible
# until the real cluster A/B ran DSv4 for the first time.
#
# v3 (2026-08-05, Phase 1): added the ``batch_axis`` header field.
# Phase 0.5's protocol only ever had ONE request per frame, so
# ``total_tokens = sum(seq_lens)`` unambiguously meant "concatenate
# along the SEQUENCE axis" (the only case that mattered at
# concurrency=1: multiple prefill CHUNKS of the same request, stacked
# in sequence). Phase 1's decode batching is structurally different:
# N DIFFERENT requests, each contributing exactly 1 token, stacked
# along the BATCH axis (axis 0) — matching mlx-lm's own decode-step
# convention (`model(input_tokens[None], cache=...)`, confirmed by
# reading `mlx_lm.generate.generate_step`'s `_model_call`, and
# `prefill_batched`'s own `model(padded_tokens[:, offset:offset+n],
# cache=batched_cache)` batch-axis-0 convention). Reusing
# `total_tokens`/sequence-axis-concat for this case would silently
# produce the WRONG tensor shape (one long single-batch-row sequence
# instead of an N-row batch) with no protocol-level signal to catch
# it — `batch_axis` makes the distinction explicit and checkable
# instead of inferred from context. 0 = sequence-axis concat (Phase
# 0.5's only case, still the default so v1/v2 callers upgrading to v3
# need no behavior change), 1 = batch-axis stack (Phase 1's decode
# batching case).
# v4 (2026-08-16, design doc Section 93): added ``PHASE_CANCEL`` as a
# THIRD ``phase_flag`` value. The header SHAPE is unchanged (still
# ``_HEADER_FIELDS`` int32 values) -- verified before relying on it:
# prior to this change ``phase_flag`` was decoded by ``recv_metaframe``
# and stored on ``MetaFrame``, but NEVER range-validated and NEVER
# branched on anywhere in ``src/`` (audited 2026-08-16), so widening its
# domain cannot misparse an existing frame. The version is nonetheless
# bumped, because a v3 receiver paired with a v4 sender would decode a
# CANCEL frame as a prefill-chunk frame and then post an activation
# ``recv_like`` that the v4 sender never satisfies -- a silent hang,
# exactly the failure mode ``handshake_metaframe_protocol`` exists to
# make loud. The handshake itself needs no code change: it already
# encodes ``METAFRAME_PROTOCOL_VERSION`` into the value it agrees on, so
# bumping the constant is sufficient for a mixed-version pair to fail at
# startup instead of mid-request.
METAFRAME_PROTOCOL_VERSION = 4

# The three legal ``phase_flag`` values (header field [1]).
#
# PHASE_CANCEL is a header-only control frame: NO activation tensor
# follows it on the wire. Because the metaframe is already sequenced
# BEFORE the activation on the SAME ordered channel, a receiver that
# decodes PHASE_CANCEL simply never posts the activation ``recv_like``
# -- which is the entire point of making this a frame TYPE rather than a
# boolean rider on a data frame. There is no unmatched send/recv left
# behind and therefore no way for this to strand the peer in
# ``Event::wait`` (design doc Section 92's observed failure).
PHASE_PREFILL_CHUNK: Final[int] = 0
PHASE_DECODE_STEP: Final[int] = 1
PHASE_CANCEL: Final[int] = 2
_LEGAL_PHASE_FLAGS: Final[frozenset[int]] = frozenset(
    {PHASE_PREFILL_CHUNK, PHASE_DECODE_STEP, PHASE_CANCEL}
)

# Fixed-shape header, sent as one int32 array immediately before the
# per-request table (also int32) and, in turn, immediately before the
# activation tensor itself. Field order:
#   [0] version           — METAFRAME_PROTOCOL_VERSION, sanity-checked
#                            by the receiver on every frame (not just at
#                            handshake) — cheap, catches a hot-reload/
#                            mixed-binary skew the startup handshake
#                            can't see.
#   [1] phase_flag         — 0 = prefill chunk, 1 = decode step.
#   [2] num_requests       — table row count. Always 1 at Phase 0.5's
#                            concurrency=1 scope; Phase 1's decode
#                            batching increases this (up to
#                            max_concurrency, N=2 per the design doc's
#                            confirmed scope) without changing the
#                            header shape.
#   [3] hidden_dim         — activation tensor's LAST dim, so the
#                            receiver can derive the full recv_like
#                            template shape from the table's per-request
#                            seq_len without any side-channel knowledge.
#   [4] extra_dim          — v2 addition. 0 means the activation tensor
#                            is 3D: (batch, seq_len, hidden_dim) — the
#                            common case (plain transformer models). A
#                            positive value N means the activation
#                            tensor is 4D: (batch, seq_len, N,
#                            hidden_dim) — DSv4-Flash's hyper-connection
#                            residual stream, where N == config.hc_mult.
#                            Generalizes to "however many extra middle
#                            dims a given model's residual stream needs"
#                            without a further protocol-version bump, as
#                            long as it's exactly one extra dim between
#                            seq_len and hidden_dim (true for every
#                            architecture in this fork today).
#   [5] batch_axis          — v3 addition. 0 = sequence-axis concat
#                            (Phase 0.5's single-request-only
#                            convention: table rows describe
#                            consecutive chunks of ONE growing
#                            sequence, `total_tokens = sum(seq_lens)`
#                            is the tensor's axis-1 length, tensor's
#                            axis-0/batch dim is always 1). 1 =
#                            batch-axis stack (Phase 1's decode
#                            batching: table rows describe N DIFFERENT
#                            requests, each contributing exactly
#                            `seq_lens[i]` tokens on ITS OWN batch row
#                            — Phase 1 scope requires every row's
#                            `seq_lens[i]` to be equal, since decode
#                            steps are naturally uniform-length with
#                            no padding needed, per design doc Section
#                            6.2 item 1).
_HEADER_FIELDS = 6


# Per-request table row width (int32). Field order per row:
#   [0] request_uid_low32  — low 32 bits of the request UID. exo's
#                            request UIDs are already representable in
#                            32 bits in practice (monotonic counter,
#                            never near 2^32 in a live cluster's
#                            lifetime) — flagged here explicitly rather
#                            than silently truncating a wider ID if that
#                            assumption ever changes.
#   [1] seq_len             — this request's real (unpadded) token count
#                            in the current activation tensor's batch
#                            slot. At concurrency=1 there's no padding
#                            to describe; this is simply the chunk's
#                            token count.
#   [2] is_last_chunk       — 1 if this is the final chunk of THIS
#                            request's current phase (prefill or
#                            decode), 0 otherwise. Replaces
#                            ``is_prefill``'s implicit "are we still in
#                            this phase" signal with an explicit
#                            per-request flag.
#   [3] reserved            — always 0 today; keeps the row width a
#                            round number and gives Phase 1+ one field
#                            of headroom (e.g. a per-request phase
#                            override) without a shape change.
_ROW_WIDTH = 4


class PipelineCancelReceived(BaseException):
    """Raised by a metaframe RECEIVER the moment it decodes a
    ``PHASE_CANCEL`` header (design doc Section 93).

    Deliberately a ``BaseException``, mirroring
    ``generate.PrefillCancelled``'s own rationale: the runner's generic
    ``except Exception`` handling must NOT swallow a cancellation and
    convert it into a per-request error, because the correct outcome is
    "this request goes away, the runner stays alive and serves the next
    one" -- not "the runner reports a failure".

    Defined HERE rather than reusing ``generate.PrefillCancelled``
    purely to avoid an import cycle (``generate`` imports the metaframe
    layers, not the reverse). The chunk-loop driver translates it.

    SINGLE CONTROL AUTHORITY (Section 93): this is raised ONLY on
    receipt of a real CANCEL frame from the peer -- never from a rank's
    own local cancel state. Rank 0 is the sole decider; every other rank
    reacts to the wire and nothing else. That is what deletes the
    "both ranks decided at different chunks" race class outright rather
    than trying to synchronize it.
    """


class MetaFrame:
    """Decoded metadata frame — the Python-side view rank 1 (or any
    receiver) constructs after reading the raw header+table int32
    arrays off the wire."""

    __slots__ = (
        "version",
        "phase_flag",
        "hidden_dim",
        "extra_dim",
        "batch_axis",
        "request_uids",
        "seq_lens",
        "is_last_chunk",
    )

    def __init__(
        self,
        version: int,
        phase_flag: int,
        hidden_dim: int,
        extra_dim: int,
        batch_axis: int,
        request_uids: list[int],
        seq_lens: list[int],
        is_last_chunk: list[bool],
    ) -> None:
        self.version = version
        self.phase_flag = phase_flag
        self.hidden_dim = hidden_dim
        self.extra_dim = extra_dim
        self.batch_axis = batch_axis
        self.request_uids = request_uids
        self.seq_lens = seq_lens
        self.is_last_chunk = is_last_chunk

    @property
    def is_cancel(self) -> bool:
        """True when this is a header-only CANCEL control frame, meaning
        NO activation tensor follows it on the wire. A receiver that
        sees this must NOT post the activation ``recv_like``."""
        return self.phase_flag == PHASE_CANCEL

    @property
    def num_requests(self) -> int:
        return len(self.request_uids)

    @property
    def total_tokens(self) -> int:
        return sum(self.seq_lens)

    def activation_template_shape(self, batch_size: int = 1) -> tuple[int, ...]:
        """Shape of the activation tensor that immediately follows this
        frame on the wire, for use as a ``recv_like`` template.

        Two structurally different cases, selected by ``batch_axis``
        (see ``METAFRAME_PROTOCOL_VERSION``'s v3 comment for the full
        rationale):

        - ``batch_axis == 0`` (Phase 0.5's sequence-axis-concat
          convention, still the default): ``batch_size`` (the
          parameter, always 1 for this case) stays on axis 0,
          ``total_tokens = sum(seq_lens)`` becomes axis 1. Returns a
          3-tuple ``(batch_size, total_tokens, hidden_dim)`` when
          ``extra_dim == 0``, or a 4-tuple ``(batch_size, total_tokens,
          extra_dim, hidden_dim)`` when ``extra_dim > 0`` (DSv4's
          hyper-connection shape).
        - ``batch_axis == 1`` (Phase 1's decode-batching convention):
          ``num_requests`` (NOT the ``batch_size`` parameter, which is
          unused in this branch) becomes axis 0, and every request's
          ``seq_lens[i]`` must be equal (decode steps are uniform-
          length, no padding needed — design doc Section 6.2 item 1) —
          that shared value becomes axis 1. Returns a 3-tuple
          ``(num_requests, seq_len, hidden_dim)`` or a 4-tuple
          ``(num_requests, seq_len, extra_dim, hidden_dim)``.
        """
        if self.batch_axis == 1:
            if self.num_requests == 0:
                raise RuntimeError(
                    "activation_template_shape: batch_axis=1 but "
                    "num_requests=0 -- a batch-axis frame must describe "
                    "at least one request"
                )
            distinct_lens = set(self.seq_lens)
            if len(distinct_lens) != 1:
                raise RuntimeError(
                    f"activation_template_shape: batch_axis=1 requires "
                    f"every request's seq_len to be equal (decode steps "
                    f"are uniform-length, no padding), got "
                    f"seq_lens={self.seq_lens} -- {len(distinct_lens)} "
                    f"distinct values"
                )
            seq_len = self.seq_lens[0]
            if self.extra_dim > 0:
                return (self.num_requests, seq_len, self.extra_dim, self.hidden_dim)
            return (self.num_requests, seq_len, self.hidden_dim)
        if self.extra_dim > 0:
            return (batch_size, self.total_tokens, self.extra_dim, self.hidden_dim)
        return (batch_size, self.total_tokens, self.hidden_dim)


def encode_metaframe(
    *,
    phase_flag: int,
    hidden_dim: int,
    request_uid: int,
    seq_len: int,
    is_last_chunk: bool,
    extra_dim: int = 0,
) -> tuple[mx.array, mx.array]:
    """Build the (header, table) int32 array pair for a SINGLE request
    (concurrency=1 — Phase 0.5's scope; ``batch_axis=0``, unchanged
    behavior from v1/v2). Returns two separate arrays (not one
    concatenated array) so the receiver can ``recv_like`` the header
    with a truly fixed, protocol-version-independent shape before it
    knows ``num_requests`` — see ``recv_metaframe``.

    ``extra_dim``: 0 for a plain 3D ``(batch, seq_len, hidden_dim)``
    activation tensor (most models); pass the size of the extra middle
    dimension (e.g. DSv4-Flash's ``config.hc_mult``) for a 4D
    ``(batch, seq_len, extra_dim, hidden_dim)`` tensor. Caller derives
    this from the ACTUAL tensor being sent (``tensor.ndim == 4``), not
    from a static model-type check — see the layer classes below.

    For Phase 1's decode-batching case (N different requests stacked
    on the batch axis), use ``encode_batched_decode_metaframe``
    instead — a separate function, not an overload of this one, so
    Phase 0.5's already-cluster-verified single-request call sites are
    never touched by Phase 1 work (matching this module's own
    established "new functions/classes, not in-place mutation"
    pattern — see the module docstring's point 5 for the layer-class
    precedent this follows).
    """
    header = mx.array(
        [METAFRAME_PROTOCOL_VERSION, phase_flag, 1, hidden_dim, extra_dim, 0],
        dtype=mx.int32,
    )
    table = mx.array(
        [[request_uid & 0xFFFFFFFF, seq_len, int(is_last_chunk), 0]],
        dtype=mx.int32,
    )
    return header, table


def encode_batched_decode_metaframe(
    *,
    hidden_dim: int,
    request_uids: list[int],
    seq_len: int,
    extra_dim: int = 0,
) -> tuple[mx.array, mx.array]:
    """Build the (header, table) int32 array pair for Phase 1's
    BATCHED decode step — N different requests, each contributing
    exactly ``seq_len`` tokens (uniform-length, no padding, per design
    doc Section 6.2 item 1), stacked on the BATCH axis
    (``batch_axis=1`` — see ``METAFRAME_PROTOCOL_VERSION``'s v3
    comment for the full rationale).

    Always ``phase_flag=1`` (decode) and ``is_last_chunk=True`` for
    every row — Phase 1's scope is decode-ONLY batching (design doc:
    "2 concurrent plain (no DSpark) decode-only requests"); a decode
    step has no concept of "more chunks coming" the way a chunked
    prefill does, so this is not a simplification, it's the actual
    invariant for every frame this function will ever build within
    Phase 1's scope.
    """
    if not request_uids:
        raise RuntimeError(
            "encode_batched_decode_metaframe: request_uids is empty -- "
            "a batched decode frame must describe at least one request"
        )
    header = mx.array(
        [
            METAFRAME_PROTOCOL_VERSION,
            1,  # phase_flag: always decode for this function
            len(request_uids),
            hidden_dim,
            extra_dim,
            1,  # batch_axis: batch-axis stack
        ],
        dtype=mx.int32,
    )
    table = mx.array(
        [
            [uid & 0xFFFFFFFF, seq_len, 1, 0]  # is_last_chunk always True
            for uid in request_uids
        ],
        dtype=mx.int32,
    )
    return header, table


def encode_cancel_metaframe(*, request_uid: int) -> tuple[mx.array, mx.array]:
    """Build the (header, table) int32 array pair for a header-only
    CANCEL control frame (design doc Section 93). NO activation tensor
    follows this frame on the wire.

    The table still carries exactly one row, naming the request being
    cancelled, for two reasons: the receiver's table ``recv_like`` shape
    is derived from ``num_requests`` and so must stay well-formed
    (``recv_metaframe`` rejects ``num_requests < 1``), and the uid is
    what lets a receiver release the RIGHT request's state rather than
    performing a wholesale reset -- with
    ``EXO_MAX_CONCURRENT_REQUESTS=2`` a second live request's KV must
    survive a cancel aimed at its neighbour.

    ``seq_len`` is 0 and ``is_last_chunk`` is True: there is no
    activation, and no further frame for this request will follow.
    ``hidden_dim``/``extra_dim`` are 0 -- a receiver must never call
    ``activation_template_shape()`` on a CANCEL frame, and zeroing them
    makes an accidental call produce an obviously-degenerate shape
    rather than a plausible-looking one that would silently hang.
    """
    header = mx.array(
        [METAFRAME_PROTOCOL_VERSION, PHASE_CANCEL, 1, 0, 0, 0],
        dtype=mx.int32,
    )
    table = mx.array([[request_uid & 0xFFFFFFFF, 0, 1, 0]], dtype=mx.int32)
    return header, table


def send_cancel_metaframe(
    request_uid: int, dst: int, *, group: mx.distributed.Group
) -> None:
    """Send one header-only CANCEL frame to ``dst``. Convenience wrapper
    over ``encode_cancel_metaframe`` + ``send_metaframe`` so call sites
    cannot accidentally follow it with an activation send."""
    header, table = encode_cancel_metaframe(request_uid=request_uid)
    send_metaframe(header, table, dst, group=group)


def send_metaframe(
    header: mx.array,
    table: mx.array,
    dst: int,
    *,
    group: mx.distributed.Group,
) -> None:
    """Send the header then the table, each fully evaluated before the
    next send — matches the existing ``PipelineFirstLayer``/
    ``PipelineLastLayer`` convention of an explicit ``mx.eval`` before
    every ``mx.distributed.send`` to materialize the tensor and isolate
    the lazy graph (see those classes' own comments in
    ``auto_parallel.py``)."""
    sent_header = mx.distributed.send(header, dst, group=group)
    mx.eval(sent_header)
    sent_table = mx.distributed.send(table, dst, group=group)
    mx.eval(sent_table)


def recv_metaframe(src: int, *, group: mx.distributed.Group) -> MetaFrame:
    """Receive and decode one metadata frame. The header's shape is
    protocol-fixed (``_HEADER_FIELDS`` int32 values) so it can be
    ``recv_like``'d with a constant template with no prior knowledge;
    the table's shape is then derived from the header's decoded
    ``num_requests`` before the table itself is received."""
    header_template = mx.zeros((_HEADER_FIELDS,), dtype=mx.int32)
    header = mx.distributed.recv_like(header_template, src, group=group)
    mx.eval(header)
    header_values = cast(list[int], header.tolist())
    version: int = int(header_values[0])
    phase_flag: int = int(header_values[1])
    num_requests: int = int(header_values[2])
    hidden_dim: int = int(header_values[3])
    extra_dim: int = int(header_values[4])
    batch_axis: int = int(header_values[5])
    if version != METAFRAME_PROTOCOL_VERSION:
        raise RuntimeError(
            f"MetaFrame protocol version mismatch: received {version}, "
            f"this build expects {METAFRAME_PROTOCOL_VERSION} — a rank "
            f"is running mismatched code; do not proceed, this would "
            f"otherwise silently misparse the table/activation that "
            f"follows"
        )
    if phase_flag not in _LEGAL_PHASE_FLAGS:
        raise RuntimeError(
            f"MetaFrame decoded phase_flag={phase_flag}, which is not one "
            f"of {sorted(_LEGAL_PHASE_FLAGS)} (0=prefill chunk, 1=decode "
            f"step, 2=cancel) -- malformed frame, refusing to proceed. "
            f"Validated as of protocol v4: before CANCEL existed this "
            f"field was decoded but never checked, so a corrupt value "
            f"would have been carried silently into the activation "
            f"recv that follows."
        )
    if num_requests < 1:
        raise RuntimeError(
            f"MetaFrame decoded num_requests={num_requests} (must be "
            f">=1) — malformed frame, refusing to proceed"
        )

    table_template = mx.zeros((num_requests, _ROW_WIDTH), dtype=mx.int32)
    table = mx.distributed.recv_like(table_template, src, group=group)
    mx.eval(table)
    rows = cast(list[list[int]], table.tolist())

    return MetaFrame(
        version=version,
        phase_flag=phase_flag,
        hidden_dim=hidden_dim,
        extra_dim=extra_dim,
        batch_axis=batch_axis,
        request_uids=[int(row[0]) for row in rows],
        seq_lens=[int(row[1]) for row in rows],
        is_last_chunk=[bool(row[2]) for row in rows],
    )


def handshake_metaframe_protocol(
    enabled: bool,
    group: mx.distributed.Group | None,
) -> None:
    """Exchange and assert agreement on ``(enabled, version)`` across
    ALL ranks in ``group`` before any real request traffic flows.
    Call once at model-load/warmup time, not per-request.

    Rationale (consult review, 2026-08-05): a per-rank env var
    (``EXO_PP_METAFRAME``) mismatch between the two nodes — plausible
    given ``start_cluster.sh``'s per-node launch — would otherwise
    manifest as a silent hang (one rank sends a 4-int32 header frame,
    the other ``recv_like``s an activation-shaped template) or garbage
    data, not a clean error. This makes that failure mode loud and
    immediate instead.

    Uses ``mx.distributed.all_sum`` (available even when coordination
    collectives are otherwise disabled under Pipeline sharding, since
    this runs once at warmup before any PP-specific
    ``EXO_PP_NO_COORD_COLLECTIVE`` gating applies to per-request
    traffic) to agree on an encoded ``(enabled, version)`` value and
    compares it against every rank's own locally-computed value.
    """
    if group is None or group.size() <= 1:
        return
    local_code = mx.array(
        [(1 if enabled else 0) * 1_000_000 + METAFRAME_PROTOCOL_VERSION],
        dtype=mx.int64,
    )
    summed = mx.distributed.all_sum(
        local_code, group=group, stream=mx.default_stream(mx.Device(mx.cpu))
    )
    mx.eval(summed)
    expected_if_unanimous = int(local_code.item()) * group.size()
    if int(summed.item()) != expected_if_unanimous:
        raise RuntimeError(
            f"MetaFrame protocol handshake FAILED: not all {group.size()} "
            f"ranks agree on (EXO_PP_METAFRAME enabled, protocol version) "
            f"— this rank has enabled={enabled}, "
            f"version={METAFRAME_PROTOCOL_VERSION}. Refusing to serve: "
            f"a mismatched pair would otherwise hang or corrupt data on "
            f"the first real request instead of failing here at "
            f"startup. Check EXO_PP_METAFRAME is set IDENTICALLY on "
            f"every node in start_cluster.sh's launch."
        )


class MetaFramedPipelineFirstLayer(CustomMlxLayer):
    """Metadata-framed counterpart to ``PipelineFirstLayer``
    (auto_parallel.py). Structurally a thin wrapper reusing the SAME
    base class and the SAME underlying ``mx.distributed.recv_like``
    primitive — the only behavioral difference is HOW this layer learns
    what to expect (an explicit wire frame, not the ambient
    ``is_prefill`` instance flag no metaframe layer ever reads).

    Deliberately does NOT read or set ``is_prefill`` — a metaframe rank
    never needs it, and NOT reading it makes it structurally impossible
    for a metaframe layer to depend on external ambient state, closing
    off exactly the class of "did the caller forget to call
    set_pipeline_prefill() first" bug that motivated this refactor.
    """

    def __init__(
        self,
        original_layer: LayerCallable,
        r: int,
        group: mx.distributed.Group,
    ) -> None:
        super().__init__(original_layer)
        self.r: int = r
        self.group = group

    def __call__(self, x: mx.array, *args: object, **kwargs: object) -> mx.array:
        if self.r != 0:
            frame = recv_metaframe(self.r - 1, group=self.group)
            if frame.is_cancel:
                # Header-only CANCEL frame: NO activation follows, so we
                # must NOT post the recv below. Returning early instead
                # of receiving is precisely why this is a frame TYPE --
                # there is no unmatched send left on the wire and the
                # peer cannot be stranded in Event::wait.
                raise PipelineCancelReceived(frame.request_uids[0])
            template_shape = frame.activation_template_shape()
            x_bf16_template = mx.zeros(template_shape, dtype=mx.bfloat16)
            x_recv = mx.distributed.recv_like(
                x_bf16_template, self.r - 1, group=self.group
            )
            mx.eval(x_recv)
            x_dtype = x.dtype
            x = x_recv.astype(x_dtype) if x_dtype != mx.bfloat16 else x_recv
        return self.original_layer(x, *args, **kwargs)


class MetaFramedPipelineLastLayer(CustomMlxLayer):
    """Metadata-framed counterpart to ``PipelineLastLayer``
    (auto_parallel.py). Preserves ``queue_sends``' exact queuing
    semantics — the same ``_pending_prefill_sends``/
    ``flush_prefill_sends`` module-level queue from ``auto_parallel.py``
    is reused directly, not reimplemented, so the metaframe path cannot
    diverge from the existing path's send-timing behavior (see module
    docstring point 4).

    Includes the decode-only final-hidden-state handoff (last rank
    sends its output back to rank 0 for sampling, exactly matching
    ``PipelineLastLayer``'s own handoff) — this is REQUIRED for decode
    to function at all (rank 0 must receive the final hidden state to
    sample the next token), not optional scope. An earlier version of
    this docstring incorrectly described this handoff as "out of
    scope"; that was wrong — caught by Phase 0.5's own parity tests
    (decode diverged/deadlocked without it), which is exactly the kind
    of bug this isolated transport-only test phase exists to catch
    before it could compound with scheduler/batching code.
    """

    def __init__(
        self,
        original_layer: LayerCallable,
        r: int,
        s: int,
        group: mx.distributed.Group,
        *,
        request_uid: int,
    ) -> None:
        super().__init__(original_layer)
        self.r: int = r
        self.s: int = s
        self.group = group
        self.request_uid = request_uid
        # 2026-08-06 (Phase 2 scoping session): NO ambient is_prefill/
        # queue_sends instance flags -- see ForwardStepInfo's own
        # docstring for the reentrancy hazard that motivated removing
        # them (a paused prefill-chunk generator and an interleaved
        # decode step share one instance; an ambient flag one of them
        # mutates is visible to the other). Both facts are now read
        # PER-CALL from ``get_forward_step_info()`` inside __call__
        # below, never stored on self.

    def __call__(self, x: mx.array, *args: object, **kwargs: object) -> mx.array:
        step_info = get_forward_step_info()
        output: mx.array = self.original_layer(x, *args, **kwargs)
        mx.eval(output)

        if self.r != self.s - 1:
            out_dtype = output.dtype
            output_to_send = (
                output.astype(mx.bfloat16) if output.dtype != mx.bfloat16 else output
            )
            # DSv4-Flash's hyper-connection residual stream is 4D
            # (batch, seq_len, hc_mult, hidden_dim); everything else in
            # this fork is 3D (batch, seq_len, hidden_dim). seq_len is
            # always axis 1 and hidden_dim always the LAST axis
            # regardless of rank, so only the extra middle axis (if
            # present) needs deriving from the actual tensor shape —
            # never a static per-model-type assumption. See
            # METAFRAME_PROTOCOL_VERSION's v2 comment for the incident
            # this fixes.
            seq_len = int(output_to_send.shape[1])
            hidden_dim = int(output_to_send.shape[-1])
            extra_dim = int(output_to_send.shape[2]) if output_to_send.ndim == 4 else 0
            header, table = encode_metaframe(
                phase_flag=step_info.phase.phase_flag,
                hidden_dim=hidden_dim,
                request_uid=self.request_uid,
                seq_len=seq_len,
                is_last_chunk=step_info.phase.is_last_chunk,
                extra_dim=extra_dim,
            )
            dst = (self.r + 1) % self.s
            if step_info.queue_sends and step_info.defer_header:
                # 2026-08-07 (chunk-drive wire-ordering bug fix): a
                # caller that needs this rank's LOCAL forward pass to
                # produce ZERO wire traffic until it explicitly decides
                # to hand off (e.g. Rank0BatchedDecodeGlue.tick()'s
                # RANK0_LOCAL phase, which must not put ANYTHING on the
                # wire before its own HANDOFF/RANK1_DRAINING phases
                # have sent the announcing PrefillAdvanceMessage --
                # found via a real 2-process subprocess test: the
                # eager header send below would otherwise land on the
                # wire BEFORE rank 1's tick() dispatcher has any
                # announced control message to receive it under,
                # corrupting rank 1's very next recv_header() call,
                # which unconditionally expects a scheduler-wire
                # header first). Queues header+table+activation
                # TOGETHER; the caller is responsible for calling
                # flush_prefill_metaframe_sends() at the correct point
                # in ITS OWN protocol (see that function's docstring).
                _pending_prefill_metaframe_sends.append(
                    (header, table, output_to_send, dst, self.group)
                )
            elif step_info.queue_sends:
                # Match PipelineLastLayer's queued-send semantics exactly:
                # defer the ACTIVATION send (reusing the existing shared
                # queue), but the metadata frame is small and must arrive
                # BEFORE the activation on the wire regardless of queuing
                # — send it immediately; only the (much larger) activation
                # tensor benefits from batched-flush deferral.
                send_metaframe(header, table, dst, group=self.group)
                _pending_prefill_sends.append((output_to_send, dst, self.group))
            else:
                send_metaframe(header, table, dst, group=self.group)
                sent_forward = mx.distributed.send(
                    output_to_send, dst, group=self.group
                )
                # CRITICAL: force this send to execute NOW. MLX distributed
                # ops are lazy — building the graph node does not transmit
                # any bytes; only mx.eval() does. The decode-only handoff
                # block immediately below REASSIGNS `output` (see
                # `output = output_for_gather` further down), which would
                # silently drop the only reference to this send's lazy
                # graph node before anything ever forced it to run —
                # meaning the activation would NEVER actually reach the
                # peer rank, which then blocks forever in its own recv
                # (`MetaFramedPipelineFirstLayer.__call__`'s `mx.eval`)
                # until jaccl's hardcoded 15s deadline fires ("[jaccl]
                # recv() deadline in drain"). Found on the first real
                # 2-node cluster run (2026-08-05) via a `consult` review
                # of the exact failure trace — evaluating immediately here
                # matches every OTHER send in this file (`send_metaframe`,
                # the decode-gather sends below) and the pattern the
                # original `PipelineLastLayer` relies on implicitly (its
                # own un-evaluated send return value survives only because
                # nothing downstream ever overwrites/discards it before
                # the caller's own `mx.eval(output)` at the top of the
                # NEXT layer's forward pass — a property this decode-gather
                # block's reassignment breaks).
                mx.eval(sent_forward)
                output = sent_forward
            if out_dtype != mx.bfloat16:
                # Keep behavior symmetric with PipelineLastLayer, which
                # re-casts `output` (the return value, not the sent copy)
                # back to the caller's original dtype after the send call
                # returns a same-shape "sent" marker array.
                output = output.astype(out_dtype) if step_info.queue_sends else output

        # DECODE-ONLY final-hidden-state handoff: the last pipeline
        # stage (r == s-1) sends its output back to rank 0 so rank 0 can
        # sample the next token — mirrors PipelineLastLayer's own
        # handoff exactly (see that class's comment in auto_parallel.py
        # for why this is decode-only: during prefill the output is
        # discarded, and firing this handoff mid-prefill-pipeline would
        # deadlock it). Framed the same way as the forward hop for
        # protocol consistency, even though at concurrency=1 the
        # metadata carries no information rank 0 doesn't already know
        # from having sent the original chunk — Phase 1+ batching is
        # exactly the point where this return-path framing starts
        # carrying real information (which of several in-flight
        # requests this handoff belongs to).
        if step_info.phase is ForwardPhase.DECODE:
            gather_dtype = output.dtype
            output_for_gather = (
                output.astype(mx.bfloat16) if output.dtype != mx.bfloat16 else output
            )
            if self.r == self.s - 1:
                seq_len = int(output_for_gather.shape[1])
                hidden_dim = int(output_for_gather.shape[-1])
                extra_dim = (
                    int(output_for_gather.shape[2])
                    if output_for_gather.ndim == 4
                    else 0
                )
                header, table = encode_metaframe(
                    phase_flag=1,
                    hidden_dim=hidden_dim,
                    request_uid=self.request_uid,
                    seq_len=seq_len,
                    is_last_chunk=True,
                    extra_dim=extra_dim,
                )
                send_metaframe(header, table, 0, group=self.group)
                sent = mx.distributed.send(output_for_gather, 0, group=self.group)
                mx.eval(sent)
            elif self.r == 0:
                frame = recv_metaframe(self.s - 1, group=self.group)
                if frame.is_cancel:
                    # Section 93's rank1->rank0 audit: rank 0 blocks on
                    # THIS recv for the final hidden state. If the peer
                    # aborted, it announces via a CANCEL frame here too,
                    # otherwise rank 0 strands on its own recv after
                    # having decided to cancel.
                    raise PipelineCancelReceived(frame.request_uids[0])
                template = mx.zeros(
                    frame.activation_template_shape(), dtype=mx.bfloat16
                )
                output_for_gather = mx.distributed.recv_like(
                    template, self.s - 1, group=self.group
                )
                mx.eval(output_for_gather)
            # Middle ranks (s > 2): no-op passthrough, matching
            # PipelineLastLayer's own middle-rank behavior.

            if gather_dtype != mx.bfloat16:
                output_for_gather = output_for_gather.astype(gather_dtype)
            output = output_for_gather

        return output


def install_metaframed_pipeline_layers(
    model: nn.Module,
    group: mx.distributed.Group,
    *,
    request_uid: int,
) -> None:
    """Replace an already-``pipeline_auto_parallel``-sharded model's
    first/last ``PipelineFirstLayer``/``PipelineLastLayer`` instances
    with their metaframed counterparts, in place. Intended for Phase
    0.5's isolated A/B test harness (single request, concurrency=1) —
    NOT wired into the production model-loading path yet, since this is
    explicitly a validation-only artifact per the design doc's Phase
    0.5 scoping.
    """
    from exo.worker.engines.mlx.auto_parallel import _set_layers
    from exo.worker.engines.mlx.sharding.pipeline import (
        PipelineFirstLayer,
        PipelineLastLayer,
        get_inner_model,
        get_layers,
    )

    inner = get_inner_model(model)
    layers = list(get_layers(inner))
    replaced = 0
    for i, layer in enumerate(layers):
        if isinstance(layer, PipelineFirstLayer):
            layers[i] = MetaFramedPipelineFirstLayer(
                layer.original_layer, r=layer.r, group=layer.group
            )
            replaced += 1
        elif isinstance(layer, PipelineLastLayer):
            layers[i] = MetaFramedPipelineLastLayer(
                layer.original_layer,
                r=layer.r,
                s=layer.s,
                group=layer.group,
                request_uid=request_uid,
            )
            replaced += 1
    if replaced == 0:
        raise ValueError(
            "install_metaframed_pipeline_layers: found no "
            "PipelineFirstLayer/PipelineLastLayer instances to replace "
            "— model was not sharded via pipeline_auto_parallel, or "
            "install_metaframed_pipeline_layers was called twice"
        )
    _set_layers(model, cast(list[Any], layers))
