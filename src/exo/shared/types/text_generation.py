"""Canonical internal type for text generation task parameters.

All external API formats (Chat Completions, Claude Messages, OpenAI Responses)
are converted to TextGenerationTaskParams at the API boundary via adapters.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, WrapValidator

from exo.shared.logging import logger
from exo.shared.types.common import ModelId, TruncatingString

MessageRole = Literal["user", "assistant", "system", "developer", "tool"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh"]
# Union of the reasoning-effort vocabularies clients may send, weakest ->
# strongest. Hermes / OpenAI-style clients send levels ABOVE this wire's
# ceiling (e.g. "max", "ultra"); those are clamped DOWN to the ceiling at the
# API boundary by clamp_reasoning_effort() instead of tripping the pydantic
# Literal with a 422.
REASONING_EFFORT_LADDER = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
    "ultra",
)
# Strongest level this wire accepts. The DeepSeek-V4 encoder maps wire "xhigh"
# to its own strongest ("max") prompt, so "xhigh" IS this wire's model-max tier.
REASONING_EFFORT_CEILING = "xhigh"


def clamp_reasoning_effort(effort: str) -> str:
    """Clamp a client-supplied reasoning effort to this wire's ceiling.

    Clients may request a level stronger than this wire accepts (e.g. ``max``
    or ``ultra``); per the "assume the model's max" directive those are clamped
    DOWN to ``REASONING_EFFORT_CEILING`` rather than rejected. An ``effort``
    that is NOT in ``REASONING_EFFORT_LADDER`` is returned unchanged, so a
    genuine typo still reaches the ``ReasoningEffort`` Literal and is rejected
    with a 422 naming the valid set -- only ladder-known over-ceiling levels
    clamp.
    """
    if effort not in REASONING_EFFORT_LADDER:
        return effort
    if REASONING_EFFORT_LADDER.index(effort) <= REASONING_EFFORT_LADDER.index(
        REASONING_EFFORT_CEILING
    ):
        return effort
    return REASONING_EFFORT_CEILING


# How a model wants prior-turn reasoning content handled. Drives both the
# server-side encoder (drop vs keep) and the integration configs we emit
# (e.g. opencode's per-model `interleaved` flag).
#   - "none":            model has no reasoning channel.
#   - "post_last_user":  reasoning is only meaningful for the latest assistant
#                        turn; older turns can drop it (drop_thinking=True).
#   - "suffix":          reasoning is embedded in the assistant content as a
#                        suffix/prefix; round-tripping content already covers
#                        it (no separate `reasoning_content` round-trip).
#   - "channel":         reasoning lives on a dedicated channel (Harmony, etc.)
#                        and must be sent back verbatim every turn.
#   - "tool_conditional": always round-trip when the conversation has tools;
#                        the model relies on prior reasoning to chain tool
#                        calls (DeepSeek V3.2 / V4).
ReasoningDialect = Literal[
    "none", "post_last_user", "suffix", "channel", "tool_conditional"
]


def resolve_reasoning_params(
    reasoning_effort: ReasoningEffort | None,
    enable_thinking: bool | None,
) -> tuple[ReasoningEffort | None, bool | None]:
    """
    enable_thinking=True  -> reasoning_effort stays unset (the model's default)
    enable_thinking=False -> reasoning_effort="none"
    reasoning_effort="none" -> enable_thinking=False
    reasoning_effort=<anything else> -> enable_thinking=True
    """
    resolved_effort: ReasoningEffort | None = reasoning_effort
    resolved_thinking: bool | None = enable_thinking

    if reasoning_effort is None and enable_thinking is False:
        resolved_effort = "none"

    if enable_thinking is None and reasoning_effort is not None:
        resolved_thinking = reasoning_effort != "none"

    return resolved_effort, resolved_thinking


class InputMessageContent(TruncatingString):
    truncate_length = 100


class InputMessage(BaseModel, frozen=True):
    """Internal message for text generation pipelines."""

    role: MessageRole
    content: InputMessageContent


class Base64Image(TruncatingString):
    truncate_length = 10


def _wrap_chat_value(x: Any) -> Any:  # pyright: ignore[reportAny]
    if isinstance(x, (InputMessageContent, Base64Image)):
        return x
    if isinstance(x, str):
        return InputMessageContent(x)
    if isinstance(x, dict):
        return {k: _wrap_chat_value(v) for k, v in x.items()}  # pyright: ignore[reportUnknownVariableType]
    if isinstance(x, list):
        return [_wrap_chat_value(i) for i in x]  # pyright: ignore[reportUnknownVariableType]
    return x  # pyright: ignore[reportAny]


type ChatTemplateValue = Annotated[
    InputMessageContent
    | Base64Image
    | dict[str, ChatTemplateValue]
    | list[ChatTemplateValue]
    | str
    | int
    | float
    | MessageRole
    | bool,
    WrapValidator(lambda a, b: b(_wrap_chat_value(a))),  # pyright: ignore[reportAny]
]


# OpenAI ``service_tier`` values that mark a request as best-effort background
# work (cheaper / slower / lower scheduling priority). We map any of these to
# ``TextGenerationTaskParams.low_priority`` so the prefix cache evicts such a
# request's leaf before interactive sessions. ``auto``/``default``/``priority``
# and unset are treated as interactive (normal priority).
LOW_PRIORITY_SERVICE_TIERS: frozenset[str] = frozenset({"flex", "scale", "batch"})


# OpenAI ``service_tier`` values that mark a request as a PROTECTED interactive
# session. We map these to ``TextGenerationTaskParams.high_priority`` so the
# prefix cache evicts such a request's leaf LAST — after low-priority background
# leaves AND untagged normal-priority leaves are exhausted. This keeps a
# long-lived interactive conversation's expensive hot KV cache resident across
# turns against any competitor (background aux OR an untagged co-equal session)
# and memory pressure, avoiding a multi-minute cold re-prefill of 100K+ context.
# ``flex``/``scale``/``batch`` are low priority; ``auto``/``default`` and unset
# remain normal priority; only the explicit ``priority`` tier is high priority.
HIGH_PRIORITY_SERVICE_TIERS: frozenset[str] = frozenset({"priority"})


class TextGenerationTaskParams(BaseModel, frozen=True):
    """Canonical internal task params for text generation.

    Every API adapter converts its wire type into this before handing
    off to the master/worker pipeline.
    """

    model: ModelId
    input: list[InputMessage]
    instructions: InputMessageContent | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    bench: bool = False
    use_prefix_cache: bool = False
    # Best-effort background request: its prefix-cache leaf is evicted before
    # interactive sessions when the cache is over its session cap. Set by the
    # chat-completions adapter from a non-default OpenAI ``service_tier``
    # (flex/scale/batch). Keeps a live conversation's KV from being evicted by
    # background aux work (e.g. context compression) that shares the instance.
    low_priority: bool = False
    # Protected interactive request: its prefix-cache leaf is evicted LAST (after
    # low-priority background AND untagged normal leaves). Set by the
    # chat-completions adapter from the OpenAI ``service_tier: priority`` value.
    # Keeps a live 100K+ conversation's hot KV resident across turns against any
    # competing leaf and memory pressure, avoiding a multi-minute re-prefill.
    high_priority: bool = False
    # Explicit request class from the ``X-MLX-Class`` header (or a service_tier
    # fallback): "interactive" (a human waits), "normal" (a job with a deadline,
    # e.g. memory extraction), "background" (nobody waits, e.g. a post-turn
    # review). "" = the client sent none, so the worker's scheduler falls back to
    # the stream flag rule (stream=True -> interactive, else background). See
    # exo/shared/request_priority.py for how the lanes, reserves and aging use it.
    request_class: str = ""
    top_k: int | None = None
    stop: str | list[str] | None = None
    seed: int | None = None
    chat_template_messages: list[dict[str, ChatTemplateValue]] | None = None
    reasoning_effort: ReasoningEffort | None = None
    enable_thinking: bool | None = None
    # Optional client cap on how many tokens a still-open reasoning block may run
    # for before the serve path forces a clean end-of-thinking transition (the
    # degeneration guard's reasoning-budget limiter -- see
    # ``dsv41/reasoning_budget.py``). None => the engine's own default
    # (``EXO_REASONING_BUDGET_FRACTION`` x ``max_output_tokens``, capped by
    # ``EXO_REASONING_BUDGET_MAX_TOKENS``). A client sends this to bound reasoning
    # depth without lowering the whole generation budget.
    reasoning_budget_tokens: int | None = None
    logprobs: bool = False
    top_logprobs: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    repetition_context_size: int | None = None
    presence_penalty: float | None = None
    presence_context_size: int | None = None
    frequency_penalty: float | None = None
    # Sent inline with the request to the nodes that run it
    images: list[Base64Image] = Field(default_factory=list)
    # Opaque client-supplied correlation id. The API node that took the request
    # lists it, with the request's CommandId, at GET /_exo/serving
    # ("correlationIds") from the moment the request is handed to its instance --
    # i.e. BEFORE prefill runs and therefore long before the first streamed chunk
    # exists. (Until upstream #2597 it was echoed in State.tasks; requests are no
    # longer in the cluster's state.)
    #
    # Why this exists: the only pre-existing way for a client to learn the
    # CommandId of its own in-flight request was to read the ``id`` field of
    # the first streamed SSE chunk. During prefill no chunk has been streamed
    # yet, so a client could not name the request it wanted to cancel until
    # prefill was already over -- making the mid-prefill cancel window (the
    # window ``PrefillCancelled`` covers) unreachable from any test harness.
    # With this field a client generates its own id up-front, then polls
    # /_exo/serving to resolve it to the real CommandId while the request is still
    # prefilling. Purely informational: exo never interprets it, never keys
    # anything on it, and does not require it to be unique.
    correlation_id: str | None = None

    prefill_endpoint: str | None = None

    def with_card_sampling_defaults(self) -> "TextGenerationTaskParams":
        from exo.shared.models import model_cards

        card = model_cards.card_cache.get(self.model)
        if card is None:
            return self

        flat = card.sampling_defaults
        if self.enable_thinking is True and flat.thinking is not None:
            card_values = flat.thinking
        elif self.enable_thinking is False and flat.non_thinking is not None:
            card_values = flat.non_thinking
        else:
            card_values = flat

        def resolve[T](request: T | None, card_value: T | None) -> T | None:
            return request if request is not None else card_value

        updates = {
            "temperature": resolve(self.temperature, card_values.temperature),
            "top_p": resolve(self.top_p, card_values.top_p),
            "top_k": resolve(self.top_k, card_values.top_k),
            "min_p": resolve(self.min_p, card_values.min_p),
            "repetition_penalty": resolve(
                self.repetition_penalty, card_values.repetition_penalty
            ),
            "presence_penalty": resolve(
                self.presence_penalty, card_values.presence_penalty
            ),
            "frequency_penalty": resolve(
                self.frequency_penalty, card_values.frequency_penalty
            ),
        }
        logger.debug(f"Using sampling params for {self.model}:\n{updates}")
        return self.model_copy(update=updates)
