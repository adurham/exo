from collections.abc import Generator, Iterator
from typing import Any

from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.api.types import ToolCallItem
from exo.shared.types.chunks import (
    ErrorChunk,
    GenerationChunk,
    TokenChunk,
    ToolCallChunk,
)
from exo.shared.types.common import ModelId
from exo.shared.types.worker.runner_response import GenerationResponse, ToolCallResponse
from exo.worker.engines.mlx.models.registry import architecture_for_model_class
from exo.worker.engines.mlx.types import Model
from exo.worker.engines.mlx.utils_mlx import (
    detect_thinking_prompt_suffix,
)
from exo.worker.runner.bootstrap import logger
from exo.worker.runner.llm_inference.tool_parsers import (
    ToolParser,
    coerce_tool_calls_to_schemas,
    tool_names,
)


def count_reasoning_tokens(
    responses: Generator[GenerationResponse | ToolCallResponse | None],
) -> Generator[GenerationResponse | ToolCallResponse | None]:
    """Count tokens with is_thinking=True and patch the total into Usage on the final response."""
    reasoning_tokens = 0
    for response in responses:
        if response is None:
            yield None
            continue
        if isinstance(response, GenerationResponse) and response.is_thinking:
            reasoning_tokens += 1
        if response.usage is not None and reasoning_tokens > 0:
            response = response.model_copy(
                update={
                    "usage": response.usage.model_copy(
                        update={
                            "completion_tokens_details": response.usage.completion_tokens_details.model_copy(
                                update={"reasoning_tokens": reasoning_tokens}
                            )
                        }
                    )
                }
            )
        yield response


def apply_all_parsers(
    receiver: Generator[GenerationResponse | None],
    prompt: str,
    tool_parser: ToolParser | None,
    tokenizer: TokenizerWrapper,
    model_type: type[Model],
    model_id: ModelId,
    tools: list[dict[str, Any]] | None,
) -> Iterator[GenerationChunk | None]:
    generator = receiver

    normalized_id = model_id.normalize().lower()
    architecture = architecture_for_model_class(model_type)
    output_parser = None if architecture is None else architecture.output_parser
    if (
        output_parser is not None
        and output_parser.applies_to_model_id(normalized_id)
        and output_parser.applies_to_prompt(prompt)
    ):
        if output_parser.after_thinking_parser and tokenizer.has_thinking:
            generator = parse_thinking_models(
                generator,
                tokenizer.think_start,
                tokenizer.think_end,
                starts_in_thinking=detect_thinking_prompt_suffix(prompt, tokenizer),
            )
        if output_parser.parse_with_tool_names is not None and tools is not None:
            generator = output_parser.parse_with_tool_names(
                generator, tool_names(tools)
            )
        elif output_parser.parse_with_tokenizer is not None:
            generator = output_parser.parse_with_tokenizer(generator, tokenizer)
        else:
            generator = output_parser.parse(generator)
        if output_parser.coerces_to_tool_schemas and tools:
            generator = coerce_tool_call_responses(generator, tools)
    else:
        if tokenizer.has_thinking:
            generator = parse_thinking_models(
                generator,
                tokenizer.think_start,
                tokenizer.think_end,
                starts_in_thinking=detect_thinking_prompt_suffix(prompt, tokenizer),
            )

        if tool_parser:
            generator = parse_tool_calls(generator, tool_parser, tools)

    generator = count_reasoning_tokens(generator)

    return map(lambda r: map_responses_to_chunks(r, model_id), generator)


def coerce_tool_call_responses(
    responses: Generator[GenerationResponse | ToolCallResponse | None],
    tools: list[dict[str, Any]],
) -> Generator[GenerationResponse | ToolCallResponse | None]:
    for response in responses:
        if isinstance(response, ToolCallResponse):
            response = response.model_copy(
                update={
                    "tool_calls": coerce_tool_calls_to_schemas(
                        response.tool_calls, tools
                    )
                }
            )
        yield response


def map_responses_to_chunks(
    response: GenerationResponse | ToolCallResponse | None, model_id: ModelId
) -> GenerationChunk | None:
    match response:
        case None:
            return None
        case GenerationResponse():
            if response.finish_reason == "error":
                return ErrorChunk(
                    error_message=response.text,
                    model=model_id,
                    error_code=response.error_code,
                    tool_call_parse_failure_kind=(
                        response.tool_call_parse_failure_kind
                    ),
                )
            else:
                finish_reason = response.finish_reason
                assert finish_reason not in (
                    "error",
                    "tool_calls",
                    "function_call",
                )
                return TokenChunk(
                    model=model_id,
                    text=response.text,
                    token_id=response.token,
                    usage=response.usage,
                    finish_reason=finish_reason,
                    stats=response.stats,
                    logprob=response.logprob,
                    top_logprobs=response.top_logprobs,
                    is_thinking=response.is_thinking,
                    loop_cause=response.loop_cause,
                )
        case ToolCallResponse():
            return ToolCallChunk(
                tool_calls=response.tool_calls,
                model=model_id,
                usage=response.usage,
                stats=response.stats,
            )


def parse_thinking_models(
    responses: Generator[GenerationResponse | None],
    think_start: str | None,
    think_end: str | None,
    starts_in_thinking: bool = True,
) -> Generator[GenerationResponse | None]:
    """Route thinking tokens via is_thinking flag.

    Swallows think tag tokens, sets is_thinking on all others.
    Always yields tokens with finish_reason to avoid hanging the chunk stream.

    Reasoning delimiters are control tokens and must NEVER appear verbatim in
    either `content` or `reasoning_content`, regardless of state. DeepSeek-V4
    has been observed re-entering a reflective / self-correction burst mid-
    answer in plain prose (no fresh <think> token) and then closing it with a
    bare </think> -- since the parser was already is_thinking=False and only
    watched for <think> to change state, that bare </think> (and, in the
    strict two-state design, any delimiter that doesn't match the direction
    expected for the current state) fell through to the default content path
    and leaked verbatim (confirmed live 2026-07-25 on hard_eval code_lru_cache
    / code_segment_tree: content contained a bare </think> mid-string with no
    preceding <think>, reproduced in isolation via a standalone unit repro).
    The fix: track BOTH delimiters at all times. The one matching the current
    state ("own") flips is_thinking as before. The other ("foreign") is a
    stray/out-of-band delimiter -- swallowed silently (never emitted, state
    NOT flipped, since there's no reliable way to retroactively know how much
    already-emitted text was actually a reasoning burst) rather than leaking.
    A per-turn counter logs how often this fires so real frequency can be
    tracked without silently masking the underlying model behavior.
    """
    is_thinking = starts_in_thinking
    accumulated = ""
    pending_buffer: list[GenerationResponse] = []
    stray_delimiter_swallows = 0

    def drain_pending(_is_thinking: bool):
        for buffered in pending_buffer:
            yield buffered.model_copy(update={"is_thinking": _is_thinking})
        pending_buffer.clear()

    for response in responses:
        if response is None:
            yield None
            continue

        accumulated += response.text

        if response.finish_reason is not None:
            # BUGFIX (found 2026-07-26 investigating the reasoning-budget
            # limiter no-op): this MUST use the CURRENT is_thinking state,
            # not hardcode False. If generation is cut off (e.g. max_tokens)
            # while still mid-reasoning, the final chunk's text is whatever
            # token the model was mid-emitting -- sometimes itself a
            # degenerate token (observed live: a stray BOS token during a
            # self-doubt loop). Hardcoding is_thinking=False here routed
            # that final token into `content` instead of
            # `reasoning_content`, making every one of these failures
            # display as "content: <BOS token literal>" instead of the true
            # "reasoning ran out of budget, content is empty" shape. Drain
            # pending with the CURRENT state too, for the same reason.
            yield from drain_pending(is_thinking)
            yield response.model_copy(update={"is_thinking": is_thinking})
            if stray_delimiter_swallows:
                logger.warning(
                    "parse_thinking_models: swallowed "
                    f"{stray_delimiter_swallows} stray reasoning delimiter(s) "
                    "this turn (model re-entered thinking-like prose without "
                    "emitting a fresh open delimiter first)"
                )
            continue

        own = think_end if is_thinking else think_start
        foreign = think_start if is_thinking else think_end

        # Fast path: the delimiter arrives as its own clean chunk (or the
        # accumulation is exactly the delimiter). Preserved verbatim so the
        # existing clean-token behavior and its regression tests are untouched.
        if own and accumulated == own:
            is_thinking = not is_thinking
            accumulated = ""
            pending_buffer.clear()
            continue
        # Stray/foreign delimiter arriving as a clean chunk on its own --
        # e.g. a bare </think> while already not-thinking. Swallow it; do
        # not flip state, do not emit.
        if foreign and accumulated == foreign:
            stray_delimiter_swallows += 1
            accumulated = ""
            pending_buffer.clear()
            continue

        # Fused / embedded delimiter handling.
        #
        # The mlx-lm streaming detokenizer yields `last_segment` deltas that can
        # carry MORE than one token's text, so a think delimiter may arrive
        # glued to neighbouring text in a single chunk (e.g. "code.</think>def")
        # or the accumulation may overshoot the exact match when the delimiter
        # spans chunks (e.g. "</" then "think>def" -> "</think>def"). The
        # exact-equality checks above miss both cases, which previously leaked
        # the delimiter + the post-delimiter answer into the wrong stream
        # (reasoning text + code dumped into `content`). Detect EITHER
        # delimiter as a SUBSTRING (own flips state, foreign is swallowed) and
        # split around whichever occurs first. Loop so multiple delimiters
        # fused into one chunk are all handled in order.
        own_idx = accumulated.find(own) if own else -1
        foreign_idx = accumulated.find(foreign) if foreign else -1
        if own_idx >= 0 or foreign_idx >= 0:
            # Any prefix-buffered tokens are mirrored in `accumulated` (both are
            # appended in lockstep), so their text is already represented in the
            # split below. Discard the parallel copy rather than draining it, to
            # avoid double-emitting delimiter fragments that were buffered as a
            # clean prefix (e.g. "</" then "think>answer").
            pending_buffer.clear()
            while True:
                own = think_end if is_thinking else think_start
                foreign = think_start if is_thinking else think_end
                own_idx = accumulated.find(own) if own else -1
                foreign_idx = accumulated.find(foreign) if foreign else -1
                if own_idx < 0 and foreign_idx < 0:
                    break
                # Whichever delimiter occurs earliest in the buffer wins;
                # own takes priority on a tie (own and foreign can't overlap
                # at the same index for distinct non-empty delimiter strings
                # in practice, but prefer the real state-flip on ambiguity).
                own_first = own_idx >= 0 and (foreign_idx < 0 or own_idx <= foreign_idx)
                idx = own_idx if own_first else foreign_idx
                delim = (own if own_first else foreign) or ""
                pre = accumulated[:idx]
                if pre:
                    yield response.model_copy(
                        update={"text": pre, "is_thinking": is_thinking}
                    )
                if own_first:
                    is_thinking = not is_thinking
                else:
                    stray_delimiter_swallows += 1
                accumulated = accumulated[idx + len(delim) :]
            # Handle the remainder after the last delimiter. If it is a clean
            # (incomplete) prefix of EITHER possible next delimiter, keep it
            # buffered and wait for more; otherwise emit it with the new flag.
            if accumulated:
                is_clean_prefix = bool(
                    (
                        think_start
                        and len(accumulated) < len(think_start)
                        and accumulated == think_start[: len(accumulated)]
                    )
                    or (
                        think_end
                        and len(accumulated) < len(think_end)
                        and accumulated == think_end[: len(accumulated)]
                    )
                )
                if is_clean_prefix:
                    pending_buffer.append(
                        response.model_copy(update={"text": accumulated})
                    )
                else:
                    yield response.model_copy(
                        update={"text": accumulated, "is_thinking": is_thinking}
                    )
                    accumulated = ""
            continue

        if (think_start and accumulated == think_start[: len(accumulated)]) or (
            think_end and accumulated == think_end[: len(accumulated)]
        ):
            pending_buffer.append(response)
            continue

        accumulated = ""

        yield from drain_pending(is_thinking)
        yield response.model_copy(update={"is_thinking": is_thinking})


def parse_tool_calls(
    responses: Generator[GenerationResponse | None],
    tool_parser: ToolParser,
    tools: list[dict[str, Any]] | None,
) -> Generator[GenerationResponse | ToolCallResponse | None]:
    in_tool_call = False
    tool_call_text_parts: list[str] = []
    accumulated_tool_calls: list[ToolCallItem] = []

    for response in responses:
        if response is None:
            yield None
            continue

        if not in_tool_call and response.text.startswith(tool_parser.start_parsing):
            in_tool_call = True

        if (
            not in_tool_call
            and accumulated_tool_calls
            and (response.stats is not None or response.finish_reason is not None)
        ):
            yield ToolCallResponse(
                tool_calls=accumulated_tool_calls,
                usage=response.usage,
                stats=response.stats,
            )
            accumulated_tool_calls.clear()
            continue

        if not in_tool_call:
            yield response
            continue

        tool_call_text_parts.append(response.text)
        if response.text.endswith(tool_parser.end_parsing):
            # parse the actual tool calls from the tool call text
            combined = "".join(tool_call_text_parts)
            parsed = tool_parser.parse(combined.strip(), tools=tools)
            logger.info(f"parsed {tool_call_text_parts=} into {parsed=}")
            in_tool_call = False
            tool_call_text_parts = []

            if parsed is None:
                # adurham fork: clean-fail with a typed parse-failure kind (counted by the
                # API's tool-call parse-failure metric) rather than upstream #2394's
                # "return it as text and keep streaming" -- deployed behavior, REVIEW.
                logger.warning(f"tool call parsing failed for text {combined}")
                yield response.model_copy(
                    update={
                        "text": combined,
                        "token": 0,
                        "finish_reason": "error",
                        "tool_call_parse_failure_kind": "malformed",
                    }
                )
                break

            accumulated_tool_calls.extend(parsed)
            if accumulated_tool_calls and (
                response.finish_reason is not None or response.stats is not None
            ):
                yield ToolCallResponse(
                    tool_calls=accumulated_tool_calls,
                    usage=response.usage,
                    stats=response.stats,
                )
                accumulated_tool_calls.clear()
            continue

        if response.finish_reason is not None:
            logger.info(
                "tool call parsing interrupted, yield partial tool call as text"
            )
            response = response.model_copy(
                update={
                    "text": "".join(tool_call_text_parts),
                    "token": 0,
                    "finish_reason": "error",
                    "tool_call_parse_failure_kind": "unterminated",
                }
            )
            yield response

    if not accumulated_tool_calls:
        logger.warning("Tool calls should have all been emitted but were not")
