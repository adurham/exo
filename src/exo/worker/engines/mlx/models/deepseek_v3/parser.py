from collections.abc import Callable, Generator

from exo.api.types import ToolCallItem, ToolCallParseFailureKind
from exo.shared.types.worker.runner_response import GenerationResponse, ToolCallResponse
from exo.worker.engines.mlx.models.deepseek_v3.dsml_encoding import strip_dsml_markers
from exo.worker.runner.bootstrap import logger


def parse_deepseek_v32(
    responses: Generator[GenerationResponse | None],
) -> Generator[GenerationResponse | ToolCallResponse | None]:
    """Parse DeepSeek V3.2 DSML tool calls from the generation stream.

    Uses accumulated-text matching (not per-token marker checks) because
    DSML markers like <｜DSML｜function_calls> may span multiple tokens.
    Thinking tag handling is delegated to parse_thinking_models, which
    wraps this parser in apply_all_parsers.
    """
    from exo.worker.engines.mlx.models.deepseek_v3.dsml_encoding import (
        TOOL_CALLS_END,
        TOOL_CALLS_START,
        parse_dsml_output,
    )

    return parse_dsml_stream(
        responses, TOOL_CALLS_START, TOOL_CALLS_END, parse_dsml_output
    )


def parse_dsml_stream(
    responses: Generator[GenerationResponse | None],
    tool_calls_start: str,
    tool_calls_end: str,
    parse_body: Callable[[str], list[ToolCallItem] | None],
    dsml_special_token_ids: frozenset[int] = frozenset(),
    strip_markers: Callable[[str], str] = strip_dsml_markers,
) -> Generator[GenerationResponse | ToolCallResponse | None]:
    accumulated = ""
    in_tool_call = False
    # Whether the DSML sentinel arrived as its special vocab token in the
    # CURRENT detection window. A real tool call emits ``｜DSML｜`` as a
    # dedicated token id; the model quoting the marker in prose emits ordinary
    # text tokens. We only commit to tool-call parsing when this is True, so a
    # quoted marker in reasoning/content no longer triggers a false parse that
    # stripped the markers and leaked the rest of the turn into ``content``.
    # When ``dsml_special_token_ids`` is empty (tokenizer couldn't resolve the
    # ids, e.g. a stub) we fall back to the legacy text-only behavior so the
    # change never regresses below today's. Reset whenever the window resets.
    dsml_special_seen = False
    # Tokens buffered while we detect the start of a DSML block
    pending_buffer: list[GenerationResponse] = []
    # Text accumulated during a tool call block
    tool_call_text = ""
    # A parsed ToolCallResponse held back until the terminal (is_done) response
    # so usage/stats can be attached. Usage is only populated on the is_done
    # response (see generator.generate's ``if is_done:`` gate), but the DSML
    # close marker ``</｜DSML｜tool_calls>`` typically arrives a token or two
    # BEFORE finish_reason/EOS. Emitting the ToolCallResponse the instant the
    # block closes therefore loses the token usage (usage=None) — the downstream
    # chat-completions adapter then returns on the tool-call chunk before the
    # usage-bearing response is ever consumed, so the client sees a tool call
    # with no usage. Holding the tool call until the terminal response keeps the
    # usage attached. (When the close marker and finish_reason land on the SAME
    # response, the finish-branch below already has usage — no deferral needed.)
    pending_tool_call: ToolCallResponse | None = None

    def _tool_call_error(
        response: GenerationResponse,
        reason: str,
        *,
        failure_kind: ToolCallParseFailureKind,
    ) -> GenerationResponse:
        # Fail the generation cleanly with finish_reason="error" (->
        # ErrorChunk -> 500 on the OpenAI stream). The hermes client classifies
        # that as a retryable upstream error and re-runs the turn, giving the
        # model another draw. Nothing tool-call-shaped is ever shown to the user
        # as content, and the (broken) call is not silently dropped.
        # ``failure_kind`` is carried to the master so the failure is counted by
        # kind in exo_tool_call_parse_failures_total.
        return response.model_copy(
            update={
                "text": reason,
                "finish_reason": "error",
                "tool_call_parse_failure_kind": failure_kind,
            }
        )

    def _try_parse_tool_call(
        text: str, response: GenerationResponse, *, confirmed_real: bool
    ) -> ToolCallResponse | GenerationResponse:
        parsed = parse_body(text)
        if parsed is not None:
            return ToolCallResponse(
                tool_calls=parsed, usage=response.usage, stats=response.stats
            )
        logger.warning(f"DSML tool call parsing failed for: {text}")
        if confirmed_real:
            # A COMPLETE tool-call block whose DSML sentinel was CONFIRMED as
            # its special vocab token (token-id detection) but that still fails
            # to parse means the model garbled the block's interior — most often
            # the ``<｜DSML｜invoke name="...">`` opening tag (observed 2026-06-15:
            # DSv4 emitted ``feather_rpc_<tool>>`` in place of the invoke tag at
            # the model's recommended temperature=1.0, a rare stochastic
            # generation hiccup). The old behavior — strip the markers and yield
            # the residue as CONTENT — surfaced raw tool-call innards to the user
            # as a garbled message AND silently dropped the tool call. Instead,
            # fail the generation cleanly so the turn is retried (see
            # _tool_call_error).
            return _tool_call_error(
                response,
                "DSv4 emitted a malformed tool-call block that could not "
                "be parsed (the tool_calls wrapper was present but its "
                "invoke body was corrupt). Failing the turn so it can be "
                "retried.",
                failure_kind="malformed",
            )
        # Legacy fallback (no special-token id resolved, so real-vs-quoted can't
        # be told apart): preserve the original safe behavior — strip the DSML
        # control tokens and yield the readable residue as content, so a quoted
        # mention never becomes a spurious turn failure and raw ``｜DSML｜`` tokens
        # never leak to the user.
        return response.model_copy(update={"text": strip_markers(text)})

    for response in responses:
        if response is None:
            yield None
            continue

        # Token-level real-vs-quoted detection. The DSML sentinel is a special
        # vocab token only when the model actually invokes a tool; quoting the
        # marker text in prose produces ordinary BPE tokens. Track whether the
        # special token appeared in the current window.
        if dsml_special_token_ids and response.token in dsml_special_token_ids:
            dsml_special_seen = True
        # Legacy fallback: with no resolved ids, trust the text marker (today's
        # behavior). Otherwise a marker is only "real" once the special token
        # has been seen.
        dsml_is_real = (not dsml_special_token_ids) or dsml_special_seen
        # CONFIRMED real means we positively saw the special token (not the
        # legacy text-only fallback). Only then do we fail a malformed block as
        # an error; in legacy mode we keep the safe strip-to-content behavior.
        dsml_confirmed_real = bool(dsml_special_token_ids) and dsml_special_seen

        # Safety: if a tool call is held but the next response is NOT the
        # terminal one (some model emitted trailing content after the block),
        # flush the held call first to preserve ordering. Usage stays None in
        # that rare case — correctness of order beats the token count.
        if pending_tool_call is not None and response.finish_reason is None:
            yield pending_tool_call
            pending_tool_call = None

        if response.finish_reason is not None:
            yield from pending_buffer
            pending_buffer.clear()
            if pending_tool_call is not None:
                # Terminal response carries usage/stats (built only on is_done).
                # Attach them to the tool call we held back when its DSML block
                # closed a token or two earlier, then emit. This is what makes
                # the client see token usage on a tool-calling turn.
                yield pending_tool_call.model_copy(
                    update={"usage": response.usage, "stats": response.stats}
                )
                pending_tool_call = None
                break
            if in_tool_call:
                tool_call_text += response.text
                if tool_calls_end in tool_call_text:
                    yield _try_parse_tool_call(
                        tool_call_text, response, confirmed_real=dsml_confirmed_real
                    )
                elif dsml_confirmed_real:
                    # Stream ended mid-tool-call with NO closing marker, on a
                    # CONFIRMED-real block (special token seen). The model began
                    # a genuine tool call then stopped before closing it
                    # (observed 2026-06-15, finish_reason=stop: DSv4 emitted
                    # ``<command>\n<timeout>`` with the closing tags never
                    # written, after a failure-spiral / hung prior tool call).
                    # Stripping markers here LEAKS the bare command (+ trailing
                    # param value) as content AND drops the call — the exact
                    # symptom. Fail cleanly so the turn is retried instead.
                    yield _tool_call_error(
                        response,
                        "DSv4 began a tool-call block but the stream ended "
                        "before it was closed (unterminated invoke). Failing "
                        "the turn so it can be retried.",
                        failure_kind="unterminated",
                    )
                else:
                    # Legacy fallback (no special-token id): can't be sure it was
                    # a real call, so preserve the original behavior — strip the
                    # DSML control tokens so an unterminated wrapper doesn't leak
                    # raw ``<｜DSML｜...>`` tokens into displayed content.
                    yield response.model_copy(
                        update={"text": strip_markers(tool_call_text)}
                    )
            elif (
                tool_calls_start in response.text
                and tool_calls_end in response.text
                and dsml_is_real
            ):
                dsml_start = response.text.index(tool_calls_start)
                before = response.text[:dsml_start]
                if before:
                    yield response.model_copy(update={"text": before})
                yield _try_parse_tool_call(
                    response.text[dsml_start:],
                    response,
                    confirmed_real=dsml_confirmed_real,
                )
            else:
                # No real tool-call block (or the marker is quoted prose):
                # emit verbatim as content. Quoted ``<｜DSML｜…>`` text is left
                # intact — it is the model's own readable output, not a leaked
                # control token, so it must NOT be stripped.
                yield response
            break

        if in_tool_call:
            tool_call_text += response.text
            if tool_calls_end in tool_call_text:
                result = _try_parse_tool_call(
                    tool_call_text, response, confirmed_real=dsml_confirmed_real
                )
                in_tool_call = False
                tool_call_text = ""
                if isinstance(result, ToolCallResponse):
                    # Hold until the terminal response so usage can be attached
                    # (this mid-stream response has usage=None).
                    pending_tool_call = result
                else:
                    # Parse failed → content residue; no usage to wait for.
                    yield result
            continue

        accumulated += response.text

        if tool_calls_start in accumulated:
            # The marker TEXT has assembled. Commit to tool-call parsing only
            # when it's a REAL block (special token seen, or legacy fallback).
            # If it's quoted prose (special token never arrived), emit the
            # buffered text + this response verbatim as content — do NOT strip
            # or reroute the model's own readable output.
            if not dsml_is_real:
                yield from pending_buffer
                pending_buffer.clear()
                accumulated = ""
                yield response
                continue
            start_idx = accumulated.index(tool_calls_start)
            pre_text = accumulated[:start_idx]
            # Flush pending buffer tokens that contributed text before the marker
            if pre_text:
                for buf_resp in pending_buffer:
                    if not pre_text:
                        break
                    chunk = buf_resp.text
                    if len(chunk) <= len(pre_text):
                        yield buf_resp
                        pre_text = pre_text[len(chunk) :]
                    else:
                        yield buf_resp.model_copy(update={"text": pre_text})
                        pre_text = ""
            pending_buffer = []
            tool_call_text = accumulated[start_idx:]
            accumulated = ""

            if tool_calls_end in tool_call_text:
                result = _try_parse_tool_call(
                    tool_call_text, response, confirmed_real=dsml_confirmed_real
                )
                tool_call_text = ""
                dsml_special_seen = False
                if isinstance(result, ToolCallResponse):
                    # Hold until the terminal response so usage can be attached.
                    pending_tool_call = result
                else:
                    yield result
            else:
                in_tool_call = True
            continue

        # Buffer on a partial marker match. This is intentionally NOT gated on
        # dsml_is_real: the special-token id and the marker's leading ``<`` can
        # arrive on the SAME or ADJACENT chunks, so we must keep accumulating
        # the candidate marker across chunks regardless. The real-vs-quoted
        # decision is made above, once the full marker text has assembled. A
        # quoted marker that never becomes "real" is flushed verbatim there.
        if _could_be_marker_prefix(accumulated, tool_calls_start):
            pending_buffer.append(response)
            continue

        # No partial match — flush all pending tokens and the current one
        yield from pending_buffer
        pending_buffer.clear()
        accumulated = ""
        yield response

    # Flush any remaining pending buffer at generator end
    yield from pending_buffer
    # If the stream ended without a terminal (finish_reason) response while a
    # tool call was held, emit it now so the call is never dropped. Usage stays
    # None in this degenerate case (no is_done response ever arrived).
    if pending_tool_call is not None:
        yield pending_tool_call


def _could_be_marker_prefix(text: str, marker: str) -> bool:
    max_check = len(marker)
    tail = text[-max_check:] if len(text) > max_check else text
    for i in range(len(tail)):
        suffix = tail[i:]
        if marker.startswith(suffix):
            return True
    return False
