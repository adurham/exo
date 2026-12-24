"""OpenAI Chat Completions API adapter for converting requests/responses."""

import base64
import os
import re
import time
from collections.abc import AsyncGenerator
from typing import Any

from exo.api.collected_response import (
    GenerationFailedError,
    away_error,
    request_error,
)
from exo.api.phase_marks import mark as mark_phase
from exo.api.phase_marks import snapshot_and_clear as snapshot_phase_marks
from exo.api.types import (
    ChatCompletionChoice,
    ChatCompletionMessage,
    ChatCompletionMessageImageUrl,
    ChatCompletionMessageText,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChoiceLoopCause,
    ErrorInfo,
    ErrorResponse,
    FinishReason,
    Logprobs,
    LogprobsContentItem,
    StreamingChoiceResponse,
    ToolCall,
    Usage,
)
from exo.download.download_utils import create_http_session
from exo.shared.request_errors import generation_error_code
from exo.shared.request_priority import CLASS_HEADER, VALID_CLASSES, class_from_header
from exo.shared.types.chunks import (
    ErrorChunk,
    PrefillProgressChunk,
    TokenChunk,
    ToolCallChunk,
)
from exo.shared.types.common import CommandId
from exo.shared.types.text_generation import (
    HIGH_PRIORITY_SERVICE_TIERS,
    LOW_PRIORITY_SERVICE_TIERS,
    Base64Image,
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
    resolve_reasoning_params,
)


def _slim_input_enabled() -> bool:
    """``EXO_API_SLIM_INPUT``: carry the conversation once (in ``chat_template_messages``), not twice. Read per request (one env lookup)."""
    return os.environ.get("EXO_API_SLIM_INPUT", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def extract_base64_from_data_url(data_url: str) -> Base64Image:
    match = re.match(r"data:[^;]+;base64,(.+)", data_url)
    if match:
        return Base64Image(match.group(1))
    return Base64Image(data_url)


async def fetch_image_url(url: str) -> Base64Image:
    headers = {"User-Agent": "exo/1.0"}
    async with (
        create_http_session(timeout_profile="short") as session,
        session.get(url, headers=headers) as resp,
    ):
        resp.raise_for_status()
        data = await resp.read()
        return Base64Image(base64.b64encode(data).decode("ascii"))


def normalize_reasoning_pad(reasoning: str | None) -> str | None:
    """A whitespace-only ``reasoning_content`` is the model's EMPTY reasoning.

    Some clients (Hermes among them: 18K of its 174K stored assistant turns) send a single space as ``reasoning_content`` on turns where the model produced no reasoning, for providers that
    insist on the field. The DeepSeek-V4 template renders an assistant turn after the last user message as ``<reasoning></think>``, so the pad turns the model's generated ``</think>`` into
    ``" </think>"``: the re-rendered conversation no longer matches the tokens the engine generated (and cached) at that turn, and the session cache must roll back to its previous checkpoint
    and re-prefill from there -- up to 2047 rows of old context (~7 s at 491K) for a turn that added a handful of tokens. Treating the pad as the empty string renders exactly what was generated.
    Real reasoning (anything with a non-whitespace character) and ``None`` are untouched.
    """
    if reasoning is not None and reasoning != "" and not reasoning.strip():
        return ""
    return reasoning


def request_class_from_headers(headers: Any) -> str:
    """Read the explicit request class from an HTTP header mapping.

    Accepts a Starlette ``Headers`` (case-insensitive ``.get``) or a plain
    dict; a present-but-unknown value is ignored (treated as unlabelled),
    matching the mlx-vlm fork's ``X-MLX-Class`` handling.
    """
    if headers is None:
        return ""
    value = None
    getter = getattr(headers, "get", None)
    if callable(getter):
        value = getter(CLASS_HEADER)
    if value is None and isinstance(headers, dict):
        for key, item in headers.items():
            if str(key).lower() == CLASS_HEADER:
                value = item
                break
    return class_from_header(value)


def _resolve_request_class_label(
    request: ChatCompletionRequest, header_label: str
) -> str:
    """Explicit X-MLX-Class label wins; with no header, a non-default
    OpenAI ``service_tier`` is mapped onto a class (flex/scale/batch ->
    background, priority -> interactive) and anything else stays unlabelled
    ("" -> the worker applies the stream rule)."""
    label = header_label if header_label in VALID_CLASSES else ""
    if label:
        return label
    tier = request.service_tier.lower() if request.service_tier else ""
    if tier in LOW_PRIORITY_SERVICE_TIERS:
        return "background"
    if tier in HIGH_PRIORITY_SERVICE_TIERS:
        return "interactive"
    return ""


async def chat_request_to_text_generation(
    request: ChatCompletionRequest,
    *,
    request_class: str = "",
) -> TextGenerationTaskParams:
    instructions: str | None = None
    input_messages: list[InputMessage] = []
    chat_template_messages: list[dict[str, Any]] = []
    images: list[Base64Image] = []

    for msg in request.messages:
        # Normalize content to string
        content: str
        has_images = False
        if msg.content is None:
            content = ""
        elif isinstance(msg.content, str):
            content = msg.content
        elif isinstance(msg.content, ChatCompletionMessageText):
            content = msg.content.text
        elif isinstance(msg.content, ChatCompletionMessageImageUrl):
            url = msg.content.image_url.get("url", "")
            if url:
                if url.startswith(("http://", "https://")):
                    images.append(await fetch_image_url(url))
                else:
                    images.append(extract_base64_from_data_url(url))
                has_images = True
            content = ""
        else:
            text_parts: list[str] = []
            for part in msg.content:
                if isinstance(part, ChatCompletionMessageText):
                    text_parts.append(part.text)
                else:
                    url = part.image_url.get("url", "")
                    if url:
                        if url.startswith(("http://", "https://")):
                            images.append(await fetch_image_url(url))
                        else:
                            images.append(extract_base64_from_data_url(url))
                        has_images = True
            content = "\n".join(text_parts)

        # Extract system message as instructions
        if msg.role == "system":
            if instructions is None:
                instructions = content
            else:
                # Append additional system messages
                instructions = f"{instructions}\n{content}"
            chat_template_messages.append({"role": "system", "content": content})
        else:
            # Skip messages with no meaningful content
            if (
                msg.content is None
                and msg.reasoning_content is None
                and msg.tool_calls is None
            ):
                continue

            if msg.role in ("user", "assistant", "developer"):
                input_messages.append(
                    InputMessage(role=msg.role, content=InputMessageContent(content))
                )

            # Build full message dict for chat template (preserves tool_calls etc.)
            # Normalize content for model_dump
            if has_images:
                multimodal_content: list[dict[str, Any]] = []
                assert isinstance(msg.content, list)
                # Image BYTES are deliberately not inlined here. They travel
                # out of band in `TextGenerationTaskParams.images`, because
                # `chat_template_messages` is serialized and shipped to every
                # worker -- inlining would duplicate a multi-MB base64 payload
                # on the wire alongside the copy already in `.images`.
                #
                # What crosses here is an ordered REFERENCE per image. The
                # `exo-image:<n>` URI is a real, non-empty source value, so a
                # consumer that validates "an image block must declare where
                # its content comes from" is satisfied without weakening that
                # check for genuinely malformed blocks. The custom scheme also
                # fails loudly rather than silently fetching the wrong bytes if
                # anything ever tries to dereference it.
                #
                # A bare `{"type": "image"}` was emitted here until 2026-09-09.
                # It is indistinguishable from "an image was dropped upstream",
                # and the vendored DSv4 encoder rightly rejected it
                # (`_extract_image` -> ValueError: "Image block does not
                # contain a valid source"). That exception was swallowed by the
                # vision-processing fallback in the generators, so EVERY image
                # request silently degraded to text-only with HTTP 200 -- found
                # by the Phase 5 on-hardware smoke test, which is the first
                # thing to exercise this seam end to end.
                #
                # Ordering is the contract: the n-th image block corresponds to
                # `images[n]`. `deepseek_v4_vision.process` independently
                # asserts placeholder_count == len(images) before expansion, so
                # a mismatch fails loudly instead of pairing the wrong image.
                image_index = 0
                for part in msg.content:
                    if isinstance(part, ChatCompletionMessageText):
                        multimodal_content.append({"type": "text", "text": part.text})
                    else:
                        multimodal_content.append(
                            {"type": "image", "url": f"exo-image:{image_index}"}
                        )
                        image_index += 1
                multimodal_msg: dict[str, Any] = {
                    "role": msg.role,
                    "content": multimodal_content,
                }
                if msg.reasoning_content is not None:
                    multimodal_msg["reasoning_content"] = normalize_reasoning_pad(
                        msg.reasoning_content
                    )
                chat_template_messages.append(multimodal_msg)
                continue
            msg_copy = msg.model_copy(update={"content": content})

            dumped: dict[str, Any] = msg_copy.model_dump(exclude_none=True)
            if "reasoning_content" in dumped:
                dumped["reasoning_content"] = normalize_reasoning_pad(
                    dumped["reasoning_content"]
                )
            chat_template_messages.append(dumped)

    resolved_effort, resolved_thinking = resolve_reasoning_params(
        request.reasoning_effort, request.enable_thinking
    )

    # EXO_API_SLIM_INPUT=1: ship the conversation ONCE. ``chat_template_messages`` already carries every message, and when it is set the DSv4.1 render path (``apply_chat_template``), the vision render and
    # ``system_prompt_token_count`` read only it -- ``input`` is read in their ``else`` fallbacks alone. A 491K-token agent turn is a 2.7 MB command with both copies and ~1.4 MB without, and every hop
    # (API -> master, master -> each worker, worker -> runner) serialises, compresses and validates it (measured: 84 ms API -> master, +66 ms master -> the API node's worker). ``input`` keeps its LAST
    # message so the field stays non-empty. Off by default; a request with images keeps ``input`` whole.
    if (
        _slim_input_enabled()
        and chat_template_messages
        and not images
        and len(input_messages) > 1
    ):
        input_messages = input_messages[-1:]

    return TextGenerationTaskParams(
        model=request.model,
        input=input_messages
        if input_messages
        else [InputMessage(role="user", content=InputMessageContent(""))],
        instructions=InputMessageContent(instructions) if instructions else None,
        max_output_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        stop=request.stop,
        seed=request.seed,
        stream=request.stream,
        tools=request.tools,
        reasoning_effort=resolved_effort,
        enable_thinking=resolved_thinking,
        reasoning_budget_tokens=request.reasoning_budget_tokens,
        chat_template_messages=chat_template_messages
        if chat_template_messages
        else None,
        logprobs=request.logprobs or False,
        top_logprobs=request.top_logprobs,
        min_p=request.min_p,
        repetition_penalty=request.repetition_penalty,
        repetition_context_size=request.repetition_context_size,
        presence_penalty=request.presence_penalty,
        frequency_penalty=request.frequency_penalty,
        images=images,
        low_priority=(
            request.service_tier is not None
            and request.service_tier.lower() in LOW_PRIORITY_SERVICE_TIERS
        ),
        high_priority=(
            request.service_tier is not None
            and request.service_tier.lower() in HIGH_PRIORITY_SERVICE_TIERS
        ),
        request_class=_resolve_request_class_label(request, request_class),
        correlation_id=request.correlation_id,
    )


def chunk_to_response(
    chunk: TokenChunk, command_id: CommandId
) -> ChatCompletionResponse:
    """Convert a TokenChunk to a streaming ChatCompletionResponse."""
    # Build logprobs if available
    logprobs: Logprobs | None = None
    if chunk.logprob is not None:
        logprobs = Logprobs(
            content=[
                LogprobsContentItem(
                    token=chunk.text,
                    logprob=chunk.logprob,
                    top_logprobs=chunk.top_logprobs or [],
                )
            ]
        )

    if chunk.is_thinking:
        delta = ChatCompletionMessage(role="assistant", reasoning_content=chunk.text)
    else:
        delta = ChatCompletionMessage(role="assistant", content=chunk.text)

    return ChatCompletionResponse(
        id=command_id,
        created=int(time.time()),
        model=chunk.model,
        choices=[
            StreamingChoiceResponse(
                index=0,
                delta=delta,
                logprobs=logprobs,
                finish_reason=chunk.finish_reason,
                dsv41=(
                    ChoiceLoopCause(
                        finish_cause=chunk.loop_cause.finish_cause,
                        cycle_period=chunk.loop_cause.cycle_period,
                        dropped_tokens=chunk.loop_cause.dropped_tokens,
                        retryable=chunk.loop_cause.retryable,
                    )
                    if chunk.loop_cause is not None
                    else None
                ),
            )
        ],
    )


async def generate_chat_stream(
    command_id: CommandId,
    chunk_stream: AsyncGenerator[
        PrefillProgressChunk | ErrorChunk | ToolCallChunk | TokenChunk, None
    ],
) -> AsyncGenerator[str, None]:
    """Generate Chat Completions API streaming events from chunks."""
    last_usage: Usage | None = None
    # Round-11 a5 (first_sse_written): fires once, on the first data-carrying
    # SSE frame (excludes the prefill-progress comment, which third-party
    # clients ignore and which is not part of the study's SSE-write chain).
    _first_sse_written = False
    # Round-11 a4 (first_chunk_received): fires once, on the FIRST chunk
    # this generator receives from the underlying command stream at all
    # (including a leading PrefillProgressChunk) -- this is the earliest
    # observable point the API process learns anything came back from the
    # command it published, which is exactly what the analysis script's
    # dispatch_and_ipc_gap formula needs on the API side of the
    # subtraction.
    _first_chunk_received = False

    async for chunk in chunk_stream:
        if not _first_chunk_received:
            mark_phase(command_id, "first_chunk_received_ms")
            _first_chunk_received = True
        match chunk:
            case PrefillProgressChunk():
                # Use SSE comment so third-party clients ignore it
                yield f": prefill_progress {chunk.model_dump_json()}\n\n"

            case ErrorChunk():
                # Carry the canonical code when the engine emitted one (e.g.
                # ``context_length_exceeded``); fall back to the status-number
                # code for an ordinary failure. The message is always emitted.
                message = chunk.error_message or "Internal server error"
                error_response = ErrorResponse(
                    error=request_error(message)
                    or away_error(message)
                    or ErrorInfo(
                        message=message,
                        type="InternalServerError",
                        code=chunk.error_code
                        if chunk.error_code is not None
                        else generation_error_code(chunk.error_message) or 500,
                    )
                )
                yield f"data: {error_response.model_dump_json(exclude_none=True)}\n\n"
                yield "data: [DONE]\n\n"
                return

            case ToolCallChunk():
                last_usage = chunk.usage or last_usage

                tool_call_deltas = [
                    ToolCall(
                        id=tool.id,
                        index=i,
                        function=tool,
                    )
                    for i, tool in enumerate(chunk.tool_calls)
                ]
                tool_response = ChatCompletionResponse(
                    id=command_id,
                    created=int(time.time()),
                    model=chunk.model,
                    choices=[
                        StreamingChoiceResponse(
                            index=0,
                            delta=ChatCompletionMessage(
                                role="assistant",
                                tool_calls=tool_call_deltas,
                            ),
                            finish_reason="tool_calls",
                        )
                    ],
                    usage=last_usage,
                )
                if not _first_sse_written:
                    mark_phase(command_id, "first_sse_written_ms")
                    _first_sse_written = True
                yield f"data: {tool_response.model_dump_json(exclude_none=True)}\n\n"
                # Round-11 a6 (last_sse_written): this is the LAST
                # data-carrying frame on the tool_calls finish path.
                mark_phase(command_id, "last_sse_written_ms")
                # Round-11 a7 (stream_closed): recorded just before the
                # generator closes so it lands inside the SAME snapshot
                # attached to this stats payload below.
                mark_phase(command_id, "stream_closed_ms")
                # Round-11 G6: the tool_calls finish path is one of the two
                # SSE stats-comment emission sites (see chat_completions.py
                # module docstring / CODE-READ) -- 44/55 of the study's real
                # requests end here, so a5-a7 MUST be wired on this branch
                # too, not just the TokenChunk branch below. G5: rides
                # inside the EXISTING "generation_stats" SSE comment, no new
                # comment type introduced.
                stats_to_emit = chunk.stats
                api_marks = snapshot_phase_marks(command_id)
                if stats_to_emit is not None and api_marks is not None:
                    stats_to_emit = stats_to_emit.model_copy(
                        update={"api_phase_marks_ms": api_marks}
                    )
                if stats_to_emit is not None:
                    yield f": generation_stats {stats_to_emit.model_dump_json()}\n\n"
                yield "data: [DONE]\n\n"
                return

            case TokenChunk():
                last_usage = chunk.usage or last_usage

                chunk_response = chunk_to_response(chunk, command_id)
                if chunk.finish_reason is not None:
                    chunk_response = chunk_response.model_copy(
                        update={"usage": last_usage}
                    )
                if not _first_sse_written:
                    mark_phase(command_id, "first_sse_written_ms")
                    _first_sse_written = True
                yield f"data: {chunk_response.model_dump_json(exclude_none=True)}\n\n"

                if chunk.finish_reason is not None:
                    mark_phase(command_id, "last_sse_written_ms")
                    mark_phase(command_id, "stream_closed_ms")
                    stats_to_emit = chunk.stats
                    api_marks = snapshot_phase_marks(command_id)
                    if stats_to_emit is not None and api_marks is not None:
                        stats_to_emit = stats_to_emit.model_copy(
                            update={"api_phase_marks_ms": api_marks}
                        )
                    if stats_to_emit is not None:
                        yield f": generation_stats {stats_to_emit.model_dump_json()}\n\n"
                    yield "data: [DONE]\n\n"
                    return


async def collect_chat_response(
    command_id: CommandId,
    chunk_stream: AsyncGenerator[
        ErrorChunk | ToolCallChunk | TokenChunk | PrefillProgressChunk, None
    ],
) -> AsyncGenerator[str]:
    # This is an AsyncGenerator[str] rather than returning a ChatCompletionReponse because
    # FastAPI handles the cancellation better but wouldn't auto-serialize for some reason
    """Collect all token chunks and return a single ChatCompletionResponse."""
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    logprobs_content: list[LogprobsContentItem] = []
    model: str | None = None
    finish_reason: FinishReason | None = None
    loop_cause: Any | None = None
    error: ErrorChunk | None = None
    last_usage: Usage | None = None

    async for chunk in chunk_stream:
        match chunk:
            case PrefillProgressChunk():
                continue

            case ErrorChunk():
                error = chunk
                break

            case TokenChunk():
                if model is None:
                    model = chunk.model
                last_usage = chunk.usage or last_usage
                if chunk.is_thinking:
                    thinking_parts.append(chunk.text)
                else:
                    text_parts.append(chunk.text)
                if chunk.logprob is not None:
                    logprobs_content.append(
                        LogprobsContentItem(
                            token=chunk.text,
                            logprob=chunk.logprob,
                            top_logprobs=chunk.top_logprobs or [],
                        )
                    )
                if chunk.finish_reason is not None:
                    finish_reason = chunk.finish_reason
                    loop_cause = chunk.loop_cause

            case ToolCallChunk():
                if model is None:
                    model = chunk.model
                last_usage = chunk.usage or last_usage
                tool_calls.extend(
                    ToolCall(
                        id=tool.id,
                        index=i,
                        function=tool,
                    )
                    for i, tool in enumerate(chunk.tool_calls)
                )
                finish_reason = chunk.finish_reason

    if error is not None:
        raise GenerationFailedError(error.error_message or "Internal server error")

    combined_text = "".join(text_parts)
    combined_thinking = "".join(thinking_parts) if thinking_parts else None
    assert model is not None

    yield ChatCompletionResponse(
        id=command_id,
        created=int(time.time()),
        model=model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatCompletionMessage(
                    role="assistant",
                    content=combined_text,
                    reasoning_content=combined_thinking,
                    tool_calls=tool_calls if tool_calls else None,
                ),
                logprobs=Logprobs(content=logprobs_content)
                if logprobs_content
                else None,
                finish_reason=finish_reason,
                dsv41=(
                    ChoiceLoopCause(
                        finish_cause=loop_cause.finish_cause,
                        cycle_period=loop_cause.cycle_period,
                        dropped_tokens=loop_cause.dropped_tokens,
                        retryable=loop_cause.retryable,
                    )
                    if loop_cause is not None
                    else None
                ),
            )
        ],
        usage=last_usage,
    ).model_dump_json(exclude_none=True)
    return
