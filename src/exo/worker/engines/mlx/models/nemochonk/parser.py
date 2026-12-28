"""Mistral 5 (NemoChonk) tool calls.

The Tekken v15 prompt format lists the request's tools in ``[AVAILABLE_TOOLS]`` and the model
writes a call as::

    [TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}

(older Mistral templates: ``[TOOL_CALLS][{"name": "get_weather", "arguments": {...}}]``).
There is no end marker: a call ends where the message ends.  A turn can hold several calls
(one ``[TOOL_CALLS]`` header each, or one JSON list) and text may come before or after them.

This parser streams the message's text as it comes and holds back from ``[TOOL_CALLS]`` to
the end of the message: what it wrote there becomes tool calls, or (when it doesn't parse
as calls) comes back as content, as other OpenAI-compatible servers do.  It runs only for
prompts that offer tools (``[AVAILABLE_TOOLS]``), so a marker quoted in an answer to a
request without tools stays text.
"""

import json
import re
from collections.abc import Generator
from typing import Final, Literal, cast, final

from exo.api.types import ToolCallItem
from exo.shared.types.worker.runner_response import GenerationResponse, ToolCallResponse
from exo.worker.runner.bootstrap import logger

MARKER: Final = "[TOOL_CALLS]"
# `name[ARGS]` opens a call's JSON arguments (mlx-lm's mistral tool parser).
_HEADER: Final = re.compile(r"([\w-]+)\s*\[ARGS\]\s*")
_decoder = json.JSONDecoder()


def offers_tools(prompt: str) -> bool:
    """Whether the rendered prompt offers tools, as the Mistral 5 chat template does when the
    request has them (``[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]``)."""
    return "[AVAILABLE_TOOLS]" in prompt


def _arguments_text(arguments: dict[str, object]) -> str | None:
    """The arguments as JSON; None for NaN or an infinity (also a number too big for a
    float), which JSON can't hold."""
    try:
        return json.dumps(arguments, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return None


def _call_from_value(value: object) -> ToolCallItem | None:
    """``{"name": ..., "arguments": {...}}`` (also with ``parameters``, as a JSON string,
    or inside ``"function"``) as a tool call; None for any other JSON."""
    if not isinstance(value, dict):
        return None
    call = cast(dict[str, object], value)
    function = call.get("function")
    if isinstance(function, dict):
        call = cast(dict[str, object], function)
    name = call.get("name")
    arguments = call.get("arguments", call.get("parameters"))
    if isinstance(arguments, str):
        try:
            arguments = cast(object, json.loads(arguments))
        except json.JSONDecodeError:
            return None
    if not isinstance(name, str) or not name or not isinstance(arguments, dict):
        return None
    encoded = _arguments_text(cast(dict[str, object], arguments))
    if encoded is None:
        return None
    return ToolCallItem(name=name, arguments=encoded)


def parse_tool_calls(text: str) -> tuple[list[ToolCallItem], str]:
    """The calls in the text after a ``[TOOL_CALLS]`` marker, and the text after them.

    Reads ``name[ARGS]{...}`` (repeated, each optionally behind another marker) or a JSON
    list / object of ``{"name", "arguments"}`` calls.  Stops at the first thing that is
    neither; then the calls read so far and the remaining text are returned -- or all of
    the text and no calls when nothing parses."""
    calls: list[ToolCallItem] = []
    position = 0
    while True:
        start = position
        while start < len(text):
            if text[start].isspace():
                start += 1
            elif text.startswith(MARKER, start):
                start += len(MARKER)
            else:
                break
        if start >= len(text):
            break
        if text[start] in "[{":
            try:
                value, end = cast(
                    tuple[object, int], _decoder.raw_decode(text, start)
                )
            except json.JSONDecodeError:
                break
            items = cast(list[object], value) if isinstance(value, list) else [value]
            parsed = [_call_from_value(item) for item in items]
            if not items or any(call is None for call in parsed):
                break
            calls.extend(call for call in parsed if call is not None)
            position = end
            continue
        match = _HEADER.match(text, start)
        if match is None:
            break
        try:
            arguments, end = cast(
                tuple[object, int], _decoder.raw_decode(text, match.end())
            )
        except json.JSONDecodeError:
            break
        if not isinstance(arguments, dict):
            break
        encoded = _arguments_text(cast(dict[str, object], arguments))
        if encoded is None:
            break
        calls.append(ToolCallItem(name=match.group(1), arguments=encoded))
        position = end
    if not calls:
        return [], text
    return calls, text[position:]


@final
class _MistralStream:
    """What the parser has read of the message so far.

    In ``text`` mode content is passed on as it comes, but a tail that may be the start of
    a ``[TOOL_CALLS]`` marker is held back until it can't be one.  Once a marker is seen
    (``calls`` mode), the rest of the message is held back to the end: tool calls if it
    parses as them, otherwise content."""

    def __init__(self) -> None:
        self._mode: Literal["text", "calls"] = "text"
        self._held = ""  # text mode: a tail that may be the start of a marker
        self._calls_text = ""  # calls mode: everything after the first marker

    def feed(self, text: str) -> str:
        """Reads the text; returns the content to pass on now."""
        if self._mode == "calls":
            self._calls_text += text
            return ""
        buffer = self._held + text
        index = buffer.find(MARKER)
        if index >= 0:
            self._mode = "calls"
            self._held = ""
            self._calls_text = buffer[index + len(MARKER) :]
            return buffer[:index]
        held = self._marker_prefix(buffer)
        self._held = buffer[len(buffer) - held :] if held else ""
        return buffer[: len(buffer) - held]

    @staticmethod
    def _marker_prefix(buffer: str) -> int:
        """The length of the longest suffix of the buffer that starts a marker."""
        for length in range(min(len(MARKER) - 1, len(buffer)), 0, -1):
            if buffer.endswith(MARKER[:length]):
                return length
        return 0

    def finish(self, content: str) -> tuple[str, list[ToolCallItem]]:
        """The rest of the content after the last piece of text, and the tool calls, at
        the end of the message."""
        if self._mode == "calls":
            calls, rest = parse_tool_calls(self._calls_text)
            if calls:
                # Text the model wrote after its calls stays content.
                return ("", calls) if not rest.strip() else (rest, calls)
            logger.warning(
                f"Mistral 5 tool call parsing failed for: {self._calls_text!r}"
            )
            return MARKER + self._calls_text, []
        return self._held, []


def parse_mistral5(
    responses: Generator[GenerationResponse | None],
) -> Generator[GenerationResponse | ToolCallResponse | None]:
    """The message's content and tool calls (``_MistralStream``)."""
    stream = _MistralStream()
    for response in responses:
        if response is None:
            yield None
            continue
        if response.is_thinking:
            yield response
            continue

        content = stream.feed(response.text)
        if response.finish_reason is None:
            if content:
                yield response.model_copy(update={"text": content})
            continue

        # The message's last response, with the finish reason, usage and stats.
        rest, calls = stream.finish(content)
        content += rest
        if not calls:
            yield response.model_copy(update={"text": content})
            continue
        if content:
            yield response.model_copy(
                update={
                    "text": content,
                    "finish_reason": None,
                    "usage": None,
                    "stats": None,
                }
            )
        yield ToolCallResponse(
            tool_calls=calls, usage=response.usage, stats=response.stats
        )
