"""A whitespace-only ``reasoning_content`` (a client's one-space pad on a turn with no reasoning) must render as the model's empty reasoning, so the re-rendered conversation matches the generated tokens.

BACKGROUND. Hermes stores ``reasoning_content=" "`` for assistant turns where the model produced no reasoning (18,312 of 174,209 stored turns on 2026-12-19; 2.4% of the last three days) and sends it
back with the next request. The DeepSeek-V4 template renders an assistant turn after the last user message as ``<reasoning></think>``, so the pad makes the prompt ``" </think>"`` where the engine
generated ``</think>``: the cached prefix stops matching at that turn and the engine re-prefills from its previous checkpoint (up to 2047 rows of old context, ~7 s at 491K).
"""

from __future__ import annotations

from typing import Any, cast

from exo.api.adapters.chat_completions import (
    chat_request_to_text_generation,
    normalize_reasoning_pad,
)
from exo.api.types.api import ChatCompletionMessage, ChatCompletionRequest
from exo.shared.models.model_cards import ModelId
from exo.worker.engines.mlx.models.deepseek_v4.encoding import encode_messages

_TOOLS = [{"type": "function", "function": {"name": "terminal", "description": "run a command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]


def _request(reasoning: str | None) -> ChatCompletionRequest:
    """A tool loop after the last user message, with tools declared (every agentic request carries them): the only case where the DeepSeek-V4 encoder keeps an earlier assistant turn's reasoning."""
    return ChatCompletionRequest.model_validate(
        {
            "model": "test/model",
            "tools": _TOOLS,
            "messages": [
                {"role": "system", "content": "You are an agent."},
                {"role": "user", "content": "list the files"},
                {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": reasoning,
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "terminal", "arguments": "{\"command\": \"ls -la\"}"}}],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "a.txt b.txt"},
            ],
        }
    )


def _render(messages: list[dict[str, Any]]) -> str:
    """The production render (utils_mlx.render_chat_template, DeepSeek-V4 branch): tools ride on the system message, thinking mode, max effort."""
    msgs = [dict(m) for m in messages]
    msgs[0]["tools"] = _TOOLS
    return cast(str, encode_messages(msgs, thinking_mode="thinking", reasoning_effort="max"))


def test_helper_maps_only_whitespace_to_empty() -> None:
    assert normalize_reasoning_pad(" ") == ""
    assert normalize_reasoning_pad(" \n\t ") == ""
    assert normalize_reasoning_pad("") == ""
    assert normalize_reasoning_pad(None) is None
    assert normalize_reasoning_pad("think") == "think"
    assert normalize_reasoning_pad(" think ") == " think "        # real reasoning is verbatim, whitespace included


async def test_adapter_replaces_the_pad_with_the_empty_string() -> None:
    params = await chat_request_to_text_generation(_request(" "))
    messages = cast(list[dict[str, Any]], params.chat_template_messages)
    assistant = [m for m in messages if m["role"] == "assistant"][0]
    assert assistant["reasoning_content"] == ""


async def test_adapter_keeps_real_reasoning_and_absent_reasoning() -> None:
    real = cast(list[dict[str, Any]], (await chat_request_to_text_generation(_request("the plan"))).chat_template_messages)
    assert [m for m in real if m["role"] == "assistant"][0]["reasoning_content"] == "the plan"
    none = cast(list[dict[str, Any]], (await chat_request_to_text_generation(_request(None))).chat_template_messages)
    assert "reasoning_content" not in [m for m in none if m["role"] == "assistant"][0]


async def test_padded_and_empty_reasoning_render_identically_in_the_template() -> None:
    """The point of the change: the prompt for a padded turn equals the prompt for the model's empty reasoning (``<think></think>``, what it generated), not ``<think> </think>``."""
    req = _request(" ")
    raw_padded = [m.model_dump(exclude_none=True) for m in req.messages]
    fixed = cast(list[dict[str, Any]], (await chat_request_to_text_generation(req)).chat_template_messages)
    empty = cast(list[dict[str, Any]], (await chat_request_to_text_generation(_request(""))).chat_template_messages)
    p_raw, p_fixed, p_empty = _render(raw_padded), _render(fixed), _render(empty)
    assert "<think> </think>" in p_raw                      # the bug: a space the model never generated
    assert p_fixed == p_empty and "<think></think>" in p_fixed and "<think> </think>" not in p_fixed


async def test_real_reasoning_renders_unchanged() -> None:
    req = _request("plan about files")
    raw = [m.model_dump(exclude_none=True) for m in req.messages]
    fixed = cast(list[dict[str, Any]], (await chat_request_to_text_generation(req)).chat_template_messages)
    assert _render(raw) == _render(fixed) and "<think>plan about files</think>" in _render(fixed)
