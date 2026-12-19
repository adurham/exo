"""``EXO_API_SLIM_INPUT=1``: the chat-completions adapter carries the conversation ONCE.

BACKGROUND. ``TextGenerationTaskParams`` holds the conversation twice: ``input`` (the user/assistant messages) and ``chat_template_messages`` (every message as a dict, tool calls and reasoning included).
A 491K-token agent turn is a 2.7 MB command with both and ~1.4 MB without, and each control-plane hop (API -> master, master -> every worker, worker -> runner) serialises, compresses and validates it.
When ``chat_template_messages`` is set, the render paths (``apply_chat_template``, the vision render, ``system_prompt_token_count``) read only it; ``input`` is read in their ``else`` fallbacks alone.
So the opt-in drops all but the LAST ``input`` message (the field must stay non-empty) and changes nothing else: the rendered prompt, the system text and the tool list are identical.
"""

from __future__ import annotations

import pytest

from exo.api.adapters.chat_completions import chat_request_to_text_generation
from exo.api.types.api import (
    ChatCompletionMessage,
    ChatCompletionMessageImageUrl,
    ChatCompletionMessageText,
    ChatCompletionRequest,
)
from exo.shared.models.model_cards import ModelId

_TURNS = 6


def _request() -> ChatCompletionRequest:
    messages: list[dict[str, str]] = [{"role": "system", "content": "You are an agent."}]
    for i in range(_TURNS):
        messages.append({"role": "user", "content": f"question {i}"})
        messages.append({"role": "assistant", "content": f"answer {i}"})
    messages.append({"role": "user", "content": "the last question"})
    return ChatCompletionRequest.model_validate({"model": "test/model", "messages": messages})


async def test_default_keeps_both_copies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXO_API_SLIM_INPUT", raising=False)
    params = await chat_request_to_text_generation(_request())
    assert len(params.input) == 2 * _TURNS + 1
    assert params.chat_template_messages is not None
    assert len(params.chat_template_messages) == 2 * _TURNS + 2  # + the system message


@pytest.mark.parametrize("value", ["1", "true", "yes", "on", " ON "])
async def test_slim_ships_the_conversation_once(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.delenv("EXO_API_SLIM_INPUT", raising=False)
    full = await chat_request_to_text_generation(_request())
    monkeypatch.setenv("EXO_API_SLIM_INPUT", value)
    slim = await chat_request_to_text_generation(_request())

    assert len(slim.input) == 1
    assert slim.input[0] == full.input[-1]  # the last message, whole
    assert slim.input[0].content == "the last question"
    # everything the render path reads is identical
    assert slim.chat_template_messages == full.chat_template_messages
    assert slim.instructions == full.instructions
    assert slim.tools == full.tools
    assert slim.images == full.images
    assert slim.model_dump(exclude={"input"}) == full.model_dump(exclude={"input"})


@pytest.mark.parametrize("value", ["", "0", "false", "off", "no"])
async def test_off_values_change_nothing(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.delenv("EXO_API_SLIM_INPUT", raising=False)
    full = await chat_request_to_text_generation(_request())
    monkeypatch.setenv("EXO_API_SLIM_INPUT", value)
    assert await chat_request_to_text_generation(_request()) == full


async def test_a_single_message_conversation_is_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_API_SLIM_INPUT", "1")
    request = ChatCompletionRequest.model_validate({"model": "test/model", "messages": [{"role": "user", "content": "hi"}]})
    params = await chat_request_to_text_generation(request)
    assert [m.content for m in params.input] == ["hi"]


async def test_requests_with_images_keep_input_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_API_SLIM_INPUT", "1")
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    request = ChatCompletionRequest(
        model=ModelId("test/model"),
        messages=[
            ChatCompletionMessage(role="user", content="first"),
            ChatCompletionMessage(role="assistant", content="second"),
            ChatCompletionMessage(
                role="user",
                content=[
                    ChatCompletionMessageText(type="text", text="Describe this."),
                    ChatCompletionMessageImageUrl(type="image_url", image_url={"url": "data:image/png;base64," + png}),
                ],
            ),
        ],
    )
    params = await chat_request_to_text_generation(request)
    assert len(params.images) == 1
    assert [m.content for m in params.input] == ["first", "second", "Describe this."]  # nothing dropped when images are present
