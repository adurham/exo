"""Tests for the ``X-MLX-Class`` request-class header plumbing.

The mlx-vlm fork reads ``X-MLX-Class: interactive|normal|background`` so a
shared local server can admit a human's turn ahead of background jobs; exo's
API mirrors that header into ``TextGenerationTaskParams.request_class`` and
the worker's scheduler (exo.shared.request_priority) acts on it.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from starlette.datastructures import Headers
from starlette.requests import Request

from exo.api.adapters.chat_completions import (
    chat_request_to_text_generation,
    request_class_from_headers,
)
from exo.api.main import API
from exo.api.types.api import (
    BenchChatCompletionRequest,
    ChatCompletionMessage,
    ChatCompletionRequest,
)
from exo.shared.models.model_cards import ModelId
from exo.shared.types.common import CommandId
from exo.shared.types.state import State

_MODEL = ModelId("test/qwen4")
_MSG = ChatCompletionMessage(role="user", content="hello")


def _request(
    *, stream: bool = False, service_tier: str | None = None
) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=_MODEL, messages=[_MSG], stream=stream, service_tier=service_tier
    )


def _header_request(label: str) -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(b"x-mlx-class", label.encode())],
        }
    )


class TestHeaderParsing:
    def test_reads_lowercase_header(self) -> None:
        assert request_class_from_headers({"x-mlx-class": "background"}) == "background"

    def test_case_insensitive_mapping(self) -> None:
        assert request_class_from_headers({"X-MLX-Class": "Normal"}) == "normal"

    def test_starlette_headers(self) -> None:
        headers = Headers({"x-mlx-class": "interactive"})
        assert request_class_from_headers(headers) == "interactive"

    def test_missing_or_unknown_is_unlabelled(self) -> None:
        assert request_class_from_headers(None) == ""
        assert request_class_from_headers({}) == ""
        assert request_class_from_headers({"x-mlx-class": "urgent"}) == ""


class TestAdapter:
    async def test_header_label_reaches_task_params(self) -> None:
        params = await chat_request_to_text_generation(
            _request(), request_class="background"
        )
        assert params.request_class == "background"

    async def test_unlabelled_stays_empty_for_worker_stream_rule(self) -> None:
        params = await chat_request_to_text_generation(_request(stream=True))
        assert params.request_class == ""

    async def test_invalid_label_ignored(self) -> None:
        params = await chat_request_to_text_generation(
            _request(), request_class="bogus"
        )
        assert params.request_class == ""

    async def test_service_tier_fallback_maps_to_class(self) -> None:
        low = await chat_request_to_text_generation(_request(service_tier="flex"))
        assert low.request_class == "background"
        high = await chat_request_to_text_generation(_request(service_tier="priority"))
        assert high.request_class == "interactive"
        default = await chat_request_to_text_generation(
            _request(service_tier="default")
        )
        assert default.request_class == ""

    async def test_explicit_header_wins_over_service_tier(self) -> None:
        params = await chat_request_to_text_generation(
            _request(service_tier="flex"), request_class="interactive"
        )
        assert params.request_class == "interactive"


def _make_api() -> tuple[API, AsyncMock]:
    """An API whose requests stop where they would be sent to an instance"""
    api = object.__new__(API)
    api.state = State()
    api.paused = False
    start = AsyncMock(return_value=SimpleNamespace(command_id=CommandId("command")))
    api._start = start  # pyright: ignore[reportPrivateUsage]
    api._token_chunk_stream = MagicMock()  # pyright: ignore[reportPrivateUsage]
    api._validate_model_has_instance = AsyncMock(return_value=_MODEL)  # pyright: ignore[reportPrivateUsage]
    return api, start


def _sent_class(start: AsyncMock) -> str:
    params: Any = start.await_args.args[0]  # pyright: ignore[reportOptionalMemberAccess]
    return params.request_class


class TestChatCompletionsEndpoint:
    async def test_x_mlx_class_header_sets_request_class(self) -> None:
        api, start = _make_api()
        await api.chat_completions(
            _request(stream=True), request=_header_request("background")
        )
        assert _sent_class(start) == "background"

    async def test_missing_header_leaves_request_unlabelled(self) -> None:
        api, start = _make_api()
        await api.chat_completions(_request(stream=True))
        assert _sent_class(start) == ""

    async def test_unknown_header_value_is_ignored(self) -> None:
        api, start = _make_api()
        await api.chat_completions(
            _request(stream=False), request=_header_request("nonsense")
        )
        assert _sent_class(start) == ""

    async def test_bench_traffic_is_interactive_unless_it_says_otherwise(self) -> None:
        api, start = _make_api()
        api._collect_text_generation_with_stats = AsyncMock()  # pyright: ignore[reportPrivateUsage]
        payload = BenchChatCompletionRequest(model=_MODEL, messages=[_MSG])
        await api.bench_chat_completions(payload)
        assert _sent_class(start) == "interactive"
        await api.bench_chat_completions(payload, request=_header_request("background"))
        assert _sent_class(start) == "background"
