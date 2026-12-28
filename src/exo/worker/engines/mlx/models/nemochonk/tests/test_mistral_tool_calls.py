"""Mistral 5 (NemoChonk) tool-call parsing: the parser, the stream, and the family wiring.

Mistral 5 writes calls as ``[TOOL_CALLS]name[ARGS]{...}`` (or one JSON list), with no end
marker, after ``[AVAILABLE_TOOLS]`` in the prompt.  See parser.py."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

from exo.api.types import ToolCallItem
from exo.shared.types.chunks import TokenChunk, ToolCallChunk
from exo.shared.types.common import ModelId
from exo.shared.types.worker.runner_response import GenerationResponse, ToolCallResponse
from exo.worker.engines.mlx.models.nemochonk.family import FAMILY
from exo.worker.engines.mlx.models.nemochonk.model import Model as NemoChonkModel
from exo.worker.engines.mlx.models.nemochonk.parser import (
    offers_tools,
    parse_mistral5,
    parse_tool_calls,
)
from exo.worker.runner.llm_inference.model_output_parsers import apply_all_parsers

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather in a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                },
                "required": ["city"],
            },
        },
    }
]
PROMPT_WITH_TOOLS = "[INST]hi[/INST][AVAILABLE_TOOLS][/AVAILABLE_TOOLS]"


def _responses(texts: list[str]) -> Generator[GenerationResponse]:
    for i, text in enumerate(texts):
        yield GenerationResponse(
            text=text,
            token=i,
            finish_reason="stop" if i == len(texts) - 1 else None,
            usage=None,
        )


def _calls(gen: Generator[GenerationResponse | ToolCallResponse | None]) -> list[ToolCallItem]:
    out: list[ToolCallItem] = []
    for item in gen:
        if isinstance(item, ToolCallResponse):
            out.extend(item.tool_calls)
    return out


def _content(gen: Generator[GenerationResponse | ToolCallResponse | None]) -> str:
    return "".join(
        item.text
        for item in gen
        if isinstance(item, GenerationResponse) and not item.is_thinking
    )


class TestParseToolCalls:
    def test_single_call(self) -> None:
        calls, rest = parse_tool_calls('get_weather[ARGS]{"city": "Paris"}')
        assert [(c.name, c.arguments) for c in calls] == [
            ("get_weather", '{"city": "Paris"}')
        ]
        assert rest == ""

    def test_two_calls_each_behind_a_marker(self) -> None:
        text = (
            'set_blinds[ARGS]{"room": "living room", "position": 50}'
            '[TOOL_CALLS]lock_door[ARGS]{"door": "front"}'
        )
        calls, rest = parse_tool_calls(text)
        assert [c.name for c in calls] == ["set_blinds", "lock_door"]
        assert rest == ""

    def test_json_list_form(self) -> None:
        text = '[{"name": "get_weather", "arguments": {"city": "Oslo", "days": 2}}]'
        calls, rest = parse_tool_calls(text)
        assert [(c.name, c.arguments) for c in calls] == [
            ("get_weather", '{"city": "Oslo", "days": 2}')
        ]
        assert rest == ""

    def test_arguments_as_json_string_and_parameters_key(self) -> None:
        text = '{"name": "get_weather", "parameters": "{\\"city\\": \\"Rome\\"}"}'
        calls, _ = parse_tool_calls(text)
        assert [(c.name, c.arguments) for c in calls] == [
            ("get_weather", '{"city": "Rome"}')
        ]

    def test_text_after_calls_is_returned(self) -> None:
        calls, rest = parse_tool_calls('get_weather[ARGS]{"city": "Paris"} and then some')
        assert len(calls) == 1
        assert rest == " and then some"

    def test_truncated_json_is_not_a_call(self) -> None:
        text = 'get_weather[ARGS]{"city": "Par'
        assert parse_tool_calls(text) == ([], text)

    def test_json_that_is_no_call_is_not_a_call(self) -> None:
        text = "[1, 2, 3]"
        assert parse_tool_calls(text) == ([], text)

    def test_prose_is_not_a_call(self) -> None:
        text = "Sure, I can help with that."
        assert parse_tool_calls(text) == ([], text)


class TestStream:
    def test_text_only_streams_as_text(self) -> None:
        gen = parse_mistral5(_responses(["Hello", " there"]))
        assert _content(gen) == "Hello there"
        assert _calls(parse_mistral5(_responses(["Hello there"]))) == []

    def test_call_after_text(self) -> None:
        gen = parse_mistral5(
            _responses(['I will check. [TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'])
        )
        assert _content(gen) == "I will check. "
        calls = _calls(
            parse_mistral5(
                _responses(
                    ['I will check. [TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}']
                )
            )
        )
        assert [(c.name, c.arguments) for c in calls] == [
            ("get_weather", '{"city": "Paris"}')
        ]

    def test_marker_split_across_pieces(self) -> None:
        chunks = ["Hi ", "[TOOL", "_CALLS]get_weather[ARGS]{\"city\": \"Pa", "ris\"}"]
        gen = parse_mistral5(_responses(chunks))
        assert _content(gen) == "Hi "
        calls = _calls(parse_mistral5(_responses(chunks)))
        assert [(c.name, c.arguments) for c in calls] == [
            ("get_weather", '{"city": "Paris"}')
        ]

    def test_two_calls_and_text_after(self) -> None:
        chunk = (
            '[TOOL_CALLS]get_weather[ARGS]{"city": "Athens"}'
            '[TOOL_CALLS]get_weather[ARGS]{"city": "Rome"}'
            " Done."
        )
        assert [(c.name, c.arguments) for c in _calls(parse_mistral5(_responses([chunk])))] == [
            ("get_weather", '{"city": "Athens"}'),
            ("get_weather", '{"city": "Rome"}'),
        ]
        assert _content(parse_mistral5(_responses([chunk]))) == " Done."

    def test_unparseable_call_comes_back_as_text(self) -> None:
        chunk = "Look: [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Par"
        assert _content(parse_mistral5(_responses([chunk]))) == chunk
        assert _calls(parse_mistral5(_responses([chunk]))) == []

    def test_thinking_passes_through_untouched(self) -> None:
        thinking = GenerationResponse(
            text="[TOOL_CALLS]not a call", token=1, finish_reason=None, usage=None,
            is_thinking=True,
        )
        final = GenerationResponse(
            text='[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}', token=2,
            finish_reason="stop", usage=None,
        )
        gen = parse_mistral5(iter([thinking, final]))
        kinds = [type(x).__name__ for x in gen]
        assert kinds == ["GenerationResponse", "ToolCallResponse"]


class TestFamilyWiring:
    def test_architecture_has_the_mistral_output_parser(self) -> None:
        arch = FAMILY.architectures[0]
        assert arch.model_class is NemoChonkModel
        parser = arch.output_parser
        assert parser is not None
        assert parser.parse is parse_mistral5
        assert parser.after_thinking_parser
        assert parser.coerces_to_tool_schemas
        assert parser.applies_to_prompt(PROMPT_WITH_TOOLS)
        assert not parser.applies_to_prompt("[INST]no tools here[/INST]")

    def test_offers_tools_marker(self) -> None:
        assert offers_tools("[AVAILABLE_TOOLS]...")
        assert not offers_tools("[INST]hi[/INST]")

    def test_apply_all_parsers_yields_a_tool_call_chunk(self) -> None:
        class _Tok:
            has_thinking = False
            think_start = None
            think_end = None

        def responses() -> Generator[GenerationResponse]:
            yield GenerationResponse(
                text='[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "days": "2"}',
                token=0,
                finish_reason="stop",
                usage=None,
            )

        chunks: list[Any] = list(
            apply_all_parsers(
                responses(),
                PROMPT_WITH_TOOLS,
                None,
                _Tok(),  # type: ignore[arg-type]
                NemoChonkModel,
                ModelId("nokeepai/Mistral-5-Nano-95B-A7B-Unbound"),
                TOOLS,
            )
        )
        tool_chunks = [c for c in chunks if isinstance(c, ToolCallChunk)]
        assert len(tool_chunks) == 1
        assert [(c.name, c.arguments) for c in tool_chunks[0].tool_calls] == [
            # "days" coerced to the schema's integer
            ("get_weather", '{"city": "Paris", "days": 2}')
        ]

    def test_apply_all_parsers_without_tools_stays_text(self) -> None:
        class _Tok:
            has_thinking = False
            think_start = None
            think_end = None

        def responses() -> Generator[GenerationResponse]:
            yield GenerationResponse(
                text='[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}',
                token=0,
                finish_reason="stop",
                usage=None,
            )

        chunks = list(
            apply_all_parsers(
                responses(),
                "[INST]no tools[/INST]",
                None,
                _Tok(),  # type: ignore[arg-type]
                NemoChonkModel,
                ModelId("nokeepai/Mistral-5-Nano-95B-A7B-Unbound"),
                None,
            )
        )
        assert not any(isinstance(c, ToolCallChunk) for c in chunks)
        assert "".join(c.text for c in chunks if isinstance(c, TokenChunk)) == (
            '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        )
