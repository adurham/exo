"""Tests for Qwen4 tool-call parsing (EXO_QWEN4_TOOL_PARSER, default qwen3_coder).

Qwen4's tokenizer renders/expects tool calls as XML-ish text wrapped in
dedicated <tool_call>...</tool_call> tokens:

    <tool_call>
    <function=get_weather>
    <parameter=city>
    Paris
    </parameter>
    </function>
    </tool_call>

and leaves tokenizer_config.chat_template unset, so before this change exo
wired no tool parser and every call came back as raw text.  These tests pin
the parser itself, the streaming parse_tool_calls integration (including
schema coercion and multi-call), and the Qwen4 tokenizer-loader wiring.
"""

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path

import pytest

from exo.shared.types.worker.runner_response import GenerationResponse, ToolCallResponse
from exo.worker.engines.mlx.utils_mlx import _load_qwen4_tokenizer
from exo.worker.runner.llm_inference.model_output_parsers import parse_tool_calls
from exo.worker.runner.llm_inference.tool_parsers import (
    make_mlx_parser,
    parse_qwen4_tool_call,
    qwen4_tool_parser_kwargs,
)


def _responses(texts: list[str]) -> Generator[GenerationResponse]:
    for i, text in enumerate(texts):
        yield GenerationResponse(
            text=text,
            token=i,
            finish_reason="stop" if i == len(texts) - 1 else None,
            usage=None,
        )


def _single_call_text() -> str:
    return (
        "<tool_call>\n"
        "<function=get_weather>\n"
        "<parameter=city>\n"
        "Paris\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )


class TestParser:
    def test_single_call(self) -> None:
        body = (
            "\n<function=get_weather>\n"
            "<parameter=city>\nParis\n</parameter>\n"
            "</function>\n"
        )
        assert parse_qwen4_tool_call(body) == {
            "name": "get_weather",
            "arguments": {"city": "Paris"},
        }

    def test_typed_values_stay_raw_strings_for_schema_coercion(self) -> None:
        body = (
            "<function=run>\n"
            "<parameter=count>\n42\n</parameter>\n"
            "<parameter=ratio>\n0.5\n</parameter>\n"
            "<parameter=flag>\ntrue\n</parameter>\n"
            "<parameter=opts>\n{\"a\": 1}\n</parameter>\n"
            "<parameter=code>\nline1\nline2\n</parameter>\n"
            "</function>"
        )
        parsed = parse_qwen4_tool_call(body)
        assert isinstance(parsed, dict)
        assert parsed["name"] == "run"
        assert parsed["arguments"] == {
            "count": "42",
            "ratio": "0.5",
            "flag": "true",
            "opts": "{\"a\": 1}",
            "code": "line1\nline2",
        }

    def test_schema_coercion_preserves_string_arguments(self) -> None:
        parser = make_mlx_parser(**qwen4_tool_parser_kwargs())
        text = (
            "<tool_call>\n<function=run>\n"
            "<parameter=count>\n42\n</parameter>\n"
            "<parameter=ratio>\n0.5\n</parameter>\n"
            "<parameter=flag>\ntrue\n</parameter>\n"
            "<parameter=opts>\n{\"a\": 1}\n</parameter>\n"
            "<parameter=query>\n2024\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        calls = parser.parse(
            text,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "run",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "count": {"type": "integer"},
                                "ratio": {"type": "number"},
                                "flag": {"type": "boolean"},
                                "opts": {"type": "object"},
                                "query": {"type": "string"},
                            },
                        },
                    },
                }
            ],
        )
        assert calls is not None and len(calls) == 1
        assert json.loads(calls[0].arguments) == {
            "count": 42,
            "ratio": 0.5,
            "flag": True,
            "opts": {"a": 1},
            # A string param whose text looks like a number stays a string.
            "query": "2024",
        }

    def test_unclosed_last_parameter_and_trailing_whitespace(self) -> None:
        body = "<function=ping>\n<parameter=host>\nlocalhost\n"
        assert parse_qwen4_tool_call(body) == {
            "name": "ping",
            "arguments": {"host": "localhost"},
        }

    def test_multiple_function_blocks_return_list(self) -> None:
        body = (
            "<function=a><parameter=x>\n1\n</parameter></function>\n"
            "<function=b><parameter=y>\n2\n</parameter></function>"
        )
        parsed = parse_qwen4_tool_call(body)
        assert isinstance(parsed, list)
        assert [c["name"] for c in parsed] == ["a", "b"]

    def test_no_function_raises(self) -> None:
        with pytest.raises(ValueError):
            parse_qwen4_tool_call("there is no function markup here")


class TestStreamingParse:
    def test_make_mlx_parser_emits_tool_call(self) -> None:
        parser = make_mlx_parser(**qwen4_tool_parser_kwargs())
        assert parser.start_parsing == "<tool_call>"
        assert parser.end_parsing == "</tool_call>"
        calls = parser.parse(_single_call_text(), tools=None)
        assert calls is not None and len(calls) == 1
        assert calls[0].name == "get_weather"
        assert json.loads(calls[0].arguments) == {"city": "Paris"}

    def test_streaming_parse_tool_calls_yields_tool_call_response(self) -> None:
        parser = make_mlx_parser(**qwen4_tool_parser_kwargs())
        texts = [
            "<tool_call>",
            "\n<function=get_weather>\n",
            "<parameter=city>\n",
            "Paris\n",
            "</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }
        ]
        results = list(parse_tool_calls(_responses(texts), parser, tools=tools))
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        assert len(tool_results) == 1
        calls = tool_results[0].tool_calls
        assert len(calls) == 1
        assert calls[0].name == "get_weather"
        assert json.loads(calls[0].arguments) == {"city": "Paris"}

    def test_schema_coercion_applies_to_qwen4_arguments(self) -> None:
        parser = make_mlx_parser(**qwen4_tool_parser_kwargs())
        text = (
            "<tool_call>\n<function=process>\n"
            "<parameter=id>\n4.0\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        calls = parser.parse(
            text,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "process",
                        "parameters": {
                            "type": "object",
                            "properties": {"id": {"type": "integer"}},
                        },
                    },
                }
            ],
        )
        assert calls is not None and len(calls) == 1
        assert json.loads(calls[0].arguments) == {"id": 4}

    def test_two_tool_call_blocks_accumulate(self) -> None:
        parser = make_mlx_parser(**qwen4_tool_parser_kwargs())
        texts = [
            "<tool_call>",
            "\n<function=a>\n<parameter=x>\n1\n</parameter>\n</function>\n",
            "</tool_call>",
            "<tool_call>",
            "\n<function=b>\n<parameter=y>\nhello\n</parameter>\n</function>\n",
            "</tool_call>",
        ]
        results = list(parse_tool_calls(_responses(texts), parser, tools=None))
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        assert len(tool_results) == 1
        names = [c.name for c in tool_results[0].tool_calls]
        args = [json.loads(c.arguments) for c in tool_results[0].tool_calls]
        assert names == ["a", "b"]
        # Without a tool schema every argument stays a string (like the fork).
        assert args == [{"x": "1"}, {"y": "hello"}]

    def test_malformed_block_reports_error_not_raw_text(self) -> None:
        parser = make_mlx_parser(**qwen4_tool_parser_kwargs())
        texts = ["<tool_call>", "not a function block", "</tool_call>"]
        results = list(parse_tool_calls(_responses(texts), parser, tools=None))
        assert len(results) == 1
        assert isinstance(results[0], GenerationResponse)
        assert results[0].finish_reason == "error"


class TestParserConfig:
    def test_default_wiring_is_qwen3_coder(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EXO_QWEN4_TOOL_PARSER", raising=False)
        kwargs = qwen4_tool_parser_kwargs()
        assert kwargs["tool_call_start"] == "<tool_call>"
        assert kwargs["tool_call_end"] == "</tool_call>"
        assert kwargs["tool_parser"] is parse_qwen4_tool_call

    @pytest.mark.parametrize("value", ["none", "off", "0", "", "disabled"])
    def test_disable_wiring(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv("EXO_QWEN4_TOOL_PARSER", value)
        assert qwen4_tool_parser_kwargs() == {}

    def test_unknown_parser_name_fails_loudly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EXO_QWEN4_TOOL_PARSER", "bogus")
        with pytest.raises(ValueError):
            qwen4_tool_parser_kwargs()


def _write_stub_qwen4_tokenizer(model_dir: Path) -> None:
    (model_dir / "encoding_qwen4.py").write_text("VALUE = 1\n")
    (model_dir / "tokenization_qwen4.py").write_text(
        "class Qwen4Tokenizer:\n"
        "    eos_token_id = 2\n"
        "    chat_template = None\n"
        "    def __init__(self, **kwargs):\n"
        "        pass\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path):\n"
        "        return cls()\n"
        "    def get_vocab(self):\n"
        "        return {'<tool_call>': 1, '</tool_call>': 2}\n"
        "    def encode(self, text, add_special_tokens=False, **kwargs):\n"
        "        return [1]\n"
        "    def decode(self, ids):\n"
        "        return 'x'\n"
        "    def apply_chat_template(self, *args, **kwargs):\n"
        "        return ''\n"
    )


class TestTokenizerWiring:
    def test_qwen4_tokenizer_gets_tool_parser(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EXO_QWEN4_TOOL_PARSER", raising=False)
        _write_stub_qwen4_tokenizer(tmp_path)
        wrapper = _load_qwen4_tokenizer(tmp_path, eos_token_ids=[2])
        assert wrapper.tool_call_start == "<tool_call>"
        assert wrapper.tool_call_end == "</tool_call>"
        assert wrapper.tool_parser is parse_qwen4_tool_call
        assert wrapper.has_tool_calling is True

    def test_qwen4_tokenizer_can_opt_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EXO_QWEN4_TOOL_PARSER", "none")
        _write_stub_qwen4_tokenizer(tmp_path)
        wrapper = _load_qwen4_tokenizer(tmp_path, eos_token_ids=[2])
        assert wrapper.tool_call_start is None
        assert wrapper.tool_parser is None
        assert wrapper.has_tool_calling is False
