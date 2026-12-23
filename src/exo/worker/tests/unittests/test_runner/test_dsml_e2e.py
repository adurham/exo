import json
from collections.abc import Generator
from typing import Any, cast

from exo.shared.types.common import ModelId
from exo.shared.types.worker.runner_response import (
    GenerationResponse,
    ToolCallResponse,
)
from exo.worker.engines.mlx.models.deepseek_v3.dsml_encoding import (
    ASSISTANT_TOKEN,
    BOS_TOKEN,
    DSML_TOKEN,
    EOS_TOKEN,
    THINKING_END,
    THINKING_START,
    TOOL_CALLS_END,
    TOOL_CALLS_START,
    USER_TOKEN,
    encode_messages,
    parse_dsml_output,
)
from exo.worker.engines.mlx.models.deepseek_v3.parser import parse_deepseek_v32
from exo.worker.engines.mlx.models.deepseek_v4.parser import parse_deepseek_v4
from exo.worker.runner.llm_inference.model_output_parsers import (
    parse_thinking_models,
)


def _parse_deepseek_with_thinking(
    source: Generator[GenerationResponse | None],
    starts_in_thinking: bool = False,
) -> Generator[GenerationResponse | ToolCallResponse | None]:
    return parse_deepseek_v32(
        parse_thinking_models(
            source,
            think_start=THINKING_START,
            think_end=THINKING_END,
            starts_in_thinking=starts_in_thinking,
        )
    )


# ── Shared fixtures ──────────────────────────────────────────────

_WEATHER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather in a given city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "The city name"},
                    "units": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature units",
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the current time in a timezone",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {"type": "string"},
                },
                "required": ["timezone"],
            },
        },
    },
]


def _simulate_tokens(
    texts: list[str],
    finish_on_last: bool = True,
    separate_terminal_chunk: bool = True,
    interleave_none: bool = True,
) -> Generator[GenerationResponse | None]:
    """Simulate a model producing tokens from a list of text strings.

    By default (``separate_terminal_chunk=True``) the terminal finish_reason
    arrives on a SEPARATE, EMPTY-text chunk after the last content chunk —
    the shape the production stream actually has (verified against a live SSE
    capture 2026-07-26: the terminal chunk carries an empty delta together
    with finish_reason, one chunk after the last content token). The old
    default — attaching finish_reason to the last TEXT chunk — never occurs
    in real streams and let the parsers' terminal decision logic pass tests
    while being dead code in production. Set
    ``separate_terminal_chunk=False`` to simulate finish_reason landing on a
    text-bearing chunk (a shape the parser must also tolerate).

    By default (``interleave_none=True``) a bare ``None`` is yielded after
    EVERY chunk — also the real production shape: ``GeneratorQueue.gen()``
    (batch_generator.py) yields ``None`` whenever its deque is empty, and the
    engine's ``step()`` pushes ONE response then drains the parser pipeline
    until a ``None`` emerges, so one ``None`` arrives between every pair of
    real tokens (verified live 2026-07-27, /tmp/orphan_chunk_debug.log on
    macstudio-m4-1: 2717 Nones for 2715 real tokens in a single turn). The
    old fixture never yielded ``None``, which let a flush-on-None bug cap the
    sentinel-less detection buffer at one token in production while every
    test stayed green — the second time an unrealistic fixture shape masked
    a real production bug. ``interleave_none=False`` keeps the old
    contiguous shape (which parsers must also tolerate).
    """
    for i, text in enumerate(texts):
        is_last = i == len(texts) - 1
        attach_finish = is_last and finish_on_last and not separate_terminal_chunk
        yield GenerationResponse(
            text=text,
            token=i,
            finish_reason="stop" if attach_finish else None,
            usage=None,
        )
        if interleave_none:
            yield None
    if finish_on_last and separate_terminal_chunk:
        yield GenerationResponse(
            text="",
            token=len(texts),
            finish_reason="stop",
            usage=None,
        )


# ── Test: Standard text response (no tool calls) ────────────────


class TestE2EStandardResponse:
    """Model generates a plain text response — no tool calling involved."""

    def test_plain_text_passthrough(self):
        """Simulate model producing: 'The weather in NYC is 72°F and sunny.'"""
        # Step 1: Encode the prompt (with tools available)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What's the weather in NYC?"},
        ]
        prompt = encode_messages(messages, thinking_mode="chat", tools=_WEATHER_TOOLS)

        # Verify prompt structure
        assert BOS_TOKEN in prompt
        assert "## Tools" in prompt
        assert "get_weather" in prompt
        assert f"{USER_TOKEN}What's the weather in NYC?{ASSISTANT_TOKEN}" in prompt

        # Step 2: Simulate model response — plain text tokens (no DSML)
        model_tokens = [
            "The weather",
            " in NYC",
            " is 72",
            "°F",
            " and sunny",
            ".",
        ]
        results = list(parse_deepseek_v32(_simulate_tokens(model_tokens)))

        # Step 3: Verify all tokens pass through as GenerationResponse
        gen_results = [r for r in results if isinstance(r, GenerationResponse)]
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]

        assert len(tool_results) == 0
        # 6 content chunks + the separate empty-text terminal chunk (the real
        # production stream shape).
        assert len(gen_results) == 7
        full_text = "".join(r.text for r in gen_results)
        assert full_text == "The weather in NYC is 72°F and sunny."
        assert gen_results[-1].finish_reason == "stop"
        assert gen_results[-1].text == ""


# ── Test: Tool call response ─────────────────────────────────────


class TestE2EToolCallResponse:
    """Model generates a DSML tool call — realistic token boundaries."""

    def test_realistic_tool_call_tokens(self):
        """Simulate model generating a get_weather tool call with realistic token splits.

        Real models split DSML markers across tokens unpredictably.
        This simulates how DeepSeek V3.2 actually tokenizes DSML output.
        """
        # Step 1: Encode prompt
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What's the weather in San Francisco?"},
        ]
        prompt = encode_messages(messages, thinking_mode="chat", tools=_WEATHER_TOOLS)
        assert "get_weather" in prompt

        # Step 2: Simulate realistic token-by-token model output
        # The model first produces some text, then a DSML tool call block
        model_tokens = [
            "I'll check the weather for you.",
            "\n\n",
            f"<{DSML_TOKEN}",  # marker split across tokens
            "function_calls>\n",
            f'<{DSML_TOKEN}invoke name="get_weather">\n',
            f'<{DSML_TOKEN}parameter name="city" string="true">',
            "San Francisco",
            f"</{DSML_TOKEN}parameter>\n",
            f'<{DSML_TOKEN}parameter name="units" string="false">',
            '"celsius"',
            f"</{DSML_TOKEN}parameter>\n",
            f"</{DSML_TOKEN}invoke>\n",
            f"</{DSML_TOKEN}function_calls>",
        ]

        results = list(parse_deepseek_v32(_simulate_tokens(model_tokens)))

        # Step 3: Verify
        gen_results = [r for r in results if isinstance(r, GenerationResponse)]
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]

        # Should have text tokens before tool call + one ToolCallResponse
        assert len(tool_results) == 1
        assert len(tool_results[0].tool_calls) == 1

        tc = tool_results[0].tool_calls[0]
        assert tc.name == "get_weather"
        args = json.loads(tc.arguments)  # pyright: ignore[reportAny]
        assert args["city"] == "San Francisco"
        assert args["units"] == "celsius"

        # The text before the tool call should still be yielded
        text_before = "".join(r.text for r in gen_results if not r.is_thinking)
        assert "check the weather" in text_before

    def test_multiple_tool_calls_in_one_block(self):
        """Model generates two tool calls in a single function_calls block."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Weather in NYC and time in EST?"},
        ]
        prompt = encode_messages(messages, thinking_mode="chat", tools=_WEATHER_TOOLS)
        assert "get_weather" in prompt
        assert "get_time" in prompt

        # Simulate model output with two invocations
        model_tokens = [
            "Let me check both.\n\n",
            TOOL_CALLS_START,
            "\n",
            f'<{DSML_TOKEN}invoke name="get_weather">\n',
            f'<{DSML_TOKEN}parameter name="city" string="true">NYC</{DSML_TOKEN}parameter>\n',
            f"</{DSML_TOKEN}invoke>\n",
            f'<{DSML_TOKEN}invoke name="get_time">\n',
            f'<{DSML_TOKEN}parameter name="timezone" string="true">EST</{DSML_TOKEN}parameter>\n',
            f"</{DSML_TOKEN}invoke>\n",
            TOOL_CALLS_END,
        ]

        results = list(parse_deepseek_v32(_simulate_tokens(model_tokens)))
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]

        assert len(tool_results) == 1
        assert len(tool_results[0].tool_calls) == 2
        assert tool_results[0].tool_calls[0].name == "get_weather"
        assert tool_results[0].tool_calls[1].name == "get_time"

        args0 = json.loads(tool_results[0].tool_calls[0].arguments)  # pyright: ignore[reportAny]
        args1 = json.loads(tool_results[0].tool_calls[1].arguments)  # pyright: ignore[reportAny]
        assert args0 == {"city": "NYC"}
        assert args1 == {"timezone": "EST"}


# ── Test: Multi-turn tool use flow ───────────────────────────────


class TestE2EMultiTurnToolUse:
    """Full multi-turn: user asks → model calls tool → tool result → model answers."""

    def test_encode_multi_turn_with_tool_results(self):
        """Verify the prompt for turn 2 (after tool results) is correctly encoded."""
        # Turn 1: user asks, model calls tool
        # Turn 2: tool result provided, model answers
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "You are a weather assistant."},
            {"role": "user", "content": "What's the weather in NYC?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "NYC"}',
                        },
                    }
                ],
            },
            {"role": "tool", "content": '{"temperature": 72, "condition": "sunny"}'},
        ]

        prompt = encode_messages(messages, thinking_mode="chat", tools=_WEATHER_TOOLS)

        # Verify multi-turn structure
        assert BOS_TOKEN in prompt
        assert "You are a weather assistant." in prompt
        assert "## Tools" in prompt

        # The assistant's tool call should be encoded as DSML
        assert TOOL_CALLS_START in prompt
        assert f'<{DSML_TOKEN}invoke name="get_weather">' in prompt
        assert EOS_TOKEN in prompt

        # The tool result should be wrapped in function_results
        assert "<function_results>" in prompt
        assert "<result>" in prompt
        assert "72" in prompt
        assert "</function_results>" in prompt

        # Now simulate model answering after seeing the tool result
        model_tokens = [
            "The current",
            " weather in NYC",
            " is 72°F",
            " and sunny.",
        ]
        results = list(parse_deepseek_v32(_simulate_tokens(model_tokens)))

        gen_results = [r for r in results if isinstance(r, GenerationResponse)]
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]

        assert len(tool_results) == 0
        full_text = "".join(r.text for r in gen_results)
        assert full_text == "The current weather in NYC is 72°F and sunny."

    def test_multi_tool_results_encoding(self):
        """Verify encoding when model called two tools and both return results."""
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": "Weather and time?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "LA"}',
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "get_time",
                            "arguments": '{"timezone": "PST"}',
                        },
                    },
                ],
            },
            {"role": "tool", "content": "85F, clear skies"},
            {"role": "tool", "content": "3:42 PM PST"},
        ]

        prompt = encode_messages(messages, thinking_mode="chat", tools=_WEATHER_TOOLS)

        # Should have one function_results block with two results
        assert prompt.count("<function_results>") == 1
        assert prompt.count("</function_results>") == 1
        assert "<result>85F, clear skies</result>" in prompt
        assert "<result>3:42 PM PST</result>" in prompt


# ── Test: Thinking + tool call ───────────────────────────────────


class TestE2EThinkingAndToolCall:
    """Model uses thinking mode, reasons, then makes a tool call."""

    def test_thinking_then_tool_call(self):
        """Model thinks first, then produces a DSML tool call block."""
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": "What's the weather?"},
        ]
        prompt = encode_messages(
            messages, tools=_WEATHER_TOOLS, thinking_mode="thinking"
        )
        # Thinking mode: prompt should end with <think>
        assert prompt.endswith(THINKING_START)

        # Simulate: model outputs <think>, thinks, closes thinking, then tool call.
        # Use the full production chain (parse_thinking_models → parse_deepseek_v32).
        model_tokens = [
            THINKING_START,
            "The user wants weather",
            " information. I should use",
            " the get_weather tool.",
            THINKING_END,
            "\n\n",
            TOOL_CALLS_START,
            "\n",
            f'<{DSML_TOKEN}invoke name="get_weather">\n',
            f'<{DSML_TOKEN}parameter name="city" string="true">',
            "San Francisco",
            f"</{DSML_TOKEN}parameter>\n",
            f"</{DSML_TOKEN}invoke>\n",
            TOOL_CALLS_END,
        ]

        results = list(_parse_deepseek_with_thinking(_simulate_tokens(model_tokens)))

        gen_results = [r for r in results if isinstance(r, GenerationResponse)]
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]

        # Should have thinking tokens + tool call
        thinking_results = [r for r in gen_results if r.is_thinking]

        assert len(thinking_results) >= 1
        thinking_text = "".join(r.text for r in thinking_results)
        assert "get_weather tool" in thinking_text

        assert len(tool_results) == 1
        assert tool_results[0].tool_calls[0].name == "get_weather"
        args = json.loads(tool_results[0].tool_calls[0].arguments)  # pyright: ignore[reportAny]
        assert args["city"] == "San Francisco"

    def test_thinking_prompt_encoding(self):
        """Verify thinking mode affects prompt encoding correctly."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "Be thorough."},
            {"role": "user", "content": "What's the weather?"},
        ]

        # With thinking enabled
        prompt_think = encode_messages(
            messages, tools=_WEATHER_TOOLS, thinking_mode="thinking"
        )
        assert prompt_think.endswith(THINKING_START)

        # With thinking disabled
        prompt_no_think = encode_messages(
            messages, tools=_WEATHER_TOOLS, thinking_mode="chat"
        )
        assert not prompt_no_think.endswith(THINKING_START)

        # Both should have the same tool definitions
        assert "get_weather" in prompt_think
        assert "get_weather" in prompt_no_think


# ── Test: Round-trip encode → parse ──────────────────────────────


class TestE2ERoundTrip:
    """Verify that DSML we encode can be parsed back correctly."""

    def test_encoded_tool_call_is_parseable(self):
        """Encode an assistant tool call message, then parse the DSML output."""
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Tokyo", "units": "celsius"}',
                        },
                    }
                ],
            },
        ]

        prompt = encode_messages(messages, thinking_mode="chat", tools=_WEATHER_TOOLS)

        # Extract the DSML function_calls block from the prompt
        start = prompt.index(TOOL_CALLS_START)
        end = prompt.index(TOOL_CALLS_END) + len(TOOL_CALLS_END)
        dsml_block = prompt[start:end]

        # Parse it back
        parsed = parse_dsml_output(dsml_block)
        assert parsed is not None
        assert len(parsed) == 1
        assert parsed[0].name == "get_weather"
        args = json.loads(parsed[0].arguments)  # pyright: ignore[reportAny]
        assert args["city"] == "Tokyo"
        assert args["units"] == "celsius"

    def test_encoded_multi_tool_call_round_trips(self):
        """Encode multiple tool calls, verify they parse back correctly."""
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": "Both please"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Paris"}',
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "get_time",
                            "arguments": '{"timezone": "CET"}',
                        },
                    },
                ],
            },
        ]

        prompt = encode_messages(messages, thinking_mode="chat", tools=_WEATHER_TOOLS)

        start = prompt.index(TOOL_CALLS_START)
        end = prompt.index(TOOL_CALLS_END) + len(TOOL_CALLS_END)
        dsml_block = prompt[start:end]

        parsed = parse_dsml_output(dsml_block)
        assert parsed is not None
        assert len(parsed) == 2
        assert parsed[0].name == "get_weather"
        assert parsed[1].name == "get_time"
        assert json.loads(parsed[0].arguments) == {"city": "Paris"}
        assert json.loads(parsed[1].arguments) == {"timezone": "CET"}


# ── Test: Edge cases with realistic token boundaries ─────────────


class TestE2EEdgeCases:
    """Edge cases that occur in real model inference."""

    def test_dsml_marker_split_at_fullwidth_pipe(self):
        """The fullwidth pipe character ｜ might be its own token."""
        # This is a realistic tokenization: the DSML marker is split at the ｜ chars
        model_tokens = [
            "Let me help.\n\n",
            "<\uff5c",  # start of ｜DSML｜
            "DSML\uff5c",  # rest of DSML token
            "function_calls>\n",
            f'<{DSML_TOKEN}invoke name="get_weather">\n',
            f'<{DSML_TOKEN}parameter name="city" string="true">NYC</{DSML_TOKEN}parameter>\n',
            f"</{DSML_TOKEN}invoke>\n",
            TOOL_CALLS_END,
        ]

        results = list(parse_deepseek_v32(_simulate_tokens(model_tokens)))
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]

        assert len(tool_results) == 1
        assert tool_results[0].tool_calls[0].name == "get_weather"

    def test_tool_call_with_nested_json_object(self):
        """Model passes a complex JSON object as a non-string parameter."""
        dsml_block = (
            f"{TOOL_CALLS_START}\n"
            f'<{DSML_TOKEN}invoke name="create_event">\n'
            f'<{DSML_TOKEN}parameter name="title" string="true">Team Standup</{DSML_TOKEN}parameter>\n'
            f'<{DSML_TOKEN}parameter name="config" string="false">'
            f'{{"recurring": true, "days": ["mon", "wed", "fri"], "time": "09:00"}}'
            f"</{DSML_TOKEN}parameter>\n"
            f"</{DSML_TOKEN}invoke>\n"
            f"{TOOL_CALLS_END}"
        )

        # Feed as single token (model might produce it all at once after prefill)
        results = list(parse_deepseek_v32(_simulate_tokens([dsml_block])))
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]

        assert len(tool_results) == 1
        tc = tool_results[0].tool_calls[0]
        assert tc.name == "create_event"
        args = json.loads(tc.arguments)  # pyright: ignore[reportAny]
        assert args["title"] == "Team Standup"
        assert args["config"]["recurring"] is True
        assert args["config"]["days"] == ["mon", "wed", "fri"]

    def test_text_with_angle_brackets_not_mistaken_for_dsml(self):
        """Angle brackets in normal text should not trigger DSML buffering."""
        model_tokens = [
            "The formula is ",
            "<x, y>",
            " where x > 0",
            " and y < 100.",
        ]

        results = list(parse_deepseek_v32(_simulate_tokens(model_tokens)))
        gen_results = [r for r in results if isinstance(r, GenerationResponse)]
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]

        assert len(tool_results) == 0
        full_text = "".join(r.text for r in gen_results)
        assert "formula" in full_text
        assert "<x, y>" in full_text

    def test_empty_model_response(self):
        """Model produces only EOS (empty response): one empty content chunk
        followed by the separate empty-text terminal chunk."""
        model_tokens = [""]
        results = list(parse_deepseek_v32(_simulate_tokens(model_tokens)))
        gen_results = [r for r in results if isinstance(r, GenerationResponse)]
        assert len(gen_results) == 2
        assert all(r.text == "" for r in gen_results)
        assert gen_results[0].finish_reason is None
        assert gen_results[-1].finish_reason == "stop"


# ── Test: Full EPDP spec round-trip ──────────────────────────────


class TestE2EFullRoundTrip:
    """Full round-trip matching the vLLM EPDP spec.

    Simulates the complete multi-turn flow:
      Turn 1: user asks → think → tool call → tool result → think → answer
      Turn 2: user asks again → old reasoning stripped → think → answer
    """

    def test_single_tool_full_flow_with_thinking(self):
        """Complete flow: user → think → tool call → tool result → think → answer.

        This is the core EPDP flow from the vLLM spec.
        """
        # ── Turn 1.1: User asks, encode prompt ──
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "You are a weather assistant."},
            {"role": "user", "content": "How's the weather in Hangzhou?"},
        ]
        prompt_1 = encode_messages(
            messages, tools=_WEATHER_TOOLS, thinking_mode="thinking"
        )
        assert prompt_1.endswith(THINKING_START)
        assert "## Tools" in prompt_1
        assert "get_weather" in prompt_1

        # ── Turn 1.1: Model thinks, then calls tool ──
        model_tokens_1 = [
            THINKING_START,
            "The user wants to know the weather in Hangzhou.",
            " I need to use the get_weather tool.",
            THINKING_END,
            "\n\n",
            TOOL_CALLS_START,
            "\n",
            f'<{DSML_TOKEN}invoke name="get_weather">\n',
            f'<{DSML_TOKEN}parameter name="city" string="true">Hangzhou</{DSML_TOKEN}parameter>\n',
            f"</{DSML_TOKEN}invoke>\n",
            TOOL_CALLS_END,
        ]
        results_1 = list(
            _parse_deepseek_with_thinking(_simulate_tokens(model_tokens_1))
        )

        # Verify: thinking tokens + tool call
        gen_1 = [r for r in results_1 if isinstance(r, GenerationResponse)]
        tool_1 = [r for r in results_1 if isinstance(r, ToolCallResponse)]
        thinking_1 = [r for r in gen_1 if r.is_thinking]

        assert len(thinking_1) >= 1
        assert "get_weather tool" in "".join(r.text for r in thinking_1)
        assert len(tool_1) == 1
        assert tool_1[0].tool_calls[0].name == "get_weather"
        tc_args = json.loads(tool_1[0].tool_calls[0].arguments)  # pyright: ignore[reportAny]
        assert tc_args == {"city": "Hangzhou"}

        # ── Turn 1.2: Add assistant response + tool result to messages ──
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "The user wants to know the weather in Hangzhou. I need to use the get_weather tool.",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Hangzhou"}',
                        },
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "content": '{"temperature": "7~13°C", "condition": "Cloudy"}',
            }
        )

        # Encode prompt for turn 1.2
        prompt_2 = encode_messages(
            messages, tools=_WEATHER_TOOLS, thinking_mode="thinking"
        )

        # Verify: prompt has the full conversation structure
        assert TOOL_CALLS_START in prompt_2  # assistant's encoded tool call
        assert EOS_TOKEN in prompt_2  # assistant turn ends with EOS
        assert "<function_results>" in prompt_2
        assert "<result>" in prompt_2
        assert "Cloudy" in prompt_2
        assert "</function_results>" in prompt_2
        # After tool results with thinking enabled → <think> appended
        assert prompt_2.endswith(THINKING_START)
        # The assistant's reasoning_content should appear (it's after last_user_idx)
        assert "get_weather tool" in prompt_2

        # ── Turn 1.2: Model thinks about results, then answers ──
        model_tokens_2 = [
            THINKING_START,
            "The weather in Hangzhou is Cloudy, 7~13°C.",
            " I'll tell the user.",
            THINKING_END,
            "The weather in Hangzhou is currently cloudy with temperatures between 7°C and 13°C.",
        ]
        results_2 = list(
            _parse_deepseek_with_thinking(_simulate_tokens(model_tokens_2))
        )

        gen_2 = [r for r in results_2 if isinstance(r, GenerationResponse)]
        tool_2 = [r for r in results_2 if isinstance(r, ToolCallResponse)]
        thinking_2 = [r for r in gen_2 if r.is_thinking]
        non_thinking_2 = [r for r in gen_2 if not r.is_thinking]

        assert len(tool_2) == 0  # No more tool calls
        assert len(thinking_2) >= 1
        assert "Cloudy" in "".join(r.text for r in thinking_2)
        assert len(non_thinking_2) >= 1
        final_text = "".join(r.text for r in non_thinking_2)
        assert "7°C" in final_text
        assert "13°C" in final_text

    def test_multi_tool_full_flow(self):
        """Flow with two tools: user → think → 2 tool calls → 2 results → think → answer."""
        # ── Initial prompt ──
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "You help with weather and time."},
            {"role": "user", "content": "Weather in NYC and time in EST?"},
        ]
        prompt_1 = encode_messages(
            messages, tools=_WEATHER_TOOLS, thinking_mode="thinking"
        )
        assert prompt_1.endswith(THINKING_START)

        # ── Model thinks, calls both tools ──
        model_tokens_1 = [
            THINKING_START,
            "Two requests: weather and time. I'll call both.",
            THINKING_END,
            "\n\n",
            TOOL_CALLS_START,
            "\n",
            f'<{DSML_TOKEN}invoke name="get_weather">\n',
            f'<{DSML_TOKEN}parameter name="city" string="true">NYC</{DSML_TOKEN}parameter>\n',
            f"</{DSML_TOKEN}invoke>\n",
            f'<{DSML_TOKEN}invoke name="get_time">\n',
            f'<{DSML_TOKEN}parameter name="timezone" string="true">EST</{DSML_TOKEN}parameter>\n',
            f"</{DSML_TOKEN}invoke>\n",
            TOOL_CALLS_END,
        ]
        results_1 = list(parse_deepseek_v32(_simulate_tokens(model_tokens_1)))
        tool_1 = [r for r in results_1 if isinstance(r, ToolCallResponse)]

        assert len(tool_1) == 1
        assert len(tool_1[0].tool_calls) == 2
        assert tool_1[0].tool_calls[0].name == "get_weather"
        assert tool_1[0].tool_calls[1].name == "get_time"

        # ── Add assistant + both tool results ──
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Two requests: weather and time. I'll call both.",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "NYC"}',
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "get_time",
                            "arguments": '{"timezone": "EST"}',
                        },
                    },
                ],
            }
        )
        messages.append({"role": "tool", "content": "72°F, sunny"})
        messages.append({"role": "tool", "content": "2:30 PM EST"})

        prompt_2 = encode_messages(
            messages, tools=_WEATHER_TOOLS, thinking_mode="thinking"
        )

        # Verify multi-tool result encoding
        # Count is 2: 1 in _TOOLS_SYSTEM_TEMPLATE example + 1 in conversation
        assert prompt_2.count("<function_results>") == 2
        assert prompt_2.count("</function_results>") == 2
        assert "<result>72°F, sunny</result>" in prompt_2
        assert "<result>2:30 PM EST</result>" in prompt_2
        assert prompt_2.endswith(THINKING_START)

        # ── Model thinks about results, answers ──
        model_tokens_2 = [
            THINKING_START,
            "Got both results. Weather is 72°F sunny, time is 2:30 PM.",
            THINKING_END,
            "In NYC it's currently 72°F and sunny. The time in EST is 2:30 PM.",
        ]
        results_2 = list(parse_deepseek_v32(_simulate_tokens(model_tokens_2)))

        tool_2 = [r for r in results_2 if isinstance(r, ToolCallResponse)]
        gen_2 = [r for r in results_2 if isinstance(r, GenerationResponse)]
        non_thinking_2 = [r for r in gen_2 if not r.is_thinking]

        assert len(tool_2) == 0
        final_text = "".join(r.text for r in non_thinking_2)
        assert "72°F" in final_text
        assert "2:30 PM" in final_text

    def test_two_user_turns_reasoning_stripped(self):
        """Turn 2: old reasoning_content is stripped from history.

        Per the vLLM spec, clear_reasoning_content is called between user turns
        to save bandwidth. Our _drop_old_thinking handles this.
        """
        # Full turn 1 conversation (already completed)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Weather in Hangzhou?"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "I need to call get_weather for Hangzhou.",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Hangzhou"}',
                        },
                    }
                ],
            },
            {"role": "tool", "content": "Cloudy 7~13°C"},
            {
                "role": "assistant",
                "content": "The weather in Hangzhou is cloudy, 7-13°C.",
                "reasoning_content": "The tool returned cloudy weather. I'll summarize.",
            },
            # Turn 2: user asks again
            {"role": "user", "content": "What about Beijing?"},
        ]

        prompt = encode_messages(
            messages, tools=_WEATHER_TOOLS, thinking_mode="thinking"
        )

        # Old reasoning_content from turn 1 assistants should be STRIPPED
        # (they're before the last user message at index 5)
        assert "I need to call get_weather" not in prompt
        assert "tool returned cloudy" not in prompt

        # But the assistant's content and tool calls should still be there
        assert "cloudy, 7-13°C" in prompt
        assert TOOL_CALLS_START in prompt

        # Prompt ends with <think> for the new turn
        assert prompt.endswith(THINKING_START)

        # ── Turn 2: Model thinks, calls tool for Beijing ──
        model_tokens = [
            THINKING_START,
            "Now the user wants Beijing weather.",
            THINKING_END,
            "\n\n",
            TOOL_CALLS_START,
            "\n",
            f'<{DSML_TOKEN}invoke name="get_weather">\n',
            f'<{DSML_TOKEN}parameter name="city" string="true">Beijing</{DSML_TOKEN}parameter>\n',
            f"</{DSML_TOKEN}invoke>\n",
            TOOL_CALLS_END,
        ]
        results = list(parse_deepseek_v32(_simulate_tokens(model_tokens)))
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]

        assert len(tool_results) == 1
        assert tool_results[0].tool_calls[0].name == "get_weather"
        args = json.loads(tool_results[0].tool_calls[0].arguments)  # pyright: ignore[reportAny]
        assert args == {"city": "Beijing"}

    def test_chained_tool_calls_loop(self):
        """Model calls tool, gets result, calls another tool, gets result, answers.

        This simulates the inner while loop from the vLLM spec where the model
        may need multiple sub-turns of tool calling before it has enough info.
        """
        # ── Sub-turn 1: user asks, model calls get_time ──
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "What's the weather in Hangzhou tomorrow?"},
        ]

        prompt_1 = encode_messages(
            messages, tools=_WEATHER_TOOLS, thinking_mode="thinking"
        )
        assert prompt_1.endswith(THINKING_START)

        # Model first calls get_time to figure out the date
        model_tokens_1 = [
            THINKING_START,
            "I need the current date first to calculate tomorrow.",
            THINKING_END,
            "\n\n",
            TOOL_CALLS_START,
            "\n",
            f'<{DSML_TOKEN}invoke name="get_time">\n',
            f'<{DSML_TOKEN}parameter name="timezone" string="true">Asia/Shanghai</{DSML_TOKEN}parameter>\n',
            f"</{DSML_TOKEN}invoke>\n",
            TOOL_CALLS_END,
        ]
        results_1 = list(parse_deepseek_v32(_simulate_tokens(model_tokens_1)))
        tool_1 = [r for r in results_1 if isinstance(r, ToolCallResponse)]
        assert len(tool_1) == 1
        assert tool_1[0].tool_calls[0].name == "get_time"

        # ── Sub-turn 2: add tool result, model calls get_weather ──
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "I need the current date first to calculate tomorrow.",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_time",
                            "arguments": '{"timezone": "Asia/Shanghai"}',
                        },
                    }
                ],
            }
        )
        messages.append({"role": "tool", "content": "2025-12-01 14:30 CST"})

        prompt_2 = encode_messages(
            messages, tools=_WEATHER_TOOLS, thinking_mode="thinking"
        )
        assert "<result>2025-12-01 14:30 CST</result>" in prompt_2
        assert prompt_2.endswith(THINKING_START)

        # Model now knows the date, calls get_weather
        model_tokens_2 = [
            THINKING_START,
            "Today is 2025-12-01, so tomorrow is 2025-12-02.",
            " Now I can check weather for Hangzhou.",
            THINKING_END,
            "\n\n",
            TOOL_CALLS_START,
            "\n",
            f'<{DSML_TOKEN}invoke name="get_weather">\n',
            f'<{DSML_TOKEN}parameter name="city" string="true">Hangzhou</{DSML_TOKEN}parameter>\n',
            f"</{DSML_TOKEN}invoke>\n",
            TOOL_CALLS_END,
        ]
        results_2 = list(parse_deepseek_v32(_simulate_tokens(model_tokens_2)))
        tool_2 = [r for r in results_2 if isinstance(r, ToolCallResponse)]
        assert len(tool_2) == 1
        assert tool_2[0].tool_calls[0].name == "get_weather"

        # ── Sub-turn 3: add weather result, model answers ──
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Today is 2025-12-01, so tomorrow is 2025-12-02. Now I can check weather for Hangzhou.",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Hangzhou"}',
                        },
                    }
                ],
            }
        )
        messages.append({"role": "tool", "content": "Sunny, 5~12°C"})

        prompt_3 = encode_messages(
            messages, tools=_WEATHER_TOOLS, thinking_mode="thinking"
        )
        # Should have both function_results blocks (one per tool round)
        # Count is 3: 1 in _TOOLS_SYSTEM_TEMPLATE example + 2 in conversation
        assert prompt_3.count("<function_results>") == 3
        assert prompt_3.count("</function_results>") == 3
        assert "<result>2025-12-01 14:30 CST</result>" in prompt_3
        assert "<result>Sunny, 5~12°C</result>" in prompt_3
        assert prompt_3.endswith(THINKING_START)

        # Model finally answers
        model_tokens_3 = [
            THINKING_START,
            "I have the weather for tomorrow in Hangzhou.",
            THINKING_END,
            "Tomorrow in Hangzhou will be sunny with temperatures between 5°C and 12°C.",
        ]
        results_3 = list(parse_deepseek_v32(_simulate_tokens(model_tokens_3)))

        tool_3 = [r for r in results_3 if isinstance(r, ToolCallResponse)]
        gen_3 = [r for r in results_3 if isinstance(r, GenerationResponse)]
        non_thinking_3 = [r for r in gen_3 if not r.is_thinking]

        assert len(tool_3) == 0  # No more tool calls — loop ends
        final_text = "".join(r.text for r in non_thinking_3)
        assert "sunny" in final_text.lower()
        assert "5°C" in final_text
        assert "12°C" in final_text


class TestMultiTurnThinkingPrompt:
    def test_no_orphan_think_end_in_multiturn(self):
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": "Hi!"},
            {"role": "assistant", "content": "Hello! How can I help you today?"},
            {"role": "user", "content": "Tell me about Paris."},
        ]
        prompt = encode_messages(messages, thinking_mode="thinking")
        assistant_token = "<\uff5cAssistant\uff5c>"
        parts = prompt.split(assistant_token)
        for part in parts[1:]:
            assert not part.startswith(THINKING_END), (
                f"Orphan </think> without <think> after <Assistant>: ...{assistant_token}{part[:50]}"
            )


class TestE2EStrayThinkDelimiterLeak:
    """Regression: DSv4 sometimes re-enters a reflective/self-correction
    burst mid-answer in plain prose (e.g. "Wait, this has a bug, let me
    reconsider") WITHOUT emitting a fresh <think> to open a new thinking
    block, then closes that burst with a bare </think>. Confirmed live
    2026-07-25 via hard_eval.py against the exo cluster (tasks
    code_lru_cache / code_segment_tree): the bare </think> leaked verbatim
    into the `content` field because parse_thinking_models was a strict
    two-state toggle only listening for <think> once is_thinking=False.
    Root-caused independent of MTP/DSpark (A/B with speculative decoding
    fully disabled reproduced the identical leak on other tasks — this is
    a stream-parser gap, not a decode-corruption bug).
    """

    def test_bare_close_delimiter_without_reopen_is_swallowed(self):
        """The exact live failure pattern: close, answer, reflect in prose,
        bare </think>, final answer. The stray </think> must never reach
        content or reasoning_content."""
        model_tokens = [
            THINKING_START,
            "Let me work through this.",
            THINKING_END,
            "```python\nclass Foo: pass\n```\n\n",
            "Wait, this has a bug. Let me reconsider and fix it.",
            THINKING_END,
            "```python\nclass Foo:\n    def __init__(self): pass\n```",
        ]
        results = list(_parse_deepseek_with_thinking(_simulate_tokens(model_tokens)))
        gen_results = [r for r in results if isinstance(r, GenerationResponse)]

        content = "".join(r.text for r in gen_results if not r.is_thinking)
        reasoning = "".join(r.text for r in gen_results if r.is_thinking)

        assert THINKING_END not in content, (
            f"bare </think> leaked into content: {content!r}"
        )
        assert THINKING_START not in content
        assert THINKING_END not in reasoning
        assert THINKING_START not in reasoning
        # The real code (both versions) must still be present in content —
        # we swallow the delimiter, not the surrounding text.
        assert "class Foo:" in content
        assert "def __init__" in content

    def test_bare_close_delimiter_split_across_chunks_is_swallowed(self):
        """Same failure, but the stray </think> arrives split across two
        streaming chunks (</thi + nk>) — must not leak either half."""
        model_tokens = [
            THINKING_START,
            "Thinking.",
            THINKING_END,
            "First attempt.\n\n",
            "Actually wait, reconsidering.",
            "</thi",
            "nk>",
            "Final answer.",
        ]
        results = list(_parse_deepseek_with_thinking(_simulate_tokens(model_tokens)))
        gen_results = [r for r in results if isinstance(r, GenerationResponse)]
        content = "".join(r.text for r in gen_results if not r.is_thinking)

        assert "</think>" not in content
        assert "<think>" not in content
        assert "Final answer." in content

    def test_bare_open_delimiter_while_already_thinking_is_swallowed(self):
        """Symmetric case: a stray <think> arriving while already
        is_thinking=True must also be swallowed, not leaked into
        reasoning_content."""
        model_tokens = [
            THINKING_START,
            "First thought. ",
            THINKING_START,  # stray — already thinking
            "More thought.",
            THINKING_END,
            "Answer.",
        ]
        results = list(_parse_deepseek_with_thinking(_simulate_tokens(model_tokens)))
        gen_results = [r for r in results if isinstance(r, GenerationResponse)]
        reasoning = "".join(r.text for r in gen_results if r.is_thinking)
        content = "".join(r.text for r in gen_results if not r.is_thinking)

        assert THINKING_START not in reasoning
        assert "First thought." in reasoning
        assert "More thought." in reasoning
        assert content == "Answer."

    def test_normal_single_think_block_unaffected(self):
        """Sanity: the common, well-formed case (one think block, no
        stray delimiters) must be completely unchanged by this fix."""
        model_tokens = [
            THINKING_START,
            "Reasoning here.",
            THINKING_END,
            "The final answer is 42.",
        ]
        results = list(_parse_deepseek_with_thinking(_simulate_tokens(model_tokens)))
        gen_results = [r for r in results if isinstance(r, GenerationResponse)]
        reasoning = "".join(r.text for r in gen_results if r.is_thinking)
        content = "".join(r.text for r in gen_results if not r.is_thinking)

        assert reasoning == "Reasoning here."
        assert content == "The final answer is 42."


class TestApplyChatTemplateWithToolCalls:
    def test_dsml_encoding_with_tool_calls_in_history(self):
        from exo.shared.types.text_generation import (
            InputMessage,
            InputMessageContent,
            TextGenerationTaskParams,
        )
        from exo.worker.engines.mlx.utils_mlx import apply_chat_template

        chat_template_messages: list[dict[str, Any]] = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Tokyo"}',
                        },
                    }
                ],
            },
            {"role": "tool", "content": "Sunny, 25°C"},
            {"role": "user", "content": "Thanks!"},
        ]

        from unittest.mock import MagicMock

        tokenizer = MagicMock()
        tokenizer.has_thinking = True
        tokenizer.think_start = "<think>"
        tokenizer.think_end = "</think>"

        params = TextGenerationTaskParams(
            model=ModelId("mlx-community/DeepSeek-V3.2-8bit"),
            input=[InputMessage(role="user", content=InputMessageContent("Thanks!"))],
            instructions=InputMessageContent("You are a helpful assistant."),
            enable_thinking=True,
            chat_template_messages=chat_template_messages,
            tools=_WEATHER_TOOLS,
        )

        prompt = apply_chat_template(tokenizer, params)
        assert "get_weather" in prompt
        assert "Tokyo" in prompt
        assert "Sunny" in prompt


class TestE2EDeepseekV4ToolCallParsing:
    """V4 emits `<｜DSML｜tool_calls>` (outer) wrapping `<｜DSML｜invoke …>` calls
    (the V4-Flash chat template promises this exact structure). Parser must
    extract the tool name + parameters back out."""

    def test_v4_tool_call_extracted_from_clean_output(self):
        """Clean V4 DSML output should yield a ToolCallResponse with the
        invoked tool name and parameter values — not bleed through as text."""
        # Realistic token splits matching the V4 tokenizer's known behavior:
        #   `<｜DSML｜tool_calls>` -> ['<', '｜DSML｜', 'tool', '_c', 'alls', '>']
        # The model emits tokens one-by-one in this multi-token pattern.
        model_tokens = [
            "<",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
            "\n<",
            DSML_TOKEN,
            "invoke",
            ' name="read"',
            ">\n<",
            DSML_TOKEN,
            "parameter",
            ' name="filePath" string="true"',
            ">",
            "/Users/l2/PycharmProjects/exo",
            "</",
            DSML_TOKEN,
            "parameter",
            ">\n</",
            DSML_TOKEN,
            "invoke",
            ">\n</",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
        ]

        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))

        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        text_results = [r for r in results if isinstance(r, GenerationResponse)]

        assert len(tool_results) == 1, (
            f"expected one ToolCallResponse, got {len(tool_results)} tool + "
            f"{len(text_results)} text results: text="
            f"{''.join(r.text for r in text_results)!r}"
        )
        tool_calls = tool_results[0].tool_calls
        assert len(tool_calls) == 1
        assert tool_calls[0].name == "read"
        args = cast(dict[str, str], json.loads(tool_calls[0].arguments))
        assert args == {"filePath": "/Users/l2/PycharmProjects/exo"}

    def test_v4_tool_call_carries_usage_from_terminal_response(self):
        """Usage must ride out on the ToolCallResponse even though the DSML
        close marker arrives a token or two BEFORE finish_reason/usage.

        The mlx generator only builds usage on the is_done (finish_reason)
        response. For a tool call, the ``</｜DSML｜tool_calls>`` marker closes
        the block on an earlier token whose usage is None. If the parser emits
        the ToolCallResponse the instant the block closes, the token usage is
        lost (usage=None) and the client's context counter never advances on a
        tool-calling turn. The parser must hold the tool call until the terminal
        response and attach its usage.
        """
        from exo.api.types import Usage
        from exo.api.types.api import (
            CompletionTokensDetails,
            PromptTokensDetails,
        )

        usage = Usage(
            prompt_tokens=265,
            completion_tokens=12,
            total_tokens=277,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=263),
            completion_tokens_details=CompletionTokensDetails(reasoning_tokens=4),
        )

        # Block closes on the ">" token (usage=None); a SEPARATE terminal
        # response carries finish_reason + usage, mirroring exo's real SSE
        # ordering for a tool call.
        text_tokens = [
            "<",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
            "\n<",
            DSML_TOKEN,
            "invoke",
            ' name="read"',
            ">\n<",
            DSML_TOKEN,
            "parameter",
            ' name="filePath" string="true"',
            ">",
            "/tmp/x",
            "</",
            DSML_TOKEN,
            "parameter",
            ">\n</",
            DSML_TOKEN,
            "invoke",
            ">\n</",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
        ]

        def _tokens() -> Generator[GenerationResponse]:
            for i, t in enumerate(text_tokens):
                yield GenerationResponse(
                    text=t, token=i, finish_reason=None, usage=None
                )
            # Terminal response: no text, carries finish_reason + usage.
            yield GenerationResponse(
                text="",
                token=len(text_tokens),
                finish_reason="tool_calls",
                usage=usage,
            )

        results = list(parse_deepseek_v4(_tokens()))
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]

        assert len(tool_results) == 1, f"expected one tool call, got {results!r}"
        tc = tool_results[0]
        assert tc.tool_calls[0].name == "read"
        # The whole point: usage survived onto the tool call.
        assert tc.usage is not None, "ToolCallResponse.usage was dropped"
        assert tc.usage.prompt_tokens == 265

    def test_v4_tool_call_usage_when_marker_and_finish_same_response(self):
        """When the full DSML block AND finish_reason land on the SAME response,
        usage is already present and must be attached without deferral."""
        from exo.api.types import Usage
        from exo.api.types.api import (
            CompletionTokensDetails,
            PromptTokensDetails,
        )

        usage = Usage(
            prompt_tokens=99,
            completion_tokens=5,
            total_tokens=104,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=0),
            completion_tokens_details=CompletionTokensDetails(reasoning_tokens=0),
        )
        # NOTE: V4 wraps tool calls in ``<｜DSML｜tool_calls>`` — NOT the V3.2
        # ``function_calls`` markers (TOOL_CALLS_START/END). Build the V4
        # wrapper explicitly here.
        v4_start = f"<{DSML_TOKEN}tool_calls>"
        v4_end = f"</{DSML_TOKEN}tool_calls>"
        block = (
            f"{v4_start}"
            f'<{DSML_TOKEN}invoke name="read">'
            f'<{DSML_TOKEN}parameter name="filePath" string="true">/x</{DSML_TOKEN}parameter>'
            f"</{DSML_TOKEN}invoke>"
            f"{v4_end}"
        )

        def _one() -> Generator[GenerationResponse]:
            yield GenerationResponse(
                text=block, token=0, finish_reason="tool_calls", usage=usage
            )

        results = list(parse_deepseek_v4(_one()))
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        assert len(tool_results) == 1
        assert tool_results[0].usage is not None
        assert tool_results[0].usage.prompt_tokens == 99

    def test_v4_malformed_block_does_not_leak_dsml_tokens(self):
        """A malformed tool-call block (wrapper opened, but the body is not a
        valid invoke) must not leak raw ``<｜DSML｜...>`` control tokens into
        displayed content.

        Reproduces an observed generation hiccup: the model opens a
        ``tool_calls`` wrapper and then, instead of an ``invoke`` block,
        regurgitates a prior tool RESULT. ``parse_dsml_output`` returns None,
        and the stream parser falls back to yielding the residue as text — that
        residue must have the DSML special tokens stripped.
        """
        # Wrapper opens, body is a parroted git-diff result (no invoke), closes.
        model_tokens = [
            "<",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
            "\n<",
            DSML_TOKEN,
            "_cli.py | 6 ++++++",
            ' 6 files changed", "exit_code": 0, "error": null}',
            "</",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
        ]

        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))

        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        full_text = "".join(r.text for r in text_results)

        # No spurious tool call should be emitted from the malformed block.
        assert len(tool_results) == 0
        # The DSML special token must never survive into displayed text.
        assert DSML_TOKEN not in full_text
        assert "<\uff5cDSML" not in full_text
        # But the human-readable residue is preserved (not silently dropped).
        assert "6 files changed" in full_text

    def test_v4_tool_call_after_thinking_block(self):
        """V4 reasoning models start in `<think>` and emit DSML tool calls
        after `</think>`. The thinking parser must hand a complete tool-call
        block off to `parse_deepseek_v4` without dropping markers."""
        # `</think>` token-splits into ['</think>'] in V4's tokenizer, so the
        # thinking parser sees it as a single token. Emit thinking, then the
        # DSML tool call.
        model_tokens = [
            "<think>",
            "The user wants me to explore the codebase.",
            "</think>",
            "<",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
            "\n<",
            DSML_TOKEN,
            "invoke",
            ' name="read"',
            ">\n<",
            DSML_TOKEN,
            "parameter",
            ' name="filePath" string="true"',
            ">",
            "/Users/l2/PycharmProjects/exo",
            "</",
            DSML_TOKEN,
            "parameter",
            ">\n</",
            DSML_TOKEN,
            "invoke",
            ">\n</",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
        ]

        results = list(
            parse_deepseek_v4(
                parse_thinking_models(
                    _simulate_tokens(model_tokens),
                    think_start="<think>",
                    think_end="</think>",
                    starts_in_thinking=True,
                )
            )
        )

        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        non_thinking_text = "".join(r.text for r in text_results if not r.is_thinking)

        assert len(tool_results) == 1, (
            f"expected ToolCallResponse, got {len(tool_results)} tool + "
            f"non-thinking text {non_thinking_text!r}"
        )
        tool_calls = tool_results[0].tool_calls
        assert len(tool_calls) == 1
        assert tool_calls[0].name == "read"
        args = cast(dict[str, str], json.loads(tool_calls[0].arguments))
        assert args == {"filePath": "/Users/l2/PycharmProjects/exo"}


# Token-ID-based real-vs-quoted DSML detection.
#
# A REAL tool call emits the ``｜DSML｜`` sentinel as a dedicated special vocab
# token. When the model QUOTES the marker in reasoning/content prose (e.g.
# explaining ``<｜DSML｜tool_calls>`` in an answer), the same characters are
# produced as ordinary BPE text tokens. The parser must distinguish the two by
# the special-token *id*, not the decoded string — otherwise a quoted marker
# triggers a false tool-call parse that strips the markers and leaks the rest of
# the turn into ``content`` (observed 2026-06-15: a turn whose reasoning
# discussed the DSML syntax had its tail fused onto the answer).
_DSML_SPECIAL_ID = 999999  # stand-in for the ｜DSML｜ special vocab id


def _simulate_tokens_with_special(
    texts: list[str],
    special_text: str,
    special_id: int,
    finish_on_last: bool = True,
    separate_terminal_chunk: bool = True,
    interleave_none: bool = True,
) -> Generator[GenerationResponse | None]:
    """Like ``_simulate_tokens`` but assigns ``special_id`` to any chunk whose
    text equals ``special_text`` (mirroring a real special vocab token), and a
    plain sequential id to everything else (ordinary BPE text). Like
    ``_simulate_tokens``, finish_reason arrives by default on a separate
    empty-text terminal chunk and a bare ``None`` follows every chunk — the
    real production stream shape (see ``_simulate_tokens``)."""
    for i, text in enumerate(texts):
        is_last = i == len(texts) - 1
        attach_finish = is_last and finish_on_last and not separate_terminal_chunk
        yield GenerationResponse(
            text=text,
            token=special_id if text == special_text else i,
            finish_reason="stop" if attach_finish else None,
            usage=None,
        )
        if interleave_none:
            yield None
    if finish_on_last and separate_terminal_chunk:
        yield GenerationResponse(
            text="",
            token=len(texts),
            finish_reason="stop",
            usage=None,
        )


class TestE2EDeepseekV4QuotedMarkerDetection:
    """The model quoting DSML markers in prose must not be parsed as a tool
    call (token-id-based real-vs-quoted detection)."""

    def test_quoted_marker_in_prose_does_not_trigger_tool_call(self):
        """Reproduces the 2026-06-15 leak: the model's answer DISCUSSES the
        DSML tool-call syntax, emitting the literal ``<｜DSML｜tool_calls>`` /
        ``</｜DSML｜tool_calls>`` text as ordinary tokens. With the special-token
        id supplied, the parser must treat this as plain content — no tool call,
        no marker stripping, full prose preserved verbatim."""
        prose_tokens = [
            "The parser opens a `<",
            DSML_TOKEN,
            "tool_calls>` wrapper but parrots a prior result instead of a valid `<",
            DSML_TOKEN,
            "invoke>` body, so we strip it. </",
            DSML_TOKEN,
            "tool_calls>` That is the whole bug.",
        ]

        # All chunks get plain sequential ids — the ｜DSML｜ never arrives as the
        # special token, so it's quoted prose, not a real call.
        def _tokens() -> Generator[GenerationResponse]:
            for i, t in enumerate(prose_tokens):
                yield GenerationResponse(
                    text=t,
                    token=i,  # never _DSML_SPECIAL_ID -> quoted
                    finish_reason="stop" if i == len(prose_tokens) - 1 else None,
                    usage=None,
                )

        results = list(parse_deepseek_v4(_tokens(), frozenset({_DSML_SPECIAL_ID})))
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        full_text = "".join(r.text for r in text_results)

        # No false tool call.
        assert len(tool_results) == 0, f"quoted marker wrongly parsed: {results!r}"
        # The prose is preserved verbatim — including the quoted marker text,
        # which is the model's own readable output, NOT a leaked control token.
        assert "That is the whole bug." in full_text
        assert "wrapper but parrots a prior result" in full_text
        assert full_text.count("tool_calls>") >= 1

    def test_real_tool_call_with_special_token_still_parses(self):
        """The genuine path: when the ｜DSML｜ sentinel arrives as its special
        vocab token, the block parses to a ToolCallResponse as before."""
        model_tokens = [
            "<",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
            "\n<",
            DSML_TOKEN,
            "invoke",
            ' name="read"',
            ">\n<",
            DSML_TOKEN,
            "parameter",
            ' name="filePath" string="true"',
            ">",
            "/tmp/x",
            "</",
            DSML_TOKEN,
            "parameter",
            ">\n</",
            DSML_TOKEN,
            "invoke",
            ">\n</",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
        ]

        results = list(
            parse_deepseek_v4(
                _simulate_tokens_with_special(
                    model_tokens, DSML_TOKEN, _DSML_SPECIAL_ID
                ),
                frozenset({_DSML_SPECIAL_ID}),
            )
        )
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        assert len(tool_results) == 1, f"real tool call not parsed: {results!r}"
        assert tool_results[0].tool_calls[0].name == "read"
        args = cast(dict[str, str], json.loads(tool_results[0].tool_calls[0].arguments))
        assert args == {"filePath": "/tmp/x"}

    def test_legacy_fallback_without_ids_unchanged(self):
        """With no special-token ids supplied (e.g. a tokenizer that can't
        resolve them), the parser falls back to the legacy text-only behavior —
        a clean DSML block still parses to a tool call."""
        model_tokens = [
            "<",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
            "\n<",
            DSML_TOKEN,
            "invoke",
            ' name="read"',
            ">\n<",
            DSML_TOKEN,
            "parameter",
            ' name="filePath" string="true"',
            ">",
            "/tmp/x",
            "</",
            DSML_TOKEN,
            "parameter",
            ">\n</",
            DSML_TOKEN,
            "invoke",
            ">\n</",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
        ]
        # No ids -> legacy text-only path (today's behavior).
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        assert len(tool_results) == 1
        assert tool_results[0].tool_calls[0].name == "read"


class TestE2EDeepseekV4GarbledInvokeFailsCleanly:
    """A CONFIRMED-real tool-call block (DSML sentinel seen as its special
    token) whose invoke body is garbled must fail the turn cleanly with
    finish_reason='error' — never leak the stripped innards as content.

    Reproduces the 2026-06-15 production symptom: DSv4 occasionally emits
    ``feather_rpc_<tool>>`` in place of ``<｜DSML｜invoke name="<tool>">`` (a rare
    stochastic hiccup at the model's recommended temperature=1.0). The wrapper
    and parameters are well-formed, so token-id detection correctly recognizes
    a real tool-call block, but ``parse_dsml_output`` can't match the garbled
    invoke tag. The old behavior stripped the markers and dumped the residue as
    a garbled user-visible message; the fix fails cleanly so hermes retries."""

    def test_garbled_invoke_in_confirmed_block_emits_error_not_content(self):
        # The exact production shape: correct wrapper (special token), garbled
        # invoke open tag as ordinary text, valid parameters, correct closers.
        model_tokens = [
            "<",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
            "\n ",
            # GARBLED invoke open tag (model emitted this instead of
            # <｜DSML｜invoke name="session_search">):
            "feather_rpc_session_search>",
            "\n",
            DSML_TOKEN,
            'parameter name="session_id" string="true">',
            "20260615_123445_c2b91c",
            "</",
            DSML_TOKEN,
            "parameter>",
            "\n",
            DSML_TOKEN,
            'parameter name="window" string="false">',
            "20",
            "</",
            DSML_TOKEN,
            "parameter>",
            "\n</",
            DSML_TOKEN,
            "invoke>",
            "\n</",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
        ]
        results = list(
            parse_deepseek_v4(
                _simulate_tokens_with_special(
                    model_tokens, DSML_TOKEN, _DSML_SPECIAL_ID
                ),
                frozenset({_DSML_SPECIAL_ID}),
            )
        )
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        text_results = [r for r in results if isinstance(r, GenerationResponse)]

        # No tool call parsed from the garbled block.
        assert len(tool_results) == 0, f"garbled block wrongly parsed: {results!r}"
        # A clean error response was emitted (-> ErrorChunk -> 500 -> hermes retry).
        error_responses = [r for r in text_results if r.finish_reason == "error"]
        assert len(error_responses) >= 1, f"expected an error response, got {results!r}"
        # CRITICAL: the garbled tool-call innards must NEVER reach the user as
        # content. No DSML sentinel, no 'feather_rpc', no parameter values leak.
        non_error_text = "".join(
            r.text for r in text_results if r.finish_reason != "error"
        )
        assert DSML_TOKEN not in non_error_text
        assert "feather_rpc" not in non_error_text
        assert "session_id" not in non_error_text
        assert "20260615_123445_c2b91c" not in non_error_text

    def test_garbled_invoke_in_legacy_mode_still_strips(self):
        """Without resolved special-token ids (legacy fallback), the same
        garbled block keeps the original safe strip-to-content behavior — we
        can't confirm it's a real call, so we don't fail the turn; we just
        ensure no raw DSML tokens leak."""
        model_tokens = [
            "<",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
            "\n ",
            "feather_rpc_session_search>",
            "\n",
            DSML_TOKEN,
            'parameter name="session_id" string="true">',
            "20260615_123445_c2b91c",
            "</",
            DSML_TOKEN,
            "parameter>",
            "\n</",
            DSML_TOKEN,
            "invoke>",
            "\n</",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
        ]
        # No ids -> legacy path -> strip, do NOT emit error.
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        assert len(tool_results) == 0
        assert all(r.finish_reason != "error" for r in text_results)
        full_text = "".join(r.text for r in text_results)
        # Raw DSML sentinel must still never leak in legacy mode either.
        assert DSML_TOKEN not in full_text


class TestE2EDeepseekV4UnterminatedToolCallFailsCleanly:
    """A CONFIRMED-real tool-call block whose stream ENDS before the closing
    tags (unterminated invoke) must fail cleanly with finish_reason='error',
    never leak the bare command (+ trailing param value) as content.

    Reproduces the 2026-06-15 production leak (recurring, several times across
    sessions): after a failure-spiral / hung prior tool call, DSv4 begins a real
    terminal tool call — ``<command>`` then a ``<timeout>`` value — and STOPS
    (finish_reason=stop) before writing </parameter></invoke></tool_calls>. The
    old unterminated-block path stripped the markers and yielded the residue as
    content, surfacing e.g. ``pwd && ... head -10\\n10`` to the user (the bare
    command plus the stripped timeout value '10') AND dropping the call. The fix
    routes confirmed-real unterminated blocks through the same clean-fail+retry
    path as malformed complete blocks."""

    def test_unterminated_confirmed_block_emits_error_not_content(self):
        # Confirmed-real wrapper + invoke + command param + timeout value, then
        # the stream ENDS (no closing tags). finish_reason=stop on last chunk.
        model_tokens = [
            "<",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
            "\n<",
            DSML_TOKEN,
            'invoke name="terminal">',
            "\n<",
            DSML_TOKEN,
            'parameter name="command" string="true">',
            'pwd && echo "---" && ps aux | grep -i "exo" | grep -v grep | head -10',
            "</",
            DSML_TOKEN,
            "parameter>",
            "\n<",
            DSML_TOKEN,
            'parameter name="timeout" string="false">',
            "10",
            # stream ends — no </parameter></invoke></tool_calls>
        ]
        results = list(
            parse_deepseek_v4(
                _simulate_tokens_with_special(
                    model_tokens, DSML_TOKEN, _DSML_SPECIAL_ID
                ),
                frozenset({_DSML_SPECIAL_ID}),
            )
        )
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        text_results = [r for r in results if isinstance(r, GenerationResponse)]

        assert len(tool_results) == 0, f"unterminated block wrongly parsed: {results!r}"
        error_responses = [r for r in text_results if r.finish_reason == "error"]
        assert len(error_responses) >= 1, f"expected an error response, got {results!r}"
        # CRITICAL: the bare command + stripped timeout value must NEVER leak.
        non_error_text = "".join(
            r.text for r in text_results if r.finish_reason != "error"
        )
        assert DSML_TOKEN not in non_error_text
        assert "pwd &&" not in non_error_text
        assert "ps aux" not in non_error_text

    def test_unterminated_in_legacy_mode_still_strips(self):
        """Without resolved special-token ids (legacy fallback), an unterminated
        block keeps the original safe strip-to-content behavior — no error, and
        no raw DSML sentinel leak."""
        model_tokens = [
            "<",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
            "\n<",
            DSML_TOKEN,
            'invoke name="terminal">',
            "\n<",
            DSML_TOKEN,
            'parameter name="command" string="true">',
            "git log -20",
            "</",
            DSML_TOKEN,
            "parameter>",
            "\n<",
            DSML_TOKEN,
            'parameter name="timeout" string="false">',
            "10",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        assert len(tool_results) == 0
        assert all(r.finish_reason != "error" for r in text_results)
        full_text = "".join(r.text for r in text_results)
        assert DSML_TOKEN not in full_text


class TestE2EDeepseekV4OrphanCloseTagsStripped:
    """Stray DSML CLOSING tags with no matching open block must not leak the
    ｜DSML｜ sentinel into displayed (reasoning/content) text.

    Observed live 2026-06-15: after a vision-summary turn, DSv4 fell into a
    repetition loop inside its <think> block and emitted orphan close tags
    (</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>) to bail out. With no
    opening <｜DSML｜tool_calls> wrapper, the stream parser never routes them
    through tool-call handling, so they passed through verbatim and the raw
    ｜DSML｜ sentinel rendered in the reasoning display. The
    _strip_orphan_dsml_from_content final stage strips them, enforcing the
    invariant that ｜DSML｜ never survives into displayed text — without affecting
    tool-call detection (no open wrapper here) or legitimate prose."""

    def test_orphan_close_tags_no_sentinel_leak(self):
        # Reasoning text then orphan close tags (no opening wrapper), as DSv4
        # emits to escape a repetition loop. Token-id mode (confirmed-real).
        model_tokens = [
            "Some reasoning about the dashboard. ",
            "</",
            DSML_TOKEN,
            "parameter>",
            "\n</",
            DSML_TOKEN,
            "invoke>",
            "\n</",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
        ]
        results = list(
            parse_deepseek_v4(
                _simulate_tokens_with_special(
                    model_tokens, DSML_TOKEN, _DSML_SPECIAL_ID
                ),
                frozenset({_DSML_SPECIAL_ID}),
            )
        )
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        full_text = "".join(r.text for r in text_results)

        # No spurious tool call from orphan close tags.
        assert len(tool_results) == 0
        # CRITICAL: the ｜DSML｜ sentinel must never survive into displayed text.
        assert DSML_TOKEN not in full_text
        # The legitimate reasoning prose is preserved.
        assert "Some reasoning about the dashboard." in full_text

    def test_orphan_close_tags_legacy_mode_also_stripped(self):
        """Even without resolved special-token ids, orphan close tags must not
        leak the sentinel (strip is unconditional in the final stage)."""
        model_tokens = [
            "Recovered text. ",
            "</",
            DSML_TOKEN,
            "parameter>",
            "\n</",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        full_text = "".join(r.text for r in text_results)
        assert DSML_TOKEN not in full_text
        assert "Recovered text." in full_text


class TestE2EDeepseekV4SentinellessToolCallFailsCleanly:
    """A tool call emitted in the WRONG dialect — correct invoke/parameter
    structure but with the ｜DSML｜ sentinel dropped from every tag — must be
    RECOVERED into a real tool call when parseable, and clean-failed (never
    leaked as raw tags) when not.

    Observed live 2026-06-15 / 2026-06-29: after a clean think block, DSv4
    emitted a memory()/read_file() call as bare <tool_called>/<invoke
    name="…">/<parameter name="…" string="true">…</parameter> tags with NO
    ｜DSML｜ prefix. The DSML parser gates on the special-token sentinel, so it
    correctly did not recognize these. Originally we clean-failed the turn;
    now ``_recover_or_fail_sentinelless_tool_call`` parses the bare block into a
    real ToolCallResponse so the tool actually RUNS (no wasted retry), falling
    back to clean-fail only when the block can't be parsed. Either way the raw
    tags never leak into content."""

    def test_sentinelless_tool_call_is_recovered_not_leaked(self):
        # Bare tool-call tags (no ｜DSML｜ sentinel) as content — a COMPLETE,
        # parseable invoke block. New contract: recover into a real tool call.
        model_tokens = [
            "<tool_called>\n",
            '<invoke name="memory">\n',
            '<parameter name="action" string="true">add</parameter>\n',
            '<parameter name="content" string="true">never pre-load context</parameter>\n',
            "</invoke>\n</tool_calls>",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        non_error_text = "".join(
            r.text for r in text_results if r.finish_reason != "error"
        )

        # Recovered into exactly one real tool call with the right args.
        assert len(tool_results) == 1
        call = tool_results[0].tool_calls[0]
        assert call.name == "memory"
        import json as _json

        assert _json.loads(call.arguments) == {
            "action": "add",
            "content": "never pre-load context",
        }
        # The raw tags must NOT leak into displayed content.
        assert "<invoke name=" not in non_error_text
        assert "<parameter name=" not in non_error_text
        assert "<tool_call" not in non_error_text

    def test_sentinelless_tool_calls_wrapper_without_invoke_fails_cleanly(self):
        """The opener the model emits VARIES. Observed live 2026-06-16 (msg
        70765): DSv4 emitted a <tool_calls> wrapper directly around a
        <parameter name="path" string="true"> tag and SKIPPED the <invoke> line
        entirely (the opening tag wasn't even closed). This has NO parseable
        invoke block, so recovery returns None and we clean-fail the turn —
        never leaking the raw markup into content."""
        model_tokens = [
            "<tool_calls\n",
            '<parameter name="path" string="true">/Users/x/repo/file.py',
            '", "error": "File not found"}</parameter>',
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        error_responses = [r for r in text_results if r.finish_reason == "error"]
        non_error_text = "".join(
            r.text for r in text_results if r.finish_reason != "error"
        )
        # No parseable invoke -> no recovered call, clean-fail instead.
        assert len(tool_results) == 0
        assert len(error_responses) >= 1, f"expected error, got {results!r}"
        assert "<tool_call" not in non_error_text
        assert "<parameter name=" not in non_error_text

    def test_prose_mentioning_invoke_tag_does_not_error(self):
        """Prose that mentions an <invoke name="..."> tag WITHOUT a paired
        <parameter ... string="..."> tag is not a tool call — must pass through
        verbatim, no error (the parameter-tag requirement guards against this)."""
        model_tokens = [
            "To call a tool you write ",
            '<invoke name="foo">',
            " and then fill in the body. That's the format.",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        assert all(r.finish_reason != "error" for r in text_results)
        full_text = "".join(r.text for r in text_results)
        assert '<invoke name="foo">' in full_text

    def test_prose_mentioning_tool_calls_word_does_not_error(self):
        """Prose that mentions 'tool_calls' (e.g. discussing commits) WITHOUT a
        <parameter ... string="..."> tag must pass through verbatim. Guards the
        widened opener set against false-positiving on ordinary text."""
        model_tokens = [
            "Here's the picture from the last 20 commits, including the ",
            "tool_calls wrapper and the <tool_call> handling changes.",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        assert all(r.finish_reason != "error" for r in text_results)


class TestE2EDeepseekV4OrphanToolCallTail:
    """The TAIL of a tool call whose opener never reached the content stream.

    Reproduces the 2026-07-26 hermes hard_eval leak (code_lru_cache t1/t2/t3,
    code_dijkstra t1/t2, code_segment_tree t2): the final visible content was a
    write_file `content` argument (a whole Python file) ending in bare
    ``</parameter>\\n</invoke>`` closers — sometimes with a trailing complete
    ``<parameter name="path" string="true">…</parameter>`` block before the
    ``</invoke>`` — with the OPENING tags lost upstream. With no opener,
    ``_is_sentinelless_tool_call`` can't confirm its signature, so the raw tail
    flushed verbatim and painted as the user-visible final answer. New
    contract: clean-fail (finish_reason="error") so the turn is retried; the
    tags never leak as content.
    """

    def test_bare_orphan_tail_strips_and_delivers(self):
        """The exact code_lru_cache t1 shape: code body + bare closers.

        Contract UPDATED 2026-07-28 after the live replay of lru t3's final
        turn: a BARE closer tail (no <parameter …> block) after real content
        is the model ending an INLINE answer with tool-call closers instead
        of its fence — the content IS the answer. Clean-failing threw it away
        and every fresh-seed retry re-degenerated identically (3/3 live, 2/2
        replayed), so the turn must DELIVER the content with the closers
        stripped, not error."""
        model_tokens = [
            "        node = self._Node(key, value)\n",
            "        self.cache[key] = node\n",
            "        self._add_to_front(node)\n",
            "</parameter>\n",
            "</invoke>\n",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        error_responses = [r for r in text_results if r.finish_reason == "error"]
        full_text = "".join(r.text for r in text_results)
        assert not error_responses, f"expected delivery, got {results!r}"
        assert "self._add_to_front(node)" in full_text
        assert "</invoke>" not in full_text
        assert "</parameter>" not in full_text
        assert text_results[-1].finish_reason == "stop"

    def test_orphan_tail_with_trailing_path_parameter_block(self):
        """The code_lru_cache t3 / code_dijkstra t1 shape: body closer, then a
        complete typed path parameter block, then </invoke>."""
        model_tokens = [
            "        del self._cache[lru.key]\n",
            "</parameter>\n",
            '<parameter name="path" string="true">/tmp/x/lru_cache.py</parameter>\n',
            "</invoke>\n",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        error_responses = [r for r in text_results if r.finish_reason == "error"]
        non_error_text = "".join(
            r.text for r in text_results if r.finish_reason != "error"
        )
        assert len(error_responses) >= 1, f"expected clean-fail, got {results!r}"
        assert "</invoke>" not in non_error_text
        assert "<parameter name=" not in non_error_text

    def test_orphan_tail_with_trailing_tool_calls_wrapper_closer(self):
        """The residual leak variant caught live 2026-07-27 (code_dijkstra
        reqs 1b29f5d0 / e4028007, /tmp/orphan_chunk_debug.log on
        macstudio-m4-1): the model closes the whole block with a sentinel-less
        ``</tool_calls>`` WRAPPER closer after the final ``</invoke>``.
        buffered_text at the terminal decision was exactly
        ``'</parameter>\\n</invoke>\\n</tool_calls>'`` — the old
        ``</invoke>\\s*$`` anchor never matched (orphan_tail=False in the
        capture), so the tail flushed verbatim and painted as the final
        answer. The tail must be recognized — and (contract updated
        2026-07-28) since it is a BARE tail after real content, the content
        is delivered with the closers stripped."""
        model_tokens = [
            "    return",
            " -1",
            "\n",
            "</",
            "parameter",
            ">",
            "\n",
            "</",
            "invoke",
            ">",
            "\n",
            "</",
            "tool",
            "_calls",
            ">",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        error_responses = [r for r in text_results if r.finish_reason == "error"]
        full_text = "".join(r.text for r in text_results)
        assert not error_responses, f"expected delivery, got {results!r}"
        assert "return -1" in full_text
        assert "</invoke>" not in full_text
        assert "</parameter>" not in full_text
        assert "</tool_calls>" not in full_text

    def test_orphan_tail_with_trailing_wrapper_closer_dialect_variants(self):
        """The wrapper closer varies with the model's degenerate dialect just
        like the OPENER does (_SENTINELLESS_OPENER): singular ``</tool_call>``,
        ``</tool_called>``, and the V3.2 ``</function_calls>`` must all be
        recognized after ``</invoke>`` (and, as bare tails after real content,
        stripped from the delivered answer)."""
        for closer in ("</tool_call>", "</tool_called>", "</function_calls>"):
            model_tokens = [
                "        return x\n",
                "</parameter>\n",
                "</invoke>\n",
                closer,
            ]
            results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
            text_results = [r for r in results if isinstance(r, GenerationResponse)]
            error_responses = [r for r in text_results if r.finish_reason == "error"]
            full_text = "".join(r.text for r in text_results)
            assert not error_responses, (
                f"expected delivery for trailing {closer!r}, got {results!r}"
            )
            assert "return x" in full_text, closer
            assert "</invoke>" not in full_text, closer
            assert closer not in full_text, closer

    def test_bare_tail_after_inline_answer_closes_open_fence(self):
        """The exact live replay shape (2026-07-28, lru t3 final turn): prose,
        an OPEN ```python fence, a complete class, then bare closers instead
        of the closing fence. The delivered content must strip the closers
        AND close the fence — hard_eval's extract_python cannot recover a
        prose+unclosed-fence answer (verified: 'Here's' in the prose is a
        SyntaxError once the un-fenced prose reaches the battery)."""
        model_tokens = [
            "All tests pass. Here's the implementation:\n\n",
            "```python\n",
            "class LRUCache:\n",
            "    def get(self, key: int) -> int:\n",
            "        return -1\n",
            "</parameter>\n",
            "</invoke>\n",
            "</tool_calls>",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        error_responses = [r for r in text_results if r.finish_reason == "error"]
        full_text = "".join(r.text for r in text_results)
        assert not error_responses, f"expected delivery, got {results!r}"
        assert "class LRUCache:" in full_text
        assert "</invoke>" not in full_text
        assert full_text.count("```") == 2, full_text[-80:]
        assert full_text.rstrip().endswith("```"), full_text[-80:]

    def test_bare_tail_followed_by_models_own_closing_fence(self):
        """The residual leak variant caught live 2026-07-28 (hard_eval
        code_segment_tree t2, verify5): the model slips into bare closers at
        the end of its inline answer and THEN still closes its code fence —
        content ended '…return res\\n</parameter>\\n</invoke>\\n\\n```\\n'.
        The trailing fence pushed end-of-string past the old '</invoke>…$'
        anchor, so the tail dodged both the delivery and the clean-fail and
        flushed verbatim (no parser event logged for that turn — verified in
        the exo log). The fence is part of the tail: strip it with the
        closers and let the fence-parity fixup re-balance."""
        model_tokens = [
            "```python\n",
            "class SegTree:\n",
            "    def query(self, l: int, r: int) -> int:\n",
            "        return res\n",
            "</parameter>\n",
            "</invoke>\n",
            "\n```\n",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        error_responses = [r for r in text_results if r.finish_reason == "error"]
        full_text = "".join(r.text for r in text_results)
        assert not error_responses, f"expected delivery, got {results!r}"
        assert "class SegTree:" in full_text
        assert "</invoke>" not in full_text
        assert "</parameter>" not in full_text
        assert full_text.count("```") == 2, full_text[-80:]
        assert full_text.rstrip().endswith("```"), full_text[-80:]

    def test_bare_tail_with_wrapper_closer_and_trailing_fence(self):
        """Same shape with a wrapper closer between </invoke> and the fence."""
        model_tokens = [
            "```python\n",
            "x = 1\n",
            "</parameter>\n",
            "</invoke>\n",
            "</tool_calls>\n",
            "```",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        full_text = "".join(r.text for r in text_results)
        assert all(r.finish_reason != "error" for r in text_results)
        assert "x = 1" in full_text
        assert "</tool_calls>" not in full_text
        assert full_text.count("```") == 2, full_text

    def test_bare_tail_after_closed_fence_gets_no_spurious_fence(self):
        """When the turn's fences are already balanced, the delivery must not
        append a spurious closing fence."""
        model_tokens = [
            "```python\n",
            "def f(): return 1\n",
            "```\n\nDone.\n",
            "</parameter>\n",
            "</invoke>\n",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        error_responses = [r for r in text_results if r.finish_reason == "error"]
        full_text = "".join(r.text for r in text_results)
        assert not error_responses, f"expected delivery, got {results!r}"
        assert full_text.count("```") == 2, full_text
        assert "</invoke>" not in full_text

    def test_fence_counting_survives_token_split_fences(self):
        """A fence split across token-boundary chunks ("``" + "`python") must
        still count — the fixup decision depends on fence parity."""
        model_tokens = [
            "Answer:\n",
            "``",
            "`python\n",
            "x = 1\n",
            "</parameter>\n",
            "</invoke>\n",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        full_text = "".join(r.text for r in text_results)
        assert all(r.finish_reason != "error" for r in text_results)
        assert full_text.count("```") == 2, full_text
        assert full_text.rstrip().endswith("```"), full_text[-60:]

    def test_bare_tail_with_no_content_still_clean_fails(self):
        """Closers with NOTHING streamed before them: there is no answer to
        deliver, so the turn must still clean-fail for a retry."""
        model_tokens = [
            "</parameter>\n",
            "</invoke>\n",
            "</tool_calls>",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        error_responses = [r for r in text_results if r.finish_reason == "error"]
        non_error_text = "".join(
            r.text for r in text_results if r.finish_reason != "error"
        )
        assert len(error_responses) >= 1, f"expected clean-fail, got {results!r}"
        assert error_responses[0].tool_call_parse_failure_kind == "sentinelless"
        assert "</invoke>" not in non_error_text

    def test_trailing_wrapper_closer_alone_is_not_a_tail(self):
        """A bare ``</tool_calls>`` at end of turn WITHOUT the preceding
        ``</parameter>``…``</invoke>`` sequence is not the orphan-tail
        signature — guards the widened regex against overreach (hermes's
        client-side think-scrubber already strips lone wrapper closers)."""
        model_tokens = [
            "Here is the answer: 42.\n",
            "</tool_calls>",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        assert all(r.finish_reason != "error" for r in text_results)
        full_text = "".join(r.text for r in text_results)
        assert "Here is the answer: 42." in full_text

    def test_prose_mentioning_closers_mid_text_passes_through(self):
        """Closers NOT at the very end of the turn are prose (e.g. the model
        explaining tag syntax) — must pass through verbatim, no error."""
        model_tokens = [
            "The closing sequence looks like </parameter> then </invoke> ",
            "and that's how the dialect terminates a call.",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        assert all(r.finish_reason != "error" for r in text_results)
        full_text = "".join(r.text for r in text_results)
        assert "</parameter>" in full_text

    def test_plain_code_answer_unaffected(self):
        """A normal inline-code final answer must flush verbatim."""
        model_tokens = [
            "```python\n",
            "def f(x):\n    return x + 1\n",
            "```\n",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        assert all(r.finish_reason != "error" for r in text_results)
        assert "".join(r.text for r in text_results) == "".join(model_tokens)


# ── Test: terminal finish_reason on a SEPARATE empty chunk (real shape) ───────


class TestE2EDeepseekV4SeparateTerminalChunk:
    """The REAL production stream shape: finish_reason arrives on a separate,
    EMPTY-text terminal chunk AFTER the last content token (verified against a
    live SSE capture 2026-07-26 — the terminal chunk was
    ``"delta":{"content":""},"finish_reason":"stop"``, one chunk after the
    final content delta, which had finish_reason=null).

    ``_recover_or_fail_sentinelless_tool_call`` used to route ANY empty-text
    item through its pass-through branch — flushing the whole buffer as
    ordinary successful content and skipping the terminal decision logic
    entirely. That made BOTH the orphan-tail clean-fail AND the sentinel-less
    tool-call recovery dead code in production, while every test (built on the
    fixture's old attach-finish_reason-to-last-text-chunk shape) stayed green.
    These tests pin the real shape explicitly and would fail against the old
    loop structure.
    """

    def test_orphan_tail_detected_on_separate_terminal_chunk(self):
        """The core repro: content chunks build up a bare closing-tag tail,
        then a SEPARATE empty-text finish_reason="stop" chunk arrives. The
        decision logic must run on that terminal chunk and recognize the
        tail — under the old loop the empty terminal chunk flushed the tail
        verbatim as the user-visible final answer. (Contract updated
        2026-07-28: a BARE tail after real content is stripped and the
        content delivered, not clean-failed.)"""
        model_tokens = [
            "        node = self._Node(key, value)\n",
            "        self.cache[key] = node\n",
            "</parameter>\n",
            "</invoke>\n",
        ]
        results = list(
            parse_deepseek_v4(
                _simulate_tokens(model_tokens, separate_terminal_chunk=True)
            )
        )
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        error_responses = [r for r in text_results if r.finish_reason == "error"]
        full_text = "".join(r.text for r in text_results)
        assert not error_responses, f"expected delivery, got {results!r}"
        assert "self.cache[key] = node" in full_text
        assert "</invoke>" not in full_text
        assert "</parameter>" not in full_text
        assert text_results[-1].finish_reason == "stop"

    def test_orphan_tail_detected_with_finish_on_text_chunk(self):
        """A terminal chunk may in principle carry trailing text AND
        finish_reason together — the decision logic must include that text in
        the buffered view and still recognize the tail (delivered stripped,
        per the 2026-07-28 bare-tail contract)."""
        model_tokens = [
            "        node = self._Node(key, value)\n",
            "</parameter>\n",
            "</invoke>\n",
        ]
        results = list(
            parse_deepseek_v4(
                _simulate_tokens(model_tokens, separate_terminal_chunk=False)
            )
        )
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        error_responses = [r for r in text_results if r.finish_reason == "error"]
        full_text = "".join(r.text for r in text_results)
        assert not error_responses, f"expected delivery, got {results!r}"
        assert "node = self._Node(key, value)" in full_text
        assert "</invoke>" not in full_text

    def test_clean_multichunk_response_passes_through(self):
        """No regression: a normal multi-chunk answer with the real terminal
        shape flushes verbatim, in order, with the terminal chunk's
        finish_reason preserved."""
        model_tokens = [
            "The capital of France",
            " is Paris",
            ".",
        ]
        results = list(
            parse_deepseek_v4(
                _simulate_tokens(model_tokens, separate_terminal_chunk=True)
            )
        )
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        assert all(r.finish_reason != "error" for r in text_results)
        assert not any(isinstance(r, ToolCallResponse) for r in results)
        assert "".join(r.text for r in text_results) == "".join(model_tokens)
        assert text_results[-1].finish_reason == "stop"
        assert text_results[-1].text == ""

    def test_sentinelless_recovery_with_separate_terminal_chunk(self):
        """The PRE-EXISTING sentinel-less recovery path — a full
        <invoke>…</invoke> block split across chunks — must actually recover
        into a real ToolCallResponse when finish_reason arrives on a separate
        empty terminal chunk. This path was ALSO dead in production under the
        old loop (the empty terminal chunk flushed the raw tags as content)."""
        model_tokens = [
            "<tool_calls>\n",
            '<invoke name="memory">\n',
            '<parameter name="action" string="true">add</parameter>\n',
            '<parameter name="content" string="true">never pre-load context</parameter>\n',
            "</invoke>\n</tool_calls>",
        ]
        results = list(
            parse_deepseek_v4(
                _simulate_tokens(model_tokens, separate_terminal_chunk=True)
            )
        )
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        non_error_text = "".join(
            r.text for r in text_results if r.finish_reason != "error"
        )
        assert len(tool_results) == 1, f"expected recovered call, got {results!r}"
        call = tool_results[0].tool_calls[0]
        assert call.name == "memory"
        assert json.loads(call.arguments) == {
            "action": "add",
            "content": "never pre-load context",
        }
        assert "<invoke name=" not in non_error_text
        assert "<parameter name=" not in non_error_text

    def test_immediate_terminal_with_no_content(self):
        """Edge case: the stream is ONLY the empty terminal chunk (e.g. an
        immediate stop with no content generated). The terminal logic must not
        crash or misbehave on an empty buffer — the chunk passes through with
        its finish_reason intact."""
        results = list(parse_deepseek_v4(_simulate_tokens([])))
        gen_results = [r for r in results if isinstance(r, GenerationResponse)]
        assert len(gen_results) == 1
        assert gen_results[0].text == ""
        assert gen_results[0].finish_reason == "stop"
        assert gen_results[0].finish_reason != "error"

    def test_thinking_terminal_does_not_trigger_recovery(self):
        """A thinking-flagged terminal item must NOT trigger tool-call
        recovery — thinking content was never tool-call XML. Buffered
        (non-triggered) content flushes and the terminal item passes through
        untouched."""
        from exo.worker.engines.mlx.models.deepseek_v4.parser import (
            _recover_or_fail_sentinelless_tool_call,
        )

        def _stream() -> Generator[GenerationResponse | ToolCallResponse | None]:
            yield GenerationResponse(
                text="some prose", token=0, finish_reason=None, usage=None
            )
            yield GenerationResponse(
                text="",
                token=1,
                finish_reason="stop",
                usage=None,
                is_thinking=True,
            )

        results = list(_recover_or_fail_sentinelless_tool_call(_stream()))
        assert len(results) == 2
        assert all(isinstance(r, GenerationResponse) for r in results)
        gen_results = cast(list[GenerationResponse], results)
        assert gen_results[0].text == "some prose"
        assert gen_results[1].finish_reason == "stop"
        assert all(r.finish_reason != "error" for r in gen_results)


# ── Test: DSML structural-tag garble repair (invinvoke etc.) ──────────────────


class TestE2EDeepseekV4StructuralTagGarbleRepair:
    """Parser-side repair of known DSML structural-tag token-garbles.

    Reproduces the 2026-06-18 production bug: DSv4 emitted
    ``</｜DSML｜invinvoke>`` (token ``inv`` split into ``in`` + ``v``) instead
    of ``</｜DSML｜invoke>`` on the closing tag. The block was otherwise
    structurally complete and the tool call fully recoverable, but the
    strict ``_INVOKE_PATTERN`` regex required exactly ``invoke`` to close,
    so ``parse_dsml_output`` returned None and the whole turn failed.

    Root cause is the model emitting a known-garbled structural tag at
    temp=1.0 (NOT MTP-specific — reproduces under the plain main sampler).
    Fix is parser-side: ``_repair_dsml_tag_garbles`` recognizes the garble
    shape (closing tag whose name ends with a known structural name but
    isn't itself one) and normalizes it before the strict regex runs.
    """

    def test_invinvoke_closing_tag_repairs_and_parses(self):
        """The exact 2026-06-18 production garble: ``</｜DSML｜invinvoke>``
        must repair to ``</｜DSML｜invoke>`` and the block must parse to a
        valid tool call."""
        garbled_block = (
            f"{TOOL_CALLS_START}\n"
            f'<{DSML_TOKEN}invoke name="terminal">\n'
            f'<{DSML_TOKEN}parameter name="command" string="true">'
            f'curl -s "https://wttr.in/Paris,France?F&lang=en"'
            f"</{DSML_TOKEN}parameter>\n"
            f'<{DSML_TOKEN}parameter name="timeout" string="false">15'
            f"</{DSML_TOKEN}parameter>\n"
            f"</{DSML_TOKEN}invinvoke>\n"
            f"{TOOL_CALLS_END}"
        )
        parsed = parse_dsml_output(garbled_block)
        assert parsed is not None, "invinvoke garble should repair and parse"
        assert len(parsed) == 1
        assert parsed[0].name == "terminal"
        args = json.loads(parsed[0].arguments)  # pyright: ignore[reportAny]
        assert args["command"] == 'curl -s "https://wttr.in/Paris,France?F&lang=en"'
        assert args["timeout"] == 15

    def test_well_formed_block_is_not_modified(self):
        """A correct block must pass through ``_repair_dsml_tag_garbles``
        unchanged (no over-repair)."""
        from exo.worker.engines.mlx.models.deepseek_v3.dsml_encoding import (
            _repair_dsml_tag_garbles,
        )

        correct = (
            f"{TOOL_CALLS_START}\n"
            f'<{DSML_TOKEN}invoke name="x">\n'
            f'<{DSML_TOKEN}parameter name="p" string="true">v</{DSML_TOKEN}parameter>\n'
            f"</{DSML_TOKEN}invoke>\n"
            f"{TOOL_CALLS_END}"
        )
        assert _repair_dsml_tag_garbles(correct) == correct

    def test_garbled_closing_parameter_tag_repairs(self):
        """A doubled ``</｜DSML｜parameter>`` like ``</｜DSML｜parameterparameter>``
        (ends with ``parameter``) must repair and parse."""
        garbled = (
            f"{TOOL_CALLS_START}\n"
            f'<{DSML_TOKEN}invoke name="f">\n'
            f'<{DSML_TOKEN}parameter name="x" string="true">42</{DSML_TOKEN}parameterparameter>\n'
            f"</{DSML_TOKEN}invoke>\n"
            f"{TOOL_CALLS_END}"
        )
        parsed = parse_dsml_output(garbled)
        assert parsed is not None
        assert parsed[0].name == "f"
        assert json.loads(parsed[0].arguments) == {"x": "42"}  # pyright: ignore[reportAny]

    def test_non_function_calls_wrapper_name_not_repaired(self):
        """The repair only fires for KNOWN structural names (``invoke``,
        ``parameter``, ``function_calls``). A wrapper named ``tool_calls``
        (not ``function_calls``) is not a known structural name, so it is
        left as-is. Note: ``_INVOKE_PATTERN`` only matches the inner
        ``invoke``/``parameter`` tags, not the wrapper, so a well-formed
        inner block inside a ``tool_calls`` wrapper still parses — this
        documents that the wrapper name is not repair-gated."""
        from exo.worker.engines.mlx.models.deepseek_v3.dsml_encoding import (
            _repair_dsml_tag_garbles,
        )

        # 'tool_calls' is not in _DSML_STRUCTURAL_NAMES and doesn't end with
        # any of them — repair is a no-op.
        wrapper = f"</{DSML_TOKEN}tool_calls>"
        assert _repair_dsml_tag_garbles(wrapper) == wrapper

    def test_non_dsml_tag_not_repaired(self):
        """A ``<｜DSML｜randomword>`` that doesn't end with a known structural
        name must NOT be repaired — left as-is so the strict regex fails loudly
        (preserving the existing fail-the-turn behavior for unknown garbles)."""
        from exo.worker.engines.mlx.models.deepseek_v3.dsml_encoding import (
            _repair_dsml_tag_garbles,
        )

        unknown = f"<{DSML_TOKEN}completelygarbled>"
        assert _repair_dsml_tag_garbles(unknown) == unknown
        unknown_close = f"</{DSML_TOKEN}xyz123>"
        assert _repair_dsml_tag_garbles(unknown_close) == unknown_close

    def test_garbled_opening_invoke_with_name_attr_not_repaired(self):
        """An opening ``<｜DSML｜invoke-ish name="foo">`` is too far from any
        structural name to repair: ``invoke-ish`` neither ends with ``invoke``
        (suffix recovery) nor is within one character edit of it (single-edit
        recovery — it is 4 edits away). So it is left untouched. This documents
        the conservative scope: recovery only fires for unambiguous garbles
        (suffix-doubling or a single-character slip), never arbitrary infixes."""
        from exo.worker.engines.mlx.models.deepseek_v3.dsml_encoding import (
            _repair_dsml_tag_garbles,
        )

        # 'invoke-ish' is 4 edits from 'invoke' — neither suffix nor single-edit.
        garbled_open = f'<{DSML_TOKEN}invoke-ish name="foo">'
        assert _repair_dsml_tag_garbles(garbled_open) == garbled_open

    def test_substitution_garble_opening_invoke_repairs(self):
        """The exact 2026-06-20 production garble (MTP-off, both nodes): the
        OPENING tag ``<｜DSML｜invode name="...">`` — a single-character
        substitution (k→d) of ``invoke``. Suffix recovery can't catch a
        substitution (``invode`` does not end with ``invoke``); single-edit
        recovery must repair it so the block parses instead of failing the
        turn."""
        garbled_block = (
            f"<{DSML_TOKEN}tool_calls>\n"
            f'<{DSML_TOKEN}invode name="terminal">\n'
            f'<{DSML_TOKEN}parameter name="command" string="true">echo hi'
            f"</{DSML_TOKEN}parameter>\n"
            f"</{DSML_TOKEN}invoke>\n"
            f"</{DSML_TOKEN}tool_calls>"
        )
        parsed = parse_dsml_output(garbled_block)
        assert parsed is not None, "invode substitution garble should repair and parse"
        assert parsed[0].name == "terminal"
        args = json.loads(parsed[0].arguments)  # pyright: ignore[reportAny]
        assert args["command"] == "echo hi"

    def test_substitution_garble_both_opener_and_closer_repairs(self):
        """The full 2026-06-20 second shape: opener garbled ``invode`` AND
        closer garbled ``invinvoke`` in the same block. Both recovery paths
        (single-edit on the opener, suffix on the closer) must fire so the
        block parses."""
        garbled_block = (
            f"<{DSML_TOKEN}tool_calls>\n"
            f'<{DSML_TOKEN}invode name="terminal">\n'
            f'<{DSML_TOKEN}parameter name="command" string="true">echo hi'
            f"</{DSML_TOKEN}parameter>\n"
            f"</{DSML_TOKEN}invinvoke>\n"
            f"</{DSML_TOKEN}tool_calls>"
        )
        parsed = parse_dsml_output(garbled_block)
        assert parsed is not None, "invode+invinvoke garble should repair and parse"
        assert parsed[0].name == "terminal"

    def test_single_edit_recovery_unit(self):
        """``_recover_structural_name`` recovers a canonical name from each
        single-edit shape (substitution / insertion / deletion) and refuses
        junk + already-valid names."""
        from exo.worker.engines.mlx.models.deepseek_v3.dsml_encoding import (
            _recover_structural_name,
        )

        assert _recover_structural_name("invode") == "invoke"  # substitution
        assert _recover_structural_name("invok") == "invoke"  # deletion
        assert _recover_structural_name("invokee") == "invoke"  # insertion
        assert _recover_structural_name("invinvoke") == "invoke"  # suffix double
        assert _recover_structural_name("paramter") == "parameter"  # deletion
        # Already-valid names are not "garbled" → no repair.
        assert _recover_structural_name("invoke") is None
        assert _recover_structural_name("parameter") is None
        # Unrelated words must not repair (would corrupt real param values /
        # prose if the sentinel ever co-occurred).
        assert _recover_structural_name("command") is None
        assert _recover_structural_name("timeout") is None
        assert _recover_structural_name("xyz") is None

    def test_e2e_garbled_block_via_parse_deepseek_v4_recovers(self):
        """End-to-end: the garbled block fed through ``parse_deepseek_v4``
        with a confirmed-real DSML special token must yield a parsed
        ToolCallResponse (not an error). This is the full production path."""
        # The exact 22:43 production shape, as token chunks.
        model_tokens = [
            "<",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
            "\n",
            "<",
            DSML_TOKEN,
            'invoke name="terminal">',
            "\n",
            "<",
            DSML_TOKEN,
            'parameter name="command" string="true">',
            'curl -s "https://wttr.in/Paris"',
            "</",
            DSML_TOKEN,
            "parameter>",
            "\n",
            "<",
            DSML_TOKEN,
            'parameter name="timeout" string="false">',
            "15",
            "</",
            DSML_TOKEN,
            "parameter>",
            "\n",
            "</",
            DSML_TOKEN,
            "invinvoke>",
            "\n",
            "</",
            DSML_TOKEN,
            "tool",
            "_c",
            "alls",
            ">",
        ]
        results = list(
            parse_deepseek_v4(
                _simulate_tokens_with_special(
                    model_tokens, DSML_TOKEN, _DSML_SPECIAL_ID
                ),
                frozenset({_DSML_SPECIAL_ID}),
            )
        )
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        assert len(tool_results) == 1, f"expected 1 tool call, got {results!r}"
        assert tool_results[0].tool_calls[0].name == "terminal"
        args = json.loads(tool_results[0].tool_calls[0].arguments)  # pyright: ignore[reportAny]
        assert args["command"] == 'curl -s "https://wttr.in/Paris"'
        assert args["timeout"] == 15


# ── Test: interleaved-None stream shape (the real drain-loop protocol) ────────


def _drive_production_drain(
    pushes: list[GenerationResponse],
) -> list[list[GenerationResponse | ToolCallResponse]]:
    """Drive ``parse_deepseek_v4`` exactly the way the production engine does.

    Mirrors ``GeneratorQueue.gen()`` + the ``step()`` drain loop in
    batch_generator.py: the source yields ``None`` whenever its deque is
    empty; the driver pushes ONE response, then pulls parsed output until a
    ``None`` emerges (``next(gen, None)`` — a yielded None and generator
    exhaustion are indistinguishable to the drain loop, as in production).
    Returns the parsed items collected per push. Fails loudly if the parser
    ever swallows the drain ``None`` (which would spin the production loop
    forever on the never-blocking queue).
    """
    from collections import deque

    queue: deque[GenerationResponse] = deque()

    def source() -> Generator[GenerationResponse | None]:
        while True:
            yield queue.popleft() if queue else None

    parsed = parse_deepseek_v4(source())
    per_push: list[list[GenerationResponse | ToolCallResponse]] = []
    for response in pushes:
        queue.append(response)
        collected: list[GenerationResponse | ToolCallResponse] = []
        pulls = 0
        while (item := next(parsed, None)) is not None:
            collected.append(item)
            pulls += 1
            assert pulls <= 100, (
                "parser failed to forward the drain None promptly — the "
                "production step() loop would spin forever"
            )
        per_push.append(collected)
    return per_push


class TestE2EDeepseekV4InterleavedNoneStream:
    """The REAL runner stream interleaves a bare ``None`` between every pair
    of real tokens (GeneratorQueue backpressure — captured live 2026-07-27 on
    macstudio-m4-1, /tmp/orphan_chunk_debug.log: one None per real token).

    ``_recover_or_fail_sentinelless_tool_call`` used to treat every non-
    GenerationResponse item as a flush boundary, so each interleaved None
    flushed and RESET the detection buffer: ``buffered_text`` never held more
    than one token while untriggered, blinding both
    ``_is_sentinelless_tool_call`` and ``_orphan_toolcall_tail_match`` to every
    multi-token pattern — i.e. ALL of them. Content still streamed fine
    (each token was flushed through), which is why the leak never showed up
    in output diffing: only the DETECTION was dead. These tests reproduce the
    captured shape token-by-token and fail against the pre-fix loop.
    """

    def test_multitoken_sentinelless_invoke_recovered_across_nones(self):
        """A sentinel-less <invoke> tool call built from realistic multi-token
        chunks WITH a None after every token (the captured production shape)
        must be recovered into a real ToolCallResponse — under the old loop
        the Nones wiped the buffer each token, the signature never confirmed,
        and the raw tags flushed into user-visible content."""
        model_tokens = [
            "<",
            "invoke",
            ' name="',
            "memory",
            '">',
            "\n",
            "<",
            "parameter",
            ' name="',
            "action",
            '" string="',
            "true",
            '">',
            "add",
            "</",
            "parameter",
            ">",
            "\n",
            "</",
            "invoke",
            ">",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        tool_results = [r for r in results if isinstance(r, ToolCallResponse)]
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        non_error_text = "".join(
            r.text for r in text_results if r.finish_reason != "error"
        )
        assert len(tool_results) == 1, f"expected recovered call, got {results!r}"
        call = tool_results[0].tool_calls[0]
        assert call.name == "memory"
        assert json.loads(call.arguments) == {"action": "add"}
        # The raw tags must never leak as content.
        assert "<invoke" not in non_error_text
        assert "<parameter" not in non_error_text
        assert "</invoke>" not in non_error_text

    def test_multitoken_orphan_tail_detected_across_nones(self):
        """A multi-token orphan tool-call tail (bare ``</parameter>`` …
        ``</invoke>`` closers, opener lost upstream) with interleaved Nones
        must be RECOGNIZED — under the old loop the closers flushed verbatim
        and painted as the final answer (the 2026-07-26 hard_eval leak, which
        83d71af7 alone did NOT fix in production because of the Nones).
        Contract updated 2026-07-28: as a bare tail after real content it is
        stripped and the content delivered."""
        model_tokens = [
            "        return",
            " self",
            ".cache",
            "[key]",
            "\n",
            "</",
            "parameter",
            ">",
            "\n",
            "</",
            "invoke",
            ">",
            "\n",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        error_responses = [r for r in text_results if r.finish_reason == "error"]
        full_text = "".join(r.text for r in text_results)
        assert not error_responses, f"expected delivery, got {results!r}"
        assert "return self.cache[key]" in full_text
        assert "</invoke>" not in full_text
        assert "</parameter>" not in full_text

    def test_nones_are_forwarded_not_swallowed(self):
        """Every interleaved None must come back out of the pipeline: it is
        the drain-loop's stop signal (GeneratorQueue never blocks — a parser
        that swallows Nones and pulls again would spin step() forever)."""
        model_tokens = ["Plain", " prose", " answer", "."]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        assert results.count(None) == len(model_tokens)
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        assert "".join(r.text for r in text_results) == "".join(model_tokens)

    def test_empty_text_chunk_does_not_wipe_detection_buffer(self):
        """Empty-text NON-terminal chunks occur mid-content in the real stream
        (detokenizer assembling multi-byte glyphs; 5 observed in the same live
        capture). Like the Nones, they carry no signal and must not wipe a
        forming pattern — here one lands mid-``</parameter>``."""
        model_tokens = [
            "        return",
            " x",
            "\n",
            "</",
            "param",
            "",  # empty-text detokenizer chunk mid-pattern
            "eter",
            ">",
            "\n",
            "</",
            "invoke",
            ">",
            "\n",
        ]
        results = list(parse_deepseek_v4(_simulate_tokens(model_tokens)))
        text_results = [r for r in results if isinstance(r, GenerationResponse)]
        error_responses = [r for r in text_results if r.finish_reason == "error"]
        full_text = "".join(r.text for r in text_results)
        assert not error_responses, f"expected delivery, got {results!r}"
        assert "return x" in full_text
        assert "</invoke>" not in full_text

    def test_prose_streams_incrementally_under_drain_protocol(self):
        """Driven exactly like production (push one token, drain until None):
        ordinary prose must stream out DURING generation, not be held until
        the terminal chunk — the safe-prefix flush keeps detection context
        without stalling streaming for thousands of tokens."""
        pushes = [
            GenerationResponse(
                text="The answer", token=0, finish_reason=None, usage=None
            ),
            GenerationResponse(text=" is", token=1, finish_reason=None, usage=None),
            GenerationResponse(text=" 42.", token=2, finish_reason=None, usage=None),
            GenerationResponse(text="", token=3, finish_reason="stop", usage=None),
        ]
        per_push = _drive_production_drain(pushes)
        # Each prose token must be emitted in the step it was pushed (no
        # marker-suspicious tail to hold) — NOT bunched at the terminal.
        pre_terminal_text = "".join(
            item.text
            for step in per_push[:-1]
            for item in step
            if isinstance(item, GenerationResponse)
        )
        assert pre_terminal_text == "The answer is 42."
        terminal_items = [
            item for item in per_push[-1] if isinstance(item, GenerationResponse)
        ]
        assert terminal_items and terminal_items[-1].finish_reason == "stop"

    def test_orphan_tail_with_wrapper_closer_stripped_under_drain_protocol(self):
        """The 2026-07-27 live leak shape (trailing ``</tool_calls>`` wrapper
        closer — req 1b29f5d0) driven exactly like production: push one token,
        drain until None. The tail must be recognized at the terminal push and
        never painted as content — delivered stripped per the 2026-07-28
        bare-tail contract."""
        texts = [
            "    return -1\n",
            "</parameter>",
            "\n",
            "</invoke>",
            "\n",
            "</tool_calls>",
        ]
        pushes = [
            GenerationResponse(text=t, token=i, finish_reason=None, usage=None)
            for i, t in enumerate(texts)
        ]
        pushes.append(
            GenerationResponse(
                text="", token=len(texts), finish_reason="stop", usage=None
            )
        )
        per_push = _drive_production_drain(pushes)
        all_items = [item for step in per_push for item in step]
        gen_items = [i for i in all_items if isinstance(i, GenerationResponse)]
        error_responses = [i for i in gen_items if i.finish_reason == "error"]
        full_text = "".join(i.text for i in gen_items)
        assert not error_responses, f"expected delivery, got {all_items!r}"
        assert "return -1" in full_text
        assert "</invoke>" not in full_text
        assert "</tool_calls>" not in full_text

    def test_orphan_tail_stripped_and_delivered_under_drain_protocol(self):
        """End-to-end under the production drain protocol: the code body
        streams, the suspicious closers are held, and the terminal push
        recognizes the bare tail — delivering the streamed answer with the
        closers stripped, never painting them as content."""
        texts = [
            "        node = self._Node(key, value)\n",
            "        self.cache[key] = node\n",
            "</parameter>",
            "\n",
            "</invoke>",
            "\n",
        ]
        pushes = [
            GenerationResponse(text=t, token=i, finish_reason=None, usage=None)
            for i, t in enumerate(texts)
        ]
        pushes.append(
            GenerationResponse(
                text="", token=len(texts), finish_reason="stop", usage=None
            )
        )
        per_push = _drive_production_drain(pushes)
        all_items = [item for step in per_push for item in step]
        gen_items = [i for i in all_items if isinstance(i, GenerationResponse)]
        error_responses = [i for i in gen_items if i.finish_reason == "error"]
        full_text = "".join(i.text for i in gen_items)
        assert not error_responses, f"expected delivery, got {all_items!r}"
        assert "</parameter>" not in full_text
        assert "</invoke>" not in full_text
        # The safe code body still streamed before the terminal decision.
        assert "self._Node(key, value)" in "".join(
            i.text
            for step in per_push[:-1]
            for i in step
            if isinstance(i, GenerationResponse)
        )
