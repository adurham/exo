import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, cast

from loguru import logger

from exo.api.types import ToolCallItem


@dataclass
class ToolParser:
    start_parsing: str
    end_parsing: str
    # Called with the tool-call text and the request's tools.
    _inner_parser: Callable[
        [str, list[dict[str, Any]] | None], list[ToolCallItem] | None
    ]

    def parse(
        self, text: str, tools: list[dict[str, Any]] | None
    ) -> list[ToolCallItem] | None:
        parsed = self._inner_parser(text, tools)
        if parsed is None:
            return None
        if tools is not None:
            parsed = _coerce_tool_calls_to_schema(parsed, tools)
        return parsed


def _json_type_matches(value: Any, expected_type: str) -> bool:  # pyright: ignore[reportAny]
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return (isinstance(value, int) and not isinstance(value, bool)) or isinstance(
            value, float
        )
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "null":
        return value is None
    return False


def _coerce_tool_arg_with_schema(value: Any, schema: dict[str, Any]) -> Any:  # pyright: ignore[reportAny]
    schema_type = schema.get("type")

    if isinstance(schema_type, list):
        for candidate in schema_type:  # pyright: ignore[reportUnknownVariableType]
            if not isinstance(candidate, str):
                continue
            if candidate == "null" and value is None:
                return None
            candidate_schema = {**schema, "type": candidate}
            coerced = _coerce_tool_arg_with_schema(value, candidate_schema)  # pyright: ignore[reportAny]
            if _json_type_matches(coerced, candidate):
                return coerced  # pyright: ignore[reportAny]
        return value  # pyright: ignore[reportAny]

    if not isinstance(schema_type, str):
        return value  # pyright: ignore[reportAny]

    if schema_type == "object":
        parsed = value  # pyright: ignore[reportAny]
        if parsed == "":
            # Formats that write values as text (XML) write an empty object as nothing.
            return {}
        if isinstance(parsed, str):
            try:
                parsed = json.loads(parsed)  # pyright: ignore[reportAny]
            except Exception:
                return value  # pyright: ignore[reportAny]
        if not isinstance(parsed, dict):
            return value  # pyright: ignore[reportAny]
        properties = schema.get("properties")
        if not isinstance(properties, dict):
            return parsed  # pyright: ignore[reportUnknownVariableType]
        return {
            key: (
                _coerce_tool_arg_with_schema(prop_value, prop_schema)  # pyright: ignore[reportUnknownArgumentType]
                if isinstance(prop_schema, dict)
                else prop_value
            )
            for key, prop_value in parsed.items()  # pyright: ignore[reportUnknownVariableType]
            for prop_schema in [properties.get(key)]  # type: ignore
        }

    if schema_type == "array":
        parsed = value  # pyright: ignore[reportAny]
        if parsed == "":
            return []
        if isinstance(parsed, str):
            try:
                parsed = json.loads(parsed)  # pyright: ignore[reportAny]
            except Exception:
                return value  # pyright: ignore[reportAny]
        if not isinstance(parsed, list):
            return value  # pyright: ignore[reportAny]
        item_schema = schema.get("items")
        if not isinstance(item_schema, dict):
            return parsed  # pyright: ignore[reportUnknownVariableType]
        return [_coerce_tool_arg_with_schema(item, item_schema) for item in parsed]  # type: ignore

    if schema_type == "integer":
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            try:
                return int(value.strip())
            except ValueError:
                # Qwen3-Coder/Qwen4 emit integer params like "4.0" occasionally;
                # the fork's parser accepts those too (int(float(...))).
                try:
                    as_float = float(value.strip())
                except ValueError:
                    return value
                if as_float.is_integer():
                    return int(as_float)
                return value
        return value

    if schema_type == "number":
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value
        if isinstance(value, str):
            try:
                num = float(value.strip())
                if math.isfinite(num):
                    return num
            except ValueError:
                return value
        return value

    if schema_type == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered == "true":
                return True
            if lowered == "false":
                return False
        return value

    return value  # pyright: ignore[reportAny]


def _coerce_tool_calls_to_schema(
    tool_calls: list[ToolCallItem], tools: list[dict[str, Any]]
) -> list[ToolCallItem]:
    schema_by_name: dict[str, dict[str, Any]] = {}
    for tool in tools:
        function = tool.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")  # type: ignore
        parameters = function.get("parameters")  # type: ignore
        if isinstance(name, str) and isinstance(parameters, dict):
            schema_by_name[name] = parameters

    if not schema_by_name:
        return tool_calls

    coerced_calls: list[ToolCallItem] = []
    for tool_call in tool_calls:
        schema = schema_by_name.get(tool_call.name)
        if schema is None:
            coerced_calls.append(tool_call)
            continue

        try:
            parsed_args = json.loads(tool_call.arguments)  # pyright: ignore[reportAny]
        except Exception:
            coerced_calls.append(tool_call)
            continue

        if not isinstance(parsed_args, dict):
            coerced_calls.append(tool_call)
            continue

        coerced_args = _coerce_tool_arg_with_schema(parsed_args, schema)  # pyright: ignore[reportAny]
        if not isinstance(coerced_args, dict):
            coerced_calls.append(tool_call)
            continue

        coerced_calls.append(
            tool_call.model_copy(update={"arguments": json.dumps(coerced_args)})
        )
    return coerced_calls


def tool_names(tools: list[dict[str, Any]]) -> frozenset[str]:
    """The names of the request's tools (in the Chat Completions format)."""
    names: set[str] = set()
    for tool in tools:
        function = cast(object, tool.get("function"))
        if isinstance(function, dict):
            name = cast(dict[str, object], function).get("name")
            if isinstance(name, str):
                names.add(name)
    return frozenset(names)


def coerce_tool_calls_to_schemas(
    tool_calls: list[ToolCallItem], tools: list[dict[str, Any]]
) -> list[ToolCallItem]:
    """Each call's arguments coerced to its tool's JSON schema (e.g. "3" to 3 for an
    integer parameter); calls to unknown tools, or that don't parse, are left as they are."""
    return _coerce_tool_calls_to_schema(tool_calls, tools)


def make_mlx_parser(
    tool_call_start: str,
    tool_call_end: str,
    tool_parser: Callable[
        [str, list[dict[str, Any]] | None], dict[str, Any] | list[dict[str, Any]]
    ],
) -> ToolParser:
    """Wrap one of mlx-lm's tool parsers. They take the request's tools as their second
    argument, as mlx-lm's server passes them: some (e.g. glm47, qwen3_coder) read the
    tools' schemas to keep string arguments as written instead of decoding them as JSON."""

    def parse_tool_calls(
        text: str, tools: list[dict[str, Any]] | None
    ) -> list[ToolCallItem] | None:
        try:
            text = text.removeprefix(tool_call_start)
            text = text.removesuffix(tool_call_end)
            parsed = tool_parser(text, tools)
            if isinstance(parsed, list):
                return [ToolCallItem.model_validate(_flatten(p)) for p in parsed]
            else:
                return [ToolCallItem.model_validate(_flatten(parsed))]

        except TypeError:
            # Not the model's text but how the parser was called: a parser that doesn't take
            # the tools would otherwise look like a model that never writes a valid call
            logger.exception(f"Tool parser {tool_parser} failed")
            return None
        except Exception:
            return None

    return ToolParser(
        start_parsing=tool_call_start,
        end_parsing=tool_call_end,
        _inner_parser=parse_tool_calls,
    )


# TODO / example code:
def _parse_json_calls(
    text: str, _tools: list[dict[str, Any]] | None
) -> list[ToolCallItem] | None:
    try:
        text = text.removeprefix("<tool_call>")
        text = text.removesuffix("</tool_call>")
        top_level = {
            k: json.dumps(v) if isinstance(v, (dict, list)) else v
            for k, v in json.loads(text).items()  # pyright: ignore[reportAny]
        }
        return [ToolCallItem.model_validate(top_level)]
    except Exception:
        return None


def _flatten(p: dict[str, Any]) -> dict[str, str]:
    return {
        k: json.dumps(v) if isinstance(v, (dict, list)) else str(v)  # pyright: ignore[reportAny]
        for k, v in p.items()  # pyright: ignore[reportAny]
    }


def make_json_parser() -> ToolParser:
    return ToolParser(
        start_parsing="<tool_call>",
        end_parsing="</tool_call>",
        _inner_parser=_parse_json_calls,
    )


def infer_tool_parser(chat_template: str) -> ToolParser | None:
    """Attempt to auto-infer a tool parser from the chat template."""
    if "<tool_call>" in chat_template and "tool_call.name" in chat_template:
        return make_json_parser()
    return None


# ── Qwen4 / Qwen3-Coder XML tool calls ──────────────────────────────────────
#
# Qwen4's tokenizer renders and expects tool calls as XML-ish plain text
# wrapped in its dedicated <tool_call> / </tool_call> boundary tokens:
#
#   <tool_call>
#   <function=name>
#   <parameter=key>
#   value
#   </parameter>
#   </function>
#   </tool_call>
#
# (see encoding_qwen4.py in the checkpoint; the model emits exactly this, one
# <tool_call> block per call). Qwen4 leaves tokenizer_config.chat_template
# unset, so mlx_lm's infer_tool_parser finds nothing and exo's builder wired
# no parser -- every tool call came back as raw text. The fork's mlx-vlm
# "qwen3_coder" parser is the reference implementation; the version below is
# adapted from it (and from mlx_lm.tool_parsers.qwen3_coder) with two fixes
# Qwen4 needs: trailing newlines after </function> are tolerated, and a
# parameter that is the last thing in the body (unclosed </parameter>) still
# parses instead of raising.
_QWEN_FUNCTION_RE = re.compile(
    r"<function=([^<>\s]+)\s*>\s*(.*?)(?:</function>|\Z)", re.DOTALL
)
_QWEN_PARAMETER_RE = re.compile(
    r"<parameter=([^<>\s]+)\s*>(.*?)(?:</parameter>|\Z)", re.DOTALL
)


def _trim_qwen_param_value(value: str) -> str:
    """Drop the single newline Qwen4's template puts after <parameter=k> and
    before </parameter>, keeping any other whitespace in the value."""
    if value.startswith("\r\n"):
        value = value[2:]
    elif value.startswith("\n"):
        value = value[1:]
    if value.endswith("\r\n"):
        value = value[:-2]
    elif value.endswith("\n"):
        value = value[:-1]
    return value


def parse_qwen4_tool_call(
    text: str, _tools: list[dict[str, Any]] | None = None
) -> dict[str, Any] | list[dict[str, Any]]:
    """Parse the body of one Qwen4 <tool_call> block into OpenAI-shaped tool
    call dicts ({name, arguments}).

    Parameter values are kept as RAW strings here: the shared ``ToolParser``
    then coerces them against the request's tool schema (string stays
    verbatim -- so a query of "2024" is not turned into a number -- while
    integer/number/boolean/object/array params are converted).  This matches
    the fork's qwen3_coder parser; without a schema every argument arrives as
    a string, as it does there.  Returns a single dict for one call, a list
    for several; raises ValueError when no function block is present (-> the
    streaming parser reports a malformed tool call instead of leaking raw
    markup as content)."""
    calls: list[dict[str, Any]] = []
    for match in _QWEN_FUNCTION_RE.finditer(text):
        name = match.group(1)
        body = match.group(2)
        arguments: dict[str, Any] = {}
        for param in _QWEN_PARAMETER_RE.finditer(body):
            key = param.group(1)
            arguments[key] = _trim_qwen_param_value(param.group(2))
        calls.append({"name": name, "arguments": arguments})
    if not calls:
        raise ValueError("No function provided.")
    return calls[0] if len(calls) == 1 else calls


QWEN4_TOOL_PARSER_ENV = "EXO_QWEN4_TOOL_PARSER"
_QWEN4_TOOL_PARSER_NAMES = ("qwen3_coder", "qwen4")


def qwen4_tool_parser_kwargs() -> dict[str, Any]:
    """TokenizerWrapper kwargs wiring Qwen4's tool parser.

    EXO_QWEN4_TOOL_PARSER (default ``qwen3_coder`` -- the parser name the fork's
    MLX_VLM_TOOL_PARSER_DEFAULT uses) selects the parser; set it to ``none``
    (or ``off``/``0``) to leave Qwen4's tokenizer without one (raw text), as
    exo shipped before. A bad name raises loudly."""
    name = os.environ.get(QWEN4_TOOL_PARSER_ENV, "qwen3_coder").strip().lower()
    if name in ("", "0", "none", "off", "false", "disabled"):
        return {}
    if name not in _QWEN4_TOOL_PARSER_NAMES:
        raise ValueError(
            f"{QWEN4_TOOL_PARSER_ENV}={name!r} is not a known Qwen4 tool parser "
            f"(expected one of {_QWEN4_TOOL_PARSER_NAMES} or 'none')"
        )
    return {
        "tool_call_start": "<tool_call>",
        "tool_call_end": "</tool_call>",
        "tool_parser": parse_qwen4_tool_call,
    }
