"""Mistral 5 Nano's tokenizer (Tekken v15) for NemoChonk checkpoints.

The checkpoint ships ``tekken.json`` and no tokenizer.json, which transformers'
AutoTokenizer cannot load.  This builds the tokenizer the way mlx-vlm's
``processing_mistral5`` does (mlx-vlm 0.8.6): MistralConverter turns the Tekken
vocabulary into a fast-tokenizer backend, and the chat template is the Tekken v15
prompt format ([INST], [MODEL_SETTINGS], [THINK] ... [/THINK]).
"""

import base64
import inspect
import json
from pathlib import Path
from typing import Any

from mlx_lm.tokenizer_utils import TokenizerWrapper
from tokenizers import normalizers
from transformers import PreTrainedTokenizerFast
from transformers.integrations.mistral import MistralConverter

from exo.shared.types.common import ModelId
from exo.worker.engines.mlx.models.family import TokenizerLoader

CHAT_TEMPLATE = """
{%- macro literal(text) -%}
    {# Escape Tekken openers, leaving JSON arrays in tool schemas intact. #}
    {%- set out = namespace(text=text) -%}
    {%- if '[' in text -%}
        {%- for c in '\u2060/ABCDEFGHIJKLMNOPQRSTUVWXYZ' if '[' + c in text -%}
            {%- set out.text = out.text | replace('[' + c, '[\u2060' + c) -%}
        {%- endfor -%}
    {%- endif -%}
    {{- out.text | replace('<', '<\u2060') -}}
{%- endmacro -%}
{%- macro content(parts) -%}
    {%- if parts is string -%}{{ literal(parts) }}
    {%- else -%}
        {%- for part in parts -%}
            {%- if part.type in ['image', 'image_url', 'input_image'] -%}[IMG]
            {%- elif part.type in ['text', 'input_text'] -%}{{ literal(part.text) }}
            {%- elif part.type == 'thinking' -%}[THINK]{{ literal(part.thinking) }}[/THINK]
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}
{{- bos_token -}}
{%- if messages[0].role == 'system' -%}
    [SYSTEM_PROMPT]{{ content(messages[0].content) }}[/SYSTEM_PROMPT]
    {%- set messages = messages[1:] -%}
{%- endif -%}
{%- if tools -%}
    {%- set available = namespace(items=[]) -%}
    {%- for tool in tools -%}
        {%- set f = tool.function -%}
        {%- set spec = dict(name=f.name, description=f.description or '', parameters=f.parameters or {}) -%}
        {%- set available.items = available.items + [dict(type='function', function=spec)] -%}
    {%- endfor -%}
    [AVAILABLE_TOOLS]{{ literal(available.items | tojson) }}[/AVAILABLE_TOOLS]
{%- endif -%}
{%- set effort = reasoning_effort or 'high' -%}
{%- if effort not in ['low', 'high', 'max'] -%}
    {{ raise_exception('reasoning_effort must be low, high or max') }}
{%- endif -%}
[MODEL_SETTINGS]{"reasoning_effort": "{{ effort }}"}[/MODEL_SETTINGS]
{%- for message in messages -%}
    {%- if message.role == 'user' -%}
        [INST]{{ content(message.content) }}[/INST]
    {%- elif message.role == 'assistant' -%}
        {{ content(message.content or '') }}
        {%- for call in message.tool_calls or [] -%}
            {%- set args = call.function.arguments -%}
            [TOOL_CALLS]{{ literal(call.function.name) }}[ARGS]{{ literal(args if args is string else args | tojson) }}
        {%- endfor -%}
        {{ eos_token }}
    {%- elif message.role == 'tool' -%}
        [TOOL_RESULTS]{{ content(message.content) }}[/TOOL_RESULTS]
    {%- else -%}
        {{ raise_exception('Unsupported Mistral 5 message role: ' + message.role) }}
    {%- endif -%}
{%- endfor -%}
"""


def is_nemochonk_model_id(model_id: str) -> bool:
    model = model_id.lower()
    return (
        "nemochonk" in model
        or "mistral-5-nano" in model
        or "mistral-5-flash" in model
        or "mistral5" in model
    )


def _convert_tekken(path: Path, data: dict[str, Any]) -> Any:
    if "vocab_file" in inspect.signature(MistralConverter).parameters:
        return MistralConverter(vocab_file=str(path)).converted()

    # Older Transformers versions take an in-memory vocabulary.
    # Tekken's BPE ranks start at zero but actual IDs follow reserved tokens.
    specials = {t["token_str"]: t["rank"] for t in data["special_tokens"]}
    vocab = dict(specials)
    vocab.update(
        (base64.b64decode(t["token_bytes"]), t["rank"]) for t in data["vocab"]
    )
    return MistralConverter(
        vocab=vocab,
        pattern=data["config"]["pattern"],
        additional_special_tokens=list(specials),
    ).converted()


def load_tokenizer(
    model_path: Path, eos_token_ids: list[int] | None
) -> TokenizerWrapper:
    tekken = model_path / "tekken.json"
    with open(tekken, encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)
    backend = _convert_tekken(tekken, data)
    # Tekken matches reserved tokens before normalization.  Undo the word joiner
    # that the template's literal() adds after "[" and "<", but only before BPE.
    backend.normalizer = normalizers.Sequence(
        [normalizers.Replace("[\u2060", "["), normalizers.Replace("<\u2060", "<")]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        chat_template=CHAT_TEMPLATE,
        padding_side="left",
        model_input_names=["input_ids", "attention_mask"],
    )
    return TokenizerWrapper(
        tokenizer,
        eos_token_ids=eos_token_ids,
        think_start="[THINK]",
        think_end="[/THINK]",
    )


def _applies_to(model_id: ModelId) -> bool:
    return is_nemochonk_model_id(model_id)


LOADER = TokenizerLoader(applies_to=_applies_to, load=load_tokenizer)
