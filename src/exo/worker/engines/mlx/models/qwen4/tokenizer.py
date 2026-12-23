import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any, cast

from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.shared.types.common import ModelId
from exo.worker.engines.mlx.models.family import TokenizerLoader
from exo.worker.runner.llm_inference.tool_parsers import qwen4_tool_parser_kwargs


def is_qwen4_model_id(model_id: str) -> bool:
    model_id_lower = model_id.lower()
    return "qwen4" in model_id_lower or "qwen-4" in model_id_lower


def is_qwen4_checkpoint(model_path: Path) -> bool:
    """Whether the checkpoint ships Qwen4's tokenizer, whatever its model id says."""
    config_path = model_path / "tokenizer_config.json"
    if not config_path.exists():
        return False
    try:
        config = cast(dict[str, object], json.loads(config_path.read_text()))
    except (OSError, json.JSONDecodeError):
        return False
    return "Qwen4Tokenizer" in str(
        config.get("tokenizer_class")
    ) or "tokenization_qwen4" in str(config.get("auto_map"))


def load_tokenizer(
    model_path: Path, eos_token_ids: list[int] | None
) -> TokenizerWrapper:
    """Load Qwen4's dynamic tokenizer directly, bypassing AutoTokenizer.

    tokenization_qwen4.py imports ``from .encoding_qwen4 import ...`` and also
    (inside an optional grammar helper) ``xgrammar``; transformers' dynamic
    module import check rejects that import when xgrammar isn't installed, so
    load the two sibling files as an explicit package instead.
    """
    package_name = "exo_qwen4_tokenizer"
    package = types.ModuleType(package_name)
    package.__path__ = [str(model_path)]  # type: ignore[attr-defined]
    sys.modules[package_name] = package
    for module_name in ("encoding_qwen4", "tokenization_qwen4"):
        module_path = model_path / f"{module_name}.py"
        spec = importlib.util.spec_from_file_location(
            f"{package_name}.{module_name}", module_path
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load Qwen4 tokenizer module: {module_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[f"{package_name}.{module_name}"] = module
        spec.loader.exec_module(module)
    tokenizer_cls: Any = sys.modules[
        f"{package_name}.tokenization_qwen4"
    ].Qwen4Tokenizer  # pyright: ignore[reportAny]
    hf_tokenizer: Any = tokenizer_cls.from_pretrained(str(model_path))  # pyright: ignore[reportAny]
    # Qwen4 leaves tokenizer_config.chat_template unset (it renders the prompt
    # in the tokenizer class), so mlx_lm's infer_tool_parser finds nothing and
    # the builder wires no parser -> tool calls came back as raw <tool_call>
    # text. Wire the Qwen3-Coder/Qwen4 XML parser explicitly (same parser name
    # the fork's MLX_VLM_TOOL_PARSER_DEFAULT uses); EXO_QWEN4_TOOL_PARSER=none
    # restores the old raw-text behaviour.
    return TokenizerWrapper(
        hf_tokenizer, eos_token_ids=eos_token_ids, **qwen4_tool_parser_kwargs()
    )


def _applies_to(model_id: ModelId) -> bool:
    return is_qwen4_model_id(model_id)


LOADER = TokenizerLoader(applies_to=_applies_to, load=load_tokenizer)
