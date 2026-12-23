"""Where an mlx-lm model keeps its text transformer and its output head.

mlx-lm's multimodal models (Qwen3.5, Qwen3-VL, Gemma 4, Kimi K2.5, MiniMax M3, Muse Spark) keep the
text transformer at ``model.language_model``, as their checkpoints name it, and the head on the model
itself, since ml-explore/mlx-lm#2082. Text-only models have the transformer at ``model`` (Nemotron H:
``backbone``), and models of the older layout (this fork's Qwen4, exo's Qwen3.8-Flash-Next) both
under ``language_model``.
"""

from typing import Any

import mlx.nn as nn


def _submodule(owner: object, name: str) -> nn.Module | None:
    module: object = getattr(owner, name, None)
    return module if isinstance(module, nn.Module) else None


def text_transformer(model: nn.Module) -> nn.Module | None:
    """The module that owns the embeddings, the list of layers and the final norm: the one a
    forward pass runs. None if the model has none of the known layouts."""
    if (inner := _submodule(model, "model")) is not None:
        text = _submodule(inner, "language_model")
        return inner if text is None else text
    if (inner := _submodule(model, "transformer")) is not None:
        return inner
    if (text := _submodule(model, "language_model")) is not None and (
        inner := _submodule(text, "model")
    ) is not None:
        return inner
    return _submodule(model, "backbone")


def lm_head_owner(model: Any) -> Any:  # pyright: ignore[reportAny]
    """The module whose ``lm_head`` turns the transformer's output into logits (without one, the
    embeddings are tied)."""
    if hasattr(model, "lm_head"):  # pyright: ignore[reportAny]
        return model  # pyright: ignore[reportAny]
    text = _submodule(model, "language_model")
    return model if text is None else text  # pyright: ignore[reportAny]
