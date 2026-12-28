"""reasoning_effort for the Mistral 5 (Tekken v15) chat template.

The template writes [MODEL_SETTINGS]{"reasoning_effort": "<effort>"}[/MODEL_SETTINGS] and
accepts only low, high and max; it raises on any other value.  Exo's levels map:
low -> low, xhigh -> max, medium/high -> high; unset stays unset (the template default
is high).  With thinking off (enable_thinking=false, or effort none/minimal) the
template has no switch: the request closes the reasoning block by appending [/THINK]
after the prompt, the way Qwen3's thinking-off prompt does.
"""

from exo.shared.types.text_generation import TextGenerationTaskParams
from exo.worker.engines.mlx.models.family import ReasoningEffortHook

_TEMPLATE_EFFORT = {
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
}


def applies_to(task_params: TextGenerationTaskParams) -> bool:
    model = task_params.model.lower()
    return (
        "nemochonk" in model
        or "mistral-5-nano" in model
        or "mistral-5-flash" in model
        or "mistral5" in model
    )


def _thinking_off(task_params: TextGenerationTaskParams) -> bool:
    return task_params.enable_thinking is False or task_params.reasoning_effort in (
        "none",
        "minimal",
    )


def template_effort(task_params: TextGenerationTaskParams) -> str | None:
    if _thinking_off(task_params):
        return None
    effort = task_params.reasoning_effort
    if effort is None:
        return None
    return _TEMPLATE_EFFORT.get(effort)


def thinking_off_suffix(task_params: TextGenerationTaskParams) -> str | None:
    return "[/THINK]" if _thinking_off(task_params) else None


HOOK = ReasoningEffortHook(
    applies_to=applies_to,
    template_effort=template_effort,
    thinking_off_suffix=thinking_off_suffix,
)
