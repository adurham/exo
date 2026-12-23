"""exo's reasoning settings for Qwen4's tokenizer, which renders the prompt itself.

Exo's wire schema uses ``none/minimal/low/medium/high/xhigh`` while Qwen4's Qwen4ChatEncoder
accepts only ``xhigh/high/low/off`` (and raises ValueError on anything else). Mapping:

- enable_thinking=False, or effort none/minimal -> enable_thinking=False,
  reasoning_effort="off" (no thinking; closed think block)
- effort low -> low; xhigh -> xhigh
- effort medium/high (and default unset) -> high (Qwen4's default)

Both conflicting inputs (e.g. enable_thinking=False + effort low) resolve toward no-thinking
so ``enable_thinking: false`` always works cleanly.
"""

from exo.shared.types.text_generation import TextGenerationTaskParams


def template_kwargs(task_params: TextGenerationTaskParams) -> dict[str, str | bool]:
    effort = task_params.reasoning_effort
    enabled = task_params.enable_thinking
    if enabled is False or effort in ("none", "minimal"):
        return {"enable_thinking": False, "reasoning_effort": "off"}
    if effort == "low":
        mapped = "low"
    elif effort == "xhigh":
        mapped = "xhigh"
    else:
        mapped = "high"
    kwargs: dict[str, str | bool] = {"reasoning_effort": mapped}
    if enabled is not None:
        kwargs["enable_thinking"] = bool(enabled)
    return kwargs
