"""Which mx.distributed collectives send float32 arrays as bfloat16.

mlx-lm's DeepSeek V4 (adurham/mlx-lm) replaces mx.distributed's collectives with wrappers that do,
for the whole process, when it is imported: the JACCL (RDMA) backend failed on float32 payloads.
Every worker imports that model, since the registry lists it, so on every instance the float32
arrays of every model lost precision between the ranks. The wrappers are now used on JACCL
instances only (as they always were there); elsewhere arrays travel as they are.
"""

from collections.abc import Callable
from typing import Any

import mlx.core as mx
import mlx_lm.models.deepseek_v4  # noqa: F401  (installs its wrappers)

_COLLECTIVES = ("all_sum", "all_gather", "all_max", "all_min", "sum_scatter")


def _raw(collective: Callable[..., Any]) -> Callable[..., Any]:
    while (wrapped := getattr(collective, "__wrapped__", None)) is not None:
        collective = wrapped
    return collective


_WRAPPED: dict[str, Callable[..., Any]] = {
    name: getattr(mx.distributed, name)
    for name in _COLLECTIVES
    if hasattr(mx.distributed, name)
}


def send_float32_as_bfloat16(enabled: bool) -> None:
    for name, wrapped in _WRAPPED.items():
        setattr(mx.distributed, name, wrapped if enabled else _raw(wrapped))


send_float32_as_bfloat16(False)
