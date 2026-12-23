"""Importing the model registry leaves mx.distributed's collectives as MLX has them; only a JACCL
instance's runner sends float32 arrays as bfloat16 (exo.worker.engines.mlx.jaccl_collectives)."""

import mlx.core as mx
import pytest

from exo.worker.engines.mlx import jaccl_collectives
from exo.worker.engines.mlx.models import registry
from exo.worker.engines.mlx.models.deepseek_v4.family import FAMILY as DEEPSEEK_V4


def _wrapped() -> set[str]:
    return {
        name
        for name in ("all_sum", "all_gather", "all_max", "all_min", "sum_scatter")
        if hasattr(getattr(mx.distributed, name, None), "__wrapped__")
    }


def test_importing_every_family_leaves_the_collectives_alone() -> None:
    assert DEEPSEEK_V4 in registry.FAMILIES
    assert _wrapped() == set()


def test_float32_travels_as_bfloat16_only_when_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    group = mx.distributed.init()  # one rank: a collective returns its argument
    exact = mx.array([1.0 + 2**-20], dtype=mx.float32)

    assert mx.distributed.all_sum(exact, group=group).item() == exact.item()
    jaccl_collectives.send_float32_as_bfloat16(True)
    try:
        assert "all_sum" in _wrapped() and "all_gather" in _wrapped()
        rounded = mx.distributed.all_sum(exact, group=group)
        assert rounded.dtype == mx.float32 and rounded.item() == 1.0
        # Every other type is sent as it is
        tokens = mx.array([2**24 + 1], dtype=mx.uint32)
        assert mx.distributed.all_sum(tokens, group=group).item() == 2**24 + 1
    finally:
        jaccl_collectives.send_float32_as_bfloat16(False)
    assert _wrapped() == set()
    assert mx.distributed.all_sum(exact, group=group).item() == exact.item()
