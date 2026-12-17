"""GPU tests for the pooled experts: the pooled ``EXL3SwitchGLU`` must give BIT-IDENTICAL output to the real full stack built by ``mlx_lm``'s own loader, for
decode (1 row), the speculative verify (2-8 rows) and the segmented prefill (> 8 rows), through hundreds of calls with misses and evictions, for the whole model
and for each tensor-parallel rank.

Needs Metal and the mlx-lm fork's ``exl3`` package, i.e. a Mac Studio's exo venv, so every test is marked ``slow`` (the project deselects those by default):

    .venv/bin/python -m pytest -m slow src/exo/worker/engines/mlx/dsv41/tests/test_expert_pool.py

The module switches MLX to the GPU and back (``conftest`` pins the rest of the suite to the CPU so a test run never takes the GPU from a serving lane; these
arrays are a few MiB and a test lasts seconds).
"""

from __future__ import annotations

import numpy as np
import pytest

from exo.worker.engines.mlx.dsv41.expert_cache import CapacityError
from exo.worker.engines.mlx.dsv41.expert_source import ExpertSource
from exo.worker.engines.mlx.dsv41.tests._expert_fixture import write_checkpoint

IN_TILES, GU_TILES, PACKED = (
    16,
    16,
    48,
)  # hidden 256, intermediate 256 (128 per rank at world 2): the v2 kernels need intermediate % 128 == 0
N_EXPERTS, SLOTS, TOPK = 96, 64, 6
FIELDS = ("gate", "up", "down", "gu_suh", "gu_svh", "dn_suh", "dn_svh")


@pytest.fixture(scope="module")
def mx():
    import mlx.core as core

    prev = core.default_device()
    core.set_default_device(core.gpu)
    yield core
    core.set_default_device(prev)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    path = tmp_path_factory.mktemp("exl3ck")
    write_checkpoint(
        path,
        layers=[0, 1],
        n_experts=N_EXPERTS,
        in_tiles=IN_TILES,
        gu_tiles=GU_TILES,
        packed=PACKED,
        seed=7,
    )
    return str(path)


def draw(rng: np.random.Generator, rows: int, hot: np.ndarray) -> np.ndarray:
    """(1, rows, TOPK) router-like indices: skewed toward a hot set, distinct within a row, at most SLOTS distinct experts per call."""
    while True:
        out = np.empty((rows, TOPK), np.int64)
        for r in range(rows):
            pool = hot if rng.random() < 0.7 else np.arange(N_EXPERTS)
            out[r] = rng.choice(pool, TOPK, replace=False)
        if len(np.unique(out)) <= SLOTS:
            return out[None]


@pytest.mark.slow
@pytest.mark.parametrize("world", [1, 2])
def test_pooled_output_is_bit_identical_to_the_full_stack(mx, ckpt, world):
    from mlx_lm.models.exl3.loader import Exl3Checkpoint, load_experts

    from exo.worker.engines.mlx.dsv41.expert_pool import PooledExperts

    rng = np.random.default_rng(world)
    for rank in range(world):
        with Exl3Checkpoint(ckpt) as ck:
            full = load_experts(ck, 1, rank=rank, world=world)
        with ExpertSource(ckpt, rank=rank, world=world, nocache=False) as src:
            pooled = PooledExperts(src, 1, SLOTS, protected_share=0.5)
            hot = rng.choice(N_EXPERTS, 30, replace=False)
            for calls, rows in enumerate(
                [1] * 60 + [2, 3, 4, 5, 6, 7, 8] * 6 + [9, 12, 16] * 4
            ):
                idx = draw(rng, rows, hot)
                x = mx.array(
                    rng.standard_normal((1, rows, IN_TILES * 16)).astype(np.float16)
                )
                want = full(x, mx.array(idx.astype(np.int32)))
                got = pooled(x, mx.array(idx.astype(np.int32)))
                mx.eval(want, got)
                assert got.shape == want.shape
                assert got.dtype == want.dtype
                diff = float(
                    mx.max(
                        mx.abs(want.astype(mx.float32) - got.astype(mx.float32))
                    ).item()
                )
                assert diff == 0.0, (
                    f"world={world} rank={rank} rows={rows} call {calls}: max abs diff {diff:.3g}"
                )
            cache = pooled.cache
            assert cache.misses > SLOTS
            assert cache.evictions > 0  # the run really cycled the pool
            assert cache.hits > 0
            pooled.cache.validate()
            # every resident slot holds exactly the bytes of the expert the cache says it holds
            for e, slot in pooled.resident().items():
                want_t = src.read(1, e)
                got_t = pooled.slot_tensors(slot)
                for name in FIELDS:
                    assert np.array_equal(got_t[name], getattr(want_t, name)), (
                        world,
                        rank,
                        e,
                        slot,
                        name,
                    )
            assert pooled.stats.misses == cache.misses
            assert pooled.stats.bytes_read > 0


@pytest.mark.slow
def test_a_call_with_too_many_distinct_experts_is_refused_and_leaves_the_pool_usable(
    mx, ckpt
):
    from exo.worker.engines.mlx.dsv41.expert_pool import PooledExperts

    with ExpertSource(ckpt, nocache=False) as src:
        pooled = PooledExperts(src, 0, SLOTS)
        too_many = np.arange(SLOTS + 1, dtype=np.int32).reshape(1, 1, -1)
        x = mx.zeros((1, 1, IN_TILES * 16), dtype=mx.float16)
        with pytest.raises(CapacityError):
            pooled(x, mx.array(too_many))
        assert len(pooled.cache) == 0
        assert pooled.stats.misses == 0
        y = pooled(x, mx.array(np.array([[[0, 1, 2, 3, 4, 5]]], np.int32)))
        mx.eval(y)
        assert len(pooled.cache) == 6
        assert y.shape == (1, 1, TOPK, IN_TILES * 16)
