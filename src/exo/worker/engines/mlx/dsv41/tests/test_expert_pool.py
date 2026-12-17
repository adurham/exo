"""GPU tests for the pooled experts: the pooled ``EXL3SwitchGLU`` must give BIT-IDENTICAL output to the real full stack built by ``mlx_lm``'s own loader, for
decode (1 row), the speculative verify (2-8 rows) and prefill (> 8 rows, on the pool alone and on the shared scratch), through hundreds of calls with misses and
evictions, for the whole model and for each tensor-parallel rank, at 3 bits per weight (35 layers of the 1214 checkpoint) and at 2 (layers 18-22).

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

IN_TILES, GU_TILES = (
    16,
    16,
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


@pytest.fixture(scope="module", params=[48, 32], ids=["3bit", "2bit"])
def ckpt(request, tmp_path_factory):
    path = tmp_path_factory.mktemp(f"exl3ck{request.param}")
    write_checkpoint(
        path,
        layers=[0, 1],
        n_experts=N_EXPERTS,
        in_tiles=IN_TILES,
        gu_tiles=GU_TILES,
        packed=request.param,
        seed=7,
    )
    return str(path)


def draw(
    rng: np.random.Generator, rows: int, hot: np.ndarray, cap: int | None = SLOTS
) -> np.ndarray:
    """(1, rows, TOPK) router-like indices: skewed toward a hot set, distinct within a row, at most ``cap`` distinct experts per call (None: no cap)."""
    while True:
        out = np.empty((rows, TOPK), np.int64)
        for r in range(rows):
            pool = hot if rng.random() < 0.7 else np.arange(N_EXPERTS)
            out[r] = rng.choice(pool, TOPK, replace=False)
        if cap is None or len(np.unique(out)) <= cap:
            return out[None]


def run_pair(mx, full, pooled, rng, rows, idx):
    x = mx.array(rng.standard_normal((1, rows, IN_TILES * 16)).astype(np.float16))
    want = full(x, mx.array(idx.astype(np.int32)))
    got = pooled(x, mx.array(idx.astype(np.int32)))
    mx.eval(want, got)
    assert got.shape == want.shape
    assert got.dtype == want.dtype
    return float(
        mx.max(mx.abs(want.astype(mx.float32) - got.astype(mx.float32))).item()
    )


def assert_slots_hold_their_experts(src, pooled, tag, layer=1):
    for e, slot in pooled.resident().items():
        want_t = src.read(layer, e)
        got_t = pooled.slot_tensors(slot)
        for name in FIELDS:
            assert np.array_equal(got_t[name], getattr(want_t, name)), (
                tag,
                e,
                slot,
                name,
            )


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
            plan = [1] * 60 + [2, 3, 4, 5, 6, 7, 8] * 6 + [9, 12, 16] * 4
            for calls, rows in enumerate(plan):
                diff = run_pair(mx, full, pooled, rng, rows, draw(rng, rows, hot))
                assert diff == 0.0, (
                    f"world={world} rank={rank} rows={rows} call {calls}: max abs diff {diff:.3g}"
                )
            cache = pooled.cache
            assert cache.misses > SLOTS
            assert cache.evictions > 0  # the run really cycled the pool
            assert cache.hits > 0
            cache.validate()
            assert_slots_hold_their_experts(src, pooled, (world, rank))
            assert pooled.stats.misses == cache.misses
            assert pooled.stats.bytes_read > 0
            # the per-expert counters add up to the totals (they select what is worth repacking and replay policies)
            assert int(pooled.stats.miss_by_expert.sum()) == pooled.stats.misses
            assert int(pooled.stats.lookup_by_expert.sum()) == pooled.stats.resolved
            assert (pooled.stats.miss_by_expert <= pooled.stats.lookup_by_expert).all()


@pytest.mark.slow
@pytest.mark.parametrize("world", [1, 2])
def test_a_pool_over_a_repack_is_bit_identical_to_the_full_stack(
    mx, ckpt, world, tmp_path
):
    """The same run as above with every expert read from the per-rank repack: decode, verify and prefill (rows > 8 go through the pool in rounds)."""
    from mlx_lm.models.exl3.loader import Exl3Checkpoint, load_experts

    from exo.worker.engines.mlx.dsv41 import expert_repack
    from exo.worker.engines.mlx.dsv41.expert_pool import PooledExperts

    rng = np.random.default_rng(100 + world)
    for rank in range(world):
        rp = tmp_path / f"rank{rank}"
        expert_repack.build(
            ckpt, str(rp), rank=rank, world=world, log=lambda _m: None, nocache=False
        )
        with Exl3Checkpoint(ckpt) as ck:
            full = load_experts(ck, 1, rank=rank, world=world)
        with ExpertSource(
            ckpt,
            rank=rank,
            world=world,
            nocache=False,
            repack_dir=str(rp),
            repack_strict=True,
        ) as src:
            pooled = PooledExperts(src, 1, SLOTS, protected_share=0.5)
            hot = rng.choice(N_EXPERTS, 30, replace=False)
            plan = [1] * 60 + [2, 3, 4, 5, 6, 7, 8] * 6 + [9, 12, 16] * 4
            for calls, rows in enumerate(plan):
                diff = run_pair(mx, full, pooled, rng, rows, draw(rng, rows, hot))
                assert diff == 0.0, (
                    f"world={world} rank={rank} rows={rows} call {calls}: max abs diff {diff:.3g}"
                )
            assert pooled.cache.misses > SLOTS and pooled.cache.evictions > 0
            pooled.cache.validate()
            assert_slots_hold_their_experts(src, pooled, (world, rank))
            # every read of this run was served by the repack, one aligned record each
            assert src.repack.reads == src.reads > 0
            assert src.repack.bytes_read == src.bytes_read
            lay = expert_repack.layout_for(src.geometry(1))
            assert src.bytes_read == src.reads * lay.stride


@pytest.mark.slow
@pytest.mark.parametrize("world", [1, 2])
def test_prefill_on_the_scratch_is_bit_identical_and_leaves_the_pool_alone(
    mx, ckpt, world
):
    from mlx_lm.models.exl3.loader import Exl3Checkpoint, load_experts

    from exo.worker.engines.mlx.dsv41.expert_pool import (
        PooledExperts,
        ScratchProvider,
    )

    rng = np.random.default_rng(100 + world)
    for rank in range(world):
        with Exl3Checkpoint(ckpt) as ck:
            full = load_experts(ck, 1, rank=rank, world=world)
        with ExpertSource(ckpt, rank=rank, world=world, nocache=False) as src:
            pooled = PooledExperts(
                src,
                1,
                SLOTS,
                protected_share=0.5,
                scratch=ScratchProvider(),
                read_workers=3,
                prefill="scratch",
            )
            hot = rng.choice(N_EXPERTS, 30, replace=False)
            for _ in range(40):  # warm the pool with decode traffic
                rows = int(rng.choice([1, 1, 1, 4]))
                assert (
                    run_pair(mx, full, pooled, rng, rows, draw(rng, rows, hot)) == 0.0
                )
            sizes = (
                9,
                16,
                40,
                64,
                100,
                128,
            )  # the bigger chunks touch (nearly) all 96 experts: more than the 64 slots, which the pool alone refuses
            for rows in sizes:
                idx = draw(rng, rows, hot, cap=None)
                uniq = {int(e) for e in np.unique(idx)}
                resident_before = pooled.resident()
                cache = pooled.cache
                counters = (
                    cache.hits,
                    cache.misses,
                    cache.evictions,
                    cache.first_touch,
                )
                st = pooled.stats
                copied0, read0, reads0 = st.prefill_copied, st.prefill_read, src.reads
                diff = run_pair(mx, full, pooled, rng, rows, idx)
                assert diff == 0.0, (
                    f"world={world} rank={rank} rows={rows}: max abs diff {diff:.3g}"
                )
                # the pool and its cache are exactly as they were: a prompt never flushes the decode working set
                assert pooled.resident() == resident_before
                assert (
                    cache.hits,
                    cache.misses,
                    cache.evictions,
                    cache.first_touch,
                ) == counters
                # resident experts were copied on the GPU, the others read from NVMe, each exactly once
                n_res = len(uniq & set(resident_before))
                assert st.prefill_copied - copied0 == n_res
                assert st.prefill_read - read0 == len(uniq) - n_res
                assert src.reads - reads0 == len(uniq) - n_res
            assert pooled.stats.prefill_calls == len(sizes)
            assert (
                pooled.stats.prefill_copied > 0
            )  # the pool really supplied part of the scratch
            assert pooled.stats.prefill_read > 0
            for _ in range(20):  # decode afterwards is still bit-identical
                assert run_pair(mx, full, pooled, rng, 1, draw(rng, 1, hot)) == 0.0
            pooled.cache.validate()
            assert_slots_hold_their_experts(src, pooled, (world, rank))


@pytest.mark.slow
@pytest.mark.parametrize("world", [1, 2])
def test_prefill_through_the_pool_is_bit_identical_and_warms_the_pool(mx, ckpt, world):
    """Chunks of 9-128 rows need more experts than the pool has slots; the pool runs them in rounds and ends up holding what the chunk used."""
    from mlx_lm.models.exl3.loader import Exl3Checkpoint, load_experts

    from exo.worker.engines.mlx.dsv41.expert_pool import PooledExperts

    rng = np.random.default_rng(300 + world)
    for rank in range(world):
        with Exl3Checkpoint(ckpt) as ck:
            full = load_experts(ck, 1, rank=rank, world=world)
        with ExpertSource(ckpt, rank=rank, world=world, nocache=False) as src:
            pooled = PooledExperts(src, 1, SLOTS, protected_share=0.5, read_workers=3)
            assert pooled._scratch is None  # no scratch stacks at all
            cache, st = pooled.cache, pooled.stats
            hot = rng.choice(N_EXPERTS, 30, replace=False)
            for step, rows in enumerate(
                (9, 64, 128, 40, 100, 16, 128)
            ):  # the first chunks meet a cold pool: several rounds
                idx = draw(rng, rows, hot, cap=None)
                uniq = {int(e) for e in np.unique(idx)}
                held_before = set(pooled.resident()) & uniq
                counters = (cache.hits, cache.misses, st.calls, st.misses)
                reads0, pcalls0, pread0, pcopied0 = (
                    src.reads,
                    st.prefill_calls,
                    st.prefill_read,
                    st.prefill_copied,
                )
                diff = run_pair(mx, full, pooled, rng, rows, idx)
                assert diff == 0.0, (
                    f"world={world} rank={rank} step {step} rows={rows}: max abs diff {diff:.3g}"
                )
                # the chunk's traffic is booked as prefill, not as decode hits/misses
                assert (cache.hits, cache.misses, st.calls, st.misses) == counters
                assert st.prefill_calls == pcalls0 + 1
                assert st.prefill_copied - pcopied0 == len(
                    held_before
                )  # served in place
                # every expert of the chunk the pool did not hold is read exactly once, none twice, and every read is counted
                assert st.prefill_read - pread0 == len(uniq) - len(held_before)
                assert src.reads - reads0 == st.prefill_read - pread0
                # the pool is consistent and holds the right bytes
                cache.validate()
                assert_slots_hold_their_experts(src, pooled, (world, rank, step))
                # ... and it now holds what the chunk used: when the chunk needed at least a pool's worth, every resident expert is one of its experts
                if len(uniq) >= SLOTS:
                    assert set(pooled.resident()) <= uniq
            assert st.prefill_calls == 7
            assert int(st.prefill_miss_by_expert.sum()) == st.prefill_read
            # decode afterwards is still bit-identical and finds the chunk's experts in the pool
            for _ in range(20):
                assert run_pair(mx, full, pooled, rng, 1, draw(rng, 1, hot)) == 0.0
            cache.validate()


@pytest.mark.slow
def test_prefill_through_an_empty_pool_takes_several_rounds(mx, ckpt):
    """A cold pool and a chunk of 96 distinct experts (pool: 64 slots): two rounds, same bytes as the full stack, nothing evicted that the chunk still needed."""
    from mlx_lm.models.exl3.loader import Exl3Checkpoint, load_experts

    from exo.worker.engines.mlx.dsv41.expert_pool import PooledExperts

    rng = np.random.default_rng(5)
    idx = np.stack(
        [np.arange(r * TOPK, (r + 1) * TOPK) % N_EXPERTS for r in range(40)]
    )  # 40 rows touching all 96 experts
    for r in range(40):  # expert 7 in EVERY row: by far the busiest
        if 7 not in idx[r]:
            idx[r, 0] = 7
    idx = idx[None]
    assert (
        len({int(e) for e in np.unique(idx)}) > SLOTS
    )  # more than one round on a cold pool
    with Exl3Checkpoint(ckpt) as ck:
        full = load_experts(ck, 0, rank=0, world=1)
    with ExpertSource(ckpt, nocache=False) as src:
        pooled = PooledExperts(src, 0, SLOTS)
        assert run_pair(mx, full, pooled, rng, 40, idx) == 0.0
        n_used = len({int(e) for e in np.unique(idx)})
        assert pooled.stats.prefill_read == n_used  # every expert read exactly once
        assert pooled.stats.prefill_copied == 0
        assert len(pooled.cache) == SLOTS  # the pool is full of the chunk's experts
        assert (
            7 in pooled.resident()
        )  # the busiest expert loads last, so it is still there
        pooled.cache.validate()
        assert_slots_hold_their_experts(src, pooled, "cold", layer=0)
        # the same chunk again: what the pool holds is served in place, only the rest is read
        r0 = src.reads
        assert run_pair(mx, full, pooled, rng, 40, idx) == 0.0
        assert pooled.stats.prefill_copied >= SLOTS - 1
        assert src.reads - r0 == pooled.stats.prefill_read - n_used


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


@pytest.mark.slow
def test_one_scratch_provider_serves_layers_of_different_bit_widths(mx, tmp_path):
    """The 1214 checkpoint has 3-bit layers and five 2-bit ones (18-22); one provider must hold a scratch per bit width and use the right one."""
    from mlx_lm.models.exl3.loader import Exl3Checkpoint, load_experts

    from exo.worker.engines.mlx.dsv41.expert_pool import (
        PooledExperts,
        ScratchProvider,
    )

    provider = ScratchProvider()
    rng = np.random.default_rng(9)
    for packed in (48, 32, 48):
        ck_dir = tmp_path / f"c{packed}"
        if not ck_dir.exists():
            write_checkpoint(
                ck_dir,
                layers=[0],
                n_experts=N_EXPERTS,
                in_tiles=IN_TILES,
                gu_tiles=GU_TILES,
                packed=packed,
                seed=packed,
            )
        with Exl3Checkpoint(str(ck_dir)) as ck:
            full = load_experts(ck, 0, rank=0, world=1)
        with ExpertSource(str(ck_dir), nocache=False) as src:
            pooled = PooledExperts(src, 0, SLOTS, scratch=provider, prefill="scratch")
            idx = draw(rng, 60, np.arange(N_EXPERTS), cap=None)
            assert run_pair(mx, full, pooled, rng, 60, idx) == 0.0
            assert pooled.stats.prefill_calls == 1
    assert (
        len(provider._by_geometry) == 2
    )  # one scratch per bit width, the third layer reused the first one's
