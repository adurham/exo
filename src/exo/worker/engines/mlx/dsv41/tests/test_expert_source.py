"""Tests for the per-expert reader (no MLX): the rank cut equals independent slicing of the raw tensors, one read per expert on the real layout, the per-tensor
fallback on a scattered layout, the 16 KiB aligned uncached path, and loud failures."""

from __future__ import annotations

import os

import numpy as np
import pytest

from exo.worker.engines.mlx.dsv41.expert_source import ExpertGeometry, ExpertSource
from exo.worker.engines.mlx.dsv41.tests._expert_fixture import write_checkpoint

IN_TILES, GU_TILES, PACKED, N_EXPERTS = 6, 4, 48, 12  # hidden 96, intermediate 64


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    path = tmp_path_factory.mktemp("ck")
    raw = write_checkpoint(
        path,
        layers=[1, 2, 5],
        n_experts=N_EXPERTS,
        in_tiles=IN_TILES,
        gu_tiles=GU_TILES,
        packed=PACKED,
        seed=3,
        layers_per_shard=2,
    )
    return path, raw


def expect(raw, rank, world):
    """The rank cut written out independently, straight from the definition in loader._slice_intermediate."""
    hpt, kpt = GU_TILES // world, GU_TILES // world
    t0, t1, k0, k1 = rank * hpt, (rank + 1) * hpt, rank * kpt, (rank + 1) * kpt
    return dict(
        gate=raw["w1.trellis"][:, t0:t1, :],
        up=raw["w3.trellis"][:, t0:t1, :],
        down=raw["w2.trellis"][k0:k1, :, :],
        gu_suh=np.stack([raw["w1.suh"], raw["w3.suh"]]),
        gu_svh=np.concatenate(
            [raw["w1.svh"][t0 * 16 : t1 * 16], raw["w3.svh"][t0 * 16 : t1 * 16]]
        ),
        dn_suh=raw["w2.suh"][k0 * 16 : k1 * 16],
        dn_svh=raw["w2.svh"],
    )


@pytest.mark.parametrize("world", [1, 2, 4])
@pytest.mark.parametrize("nocache", [False, True])
def test_every_rank_cut_equals_the_definition(ckpt, world, nocache):
    path, raw = ckpt
    for rank in range(world):
        with ExpertSource(str(path), rank=rank, world=world, nocache=nocache) as src:
            for layer in (1, 2, 5):
                for e in (0, 1, 7, N_EXPERTS - 1):
                    got = src.read(layer, e)
                    for name, want in expect(raw[(layer, e)], rank, world).items():
                        a = getattr(got, name)
                        assert a.dtype == want.dtype and a.shape == want.shape, (
                            name,
                            a.shape,
                            want.shape,
                        )
                        assert np.array_equal(a, want), (world, rank, layer, e, name)


def test_geometry_and_discovery(ckpt):
    path, _ = ckpt
    with ExpertSource(str(path), rank=1, world=2) as src:
        assert src.layers == [1, 2, 5]
        assert src.n_experts(2) == N_EXPERTS
        g = src.geometry(5)
        assert (g.in_tiles, g.gu_tiles, g.hid_tiles, g.dn_tiles, g.packed) == (
            IN_TILES,
            GU_TILES,
            GU_TILES,
            IN_TILES,
            PACKED,
        )
        assert (g.hpt, g.kpt, g.hidden, g.rank_inter) == (2, 2, 96, 32)
        # gate+up (2 * 6 * 2 * 48 * 2 B) + down (2 * 6 * 48 * 2 B) + signs ((2*96 + 2*32 + 32 + 96) * 2 B)
        assert (
            g.rank_bytes
            == 2 * 6 * 2 * 48 * 2 + 2 * 6 * 48 * 2 + (2 * 96 + 2 * 32 + 32 + 96) * 2
        )


def test_one_read_per_expert_on_the_real_layout_and_nine_on_a_scattered_one(tmp_path):
    write_checkpoint(
        tmp_path / "real",
        layers=[0],
        n_experts=N_EXPERTS,
        in_tiles=IN_TILES,
        gu_tiles=GU_TILES,
        packed=PACKED,
        seed=1,
    )
    write_checkpoint(
        tmp_path / "scat",
        layers=[0],
        n_experts=N_EXPERTS,
        in_tiles=IN_TILES,
        gu_tiles=GU_TILES,
        packed=PACKED,
        seed=1,
        scatter=True,
    )
    with (
        ExpertSource(str(tmp_path / "real"), nocache=False) as a,
        ExpertSource(str(tmp_path / "scat"), nocache=False) as b,
    ):
        for e in range(N_EXPERTS):
            x, y = a.read(0, e), b.read(0, e)
            for name in ("gate", "up", "down", "gu_suh", "gu_svh", "dn_suh", "dn_svh"):
                assert np.array_equal(getattr(x, name), getattr(y, name)), (e, name)
        assert a.reads == N_EXPERTS  # one range per expert
        assert b.reads == 9 * N_EXPERTS  # one per needed tensor
        per_expert = sum(
            int(np.prod(t.shape)) * t.dtype.itemsize
            for t in write_checkpoint(
                tmp_path / "ref",
                layers=[0],
                n_experts=1,
                in_tiles=IN_TILES,
                gu_tiles=GU_TILES,
                packed=PACKED,
                seed=1,
            )[(0, 0)].values()
        )
        assert a.bytes_read <= N_EXPERTS * (
            per_expert + 4
        )  # the range plus the three 4-byte flags between the tensors, nothing else


def test_uncached_reads_are_aligned_and_cover_the_range(ckpt):
    path, raw = ckpt
    with ExpertSource(str(path), nocache=True) as src:
        sizes = []
        for e in range(N_EXPERTS):
            before = src.bytes_read
            src.read(2, e)
            sizes.append(src.bytes_read - before)
        shard_size = os.path.getsize(
            path / src._index["layers.2.ffn.experts.0.w1.trellis"]
        )
        # every read is a whole number of 16 KiB blocks, except the one clipped by the end of the file, and covers at least the expert's own bytes
        assert sum(n % 16384 != 0 for n in sizes) <= 1, (sizes, shard_size)
        assert (
            min(sizes) >= 2 * IN_TILES * GU_TILES * PACKED * 2
        )  # at least gate + up of the full expert


def test_wrong_requests_and_damage_fail_loudly(tmp_path):
    write_checkpoint(
        tmp_path / "c",
        layers=[0],
        n_experts=4,
        in_tiles=IN_TILES,
        gu_tiles=GU_TILES,
        packed=PACKED,
    )
    with ExpertSource(str(tmp_path / "c"), nocache=False) as src:
        with pytest.raises(IndexError):
            src.read(0, 4)
        with pytest.raises(IndexError):
            src.read(0, -1)
        with pytest.raises(KeyError):
            src.read(9, 0)  # no such layer
    with pytest.raises(ValueError, match="must divide"):
        ExpertSource(str(tmp_path / "c"), rank=0, world=3).geometry(
            0
        )  # 4 tiles do not split three ways
    with pytest.raises(ValueError, match="out of range"):
        ExpertGeometry(1, 4, 4, 1, 48, world=2, rank=2)
    shard = next((tmp_path / "c").glob("*.safetensors"))
    os.truncate(shard, os.path.getsize(shard) - 100)  # the last tensors are cut off
    with (
        ExpertSource(str(tmp_path / "c"), nocache=False) as src,
        pytest.raises(OSError, match="short read"),
    ):
        for e in range(4):
            src.read(0, e)


def test_an_empty_checkpoint_is_refused(tmp_path):
    (tmp_path / "e").mkdir()
    (tmp_path / "e" / "model.safetensors.index.json").write_text(
        '{"weight_map": {"layers.0.attn.q": "a"}}'
    )
    with pytest.raises(KeyError, match="no routed expert"):
        ExpertSource(str(tmp_path / "e"))


def test_concurrent_reads_return_the_same_bytes_and_the_counters_stay_exact(ckpt):
    from concurrent.futures import ThreadPoolExecutor

    path, raw = ckpt
    ids = [
        (layer, e) for layer in (1, 2) for e in range(N_EXPERTS)
    ] * 3  # repeats: the same range read from several threads at once
    with ExpertSource(str(path), rank=1, world=2, nocache=True) as seq:
        for layer, e in ids:
            seq.read(layer, e)
        want_reads, want_bytes = seq.reads, seq.bytes_read
    with (
        ExpertSource(str(path), rank=1, world=2, nocache=True) as par,
        ThreadPoolExecutor(8) as ex,
    ):
        out = list(ex.map(lambda k: par.read(*k), ids))
        assert par.reads == want_reads == len(ids)
        assert par.bytes_read == want_bytes
    for (layer, e), got in zip(ids, out, strict=True):
        for name, want in expect(raw[(layer, e)], 1, 2).items():
            assert np.array_equal(getattr(got, name), want), (layer, e, name)
