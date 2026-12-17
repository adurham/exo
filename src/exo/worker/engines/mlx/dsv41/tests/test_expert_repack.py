"""Tests for the per-rank expert repack (no MLX): records equal the rank cut of the checkpoint bit for bit, a miss costs one aligned read of about half the bytes, a repack
that does not match the checkpoint (other rank or world, other checkpoint, damaged or cut file) is refused and the reads fall back to the checkpoint, a partial repack
serves the layers it has, and the build stops at the free-space floor leaving what it finished valid."""

from __future__ import annotations

import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from exo.worker.engines.mlx.dsv41 import expert_repack as xr
from exo.worker.engines.mlx.dsv41.expert_source import ExpertSource
from exo.worker.engines.mlx.dsv41.tests._expert_fixture import write_checkpoint

IN_TILES, GU_TILES, N_EXPERTS = 6, 4, 12  # hidden 96, intermediate 64
FIELDS = ("gate", "up", "down", "gu_suh", "gu_svh", "dn_suh", "dn_svh")
LAYERS = [1, 2, 5, 6]
PACKED_BY_LAYER = {
    1: 48,
    2: 48,
    5: 32,
    6: 48,
}  # layer 5 is a 2-bit layer (32 words per tile), like layers 18-22 of the real checkpoint


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("ck")
    # one fixture checkpoint per bit width, merged into one directory is not supported by the helper: build two and merge the shards and the index
    a = write_checkpoint(
        path / "a",
        layers=[1, 2, 6],
        n_experts=N_EXPERTS,
        in_tiles=IN_TILES,
        gu_tiles=GU_TILES,
        packed=48,
        seed=11,
    )
    b = write_checkpoint(
        path / "b",
        layers=[5],
        n_experts=N_EXPERTS,
        in_tiles=IN_TILES,
        gu_tiles=GU_TILES,
        packed=32,
        seed=12,
    )
    del a, b
    out = path / "merged"
    out.mkdir()
    weight_map: dict[str, str] = {}
    for sub in ("a", "b"):
        for f in (path / sub).glob("*.safetensors"):
            shutil.copy(f, out / f"{sub}-{f.name}")
        idx = json.loads((path / sub / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        weight_map.update({k: f"{sub}-{v}" for k, v in idx.items()})
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    (out / "config.json").write_text(json.dumps({"hidden_size": IN_TILES * 16}))
    return out


def same(a, b) -> bool:
    return all(
        getattr(a, f).dtype == getattr(b, f).dtype
        and getattr(a, f).shape == getattr(b, f).shape
        and np.array_equal(getattr(a, f), getattr(b, f))
        for f in FIELDS
    )


def build_repack(
    ckpt: Path, out: Path, rank: int, world: int, layers=None, **kw
) -> dict:
    return xr.build(
        str(ckpt),
        str(out),
        rank=rank,
        world=world,
        layers=layers,
        log=lambda _m: None,
        **kw,
    )


# ------------------------------------------------------------------------------------------------------------------------------ the records
@pytest.mark.parametrize(("world", "rank"), [(2, 0), (2, 1), (1, 0), (4, 3)])
def test_every_record_equals_the_rank_cut_of_the_checkpoint(
    ckpt, tmp_path, world, rank
):
    build_repack(ckpt, tmp_path, rank, world)
    with (
        ExpertSource(str(ckpt), rank=rank, world=world) as plain,
        ExpertSource(
            str(ckpt),
            rank=rank,
            world=world,
            repack_dir=str(tmp_path),
            repack_strict=True,
        ) as rp,
    ):
        assert rp.repack is not None and rp.repack.layers == sorted(plain.layers)
        for layer in plain.layers:
            for e in range(N_EXPERTS):
                assert same(plain.read(layer, e), rp.read(layer, e)), (layer, e)
        assert (
            rp.repack.reads == len(plain.layers) * N_EXPERTS
        )  # every read came from the repack


def test_a_miss_is_one_aligned_read_of_about_half_the_bytes(ckpt, tmp_path):
    build_repack(ckpt, tmp_path, 0, 2)
    with (
        ExpertSource(str(ckpt), rank=0, world=2) as plain,
        ExpertSource(str(ckpt), rank=0, world=2, repack_dir=str(tmp_path)) as rp,
    ):
        for layer in (1, 5):
            g = plain.geometry(layer)
            lay = xr.layout_for(g)
            assert lay.stride % xr.ALIGN == 0 and lay.stride >= g.rank_bytes
            assert (
                lay.stride < g.rank_bytes + xr.ALIGN + 64 * 8
            )  # the slot's bytes, field alignment and the pad to 16 KiB, nothing else
            b0, r0 = rp.bytes_read, rp.reads
            rp.read(layer, 3)
            assert (rp.reads - r0, rp.bytes_read - b0) == (1, lay.stride)
            b1 = plain.bytes_read
            plain.read(layer, 3)
            assert (
                plain.bytes_read - b1 >= 2 * lay.payload * 0.9
            )  # the checkpoint read is the whole expert: about twice the rank's half
        # field offsets: 64-byte aligned, in record order, inside the stride
        offs = [f.offset for f in lay.fields]
        assert (
            offs == sorted(offs)
            and all(o % 64 == 0 for o in offs)
            and offs[-1] + lay.fields[-1].nbytes <= lay.stride
        )


def test_mixed_bit_widths_get_their_own_strides(ckpt, tmp_path):
    build_repack(ckpt, tmp_path, 1, 2)
    m = json.loads((tmp_path / xr.MANIFEST).read_text())
    assert (
        m["layers"]["5"]["geometry"]["packed"] == 32
        and m["layers"]["1"]["geometry"]["packed"] == 48
    )
    assert (
        m["layers"]["5"]["stride"] < m["layers"]["1"]["stride"]
        or m["layers"]["5"]["stride"] == xr.ALIGN * 1
    )  # tiny fixture: both fit one block
    assert all(
        Path(tmp_path / e["file"]).stat().st_size == e["bytes"]
        for e in m["layers"].values()
    )


def test_threads_read_the_same_bytes_and_the_counters_stay_exact(ckpt, tmp_path):
    build_repack(ckpt, tmp_path, 1, 2)
    ids = [(layer, e) for layer in (1, 2, 6) for e in range(N_EXPERTS)] * 4
    with (
        ExpertSource(str(ckpt), rank=1, world=2) as plain,
        ExpertSource(str(ckpt), rank=1, world=2, repack_dir=str(tmp_path)) as rp,
        ThreadPoolExecutor(8) as ex,
    ):
        got = list(ex.map(lambda k: rp.read(*k), ids))
        assert rp.reads == rp.repack.reads == len(ids)
        assert rp.bytes_read == rp.repack.bytes_read
        for (layer, e), g in zip(ids, got, strict=True):
            assert same(plain.read(layer, e), g)


# -------------------------------------------------------------------------------------------------------------------- partial repack, fallback
def test_a_partial_repack_serves_its_layers_and_the_rest_read_the_checkpoint(
    ckpt, tmp_path
):
    r = build_repack(ckpt, tmp_path, 0, 2, layers="1-2")
    assert r["built"] == [1, 2]
    with (
        ExpertSource(str(ckpt), rank=0, world=2) as plain,
        ExpertSource(str(ckpt), rank=0, world=2, repack_dir=str(tmp_path)) as rp,
    ):
        assert rp.repack.layers == [1, 2]
        for layer in plain.layers:
            for e in range(N_EXPERTS):
                assert same(plain.read(layer, e), rp.read(layer, e))
        assert (
            rp.repack.reads == 2 * N_EXPERTS
        )  # layers 5 and 6 came from the checkpoint
    # a second build adds the missing layers and keeps the finished ones as they are
    mtime = (tmp_path / "layer01.rank0of2.bin").stat().st_mtime_ns
    r2 = build_repack(ckpt, tmp_path, 0, 2)
    assert r2["kept"] == [1, 2] and r2["built"] == [5, 6]
    assert (tmp_path / "layer01.rank0of2.bin").stat().st_mtime_ns == mtime


@pytest.mark.parametrize(("rank", "world"), [(1, 2), (0, 4), (0, 1)])
def test_a_repack_of_another_rank_or_world_is_refused_and_reads_fall_back(
    ckpt, tmp_path, rank, world
):
    build_repack(ckpt, tmp_path, 0, 2)
    with ExpertSource(
        str(ckpt), rank=rank, world=world, repack_dir=str(tmp_path)
    ) as src:
        assert (
            src.repack.layers == []
            and "built for rank 0 of 2" in src.repack.status["problem"]
        )
        with ExpertSource(str(ckpt), rank=rank, world=world) as plain:
            assert same(plain.read(1, 4), src.read(1, 4))  # the checkpoint answers
        assert src.repack.reads == 0
    with pytest.raises(xr.RepackError, match="built for rank 0 of 2"):
        ExpertSource(
            str(ckpt),
            rank=rank,
            world=world,
            repack_dir=str(tmp_path),
            repack_strict=True,
        )


def test_a_repack_of_another_checkpoint_is_refused(ckpt, tmp_path):
    build_repack(ckpt, tmp_path / "rp", 0, 2)
    other = tmp_path / "other"
    shutil.copytree(ckpt, other)
    shard = sorted(other.glob("a-*.safetensors"))[0]
    os.utime(
        shard, ns=(1, 1)
    )  # a re-download or restore changes the mtime: the repack no longer binds
    with ExpertSource(
        str(other), rank=0, world=2, repack_dir=str(tmp_path / "rp")
    ) as src:
        assert (
            src.repack.layers == []
            and "not cut from this checkpoint" in src.repack.status["problem"]
        )
    idx = other / "model.safetensors.index.json"
    idx.write_text(idx.read_text() + " ")  # another index
    shutil.copystat(shard, shard)
    with ExpertSource(
        str(other), rank=0, world=2, repack_dir=str(tmp_path / "rp")
    ) as src2:
        assert src2.repack.layers == []


def test_a_cut_or_missing_layer_file_drops_only_that_layer(ckpt, tmp_path):
    build_repack(ckpt, tmp_path, 0, 2)
    os.truncate(tmp_path / "layer02.rank0of2.bin", 1000)
    (tmp_path / "layer06.rank0of2.bin").unlink()
    with ExpertSource(str(ckpt), rank=0, world=2, repack_dir=str(tmp_path)) as src:
        assert src.repack.layers == [1, 5]
        assert set(src.repack.status["refused"]) == {2, 6}
        with ExpertSource(str(ckpt), rank=0, world=2) as plain:
            for layer in plain.layers:
                assert same(plain.read(layer, 7), src.read(layer, 7))
    with pytest.raises(xr.RepackError):
        ExpertSource(
            str(ckpt), rank=0, world=2, repack_dir=str(tmp_path), repack_strict=True
        )


def test_no_manifest_and_a_wrong_format_are_refused(ckpt, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with ExpertSource(str(ckpt), repack_dir=str(empty)) as src:
        assert (
            src.repack.layers == []
            and "no manifest.json" in src.repack.status["problem"]
        )
    build_repack(ckpt, tmp_path / "rp", 0, 2)
    m = json.loads((tmp_path / "rp" / xr.MANIFEST).read_text())
    m["format"] = "something-else"
    (tmp_path / "rp" / xr.MANIFEST).write_text(json.dumps(m))
    with ExpertSource(
        str(ckpt), rank=0, world=2, repack_dir=str(tmp_path / "rp")
    ) as src:
        assert (
            src.repack.layers == [] and "something-else" in src.repack.status["problem"]
        )


def test_reads_out_of_range_still_fail_loudly(ckpt, tmp_path):
    build_repack(ckpt, tmp_path, 0, 2)
    with ExpertSource(str(ckpt), rank=0, world=2, repack_dir=str(tmp_path)) as src:
        with pytest.raises(IndexError):
            src.read(1, N_EXPERTS)
        with pytest.raises(IndexError):
            src.read(1, -1)
        with pytest.raises(KeyError):
            src.read(9, 0)


# ------------------------------------------------------------------------------------------------------------------------- build and verify
def test_verify_finds_a_flipped_byte_and_a_cut_file(ckpt, tmp_path):
    build_repack(ckpt, tmp_path, 1, 2)
    assert xr.verify(str(ckpt), str(tmp_path), log=lambda _m: None) == []
    assert xr.verify(str(ckpt), str(tmp_path), sha_only=True, log=lambda _m: None) == []
    p = tmp_path / "layer01.rank1of2.bin"
    raw = bytearray(p.read_bytes())
    raw[100] ^= 0x01
    p.write_bytes(bytes(raw))
    bad = xr.verify(str(ckpt), str(tmp_path), log=lambda _m: None)
    assert len(bad) == 1 and "layer 1" in bad[0]
    assert any(
        "layer 1" in b
        for b in xr.verify(
            str(ckpt), str(tmp_path), sha_only=True, layers="1", log=lambda _m: None
        )
    )
    os.truncate(tmp_path / "layer02.rank1of2.bin", 10)
    assert any(
        "layer 2" in b
        for b in xr.verify(str(ckpt), str(tmp_path), layers=[2], log=lambda _m: None)
    )


def test_the_build_stops_at_the_free_space_floor_and_keeps_what_it_finished(
    ckpt, tmp_path, monkeypatch
):
    real = shutil.disk_usage
    calls = {"n": 0}

    def fake(path):
        calls["n"] += 1
        u = real(path)
        free = (
            10**12 if calls["n"] <= 2 else 1000
        )  # room for two layers, then the disk is "full"
        return type(u)(u.total, u.total - free, free)

    monkeypatch.setattr(xr.shutil, "disk_usage", fake)
    with pytest.raises(xr.RepackAbortError, match="free"):
        build_repack(ckpt, tmp_path, 0, 2)
    m = json.loads((tmp_path / xr.MANIFEST).read_text())
    assert sorted(map(int, m["layers"])) == [1, 2]
    assert not list(tmp_path.glob("*.tmp"))
    monkeypatch.undo()
    with ExpertSource(str(ckpt), rank=0, world=2, repack_dir=str(tmp_path)) as src:
        assert src.repack.layers == [1, 2]  # the partial repack is usable as it is
    assert xr.verify(str(ckpt), str(tmp_path), log=lambda _m: None) == []


def test_a_build_into_a_directory_of_another_rank_needs_force(ckpt, tmp_path):
    build_repack(ckpt, tmp_path, 0, 2, layers="1")
    with pytest.raises(xr.RepackError, match="--force"):
        build_repack(ckpt, tmp_path, 1, 2, layers="1")
    build_repack(ckpt, tmp_path, 1, 2, layers="1", force=True)
    m = json.loads((tmp_path / xr.MANIFEST).read_text())
    assert (m["rank"], sorted(m["layers"])) == (1, ["1"]) and not (
        tmp_path / "layer01.rank0of2.bin"
    ).exists()


def test_layer_lists():
    assert xr.parse_layers("10-12,20", range(40)) == [10, 11, 12, 20]
    assert xr.parse_layers(None, [3, 1, 2]) == [1, 2, 3] and xr.parse_layers(
        "", [3, 1]
    ) == [1, 3]
    assert xr.parse_layers([5, 3, 3], range(10)) == [3, 5]
    with pytest.raises(ValueError, match="no routed experts"):
        xr.parse_layers("1-3", [1, 2])
    with pytest.raises(ValueError, match="bad layer list"):
        xr.parse_layers("a-b", [1])


def test_the_command_line(ckpt, tmp_path, capsys):
    assert (
        xr.main(
            [
                "build",
                "--model-dir",
                str(ckpt),
                "--out",
                str(tmp_path),
                "--rank",
                "0",
                "--world",
                "2",
                "--layers",
                "1-2",
                "--workers",
                "2",
            ]
        )
        == 0
    )
    assert "built 2 layer(s)" in capsys.readouterr().out
    assert xr.main(["verify", "--model-dir", str(ckpt), "--out", str(tmp_path)]) == 0
    assert (
        xr.main(
            [
                "status",
                "--model-dir",
                str(ckpt),
                "--out",
                str(tmp_path),
                "--rank",
                "0",
                "--world",
                "2",
            ]
        )
        == 0
    )
    assert (
        xr.main(
            [
                "status",
                "--model-dir",
                str(ckpt),
                "--out",
                str(tmp_path),
                "--rank",
                "1",
                "--world",
                "2",
            ]
        )
        == 1
    )  # another rank
    assert (
        xr.main(
            [
                "build",
                "--model-dir",
                str(ckpt),
                "--out",
                str(tmp_path),
                "--rank",
                "1",
                "--world",
                "2",
            ]
        )
        == 2
    )  # refuses without --force


def test_a_manifest_that_disagrees_with_the_checkpoint_is_refused_layer_by_layer(
    ckpt, tmp_path
):
    build_repack(ckpt, tmp_path, 0, 2)
    m = json.loads((tmp_path / xr.MANIFEST).read_text())
    m["layers"]["1"]["geometry"]["packed"] = (
        32  # another bit width than the checkpoint's layer 1
    )
    m["layers"]["2"]["n_experts"] = N_EXPERTS + 1
    m["layers"]["5"]["stride"] = m["layers"]["5"]["stride"] + xr.ALIGN
    (tmp_path / xr.MANIFEST).write_text(json.dumps(m))
    with ExpertSource(str(ckpt), rank=0, world=2, repack_dir=str(tmp_path)) as src:
        assert src.repack.layers == [6]
        assert set(src.repack.status["refused"]) == {1, 2, 5}
        assert (
            "geometry" in src.repack.status["refused"][1]
            and "stride" in src.repack.status["refused"][5]
        )


def test_a_build_that_writes_wrong_records_is_caught_by_its_own_comparison(
    ckpt, tmp_path, monkeypatch
):
    real = xr.pack_record

    def broken(buf, t, lay):
        real(buf, t, lay)
        f = lay.fields[2]  # the down trellis: one bit flipped in every record
        buf[f.offset + 5] ^= 0x01

    monkeypatch.setattr(xr, "pack_record", broken)
    with pytest.raises(xr.RepackError, match="differs from the checkpoint"):
        build_repack(ckpt, tmp_path, 0, 2, layers="1")
    assert "1" not in json.loads(
        (tmp_path / xr.MANIFEST).read_text()
        if (tmp_path / xr.MANIFEST).exists()
        else "{}"
    ).get("layers", {})


def test_the_free_space_floor_counts_the_layer_it_is_about_to_write(
    ckpt, tmp_path, monkeypatch
):
    real = shutil.disk_usage

    def fake(path):
        u = real(path)
        free = 4 * xr.ALIGN  # less than one layer (12 records of 16 KiB)
        return type(u)(u.total, u.total - free, free)

    monkeypatch.setattr(xr.shutil, "disk_usage", fake)
    with pytest.raises(xr.RepackAbortError):
        build_repack(ckpt, tmp_path, 0, 2, layers="1", min_free_gib=0.0)
    assert not (tmp_path / "layer01.rank0of2.bin").exists()
