"""Tests for the streaming switch (no MLX, no checkpoint): the environment settings, the hook is pointed at a factory only while the model is built, the factory shares
one source per (rank, world) and refuses a pool larger than the layer, and the statistics add up over pooled layers only."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from exo.worker.engines.mlx.dsv41 import expert_pool, expert_source, expert_stream
from exo.worker.engines.mlx.dsv41.expert_stream import (
    StreamSettings,
    collect_stream_stats,
    make_experts_factory,
    start_stats_reporter,
    stream_settings,
    streamed_experts,
)


def test_off_unless_slots_are_set():
    for env in (
        {},
        {"EXO_DSV41_STREAM_SLOTS": ""},
        {"EXO_DSV41_STREAM_SLOTS": "  "},
        {"EXO_DSV41_STREAM_SLOTS": "0"},
    ):
        assert stream_settings(env).slots == 0


def test_settings_and_their_validation():
    assert stream_settings({"EXO_DSV41_STREAM_SLOTS": "226"}) == StreamSettings(
        226, 0.7, True, 4, "pool"
    )
    got = stream_settings(
        {
            "EXO_DSV41_STREAM_SLOTS": "64",
            "EXO_DSV41_STREAM_PROTECTED_SHARE": "0",
            "EXO_DSV41_STREAM_NOCACHE": "0",
            "EXO_DSV41_STREAM_READ_WORKERS": "1",
            "EXO_DSV41_STREAM_PREFILL": "scratch",
        }
    )
    assert got == StreamSettings(64, 0.0, False, 1, "scratch")
    for bad in (
        {"EXO_DSV41_STREAM_SLOTS": "abc"},
        {"EXO_DSV41_STREAM_SLOTS": "63"},
        {"EXO_DSV41_STREAM_SLOTS": "-5"},
    ):
        with pytest.raises(ValueError):
            stream_settings(bad)
    for key, value in (
        ("EXO_DSV41_STREAM_PROTECTED_SHARE", "0.95"),
        ("EXO_DSV41_STREAM_PROTECTED_SHARE", "-0.1"),
        ("EXO_DSV41_STREAM_PROTECTED_SHARE", "x"),
        ("EXO_DSV41_STREAM_READ_WORKERS", "0"),
        ("EXO_DSV41_STREAM_READ_WORKERS", "65"),
        ("EXO_DSV41_STREAM_READ_WORKERS", "many"),
        ("EXO_DSV41_STREAM_PREFILL", "yes"),
        ("EXO_DSV41_STREAM_PREFILL", "0"),
    ):
        with pytest.raises(ValueError):
            stream_settings({"EXO_DSV41_STREAM_SLOTS": "100", key: value})


def test_the_hook_is_set_only_while_the_model_is_built_and_always_restored():
    build = SimpleNamespace(EXPERTS_FACTORY="before")
    env = {"EXO_DSV41_STREAM_SLOTS": "100"}
    with streamed_experts(build, "/m", env) as slots:
        assert slots == 100
        assert callable(build.EXPERTS_FACTORY)
    assert build.EXPERTS_FACTORY == "before"
    with pytest.raises(KeyError), streamed_experts(build, "/m", env):
        assert callable(build.EXPERTS_FACTORY)
        raise KeyError("the build failed")
    assert build.EXPERTS_FACTORY == "before"  # restored even when the build raises
    with streamed_experts(
        build, "/m", {}
    ) as off:  # streaming off: the hook is never touched
        assert off == 0
        assert build.EXPERTS_FACTORY == "before"


def test_an_mlx_lm_without_the_hook_is_refused_loudly_only_when_streaming_is_asked_for():
    old = SimpleNamespace()  # no EXPERTS_FACTORY attribute
    with streamed_experts(old, "/m", {}):
        pass
    with (
        pytest.raises(RuntimeError, match="EXPERTS_FACTORY"),
        streamed_experts(old, "/m", {"EXO_DSV41_STREAM_SLOTS": "100"}),
    ):
        pass


class FakeSource:
    made: list = []

    summary: dict | None = None
    layers = list(range(40))

    def __init__(
        self, model_dir, *, rank, world, nocache, repack_dir=None, repack_strict=False
    ):
        self.args = (model_dir, rank, world, nocache)
        self.repack_args = (repack_dir, repack_strict)
        FakeSource.made.append(self)

    def n_experts(self, layer):
        return 384

    def repack_summary(self):
        return FakeSource.summary


class FakePool:
    def __init__(
        self, source, layer, slots, *, protected_share, scratch, read_workers, prefill
    ):
        self.source, self.layer, self.slots, self.protected_share = (
            source,
            layer,
            slots,
            protected_share,
        )
        self.scratch, self.read_workers, self.prefill = scratch, read_workers, prefill


def test_the_factory_shares_one_source_per_rank_and_one_scratch_and_checks_the_pool_fits(
    monkeypatch,
):
    FakeSource.made = []
    monkeypatch.setattr(expert_source, "ExpertSource", FakeSource)
    monkeypatch.setattr(expert_pool, "PooledExperts", FakePool)
    f = make_experts_factory("/model", StreamSettings(226, 0.5, False, 8, "scratch"))
    a, b = f(None, 3, 0, 2), f(None, 4, 0, 2)
    assert a.source is b.source
    assert len(FakeSource.made) == 1
    assert FakeSource.made[0].args == ("/model", 0, 2, False)
    assert (a.layer, b.layer, a.slots, a.protected_share, a.read_workers) == (
        3,
        4,
        226,
        0.5,
        8,
    )
    assert a.scratch is b.scratch
    assert isinstance(a.scratch, expert_pool.ScratchProvider)
    assert a.prefill == "scratch"
    other = f(
        None, 3, 1, 2
    )  # the other rank gets its own source (and shares the scratch provider: it is per process)
    assert other.source is not a.source
    assert len(FakeSource.made) == 2
    with pytest.raises(ValueError, match="fewer than"):
        make_experts_factory("/model", StreamSettings(400))(None, 3, 0, 2)
    pooled = make_experts_factory("/model", StreamSettings(100))(None, 3, 0, 2)
    assert (
        pooled.scratch is None
    )  # the default prefill goes through the pool: no scratch stacks at all
    assert pooled.prefill == "pool"


def _pool(
    hits,
    misses,
    first,
    evict,
    calls,
    read,
    write,
    sync,
    nbytes,
    prefill=(0, 0, 0, 0, 0.0, 0.0),
    slots=226,
):
    pcalls, pexperts, pcopied, pread, pread_s, pwrite_s = prefill
    return SimpleNamespace(
        slots=slots,
        cache=SimpleNamespace(
            hits=hits, misses=misses, first_touch=first, evictions=evict
        ),
        stats=SimpleNamespace(
            lookup_by_expert=np.array([3, 0, 2], np.int32),
            miss_by_expert=np.array([1, 0, 1], np.int32),
            calls=calls,
            read_s=read,
            write_s=write,
            sync_s=sync,
            bytes_read=nbytes,
            prefill_hits=0,
            prefill_misses=0,
            prefill_miss_by_expert=np.array([0, 1, 0], np.int32),
            prefill_calls=pcalls,
            prefill_experts=pexperts,
            prefill_copied=pcopied,
            prefill_read=pread,
            prefill_read_s=pread_s,
            prefill_write_s=pwrite_s,
        ),
    )


def test_stats_add_up_over_pooled_layers_and_ignore_resident_ones():
    resident = SimpleNamespace(
        ffn=SimpleNamespace(experts=SimpleNamespace(_sg=object()))
    )  # a stock stacked layer
    dense = SimpleNamespace(ffn=None)  # a layer without routed experts
    pooled = [
        SimpleNamespace(
            ffn=SimpleNamespace(
                experts=SimpleNamespace(
                    _sg=_pool(
                        90,
                        10,
                        4,
                        3,
                        50,
                        1.0,
                        0.5,
                        0.25,
                        1000,
                        prefill=(3, 100, 40, 60, 0.5, 0.25),
                    )
                )
            )
        ),
        SimpleNamespace(
            ffn=SimpleNamespace(
                experts=SimpleNamespace(
                    _sg=_pool(
                        10,
                        30,
                        8,
                        20,
                        70,
                        2.0,
                        1.5,
                        0.75,
                        3000,
                        prefill=(4, 200, 80, 120, 1.0, 0.25),
                    )
                )
            )
        ),
    ]
    model = SimpleNamespace(layers=[resident, dense, *pooled])
    s = collect_stream_stats(model)
    assert (s["layers"], s["slots_per_layer"], s["calls"], s["hits"], s["misses"]) == (
        2,
        226,
        120,
        100,
        40,
    )
    assert s["miss_rate"] == pytest.approx(40 / 140)
    assert (s["first_touch"], s["evictions"], s["bytes_read"]) == (12, 23, 4000)
    assert (
        s["prefill_calls"],
        s["prefill_experts"],
        s["prefill_copied"],
        s["prefill_read"],
    ) == (7, 300, 120, 180)
    assert (s["prefill_read_s"], s["prefill_write_s"]) == (1.5, 0.5)
    assert (s["read_s"], s["write_s"], s["sync_s"]) == (3.0, 2.0, 1.0)
    assert collect_stream_stats(SimpleNamespace(layers=[resident, dense])) == {}
    assert collect_stream_stats(SimpleNamespace()) == {}
    assert expert_stream.ENV_SLOTS == "EXO_DSV41_STREAM_SLOTS"


def test_the_stats_reporter_writes_the_totals_and_per_layer_counters_and_stops(
    tmp_path,
):
    pooled = [
        SimpleNamespace(
            ffn=SimpleNamespace(
                experts=SimpleNamespace(
                    _sg=_pool(
                        90,
                        10,
                        4,
                        3,
                        50,
                        1.0,
                        0.5,
                        0.25,
                        1000,
                        prefill=(1, 10, 4, 6, 0.1, 0.1),
                    )
                )
            )
        ),
        SimpleNamespace(
            ffn=SimpleNamespace(
                experts=SimpleNamespace(
                    _sg=_pool(10, 30, 8, 20, 70, 2.0, 1.5, 0.75, 3000)
                )
            )
        ),
    ]
    model = SimpleNamespace(layers=pooled)
    lines: list[str] = []
    handle = start_stats_reporter(
        model, str(tmp_path / "d"), 1, interval=0.02, log=lines.append
    )
    assert handle is not None
    thread, stop = handle
    path = tmp_path / "d" / "stream_stats_rank1.json"
    deadline = time.time() + 5
    while not path.exists() and time.time() < deadline:
        time.sleep(0.01)
    got = json.loads(path.read_text())
    assert (got["layers"], got["hits"], got["misses"], got["bytes_read"]) == (
        2,
        100,
        40,
        4000,
    )
    assert got["per_layer"] == [[90, 10, 3], [10, 30, 20]]
    deadline = time.time() + 5
    ex_path = tmp_path / "d" / "stream_experts_rank1.json"
    while not ex_path.exists() and time.time() < deadline:
        time.sleep(0.01)
    ex = json.loads(ex_path.read_text())
    assert ex["lookups"] == [[3, 0, 2], [3, 0, 2]]
    assert ex["misses"] == [[1, 0, 1], [1, 0, 1]]
    assert ex["prefill_misses"] == [[0, 1, 0], [0, 1, 0]]
    assert got["time"] > 0
    assert not (tmp_path / "d" / "stream_stats_rank1.json.tmp").exists()
    deadline = time.time() + 5
    while not lines and time.time() < deadline:
        time.sleep(0.01)
    assert lines
    assert "miss rate 0.286" in lines[0]
    stop.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    # an all-resident model gets no reporter at all
    assert (
        start_stats_reporter(SimpleNamespace(layers=[]), str(tmp_path / "e"), 0) is None
    )
    assert not (tmp_path / "e").exists()


def test_the_repack_settings_come_from_the_environment(tmp_path):
    base = {"EXO_DSV41_STREAM_SLOTS": "226"}
    assert (
        stream_settings(base).repack_dir == ""
        and not stream_settings(base).repack_strict
    )
    got = stream_settings({**base, "EXO_DSV41_STREAM_REPACK_DIR": str(tmp_path)})
    assert got.repack_dir == str(tmp_path) and not got.repack_strict
    for raw, want in (("1", True), ("true", True), ("0", False), ("", False)):
        env = {
            **base,
            "EXO_DSV41_STREAM_REPACK_DIR": str(tmp_path),
            "EXO_DSV41_STREAM_REPACK_STRICT": raw,
        }
        assert stream_settings(env).repack_strict is want, raw
    with pytest.raises(ValueError, match="not a directory"):
        stream_settings({**base, "EXO_DSV41_STREAM_REPACK_DIR": str(tmp_path / "nope")})
    assert (
        stream_settings({"EXO_DSV41_STREAM_REPACK_DIR": str(tmp_path / "nope")}).slots
        == 0
    )  # streaming off: nothing to check


def test_the_factory_hands_the_repack_to_the_source_and_says_what_it_got(monkeypatch):
    FakeSource.made, lines = [], []
    monkeypatch.setattr(expert_source, "ExpertSource", FakeSource)
    monkeypatch.setattr(expert_pool, "PooledExperts", FakePool)
    cfg = StreamSettings(226, repack_dir="/rp", repack_strict=True)
    FakeSource.summary = {"dir": "/rp", "layers": 40, "refused": {}, "problem": None}
    make_experts_factory("/model", cfg, lines.append)(None, 3, 0, 2)
    assert FakeSource.made[0].repack_args == ("/rp", True)
    assert len(lines) == 1 and "40 of 40 layers serve rank 0 of 2" in lines[0]
    FakeSource.made, lines = [], []
    FakeSource.summary = {
        "dir": "/rp",
        "layers": 8,
        "refused": {9: "file is cut"},
        "problem": "built for rank 1 of 2",
    }
    make_experts_factory("/model", cfg, lines.append)(None, 3, 0, 2)
    assert (
        len(lines) == 1
        and "NOT fully used" in lines[0]
        and "built for rank 1 of 2" in lines[0]
        and "file is cut" in lines[0]
    )
    FakeSource.made, lines = [], []
    FakeSource.summary = (
        None  # no repack asked for: no line, and the source gets no directory
    )
    make_experts_factory("/model", StreamSettings(226), lines.append)(None, 3, 0, 2)
    assert lines == [] and FakeSource.made[0].repack_args == (None, False)


def test_the_stats_carry_what_the_repack_served():
    pooled = SimpleNamespace(
        ffn=SimpleNamespace(
            experts=SimpleNamespace(_sg=_pool(90, 10, 4, 3, 50, 1.0, 0.5, 0.25, 1000))
        )
    )
    pooled.ffn.experts._sg.source = SimpleNamespace(
        repack_summary=lambda: {"layers": 8, "reads": 5}
    )
    assert collect_stream_stats(SimpleNamespace(layers=[pooled]))["repack"] == {
        "layers": 8,
        "reads": 5,
    }
    pooled.ffn.experts._sg.source = SimpleNamespace(repack_summary=lambda: None)
    assert collect_stream_stats(SimpleNamespace(layers=[pooled]))["repack"] is None
    del (
        pooled.ffn.experts._sg.source
    )  # a pool without a source attribute (older objects): no key error
    assert collect_stream_stats(SimpleNamespace(layers=[pooled]))["repack"] is None
