"""Tests for the streaming switch (no MLX, no checkpoint): the environment settings, the hook is pointed at a factory only while the model is built, the factory shares
one source per (rank, world) and refuses a pool larger than the layer, and the statistics add up over pooled layers only."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from exo.worker.engines.mlx.dsv41 import expert_pool, expert_source, expert_stream
from exo.worker.engines.mlx.dsv41.expert_stream import (
    collect_stream_stats,
    make_experts_factory,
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
        assert stream_settings(env)[0] == 0


def test_settings_and_their_validation():
    assert stream_settings({"EXO_DSV41_STREAM_SLOTS": "226"}) == (226, 0.7, True)
    assert stream_settings(
        {
            "EXO_DSV41_STREAM_SLOTS": "64",
            "EXO_DSV41_STREAM_PROTECTED_SHARE": "0",
            "EXO_DSV41_STREAM_NOCACHE": "0",
        }
    ) == (64, 0.0, False)
    for bad in (
        {"EXO_DSV41_STREAM_SLOTS": "abc"},
        {"EXO_DSV41_STREAM_SLOTS": "63"},
        {"EXO_DSV41_STREAM_SLOTS": "-5"},
    ):
        with pytest.raises(ValueError):
            stream_settings(bad)
    for share in ("0.95", "-0.1", "x"):
        with pytest.raises(ValueError):
            stream_settings(
                {
                    "EXO_DSV41_STREAM_SLOTS": "100",
                    "EXO_DSV41_STREAM_PROTECTED_SHARE": share,
                }
            )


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

    def __init__(self, model_dir, *, rank, world, nocache):
        self.args = (model_dir, rank, world, nocache)
        FakeSource.made.append(self)

    def n_experts(self, layer):
        return 384


class FakePool:
    def __init__(self, source, layer, slots, *, protected_share):
        self.source, self.layer, self.slots, self.protected_share = (
            source,
            layer,
            slots,
            protected_share,
        )


def test_the_factory_shares_one_source_per_rank_and_checks_the_pool_fits(monkeypatch):
    FakeSource.made = []
    monkeypatch.setattr(expert_source, "ExpertSource", FakeSource)
    monkeypatch.setattr(expert_pool, "PooledExperts", FakePool)
    f = make_experts_factory("/model", 226, protected_share=0.5, nocache=False)
    a, b = f(None, 3, 0, 2), f(None, 4, 0, 2)
    assert a.source is b.source and len(FakeSource.made) == 1
    assert FakeSource.made[0].args == ("/model", 0, 2, False)
    assert (a.layer, b.layer, a.slots, a.protected_share) == (3, 4, 226, 0.5)
    other = f(None, 3, 1, 2)  # the other rank gets its own source
    assert other.source is not a.source and len(FakeSource.made) == 2
    with pytest.raises(ValueError, match="fewer than"):
        make_experts_factory("/model", 400)(None, 3, 0, 2)


def _pool(hits, misses, first, evict, calls, read, write, sync, nbytes, slots=226):
    return SimpleNamespace(
        slots=slots,
        cache=SimpleNamespace(
            hits=hits, misses=misses, first_touch=first, evictions=evict
        ),
        stats=SimpleNamespace(
            calls=calls, read_s=read, write_s=write, sync_s=sync, bytes_read=nbytes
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
                    _sg=_pool(90, 10, 4, 3, 50, 1.0, 0.5, 0.25, 1000)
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
    assert (s["read_s"], s["write_s"], s["sync_s"]) == (3.0, 2.0, 1.0)
    assert collect_stream_stats(SimpleNamespace(layers=[resident, dense])) == {}
    assert collect_stream_stats(SimpleNamespace()) == {}
    assert expert_stream.ENV_SLOTS == "EXO_DSV41_STREAM_SLOTS"
