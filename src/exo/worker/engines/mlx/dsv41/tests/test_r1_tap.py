"""Tests for the hidden-state tap (exo.worker.engines.mlx.dsv41.r1_instrument.install_tap).

Drives the REAL ``Block._fused_call`` of the installed mlx-lm fork (hyper-connection Metal kernels included) with tiny fake attention / FFN modules, so the
copy in ``_tapped_block_class`` is checked against the original: bit-identical outputs whether the tap is on or off, and recorded arrays equal to an
independent recomputation. Runs on a Mac with MLX (skipped elsewhere).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
M = pytest.importorskip("mlx_lm.models.deepseek_v41.model")

from mlx_lm.models.deepseek_v41.moe import Gate  # noqa: E402

from exo.worker.engines.mlx.dsv41 import r1_instrument as r1  # noqa: E402

D, HC, NE, TOPK = 32, 4, 16, 3


class FakeAttn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(D, D, bias=False)

    def __call__(self, x, start_pos, cache, shared):
        return self.proj(x)


class FakeFFN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        a = SimpleNamespace(n_routed_experts=NE, n_activated_experts=TOPK, score_func="sigmoid", gate_temp=1.0, norm_topk_prob=True, route_scale=1.0, dim=D)
        self.gate = Gate(a)
        self.gate.weight = mx.random.normal(self.gate.weight.shape)
        self.proj = nn.Linear(D, D, bias=False)

    def __call__(self, x, image_mask=None):
        w, _idx = self.gate(x.reshape(-1, D))
        return self.proj(x) + 0.0 * mx.sum(w)


def _block(i: int):
    mx.random.seed(100 + i)
    b = object.__new__(M.Block)
    nn.Module.__init__(b)
    b.layer_id, b.norm_eps, b.hc_mult, b.hc_iters, b.hc_eps = i, 1e-6, HC, 3, 1e-6
    b.attn, b.ffn = FakeAttn(), FakeFFN()
    b.attn_norm, b.ffn_norm = nn.RMSNorm(D), nn.RMSNorm(D)
    mix = (2 + HC) * HC
    for nm in ("attn", "ffn"):
        setattr(b, f"hc_{nm}_fn", mx.random.normal((mix, HC * D)) * 0.1)
        setattr(b, f"hc_{nm}_base", mx.random.normal((mix,)) * 0.1)
        setattr(b, f"hc_{nm}_scale", mx.ones((3,)) * 0.5)
    b.engram = None
    return b


def _model(n: int = 3):
    return SimpleNamespace(layers=[_block(i) for i in range(n)])


def _inputs(s: int, seed: int = 7):
    mx.random.seed(seed)
    x = mx.random.normal((1, s, HC, D)).astype(mx.bfloat16)
    pre = mx.ones((1, s, HC)) * 0.25
    return x, pre


def _forward(model, x, pre):
    shared = SimpleNamespace(image_mask=None)
    for b in model.layers:
        x, pre = b(x, pre, 0, None, shared)
    return x, pre


def _manual(model, x, pre):
    """The original block body written out step by step, keeping what the tap is meant to record."""
    recs = []
    for b in model.layers:
        h, a_pre, a_post, a_comb = M.mixes_and_collapse(x, b.hc_attn_fn, b.hc_attn_scale, b.hc_attn_base, pre, b.hc_iters, b.norm_eps, b.hc_eps)
        h = b.attn(b.attn_norm(h), 0, None, None)
        x = M.hc_expand(h, x, a_post, a_comb)
        h, f_pre, f_post, f_comb = M.mixes_and_collapse(x, b.hc_ffn_fn, b.hc_ffn_scale, b.hc_ffn_base, a_pre, b.hc_iters, b.norm_eps, b.hc_eps)
        gate_in = b.ffn_norm(h)
        idx = b.ffn.gate(gate_in.reshape(-1, D))[1]
        recs.append((x, h, a_pre, f_pre, idx))
        h2 = b.ffn(gate_in, None)
        x = M.hc_expand(h2, x, f_post, f_comb)
        pre = f_pre
    mx.eval(x)
    return recs, x, pre


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(r1, "_FLAG_EVERY", 0.0)
    for k in ("EXO_ROUTER_TRACE", "EXO_UNCENSOR_HOOK", "EXO_TAP", "EXO_TAP_X_LAYERS", "EXO_TAP_STRIDE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("EXO_ROUTER_TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("EXO_TAP_RANKS", "0")  # these tests run as rank 0 of 1


def _f32(bits):
    return r1.bf16_to_f32(bits)


def test_inactive_tap_is_exact_and_writes_nothing(tmp_path) -> None:
    m = _model()
    x, pre = _inputs(4)
    ref_x, ref_pre = _forward(m, x, pre)
    mx.eval(ref_x, ref_pre)
    assert r1.install_tap(m, None, str(tmp_path)) == 3
    got_x, got_pre = _forward(m, x, pre)  # TAP file absent
    assert np.array_equal(np.asarray(got_x.astype(mx.float32)), np.asarray(ref_x.astype(mx.float32)))
    assert np.array_equal(np.asarray(got_pre), np.asarray(ref_pre))
    assert (tmp_path / "tap_rank0.bin").stat().st_size == 0


def test_decode_records_match_an_independent_recomputation(tmp_path) -> None:
    m = _model()
    x, pre = _inputs(4)
    recs, ref_x, ref_pre = _manual(m, x, pre)
    r1.install_tap(m, None, str(tmp_path))
    (tmp_path / "TAP").touch()
    got_x, got_pre = _forward(m, x, pre)
    mx.eval(got_x)
    # tapping must not change the block outputs by a single bit
    assert np.array_equal(np.asarray(got_x.astype(mx.float32)), np.asarray(ref_x.astype(mx.float32)))
    assert np.array_equal(np.asarray(got_pre), np.asarray(ref_pre))
    out = list(r1.read_tap(str(tmp_path / "tap_rank0.bin")))
    assert [o["layer"] for o in out] == [0, 1, 2]
    assert {o["pass_id"] for o in out} == {0} and [o["seq"] for o in out] == [0, 1, 2]
    for o, (rx, rh, rap, rfp, ridx) in zip(out, recs):
        assert o["kind"] == r1.TAP_DECODE and o["dtype"] == 1 and list(o["rows"]) == [0, 1, 2, 3]
        assert np.array_equal(_f32(o["h"]), np.asarray(rh.astype(mx.float32)).reshape(4, D))
        assert np.array_equal(o["attn_pre"], np.asarray(rap).reshape(4, HC))
        assert np.array_equal(o["ffn_pre"], np.asarray(rfp).reshape(4, HC))
        assert np.array_equal(o["idx"], np.asarray(ridx).reshape(4, TOPK).astype("<u2"))
        if o["x"] is not None:  # default x layers: 1, 5, 9, ...
            assert o["layer"] == 1
            assert np.array_equal(_f32(o["x"]), np.asarray(rx.astype(mx.float32)).reshape(4, HC, D))
        else:
            assert o["layer"] != 1


def test_prefill_rows_are_strided_and_x_layers_selected(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_TAP_X_LAYERS", "0,2")
    m = _model()
    x, pre = _inputs(40)
    recs, _, _ = _manual(m, x, pre)
    r1.install_tap(m, None, str(tmp_path))
    (tmp_path / "TAP").write_text("8\n")  # every 8th row of a prefill chunk
    _forward(m, x, pre)
    out = list(r1.read_tap(str(tmp_path / "tap_rank0.bin")))
    assert len(out) == 3 and all(o["kind"] == r1.TAP_PREFILL for o in out)
    assert [o["x"] is not None for o in out] == [True, False, True]
    for o, (rx, rh, _ap, _fp, ridx) in zip(out, recs):
        assert list(o["rows"]) == [0, 8, 16, 24, 32]
        assert np.array_equal(_f32(o["h"]), np.asarray(rh.astype(mx.float32)).reshape(40, D)[::8])
        assert np.array_equal(o["idx"], np.asarray(ridx).reshape(40, TOPK).astype("<u2")[::8])
        if o["x"] is not None:
            assert np.array_equal(_f32(o["x"]), np.asarray(rx.astype(mx.float32)).reshape(40, HC, D)[::8])


def test_pass_ids_and_flag_toggle(tmp_path) -> None:
    m = _model()
    x, pre = _inputs(2)
    r1.install_tap(m, None, str(tmp_path))
    _forward(m, x, pre)  # off
    (tmp_path / "TAP").touch()
    _forward(m, x, pre)
    _forward(m, x, pre)
    (tmp_path / "TAP").unlink()
    _forward(m, x, pre)  # off again
    out = list(r1.read_tap(str(tmp_path / "tap_rank0.bin")))
    assert [o["pass_id"] for o in out] == [0, 0, 0, 1, 1, 1]
    assert [o["seq"] for o in out] == list(range(6))


def test_refuses_when_the_block_source_changed(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(r1, "_FUSED_CALL_SHA", "0" * 64)
    m = _model()
    before = [type(b) for b in m.layers]
    assert r1.install_tap(m, None, str(tmp_path)) == 0
    assert [type(b) for b in m.layers] == before
    assert not (tmp_path / "tap_meta_rank0.json").exists()


def test_non_writer_rank_runs_but_writes_nothing(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_TAP_RANKS", "1")  # this process is rank 0
    m = _model()
    x, pre = _inputs(4)
    ref_x, _ = _forward(m, x, pre)
    mx.eval(ref_x)
    r1.install_tap(m, None, str(tmp_path))
    (tmp_path / "TAP").touch()
    got_x, _ = _forward(m, x, pre)
    assert np.array_equal(np.asarray(got_x.astype(mx.float32)), np.asarray(ref_x.astype(mx.float32)))
    assert not (tmp_path / "tap_rank0.bin").exists()


def test_install_entry_point_and_twice(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_TAP", "1")
    m = _model()
    assert r1.install(m, None)["tap_blocks"] == 3
    assert r1.install(m, None)["tap_blocks"] == 0  # already wrapped
    assert (tmp_path / "tap_meta_rank0.json").exists()
