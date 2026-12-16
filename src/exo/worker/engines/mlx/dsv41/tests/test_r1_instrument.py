"""Tests for the R1 router trace + refusal-edit hook (exo.worker.engines.mlx.dsv41.r1_instrument).

Runs on a Mac with MLX (skipped elsewhere). No model, no distributed group: the
stand-in model has ``layers`` of blocks that carry the real ``Gate`` and plain
``nn.Linear`` for ``attn.wo_b`` / ``ffn.shared_experts.w2``, the shape the
installer relies on.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("mlx_lm.models.deepseek_v41.moe")

from mlx_lm.models.deepseek_v41.moe import Gate  # noqa: E402

from exo.worker.engines.mlx.dsv41 import r1_instrument as r1  # noqa: E402

DIM = 8


def _args() -> SimpleNamespace:
    return SimpleNamespace(
        n_routed_experts=16,
        n_activated_experts=3,
        score_func="sigmoid",
        gate_temp=1.0,
        norm_topk_prob=True,
        route_scale=1.0,
        dim=DIM,
    )


def _model(n: int = 4, seed: int = 0) -> SimpleNamespace:
    mx.random.seed(seed)
    layers = []
    for i in range(n):
        g = Gate(_args())
        g.weight = mx.random.normal(g.weight.shape)
        layers.append(
            SimpleNamespace(
                layer_id=i,
                ffn=SimpleNamespace(gate=g, shared_experts=SimpleNamespace(w2=nn.Linear(6, DIM, bias=False))),
                attn=SimpleNamespace(wo_b=nn.Linear(6, DIM, bias=False)),
            )
        )
    return SimpleNamespace(layers=layers)


def _read(path: str) -> list[tuple[int, int, int, np.ndarray]]:
    data = open(path, "rb").read()
    off, out = 0, []
    while off < len(data):
        magic, kind, layer, _, ntok, topk, _, seq = r1.HEADER.unpack_from(data, off)
        assert magic == r1.MAGIC
        off += r1.HEADER.size
        ids = np.frombuffer(data, "<u2", ntok * topk, off).reshape(ntok, topk)
        off += ntok * topk * 2
        out.append((kind, layer, seq, ids))
    return out


@pytest.fixture(autouse=True)
def _fast_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(r1, "_FLAG_EVERY", 0.0)
    for k in ("EXO_ROUTER_TRACE", "EXO_ROUTER_TRACE_DIR", "EXO_UNCENSOR_HOOK", "EXO_UNCENSOR_HOOK_ALWAYS"):
        monkeypatch.delenv(k, raising=False)


def test_install_is_a_noop_without_env() -> None:
    m = _model()
    before = [type(b.ffn.gate) for b in m.layers]
    assert r1.install(m, None) == {}
    assert [type(b.ffn.gate) for b in m.layers] == before


def test_trace_records_only_while_enabled(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_ROUTER_TRACE", "1")
    monkeypatch.setenv("EXO_ROUTER_TRACE_DIR", str(tmp_path))
    m = _model()
    assert r1.install(m, None)["gates_wrapped"] == 4
    x_pre, x_dec = mx.random.normal((5, DIM)), mx.random.normal((1, DIM))

    expected = []
    for blk in m.layers:  # flag absent: nothing written, results untouched
        blk.ffn.gate(x_pre)
    assert (tmp_path / "trace_rank0.bin").stat().st_size == 0

    (tmp_path / "ENABLE").touch()
    for x in (x_pre, x_dec):  # two forward passes
        for blk in m.layers:
            w, idx = blk.ffn.gate(x)
            expected.append(np.asarray(idx).astype("<u2"))
    recs = _read(str(tmp_path / "trace_rank0.bin"))
    assert len(recs) == 8
    assert [r[1] for r in recs] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert [r[3].shape for r in recs] == [(5, 3)] * 4 + [(1, 3)] * 4
    assert [r[2] for r in recs] == list(range(8))  # seq counts calls
    for r, e in zip(recs, expected):
        assert r[0] == r1.KIND_MAIN
        assert np.array_equal(r[3], e.reshape(r[3].shape))

    (tmp_path / "ENABLE").unlink()
    m.layers[0].ffn.gate(x_pre)
    assert len(_read(str(tmp_path / "trace_rank0.bin"))) == 8  # off again


def test_trace_does_not_change_the_gate_result(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = _model(seed=3)
    x = mx.random.normal((7, DIM))
    ref = [tuple(np.asarray(t) for t in b.ffn.gate(x)) for b in m.layers]
    monkeypatch.setenv("EXO_ROUTER_TRACE", "1")
    monkeypatch.setenv("EXO_ROUTER_TRACE_DIR", str(tmp_path))
    r1.install(m, None)
    (tmp_path / "ENABLE").touch()
    for b, (w0, i0) in zip(m.layers, ref):
        w1, i1 = b.ffn.gate(x)
        assert np.array_equal(np.asarray(i1), i0) and np.allclose(np.asarray(w1), w0)


def test_install_twice_wraps_once(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_ROUTER_TRACE", "1")
    monkeypatch.setenv("EXO_ROUTER_TRACE_DIR", str(tmp_path))
    m = _model()
    assert r1.install(m, None)["gates_wrapped"] == 4
    assert r1.install(m, None)["gates_wrapped"] == 0


def _edit(tmp_path, dim: int = DIM):
    rng = np.random.default_rng(1)
    Q, _ = np.linalg.qr(rng.standard_normal((dim, 2)))
    S = np.array([[1.0, 0.0], [0.0, 1.5], [0.5, 0.5], [0.0, 0.0]], dtype=np.float32)
    p = tmp_path / "edit.npz"
    np.savez(p, Q=Q.astype(np.float32), scales=S)
    return p, Q.astype(np.float32), S


def _count_sites(S: np.ndarray) -> int:
    return int((S != 0).sum())


def test_hook_sites_flag_and_math(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    p, Q, S = _edit(tmp_path)
    m = _model(seed=5)
    x = mx.random.normal((3, 6))
    base_attn = [np.asarray(b.attn.wo_b(x)) for b in m.layers]
    base_sh = [np.asarray(b.ffn.shared_experts.w2(x)) for b in m.layers]
    monkeypatch.setenv("EXO_UNCENSOR_HOOK", str(p))
    monkeypatch.setenv("EXO_ROUTER_TRACE_DIR", str(tmp_path))
    assert r1.install(m, None)["hook_sites"] == _count_sites(S)

    # flag file absent: byte-identical to the original module output
    for i, b in enumerate(m.layers):
        assert np.array_equal(np.asarray(b.attn.wo_b(x)), base_attn[i])
        assert np.array_equal(np.asarray(b.ffn.shared_experts.w2(x)), base_sh[i])

    (tmp_path / "HOOK").touch()
    for i, b in enumerate(m.layers):
        for col, mod, base in ((0, b.attn.wo_b, base_attn[i]), (1, b.ffn.shared_experts.w2, base_sh[i])):
            ref = base - S[i, col] * (base @ Q) @ Q.T
            got = np.asarray(mod(x))
            assert np.allclose(got, ref, atol=1e-5), (i, col)
            if S[i, col] == 0.0:
                assert type(mod) is nn.Linear  # untouched sites are not even wrapped
    # the removed energy lies in span(Q): re-projecting the hooked output leaves nothing more to remove
    got = np.asarray(m.layers[0].attn.wo_b(x))
    assert np.allclose((got @ Q), (base_attn[0] @ Q) * (1 - S[0, 0]), atol=1e-5)


def test_hook_always_env(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    p, Q, S = _edit(tmp_path)
    m = _model(seed=6)
    x = mx.random.normal((2, 6))
    base = np.asarray(m.layers[0].attn.wo_b(x))
    monkeypatch.setenv("EXO_UNCENSOR_HOOK", str(p))
    monkeypatch.setenv("EXO_UNCENSOR_HOOK_ALWAYS", "1")
    monkeypatch.setenv("EXO_ROUTER_TRACE_DIR", str(tmp_path))
    r1.install(m, None)
    assert not np.allclose(np.asarray(m.layers[0].attn.wo_b(x)), base)  # active without a flag file


def test_hook_counts_only_applied_calls(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    p, Q, S = _edit(tmp_path)
    m = _model(seed=7)
    x = mx.random.normal((2, 6))
    monkeypatch.setenv("EXO_UNCENSOR_HOOK", str(p))
    monkeypatch.setenv("EXO_ROUTER_TRACE_DIR", str(tmp_path))
    r1.install(m, None)
    status = tmp_path / "hook_calls_rank0.txt"
    m.layers[0].attn.wo_b(x)                       # flag absent: the hook does not run, nothing is counted
    assert not status.exists()
    (tmp_path / "HOOK").touch()
    m.layers[0].attn.wo_b(x)
    assert status.read_text().split()[0] == "1"    # the first applied call is recorded at once
    for _ in range(499):
        m.layers[2].attn.wo_b(x)
    assert int(status.read_text().split()[0]) == 500   # then every 500th
    (tmp_path / "HOOK").unlink()
    m.layers[0].attn.wo_b(x)
    assert int(status.read_text().split()[0]) == 500   # off again: no more counting
