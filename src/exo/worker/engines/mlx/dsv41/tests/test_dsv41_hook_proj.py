"""EXO_UNCENSOR_HOOK_KERNEL: the uncensor hook's rank-2 projection as one Metal dispatch (dsv41/hook_proj.py + r1_instrument.install_hook).

CPU-only (``conftest`` pins MLX to the CPU, so ``hook_proj.available()`` is False here): what these tests pin is everything AROUND the Metal source -- the arithmetic and indexing of the kernel (a numpy
emulation of its exact decomposition: strided per-thread partial sums, simd_sum over 32 lanes, a threadgroup reduce, one subtraction), the install wiring (default OFF, the flag, the install-time self-check, the
fallback to the reference chain with a log line, ``hook_kernel`` in the install report), and that a failed self-check can never change what the hook computes. The Metal source itself is compiled and checked
against the reference on the real geometry by ``selfcheck`` when the hook is installed on a Studio.
"""
# pyright: reportPrivateUsage=false, reportAny=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn  # noqa: F401
import numpy as np
import pytest

from exo.worker.engines.mlx.dsv41 import hook_proj  # noqa: E402
from exo.worker.engines.mlx.dsv41 import r1_instrument as r1  # noqa: E402

from .test_r1_instrument import DIM, _edit, _model  # noqa: E402


def _emulate(y: np.ndarray, qs: np.ndarray, qt: np.ndarray, tg: int = hook_proj.THREADS) -> np.ndarray:
    """The kernel's arithmetic in numpy fp32, in the kernel's own order: thread ``tid`` accumulates elements tid, tid + TG, ...; a simdgroup sums its 32 lanes; the NSG simdgroup sums are added in order."""
    rows, dim = y.shape
    nsg = tg // 32
    out = np.empty((rows, dim), np.float32)
    for r in range(rows):
        v = y[r].astype(np.float32)
        part = np.zeros((tg, 2), np.float32)
        for tid in range(tg):
            for d in range(tid, dim, tg):
                part[tid, 0] = np.float32(part[tid, 0] + np.float32(v[d] * qs[d, 0]))
                part[tid, 1] = np.float32(part[tid, 1] + np.float32(v[d] * qs[d, 1]))
        sg = np.zeros((nsg, 2), np.float32)
        for s in range(nsg):
            for lane in range(32):
                sg[s] = (sg[s] + part[s * 32 + lane]).astype(np.float32)
        c = np.zeros(2, np.float32)
        for s in range(nsg):
            c = (c + sg[s]).astype(np.float32)
        corr = (np.float32(c[0]) * qt[0]).astype(np.float32) + (np.float32(c[1]) * qt[1]).astype(np.float32)
        out[r] = (v - corr).astype(np.float32)
    return out


def _edit_arrays(dim: int, scale: float = 1.0, seed: int = 11) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((dim, 2)))
    q = q.astype(np.float32)
    return np.ascontiguousarray(scale * q), np.ascontiguousarray(q.T)


@pytest.mark.parametrize("dim", [64, 100, 5120])          # a multiple of 256, neither a multiple of 32 nor of 256, and the lane's width
@pytest.mark.parametrize("rows", [1, 4])
def test_the_kernel_arithmetic_matches_the_reference_chain(dim: int, rows: int) -> None:
    qs, qt = _edit_arrays(dim, scale=1.37)
    rng = np.random.default_rng(3)
    y = (rng.standard_normal((rows, dim)) * 3.0).astype(np.float32)
    want = np.asarray(hook_proj.reference(mx.array(y), mx.array(qs), mx.array(qt)))
    got = _emulate(y, qs, qt)
    scale = float(np.abs(want).max())
    assert np.abs(got - want).max() / scale < 2e-5


def test_the_emulated_kernel_rounds_to_the_same_bf16_as_the_reference_almost_everywhere() -> None:
    dim, rows = 5120, 3
    qs, qt = _edit_arrays(dim, scale=1.0)
    rng = np.random.default_rng(5)
    y = mx.array((rng.standard_normal((rows, dim)) * 3.0).astype(np.float32)).astype(mx.bfloat16)
    want = hook_proj.reference(y, mx.array(qs), mx.array(qt))
    got = mx.array(_emulate(np.asarray(y.astype(mx.float32)), qs, qt)).astype(mx.bfloat16)
    a, b = np.asarray(want.astype(mx.float32)), np.asarray(got.astype(mx.float32))
    assert (a == b).mean() > 0.995                         # an fp32 reordering of the correction moves a bf16 result only at a rounding boundary
    assert np.abs(a - b).max() <= 2.0 ** -7 * np.abs(a).max()      # and never by more than one bf16 ulp of the largest value


def test_without_metal_the_kernel_is_unavailable_and_selfcheck_says_so_without_raising(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hook_proj, "available", lambda: False)         # the host may well have Metal (the T0 gate runs on a Studio): force the no-device path
    qs, qt = _edit_arrays(64)
    assert hook_proj.available() is False
    assert hook_proj.supported(mx.zeros((4, 64), dtype=mx.bfloat16), 64) is False
    ok, why = hook_proj.selfcheck(mx.array(qs), mx.array(qt))
    assert ok is False and "Metal" in why


def test_supported_requires_the_hooked_width_a_checked_dtype_and_a_nonempty_input(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hook_proj, "available", lambda: True)
    assert hook_proj.supported(mx.zeros((4, 64), dtype=mx.bfloat16), 64)
    assert hook_proj.supported(mx.zeros((1, 3, 64), dtype=mx.float32), 64)
    assert not hook_proj.supported(mx.zeros((4, 63), dtype=mx.bfloat16), 64)        # not the hooked width
    assert not hook_proj.supported(mx.zeros((4, 64), dtype=mx.float16), 64)         # fp16 was never compiled by the self-check
    assert not hook_proj.supported(mx.zeros((0, 64), dtype=mx.bfloat16), 64)        # nothing to project


class _Rec:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def info(self, msg: str) -> None:
        self.lines.append(msg)

    warning = info


@pytest.fixture(autouse=True)
def _fast_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(r1, "_FLAG_EVERY", 0.0)
    for k in ("EXO_ROUTER_TRACE", "EXO_UNCENSOR_HOOK", "EXO_UNCENSOR_HOOK_ALWAYS", "EXO_UNCENSOR_HOOK_KERNEL"):
        monkeypatch.delenv(k, raising=False)


def _hooked(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, *, kernel_flag: str | None, seed: int = 5) -> tuple[Any, dict[str, int], Any, _Rec]:
    p, _q, _s = _edit(tmp_path)
    m = _model(seed=seed)
    monkeypatch.setenv("EXO_UNCENSOR_HOOK", str(p))
    monkeypatch.setenv("EXO_ROUTER_TRACE_DIR", str(tmp_path))
    if kernel_flag is not None:
        monkeypatch.setenv("EXO_UNCENSOR_HOOK_KERNEL", kernel_flag)
    rec = _Rec()
    monkeypatch.setattr(r1, "_log", lambda: rec)
    report = r1.install(m, None)
    (tmp_path / "HOOK").touch()
    return m, report, tmp_path, rec


def _outputs(m: Any) -> list[np.ndarray]:
    x = mx.array(np.random.default_rng(9).standard_normal((3, 6)).astype(np.float32))
    return [np.asarray(mod(x)) for b in m.layers for mod in (b.attn.wo_b, b.ffn.shared_experts.w2)]


def test_the_flag_is_off_by_default_and_hook_proj_is_never_consulted(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("hook_proj.selfcheck must not run unless EXO_UNCENSOR_HOOK_KERNEL=1")

    monkeypatch.setattr(hook_proj, "selfcheck", boom)
    m, report, _, rec = _hooked(tmp_path, monkeypatch, kernel_flag=None)
    assert report["hook_kernel"] == 0 and report["hook_sites"] > 0
    assert not any("hook kernel" in ln for ln in rec.lines)
    assert len(_outputs(m)) == 2 * len(m.layers)


def test_flag_on_without_metal_keeps_the_reference_chain_bit_for_bit_and_says_why(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hook_proj, "available", lambda: False)         # force the no-device path whatever the host is
    (tmp_path / "ref").mkdir()
    base = _outputs(_hooked(tmp_path / "ref", monkeypatch, kernel_flag=None)[0])
    m, report, _, rec = _hooked(tmp_path, monkeypatch, kernel_flag="1")
    assert report["hook_kernel"] == 0
    assert any("OFF, reference chain kept" in ln and "Metal" in ln for ln in rec.lines), rec.lines
    for got, want in zip(_outputs(m), base):
        assert np.array_equal(got, want)


def test_a_passing_selfcheck_routes_every_site_through_the_kernel(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "ref").mkdir()
    ref = _outputs(_hooked(tmp_path / "ref", monkeypatch, kernel_flag=None)[0])
    calls: list[tuple[int, ...]] = []

    def fake_project(y: Any, qs: Any, qt: Any) -> Any:             # stands in for the Metal kernel: same math, recorded
        calls.append(tuple(y.shape))
        return hook_proj.reference(y, qs, qt)

    monkeypatch.setattr(hook_proj, "selfcheck", lambda qs, qt: (True, "ok"))
    monkeypatch.setattr(hook_proj, "supported", lambda y, dim: True)
    monkeypatch.setattr(hook_proj, "project_out", fake_project)
    m, report, _, rec = _hooked(tmp_path, monkeypatch, kernel_flag="1")
    assert report["hook_kernel"] == 1
    assert any("ON (one dispatch per site)" in ln for ln in rec.lines), rec.lines
    got = _outputs(m)
    assert len(calls) == report["hook_sites"]                        # exactly the hooked sites ran the kernel, once each
    for g, w in zip(got, ref):
        assert np.allclose(g, w, atol=1e-6)


def test_a_failing_selfcheck_falls_back_and_the_outputs_are_the_reference_ones(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "ref").mkdir()
    ref = _outputs(_hooked(tmp_path / "ref", monkeypatch, kernel_flag=None)[0])
    monkeypatch.setattr(hook_proj, "selfcheck", lambda qs, qt: (False, "bf16: max relative error 3.0e-01 > 1.2e-02"))
    monkeypatch.setattr(hook_proj, "project_out", lambda *a, **k: (_ for _ in ()).throw(AssertionError("kernel used after a failed self-check")))
    m, report, _, rec = _hooked(tmp_path, monkeypatch, kernel_flag="1")
    assert report["hook_kernel"] == 0
    assert any("OFF, reference chain kept" in ln and "3.0e-01" in ln for ln in rec.lines)
    for g, w in zip(_outputs(m), ref):
        assert np.array_equal(g, w)


def test_a_selfcheck_that_raises_is_a_fallback_not_a_crash(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(qs: Any, qt: Any) -> Any:
        raise RuntimeError("shader did not compile")

    monkeypatch.setattr(hook_proj, "selfcheck", boom)
    m, report, _, rec = _hooked(tmp_path, monkeypatch, kernel_flag="1")
    assert report["hook_kernel"] == 0 and report["hook_sites"] > 0
    assert any("shader did not compile" in ln for ln in rec.lines)
    assert len(_outputs(m)) == 2 * len(m.layers)


def test_the_unsupported_shape_inside_a_kernel_install_takes_the_reference_chain(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "ref").mkdir()
    ref = _outputs(_hooked(tmp_path / "ref", monkeypatch, kernel_flag=None)[0])
    monkeypatch.setattr(hook_proj, "selfcheck", lambda qs, qt: (True, "ok"))
    monkeypatch.setattr(hook_proj, "supported", lambda y, dim: False)
    monkeypatch.setattr(hook_proj, "project_out", lambda *a, **k: (_ for _ in ()).throw(AssertionError("kernel used for an unsupported input")))
    m, report, _, _ = _hooked(tmp_path, monkeypatch, kernel_flag="1")
    assert report["hook_kernel"] == 1
    for g, w in zip(_outputs(m), ref):
        assert np.allclose(g, w, atol=1e-6)


def test_the_stand_in_model_width_is_the_one_the_tests_assume() -> None:
    assert DIM == 8 and SimpleNamespace is not None


def test_the_metal_kernel_passes_its_own_selfcheck_on_a_real_device_or_the_host_says_it_has_none() -> None:
    """With a Metal device (a Studio) the REAL kernel must pass its own selfcheck: a failure here means the lane's hook install falls back to the reference chain. Without one the contract is the no-device
    answer: ``available()`` is False and the kernel is never attempted (the fallback itself is covered by the install tests above). Written without skip / xfail markers on purpose."""
    if not hook_proj.available():
        assert hook_proj.available() is False
        return
    qs, qt = _edit_arrays(5120)
    ok, why = hook_proj.selfcheck(mx.array(qs), mx.array(qt))
    assert ok, why
