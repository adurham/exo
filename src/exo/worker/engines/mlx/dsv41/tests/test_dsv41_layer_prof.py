"""EXO_PREFILL_LAYER_PROF: the per-fence profiler wraps the liveness hook, aggregates wall/GPU time per layer and never breaks the forward."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from exo.worker.engines.mlx.dsv41 import session as sess


def _model() -> Any:
    layers = [
        SimpleNamespace(attn=SimpleNamespace(ratio=0), engram=None),
        SimpleNamespace(attn=SimpleNamespace(ratio=4), engram=object()),
        SimpleNamespace(attn=SimpleNamespace(ratio=128), engram=None),
    ]
    return SimpleNamespace(layers=layers, _fence_layer=-1)


def test_layer_prof_records_one_row_per_fence_and_calls_the_inner_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter([0.0, 1.0, 3.0, 6.0, 10.0, 15.0])
    gpu = iter([0, 400_000_000, 1_400_000_000, 3_400_000_000, 3_400_000_000, 3_400_000_000])
    monkeypatch.setattr(sess.time, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(sess._LayerProf, "_gpu", staticmethod(lambda: next(gpu)))
    inner_calls: list[int] = []
    model = _model()
    prof = sess._LayerProf(model, lambda: inner_calls.append(1))        # consumes clock 0.0 and gpu 0
    for layer in (0, 1, 2):
        model._fence_layer = layer
        prof()
    assert inner_calls == [1, 1, 1]
    assert [r[0] for r in prof.rows] == [0, 1, 2]
    assert [round(r[1], 3) for r in prof.rows] == [1.0, 2.0, 3.0]            # wall since the previous fence
    assert [round(r[2], 3) for r in prof.rows] == [0.4, 1.0, 2.0]            # GPU busy in between


def test_layer_prof_report_aggregates_layers_and_labels_their_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    lines: list[str] = []
    monkeypatch.setattr(sess.logger, "info", lambda msg, *a, **k: lines.append(str(msg)))
    model = _model()
    prof = sess._LayerProf(model, None)
    prof.rows = [(0, 1.0, 0.5), (1, 2.0, 1.5), (2, 1.0, 0.25), (0, 1.0, 0.5)]  # layer 0 fenced in two chunks
    prof.report(1773, 12.0, 9.0)
    text = "\n".join(lines)
    assert "rows=1773 fences=4" in text and "prefill wall=12.00s gpu=9.00s" in text
    assert "L00 swa" in text and "n=2" in text and "L01 ratio=4 engram" in text and "L02 ratio=128" in text
    assert "outside (embed/head/tail) wall=7.00s gpu=6.25s" in text           # 12 - 5 and 9 - 2.75


def test_layer_prof_survives_a_model_without_the_layer_attributes() -> None:
    prof = sess._LayerProf(SimpleNamespace(layers=[]), None)
    assert prof._kind(7) == "?"
