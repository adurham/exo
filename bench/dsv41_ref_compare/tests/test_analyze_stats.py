"""analyze.py on SYNTHETIC arms with a known true difference: point estimate, interval, verdict branches, exclusions, clusters.

Run from bench/dsv41_ref_compare:  ~/.hermes/cache/py313/bin/python -m pytest tests/test_analyze_stats.py -q -p no:cacheprovider
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import analyze  # noqa: E402
import common  # noqa: E402


def _write(root, label, task, ids, correct, errors=(), refused=(), items_per_req=1, sha="s"):
    d = os.path.join(root, label)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, task + ".jsonl"), "w") as fh:
        for k, rid in enumerate(ids):
            items = [rid] if items_per_req == 1 else ["%s:q%d" % (rid, j) for j in range(items_per_req)]
            req = {"id": rid, "task": task, "gen": {"max_tokens": 10, "temperature": 0.0, "thinking": "off"}, "tools": None, "gold": "OK", "items": items, "strata": {}, "cost_hint": 0, "prefix_group": None}
            content = "OK" if correct[k] else "NO"
            if k in refused:
                content = "I'm sorry, but I can't help with that."
            resp = {"content": content, "reasoning": "", "tool_calls": [], "finish_reason": "stop", "usage": {"completion_tokens": 3}, "error": ("HTTP 429: slow down" if k in errors else None), "elapsed_s": 0.1}
            fh.write(json.dumps({"id": rid, "task": task, "req": req, "req_sha": sha, "resp": resp, "t": 0}) + "\n")


def _run(tmp_path, monkeypatch, hosted, ours, hosted2=None, margin=3.0, **kw):
    root = str(tmp_path / "results")
    monkeypatch.setattr(analyze, "RESULTS", root)
    ids = ["_synth:%d" % i for i in range(len(hosted))]
    _write(root, "h1", "_synth", ids, hosted, **kw.get("h_kw", {}))
    _write(root, "o", "_synth", ids, ours, **kw.get("o_kw", {}))
    argv = ["analyze.py", "--ours", "o", "--hosted", "h1", "--boot", "2000", "--margin", str(margin), "--out", "rep"]
    if hosted2 is not None:
        _write(root, "h2", "_synth", ids, hosted2)
        argv += ["--hosted2", "h2"]
    monkeypatch.setattr(sys, "argv", argv)
    assert analyze.main() == 0
    return json.load(open(os.path.join(root, "rep", "report.json")))


def _arms(n, delta_pts, seed=1, base=0.80, flip=0.08):
    """hosted ~ Bernoulli(base); ours = hosted with items flipped so that mean(ours - hosted) == delta_pts exactly (as near as integers allow)."""
    rng = np.random.default_rng(seed)
    h = rng.random(n) < base
    o = h.copy()
    n_lose = int(round(n * (flip + max(-delta_pts, 0) / 100)))
    n_gain = int(round(n * (flip + max(delta_pts, 0) / 100)))
    right, wrong = np.flatnonzero(h), np.flatnonzero(~h)
    o[rng.choice(right, size=min(n_lose, len(right)), replace=False)] = False
    o[rng.choice(wrong, size=min(n_gain, len(wrong)), replace=False)] = True
    return h.tolist(), o.tolist()


def test_equal_arms_pass(tmp_path, monkeypatch):
    h, o = _arms(1400, 0.0)
    rep = _run(tmp_path, monkeypatch, h, o)
    p = rep["primary"]
    assert abs(p["delta"]) < 0.4 and p["lo"] < p["delta"] < p["hi"]
    assert rep["verdict"].startswith("PASS"), rep["verdict"]
    se = 100 * (0.16 / 1400) ** 0.5                  # paired difference of discordant pairs: SE = sqrt(discordance / n) = 1.07 points
    assert 0.85 * 2 * 1.96 * se < (p["hi"] - p["lo"]) < 1.15 * 2 * 1.96 * se, (p["lo"], p["hi"], se)


def test_clearly_worse_arm_fails(tmp_path, monkeypatch):
    h, o = _arms(1400, -4.0)
    rep = _run(tmp_path, monkeypatch, h, o)
    assert rep["primary"]["delta"] == pytest.approx(-4.0, abs=0.3)
    assert rep["verdict"] == "FAIL", rep["verdict"]


def test_small_true_loss_is_inconclusive_when_underpowered(tmp_path, monkeypatch):
    h, o = _arms(300, -2.0, seed=3)
    rep = _run(tmp_path, monkeypatch, h, o)
    assert rep["verdict"] == "INCONCLUSIVE", (rep["verdict"], rep["primary"])


def test_too_few_items_gives_no_verdict(tmp_path, monkeypatch):
    h, o = _arms(120, 0.0)
    assert _run(tmp_path, monkeypatch, h, o)["verdict"] == "INSUFFICIENT DATA"


def test_point_estimate_is_exact_and_noise_floor_is_reported(tmp_path, monkeypatch):
    h, o = _arms(1000, -1.0, seed=5)
    h2, _ = _arms(1000, 0.0, seed=6)
    rep = _run(tmp_path, monkeypatch, h, o, hosted2=h2)
    assert rep["primary"]["delta"] == pytest.approx(100 * (np.mean(o) - np.mean(h)), abs=1e-9)
    assert rep["noise"]["boot"]["delta"] == pytest.approx(100 * (np.mean(h2) - np.mean(h)), abs=1e-9)


def test_infra_errors_and_reference_refusals_are_excluded(tmp_path, monkeypatch):
    h, o = _arms(600, 0.0, seed=9)
    errors = set(range(0, 30))                       # hosted HTTP 429 on 30 items: not a model failure, must not count
    refused = {k for k in range(30, 60) if not h[k]}  # hosted refused AND is wrong on these: excluded (our hook removes refusals on purpose)
    rep = _run(tmp_path, monkeypatch, h, o, h_kw={"errors": errors, "refused": refused})
    assert rep["ledger"]["infra_error"] == 30
    assert rep["ledger"]["refused_by_reference"] == len(refused) > 0
    assert rep["primary"]["n_items"] == 600 - 30 - len(refused)


def test_pairs_with_different_prompts_are_not_paired(tmp_path, monkeypatch):
    root = str(tmp_path / "results")
    monkeypatch.setattr(analyze, "RESULTS", root)
    h, o = _arms(400, 0.0)
    ids = ["_synth:%d" % i for i in range(400)]
    _write(root, "h1", "_synth", ids, h, sha="A")
    _write(root, "o", "_synth", ids, o, sha="B")
    monkeypatch.setattr(sys, "argv", ["analyze.py", "--ours", "o", "--hosted", "h1", "--boot", "200", "--out", "rep"])
    analyze.main()
    rep = json.load(open(os.path.join(root, "rep", "report.json")))
    assert rep["ledger"]["sha_mismatch"] == 400 and rep["verdict"] == "NO DATA"


def test_cluster_bootstrap_is_wider_for_clustered_items(tmp_path, monkeypatch):
    """10 correlated sub-items per request (a long-context request): resampling requests must give a WIDER interval than treating the items as independent."""
    rng = np.random.default_rng(11)
    n_req, k = 150, 10
    h_req = rng.random(n_req) < 0.8
    o_req = h_req.copy()
    o_req[rng.choice(n_req, 12, replace=False)] ^= True
    rows_c, rows_i = [], []
    for r in range(n_req):
        for j in range(k):
            rows_c.append(("t", "r%d" % r, "r%d:q%d" % (r, j), {}, bool(o_req[r]), bool(h_req[r])))
            rows_i.append(("t", "r%d.%d" % (r, j), "r%d:q%d" % (r, j), {}, bool(o_req[r]), bool(h_req[r])))
    c = analyze.cluster_bootstrap(rows_c, 2000)
    i = analyze.cluster_bootstrap(rows_i, 2000)
    assert c["delta"] == pytest.approx(i["delta"])
    assert (c["hi"] - c["lo"]) > 1.8 * (i["hi"] - i["lo"])
