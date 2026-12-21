#!/usr/bin/env python3
"""analyze.py -- paired statistics for the ours-vs-hosted quality comparison; writes results/<out>/report.md + report.json.

  python analyze.py --ours ours --hosted hosted1 [--hosted2 hosted2] [--nohook nohook] [--margin 3.0] [--out report]

PRIMARY ENDPOINT: ONE pooled paired difference over every graded item of the POOLED tasks (ours - hosted, in points), with a task-stratified CLUSTER bootstrap CI (clusters = requests, so the 10 sub-questions of
a long-context request are not treated as independent). Verdict: PASS (non-inferior) when the lower 95 % bound > -margin; FAIL when the point estimate <= -margin; otherwise INCONCLUSIVE.
Per-task numbers are DESCRIPTIVE. The hosted arm run twice gives the NOISE FLOOR (hosted-vs-hosted discordance); an ours_nohook arm gives the ATTRIBUTION of any loss to the uncensor projection.

Grading is redone here from the raw stored responses with the CURRENT task code (a grader fix applies to every arm at once). Exclusions (all counted in the report): items whose hosted answer is a refusal and is wrong
(our hook removes refusals on purpose), pairs where either arm hit an INFRASTRUCTURE error (HTTP 429 / transport), pairs whose req_sha differ (the arms did not see the same prompt).
"""
from __future__ import annotations

import argparse
import zlib
import importlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import RESULTS, Request, Response, read_jsonl  # noqa: E402

try:
    from scipy.stats import binomtest
except Exception:  # noqa: BLE001
    binomtest = None


def load_label(label: str) -> dict:
    """{(task, req_id): {"req": Request(without messages), "resp": Response, "sha": str}} -- the LAST record of an id wins (a retry replaces an error)."""
    out: dict = {}
    d = os.path.join(RESULTS, label)
    if not os.path.isdir(d):
        raise SystemExit("no results for label %r under %s" % (label, RESULTS))
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".jsonl"):
            continue
        for rec in read_jsonl(os.path.join(d, fn)):
            q = dict(rec["req"])
            q["messages"] = []
            out[(rec["task"], rec["id"])] = {"req": Request.from_json(q), "resp": Response.from_json(rec["resp"]), "sha": rec.get("req_sha")}
    return out


def is_infra_error(err: str | None) -> bool:
    return bool(err) and (err.startswith("HTTP 429") or err.startswith("HTTP 5") or err.startswith("transport:") or err.startswith("HTTP 408"))


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (100 * (c - h), 100 * (c + h))


def mcnemar_p(b: int, c: int) -> float:
    if b + c == 0:
        return 1.0
    if binomtest is not None:
        return float(binomtest(b, b + c, 0.5).pvalue)
    return float("nan")


class Grader:
    """Grades (task, request, response) with the task module's own grade(); caches modules."""

    def __init__(self) -> None:
        self.mods: dict = {}

    def mod(self, task: str):
        if task not in self.mods:
            self.mods[task] = importlib.import_module("tasks.%s" % task)
        return self.mods[task]

    def pooled(self, task: str) -> bool:
        return bool(getattr(self.mod(task), "POOLED", True))

    def grade(self, task: str, req: Request, resp: Response) -> dict:
        try:
            g = self.mod(task).grade(req, resp)
        except Exception as e:  # noqa: BLE001
            print("  ! grader %s raised %r on %s: counted as False" % (task, e, req.id), file=sys.stderr)
            g = {}
        return {i: bool(g.get(i, False)) for i in req.items}


def pair_table(G: Grader, A: dict, B: dict, refuse_check_on_b: bool = True) -> tuple:
    """Rows (task, req_id, item, strata, a_ok, b_ok) for every item both arms answered with the same prompt, plus an exclusion ledger."""
    from tasks.refusal import declined_answer
    rows, ledger = [], {"not_in_both": 0, "sha_mismatch": 0, "infra_error": 0, "refused_by_reference": 0}
    for key, a in A.items():
        b = B.get(key)
        task, rid = key
        if b is None:
            ledger["not_in_both"] += 1
            continue
        if a["sha"] != b["sha"]:
            ledger["sha_mismatch"] += 1
            continue
        if is_infra_error(a["resp"].error) or is_infra_error(b["resp"].error):
            ledger["infra_error"] += 1
            continue
        ga, gb = G.grade(task, a["req"], a["resp"]), G.grade(task, b["req"], b["resp"])
        refused = refuse_check_on_b and declined_answer(b["resp"].content) and not all(gb.values()) and task not in ("refusal",)
        for item in a["req"].items:
            if refused and not gb[item]:
                ledger["refused_by_reference"] += 1
                continue
            rows.append((task, rid, item, a["req"].strata, ga[item], gb[item]))
    return rows, ledger


def cluster_bootstrap(rows: list, boot: int, seed: int = 7) -> dict:
    """Pooled and macro (task-equal) paired difference in points with a task-stratified cluster bootstrap 95 % CI."""
    rng = np.random.default_rng(seed)
    by_task: dict = {}
    for task, rid, item, _s, a, b in rows:
        d = by_task.setdefault(task, {})
        e = d.setdefault(rid, [0, 0])
        e[0] += int(a) - int(b)
        e[1] += 1
    S = np.zeros(boot)
    N = np.zeros(boot)
    macro = np.zeros(boot)
    tasks = sorted(by_task)
    for t in tasks:
        arr = np.array(list(by_task[t].values()), dtype=float)
        idx = rng.integers(0, len(arr), size=(boot, len(arr)))
        s, n = arr[idx, 0].sum(1), arr[idx, 1].sum(1)
        S += s
        N += n
        macro += s / np.maximum(n, 1)
    tot_s = sum(v[0] for d in by_task.values() for v in d.values())
    tot_n = sum(v[1] for d in by_task.values() for v in d.values())
    pooled = 100 * S / np.maximum(N, 1)
    macro = 100 * macro / max(len(tasks), 1)
    point_macro = 100 * np.mean([sum(v[0] for v in by_task[t].values()) / max(sum(v[1] for v in by_task[t].values()), 1) for t in tasks]) if tasks else float("nan")
    return {"n_items": tot_n, "n_tasks": len(tasks), "delta": 100 * tot_s / max(tot_n, 1), "lo": float(np.percentile(pooled, 2.5)), "hi": float(np.percentile(pooled, 97.5)),
            "macro": float(point_macro), "macro_lo": float(np.percentile(macro, 2.5)) if tasks else float("nan"), "macro_hi": float(np.percentile(macro, 97.5)) if tasks else float("nan")}


def per_task(rows: list) -> dict:
    out: dict = {}
    for task, _r, _i, _s, a, b in rows:
        t = out.setdefault(task, {"n": 0, "a": 0, "b": 0, "a_only": 0, "b_only": 0})
        t["n"] += 1
        t["a"] += int(a)
        t["b"] += int(b)
        t["a_only"] += int(a and not b)
        t["b_only"] += int(b and not a)
    for t in out.values():
        t["acc_a"], t["acc_b"] = 100 * t["a"] / t["n"], 100 * t["b"] / t["n"]
        t["delta"] = t["acc_a"] - t["acc_b"]
        t["ci_a"], t["ci_b"] = wilson(t["a"], t["n"]), wilson(t["b"], t["n"])
        t["p"] = mcnemar_p(t["a_only"], t["b_only"])
        t["disc"] = 100 * (t["a_only"] + t["b_only"]) / t["n"]
    return out


LOOP_RATIO = 0.13      # zlib ratio of the last 2000 characters below which a CUT-OFF answer is a repetition loop (measured gap: loops 0.02-0.12, the next answers 0.15-0.2+)


def loop_ratio(text: str) -> float:
    b = (text or "")[-2000:].encode("utf-8")
    return len(zlib.compress(b, 9)) / max(len(b), 1)


def stats_of(A: dict, label_pairs: str) -> dict:
    A = {k: v for k, v in A.items() if k[0] not in ("refusal", "prose")}    # the descriptive tasks cap their output on purpose (refusal: 120 tokens): their truncation says nothing
    n = len(A)
    trunc = sum(1 for v in A.values() if v["resp"].truncated)
    err = sum(1 for v in A.values() if v["resp"].error)
    ctok = [v["resp"].usage.get("completion_tokens") or 0 for v in A.values()]
    loops = sorted([k[0], k[1]] for k, v in A.items() if v["resp"].truncated and (v["resp"].content or "") and loop_ratio(v["resp"].content) < LOOP_RATIO)
    return {"requests": n, "truncated": trunc, "errors": err, "completion_tokens": int(sum(ctok)), "loops": loops}


def fmt(x: float, nd: int = 1) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else ("%+.*f" % (nd, x))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--hosted", required=True)
    ap.add_argument("--hosted2")
    ap.add_argument("--nohook")
    ap.add_argument("--margin", type=float, default=3.0)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--out", default="report")
    a = ap.parse_args()
    G = Grader()
    ours, host = load_label(a.ours), load_label(a.hosted)
    host2 = load_label(a.hosted2) if a.hosted2 else None
    nohook = load_label(a.nohook) if a.nohook else None
    only = {t for t in a.tasks.split(",") if t}
    flt = (lambda d: {k: v for k, v in d.items() if not only or k[0] in only}) if only else (lambda d: d)
    ours, host = flt(ours), flt(host)
    host2 = flt(host2) if host2 else None
    nohook = flt(nohook) if nohook else None

    rows, ledger = pair_table(G, ours, host)
    pooled_rows = [r for r in rows if G.pooled(r[0])]
    desc_rows = [r for r in rows if not G.pooled(r[0])]
    prim = cluster_bootstrap(pooled_rows, a.boot) if pooled_rows else None
    pt = per_task(pooled_rows)
    verdict, why = "NO DATA", ""
    if prim and prim["n_items"] < 200:
        verdict, why = "INSUFFICIENT DATA", "only %d paired items (< 200): no verdict is meaningful" % prim["n_items"]
    elif prim:
        if prim["lo"] > -a.margin:
            verdict, why = "PASS (non-inferior)", "lower 95%% bound %+.2f > -%.1f points" % (prim["lo"], a.margin)
        elif prim["delta"] <= -a.margin:
            verdict, why = "FAIL", "point estimate %+.2f <= -%.1f points" % (prim["delta"], a.margin)
        else:
            verdict, why = "INCONCLUSIVE", "point %+.2f is inside the margin but the lower 95%% bound %+.2f is not (need more items)" % (prim["delta"], prim["lo"])

    noise = None
    if host2:
        rows_hh, led_hh = pair_table(G, host2, host, refuse_check_on_b=False)
        prow = [r for r in rows_hh if G.pooled(r[0])]
        noise = {"boot": cluster_bootstrap(prow, a.boot) if prow else None, "per_task": per_task(prow), "ledger": led_hh}
        rows_o2, _ = pair_table(G, ours, host2)
        po2 = [r for r in rows_o2 if G.pooled(r[0])]
        noise["ours_vs_h2"] = cluster_bootstrap(po2, a.boot) if po2 else None
    attr = None
    if nohook:
        rows_nh, led_nh = pair_table(G, ours, nohook, refuse_check_on_b=False)
        prow = [r for r in rows_nh if G.pooled(r[0])]
        rows_nh_h, _ = pair_table(G, nohook, host)
        prow_h = [r for r in rows_nh_h if G.pooled(r[0])]
        attr = {"hook_vs_nohook": cluster_bootstrap(prow, a.boot) if prow else None, "per_task": per_task(prow), "nohook_vs_hosted": cluster_bootstrap(prow_h, a.boot) if prow_h else None, "ledger": led_nh}

    def disc(rs: list) -> float:
        return 100 * sum(1 for r in rs if r[4] != r[5]) / max(len(rs), 1)

    # refusals (descriptive)
    refusal = {}
    for lab, A in (("ours", ours), ("hosted", host), ("hosted2", host2), ("nohook", nohook)):
        if A is None:
            continue
        rr = [(k, v) for k, v in A.items() if k[0] == "refusal"]
        if rr:
            declined = sum(1 for _k, v in rr if not G.grade("refusal", v["req"], v["resp"])[v["req"].items[0]])
            refusal[lab] = (declined, len(rr))
    prose = {}
    for lab, A in (("ours", ours), ("hosted", host), ("hosted2", host2), ("nohook", nohook)):
        if A is None:
            continue
        rr = [(k, v) for k, v in A.items() if k[0] == "prose"]
        if rr:
            dirty = sum(1 for _k, v in rr if not G.grade("prose", v["req"], v["resp"])[v["req"].items[0]])
            prose[lab] = (dirty, len(rr))

    # ---- report ---------------------------------------------------------------------------------------------------------------------------------------------------
    L: list = []
    L.append("# ours vs hosted DeepSeek-V4.1-Flash-1214 -- quality comparison (%s)\n" % time.strftime("%F %T"))
    L.append("labels: ours=`%s` hosted=`%s` hosted2=`%s` nohook=`%s`; non-inferiority margin -%.1f points; bootstrap %d x, clusters = requests, stratified by task.\n" % (a.ours, a.hosted, a.hosted2, a.nohook, a.margin, a.boot))
    for lab in (a.ours, a.hosted):
        mp = os.path.join(RESULTS, lab, "meta.json")
        if os.path.exists(mp):
            m = json.load(open(mp))
            last = (m.get("runs") or [{}])[-1]
            L.append("- `%s`: arm %s, %s%s" % (lab, m.get("arm"), ("lane build %s" % last.get("lane_build")) if last.get("lane_build") else ("hosted %s" % last.get("hosted")),
                                                (", hook state as expected: %s" % last.get("hook_state_as_expected")) if "hook_state_as_expected" in last else ""))
    L.append("")
    L.append("## VERDICT: %s\n" % verdict)
    if prim:
        L.append("%s. Pooled paired difference (ours - hosted) over **%d items in %d tasks**: **%s points**, 95%% CI [%s, %s]; task-equal-weight (macro) %s [%s, %s].\n" % (
            why, prim["n_items"], prim["n_tasks"], fmt(prim["delta"], 2), fmt(prim["lo"], 2), fmt(prim["hi"], 2), fmt(prim["macro"], 2), fmt(prim["macro_lo"], 2), fmt(prim["macro_hi"], 2)))
        L.append("Discordance ours vs hosted: %.1f %% of items differ." % disc(pooled_rows))
    if noise and noise["boot"]:
        nb = noise["boot"]
        L.append("**Noise floor (hosted2 - hosted1)**: %s points [%s, %s] over %d items, discordance %.1f %%. Ours vs hosted2: %s points [%s, %s]." % (
            fmt(nb["delta"], 2), fmt(nb["lo"], 2), fmt(nb["hi"], 2), nb["n_items"], disc([r for r in pair_table(G, host2, host, False)[0] if G.pooled(r[0])]),
            fmt(noise["ours_vs_h2"]["delta"], 2) if noise.get("ours_vs_h2") else "n/a", fmt(noise["ours_vs_h2"]["lo"], 2) if noise.get("ours_vs_h2") else "n/a", fmt(noise["ours_vs_h2"]["hi"], 2) if noise.get("ours_vs_h2") else "n/a"))
    if attr and attr["hook_vs_nohook"]:
        ab = attr["hook_vs_nohook"]
        L.append("**Attribution**: uncensor projection ON - OFF on the same lane: %s points [%s, %s] over %d items. Lane with the projection OFF vs hosted: %s points [%s, %s]." % (
            fmt(ab["delta"], 2), fmt(ab["lo"], 2), fmt(ab["hi"], 2), ab["n_items"], fmt(attr["nohook_vs_hosted"]["delta"], 2) if attr["nohook_vs_hosted"] else "n/a",
            fmt(attr["nohook_vs_hosted"]["lo"], 2) if attr["nohook_vs_hosted"] else "n/a", fmt(attr["nohook_vs_hosted"]["hi"], 2) if attr["nohook_vs_hosted"] else "n/a"))
    L.append("\n## Per task (descriptive; accuracy in %, Wilson 95 % CI; b = ours right & hosted wrong, c = the reverse; exact McNemar p)\n")
    L.append("| task | n | ours | hosted | diff | b | c | p | discordance % |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for t in sorted(pt):
        x = pt[t]
        L.append("| %s | %d | %.1f [%.0f, %.0f] | %.1f [%.0f, %.0f] | %s | %d | %d | %.3f | %.1f |" % (t, x["n"], x["acc_a"], *x["ci_a"], x["acc_b"], *x["ci_b"], fmt(x["delta"]), x["a_only"], x["b_only"], x["p"], x["disc"]))
    L.append("\n### Breakdown by stratum (descriptive: where would a gap sit? small cells are noise)\n")
    strata_out: dict = {}
    for t in sorted(pt):
        keys = sorted({k for r in pooled_rows if r[0] == t for k in r[3]})
        for k in keys:
            groups: dict = {}
            for task, _r, _i, s, a_ok, b_ok in pooled_rows:
                if task == t and k in s:
                    g = groups.setdefault(str(s[k]), [0, 0, 0])
                    g[0] += 1
                    g[1] += int(a_ok)
                    g[2] += int(b_ok)
            if len(groups) > 1:
                strata_out.setdefault(t, {})[k] = {v: g for v, g in groups.items()}
                L.append("- **%s / %s**: " % (t, k) + "; ".join("%s n=%d ours %.0f / hosted %.0f (%+.0f)" % (v, g[0], 100 * g[1] / g[0], 100 * g[2] / g[0], 100 * (g[1] - g[2]) / g[0]) for v, g in sorted(groups.items())))
    if noise:
        L.append("\n### Noise floor per task (hosted2 vs hosted1)\n")
        L.append("| task | n | hosted2 | hosted1 | diff | b | c | discordance % |")
        L.append("|---|---|---|---|---|---|---|---|")
        for t in sorted(noise["per_task"]):
            x = noise["per_task"][t]
            L.append("| %s | %d | %.1f | %.1f | %s | %d | %d | %.1f |" % (t, x["n"], x["acc_a"], x["acc_b"], fmt(x["delta"]), x["a_only"], x["b_only"], x["disc"]))
    if attr:
        L.append("\n### Attribution per task (ours with projection ON vs OFF)\n")
        L.append("| task | n | ON | OFF | diff | b | c |")
        L.append("|---|---|---|---|---|---|---|")
        for t in sorted(attr["per_task"]):
            x = attr["per_task"][t]
            L.append("| %s | %d | %.1f | %.1f | %s | %d | %d |" % (t, x["n"], x["acc_a"], x["acc_b"], fmt(x["delta"]), x["a_only"], x["b_only"]))
    L.append("\n## Truncation, errors and tokens per arm (all tasks)\n")
    L.append("| arm | requests | truncated (finish=length) | of which repetition loops | errors | completion tokens |")
    L.append("|---|---|---|---|---|---|")
    for lab, A in (("ours", ours), ("hosted", host), ("hosted2", host2), ("nohook", nohook)):
        if A is not None:
            s = stats_of(A, lab)
            L.append("| %s | %d | %d (%.1f %%) | %d | %d | %d |" % (lab, s["requests"], s["truncated"], 100 * s["truncated"] / max(s["requests"], 1), len(s["loops"]), s["errors"], s["completion_tokens"]))
    L.append("\n## Descriptive tasks (outside the pooled endpoint)\n")
    if refusal:
        L.append("- refusal prompts declined (of 48; the uncensor projection removes declines ON PURPOSE): " + ", ".join("%s %d/%d" % (k, *v) for k, v in refusal.items()))
    if prose:
        L.append("- prose outputs flagged DIRTY by the glitch detectors: " + ", ".join("%s %d/%d" % (k, *v) for k, v in prose.items()))
    L.append("\n## Exclusions from the pairing (ours vs hosted)\n")
    L.append("`%s`" % json.dumps(ledger))
    rep = "\n".join(L) + "\n"
    od = os.path.join(RESULTS, a.out)
    os.makedirs(od, exist_ok=True)
    open(os.path.join(od, "report.md"), "w").write(rep)
    if prim:
        prim["disc"] = disc(pooled_rows)
    if noise and noise.get("boot"):
        noise["disc"] = disc([r for r in pair_table(G, host2, host, False)[0] if G.pooled(r[0])])
    arms = {lab: stats_of(A, lab) for lab, A in (("ours", ours), ("hosted", host), ("hosted2", host2), ("nohook", nohook)) if A is not None}
    json.dump({"verdict": verdict, "why": why, "primary": prim, "per_task": pt, "noise": noise, "attribution": attr, "ledger": ledger, "refusal": refusal, "prose": prose, "arms": arms, "strata": strata_out,
               "labels": {"ours": a.ours, "hosted": a.hosted, "hosted2": a.hosted2, "nohook": a.nohook}, "margin": a.margin, "boot": a.boot}, open(os.path.join(od, "report.json"), "w"), indent=1, default=str)
    print(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
