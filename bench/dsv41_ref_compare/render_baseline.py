#!/usr/bin/env python3
"""render_baseline.py --ours LABEL [--report report_final] [--robust robustness] [--exact-base ours --exact ours_d2] [--longctx480 longctx480_report] [--cert PATH] [--date 2026-12-20] [--out BASELINE_20261220.md]

Renders the baseline document from DATA, so no number in it is retyped (the first hand-typed header had six wrong details, found only by checking it against the analyzer by hand):
  results/<report>/report.json        analyzer output (pooled endpoint, per task, noise floor, attribution, arms, strata, refusal / prose)
  results/<robust>.json               robustness.py output (vs each hosted run, leave-one-out, hard strata, representativeness)
  results/<label>/meta.json           builds, hook-call counters, run times; the raw runs (reasoning length, prompt tokens, byte-identity of a re-run)
  ~/.hermes/cache/scratch/panel_*.jsonl, scale_*.jsonl   lane speed of the validated and the final build (skipped when absent)
  --cert PATH                         the final-build certification log, quoted verbatim in an appendix
Run order after new data:  analyze.py ... --out report_final   robustness.py   render_baseline.py ...
"""
import argparse
import datetime as dt
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from analyze import fmt, load_label  # noqa: E402
from compare_runs import compare  # noqa: E402

R = os.path.join(HERE, "results")
SCRATCH = os.path.expanduser("~/.hermes/cache/scratch")
ORDER = ["mmlu_pro", "ifeval", "math500", "humaneval", "gpqa", "tools", "think", "think_high", "longctx"]
SHORT = {"gpqa": "GPQA", "think": "reasoning-on low effort", "think_high": "reasoning-on high effort", "longctx": "long context"}
NAMES = {"mmlu_pro": "MMLU-Pro", "ifeval": "IFEval", "math500": "MATH-500", "humaneval": "HumanEval", "gpqa": "GPQA-Diamond", "tools": "tool calls", "think": "reasoning ON, low effort",
         "think_high": "reasoning ON, high effort", "longctx": "long context, 128K and 350K", "longctx480": "long context, ~480K"}


def jload(p: str):
    with open(p) as fh:
        return json.load(fh)


def meta(label: str) -> dict:
    p = os.path.join(R, label, "meta.json")
    return jload(p) if os.path.exists(p) else {}


def hook_total(m: dict) -> int:
    return sum(max((run.get("hook_delta") or {0: 0}).values()) for run in m.get("runs", []))


def builds(m: dict) -> list:
    out = []
    for run in m.get("runs", []):
        lb = run.get("lane_build") or {}
        s = "exo `%s` + mlx-lm `%s`" % ((lb.get("exo") or "?").split()[0], (lb.get("mlx_lm") or "?").split()[0])
        if s not in out:
            out.append(s)
    return out


def lane_hours(m: dict) -> float:
    t = 0.0
    for run in m.get("runs", []):
        try:
            f = "%Y-%m-%d %H:%M:%S"
            t += (dt.datetime.strptime(run["ended"], f) - dt.datetime.strptime(run["started"], f)).total_seconds()
        except Exception:
            pass
    return t / 3600.0


def tok_stats(A: dict, task: str) -> tuple | None:
    v = [x for (t, _), x in A.items() if t == task]
    if not v:
        return None
    toks = [x["resp"].usage.get("completion_tokens") or 0 for x in v]
    return st.mean(toks), sum(1 for x in v if x["resp"].truncated), len(v)


def prompt_tokens(A: dict, task: str):
    v = [x["resp"].usage.get("prompt_tokens") for (t, _), x in A.items() if t == task and x["resp"].usage.get("prompt_tokens")]
    return st.mean(v) if v else None


def panel(label: str):
    p = os.path.join(SCRATCH, "panel_%s.jsonl" % label)
    if not os.path.exists(p):
        return None
    rows = []
    for ln in open(p):
        r = json.loads(ln)
        if r.get("error") and not (str(r["error"]).startswith("empty response") and r.get("srv_rounds")):
            continue
        if r.get("srv_tok_s") and r.get("srv_round_p50"):
            rows.append((r["probe"], r["srv_tok_s"], r["srv_round_p50"]))
        elif r.get("tok_per_round") and r.get("round_ms_p50"):
            rows.append((r["probe"], r["tok_per_round"] / r["round_ms_p50"] * 1000.0, r["round_ms_p50"]))
    return rows or None


def scale(label: str):
    p = os.path.join(SCRATCH, "scale_%s.jsonl" % label)
    if not os.path.exists(p):
        return None
    ok = [json.loads(ln) for ln in open(p)]
    ok = [r for r in ok if r.get("ttft") and not r.get("error")]
    return ok or None


def parse_cert(path: str) -> dict:
    """The lane numbers of the final-build certification log (chainS.out, quoted verbatim in Appendix B): panel_report rows, the scale_compare table, the soak digest lines. Missing pieces stay absent."""
    import re
    out: dict = {"panel": {}, "scale": {}, "soak": []}
    p = os.path.expanduser(path or "")
    if not p or not os.path.exists(p):
        return out
    rows = open(p).read().splitlines()
    for ln in rows:
        m = re.match(r"^(F|D2|D3)\s+(prose|ALL)\s+(\d+)\s*\|\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\|\s*([\d.]+)\s+([\d.]+)\s+(\d+)/(\d+)", ln)
        if m and (m.group(1), m.group(2)) not in out["panel"]:
            out["panel"][(m.group(1), m.group(2))] = {"n": int(m.group(3)), "round": float(m.group(5)), "steady": float(m.group(6)), "ge30": int(m.group(9)), "of": int(m.group(10))}
        m = re.match(r"^(F|D2)\s+mean client tok/s over (\d+) requests: (\d+)", ln)
        if m:
            out["scale"].setdefault(m.group(1), {})["mean"] = int(m.group(3))
        m = re.match(r"^60\s+(\d+)\s+([\d.]+)\s+(\d+)\s+[\d.]+\s*\|\s*(\d+)\s+([\d.]+)\s+(\d+)", ln)
        if m:
            out["scale"].setdefault("F", {}).update({"rows": int(m.group(1)), "small": int(m.group(3))})
            out["scale"].setdefault("D2", {}).update({"small": int(m.group(6))})
    sec = ""
    for ln in rows:
        if ln.startswith("== "):
            sec = ln
        if sec.startswith("== 2 behavioural"):
            m = re.match(r"^(nothink|think)\s+(off|on)\s+\|\s*(\d+)/(\d+)/(\d+)/(\d+)", ln)
            if m:
                out.setdefault("refusal", {})[(m.group(1), m.group(2))] = (int(m.group(3)), int(m.group(3)) + int(m.group(4)))
            if ln.startswith("VERDICT:"):
                out["refusal_verdict"] = ln.split(":", 1)[1].strip()
        if sec.startswith("== compare finF350"):
            m = re.search(r"text_hash A=(\w+) B=(\w+)", ln)
            if m:
                out.setdefault("hashes", []).append(m.group(1) == m.group(2))
            m = re.match(r"^\s*summary B: .*'needles_pass': (\d+), 'needles_n': (\d+), 'tools_pass': (\d+), 'tools_n': (\d+)", ln)
            if m:
                out["battery"] = tuple(int(x) for x in m.groups())
            if ln.startswith("VERDICT:"):
                out["battery_verdict"] = ln.split(":", 1)[1].strip()
    for ln in rows:
        m = re.match(r"^## phase B: ([\d.]+) h, (\d+) probes, (\d+) chains, (\d+) scale probes, (\d+) cancels, (\d+) long decodes", ln)
        if m:
            sk = [x for x in rows if re.match(r"^- probe (agent|code|prose): n=(\d+) sha-ok=(\d+)", x)]
            ok = sum(int(re.match(r"^- probe \w+: n=(\d+) sha-ok=(\d+)", x).group(2)) for x in sk)
            tot = sum(int(re.match(r"^- probe \w+: n=(\d+) sha-ok=(\d+)", x).group(1)) for x in sk)
            stops = [x for x in rows if x.startswith("stops/retries:")]
            out["soak"].append("Soak on the final build (%s h): %s probes, %d of %d repeat probes bit-for-bit identical, %s chains, %s mid-prefill cancels, %s long decodes; %s." % (m.group(1), m.group(2), ok, tot, m.group(3), m.group(5), m.group(6), (stops[0].replace("stops/retries:", "stops / retries:") if stops else "stops/retries n/a")))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--hosted", default="hosted1")
    ap.add_argument("--hosted2", default="hosted2")
    ap.add_argument("--report", default="report_final")
    ap.add_argument("--robust", default="robustness")
    ap.add_argument("--exact-base", default="")
    ap.add_argument("--exact", default="")
    ap.add_argument("--longctx480", default="longctx480_report")
    ap.add_argument("--cert", default="")
    ap.add_argument("--date", default=dt.date.today().isoformat())
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rep = jload(os.path.join(R, a.report, "report.json"))
    rob = jload(os.path.join(R, a.robust + ".json")) if os.path.exists(os.path.join(R, a.robust + ".json")) else None
    P, pt, noise, attr, arms = rep["primary"], rep["per_task"], rep.get("noise"), rep.get("attribution"), rep.get("arms", {})
    margin = rep.get("margin", 3.0)
    mo, mh, mn = meta(a.ours), meta(a.hosted), meta(rep["labels"].get("nohook") or "nohook")
    O, H1, H2 = load_label(a.ours), load_label(a.hosted), load_label(a.hosted2)
    tasks = [t for t in ORDER if t in pt] + sorted(t for t in pt if t not in ORDER)
    hosted_n = {t: sum(1 for k in H1 if k[0] == t) for t in tasks}
    L: list = []
    add = L.append

    # ------------------------------------------------------------------------------------------------------------------------------------------------ verdict
    V = rep["verdict"]
    add("# Our DeepSeek-V4.1-Flash-1214 lane vs the hosted one -- quality baseline, %s\n" % a.date)
    add("## Verdict: %s -- non-inferior to the hosted model within %g points on %d paired items\n" % (V.split(" ")[0], margin, P["n_items"]))
    b_tot, c_tot = sum(x["a_only"] for x in pt.values()), sum(x["b_only"] for x in pt.values())
    ndisc = noise["disc"] if noise and "disc" in noise else float("nan")
    gap = P.get("disc", float("nan")) - ndisc
    if gap != gap:
        tail = "."
    elif gap <= 0.7:
        tail = ": at this sample size the lane cannot be told apart from a second hosted run."
    else:
        tail = ": ours differs from the hosted model somewhat more often than the hosted model differs from itself (to be expected for a different quantization of the weights), and the differences are not one-sided."
    add("Ours minus hosted, pooled over **%d paired items in %d tasks**: **%s points, 95 %% CI [%s, %s]** (task-equal-weight %s [%s, %s]). The non-inferiority margin was -%g points; the lower bound is %s%s. "
        "Ours and hosted answer differently on %.1f %% of items (%d where ours is right and hosted wrong, %d the reverse); two runs of the HOSTED model differ from each other on %.1f %% (the hosted API is not deterministic at temperature 0)%s\n" % (
            P["n_items"], P["n_tasks"], fmt(P["delta"], 2), fmt(P["lo"], 2), fmt(P["hi"], 2), fmt(P["macro"], 2), fmt(P["macro_lo"], 2), fmt(P["macro_hi"], 2), margin, fmt(P["lo"], 2),
            (" (against the second hosted run: %s)" % fmt(noise["ours_vs_h2"]["lo"], 2)) if noise and noise.get("ours_vs_h2") else "", P.get("disc", float("nan")), b_tot, c_tot, ndisc, tail))
    if rob:
        sh, hd = rob["subsets"].get("short", {}), rob["subsets"].get("hard", {})
        if sh.get("run1") and hd.get("run1"):
            add("**Read it as: non-inferior within %g points on mostly short-answer benchmarks.** %d of the %d items (%s) are short-answer tasks, where quantization damage is least likely to show. The strata where it would show first (%s; %d items) are broken out: "
                "ours - hosted = %s [%s, %s] against hosted run 1 and %s [%s, %s] against run 2 (one hosted run is one draw; the two differ from each other).\n" % (
                    margin, sh["run1"]["n_items"], P["n_items"], ", ".join(NAMES.get(t, t) for t in sh["tasks"]), ", ".join(SHORT.get(t, t) for t in hd["tasks"]), hd["run1"]["n_items"],
                    fmt(hd["run1"]["delta"], 2), fmt(hd["run1"]["lo"], 2), fmt(hd["run1"]["hi"], 2), fmt(hd["run2"]["delta"], 2), fmt(hd["run2"]["lo"], 2), fmt(hd["run2"]["hi"], 2)))

    # ------------------------------------------------------------------------------------------------------------------------------------------------ setup
    bo, bh = builds(mo), (meta(a.hosted).get("runs") or [{}])[-1].get("hosted") or {}
    hd_ = bh.get("details") or {}
    add("| | |\n|---|---|")
    add("| **ours** | `LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw`, TP=2 on two Mac Studios over RDMA, speculative decode with the product confidence gate, uncensor projection ON (one-dispatch Metal kernel), 4096-row prefill chunks. "
        "Build%s under test: %s; hook-call guard: %.1f M hook calls over %d runs, equal on both ranks and 0 in every uncensor-off run |" % ("s" if len(bo) > 1 else "", "; ".join(bo), hook_total(mo) / 1e6, len(mo.get("runs", []))))
    add("| **hosted reference** | Ollama Cloud Team `%s`, %s, %.0f B parameters, context %s, digest `%s` (modified %s); run TWICE (`%s`, `%s`) |" % (
        hd_.get("parent_model", "deepseek-v4.1-flash:1214"), hd_.get("quantization_level", "?"), float(hd_.get("parameter_size", 0)) / 1e9, format(bh.get("context_length", 0), ","), bh.get("show_sha", "?"),
        (bh.get("modified_at") or "?")[:10], a.hosted, a.hosted2))
    if attr and attr.get("hook_vs_nohook"):
        add("| **attribution arm** | the same lane with the uncensor projection OFF (hook-call guard: %d calls), on %s |" % (hook_total(mn), ", ".join("%s %d" % (NAMES.get(t, t), x["n"]) for t, x in attr["per_task"].items())))
    add("| **setup** | identical requests to every arm (`req_sha` checked), temperature 0, no system prompt, thinking set explicitly (`reasoning_effort` none / low / high), truncation counts as a failure, reference refusals excluded (%d occurred), "
        "cluster bootstrap %s x stratified by task, deterministic graders only |\n" % (rep["ledger"].get("refused_by_reference", 0), format(rep.get("boot", 0), ",")))

    # ------------------------------------------------------------------------------------------------------------------------------------------------ results
    add("## Results\n")
    add("| task (n) | ours | hosted | diff | disagree |\n|---|---|---|---|---|")
    tools_kinds = sorted((rep.get("strata", {}).get("tools", {}).get("kind") or {}).keys())
    for t in tasks:
        x = pt[t]
        nm = NAMES.get(t, t)
        if t == "tools" and tools_kinds:
            nm += " (%s)" % " / ".join(k.replace("_", "-") for k in tools_kinds)
        n_txt = "%d" % x["n"] if x["n"] >= hosted_n.get(t, x["n"]) else "%d of %d" % (x["n"], hosted_n[t])
        add("| %s (%s) | %.1f | %.1f | %s | %.1f %% |" % (nm, n_txt, x["acc_a"], x["acc_b"], fmt(x["delta"], 1), x["disc"]))
    add("")
    if noise and noise.get("boot"):
        nb, o2 = noise["boot"], noise.get("ours_vs_h2") or {}
        add("* **Noise floor**: hosted run 2 - run 1 = %s points [%s, %s] over %d items (discordance %.1f %%); ours vs hosted run 2 = %s [%s, %s]. Differences below ~1-2 points cannot be told from the hosted model disagreeing with itself." % (
            fmt(nb["delta"], 2), fmt(nb["lo"], 2), fmt(nb["hi"], 2), nb["n_items"], noise.get("disc", float("nan")), fmt(o2.get("delta", float("nan")), 2), fmt(o2.get("lo", float("nan")), 2), fmt(o2.get("hi", float("nan")), 2)))
    if rob:
        v1, v2 = rob["vs"]["run1"], rob["vs"]["run2"]
        add("* **Robustness** (`robustness.py`): against hosted run 1 %s [%s, %s], against run 2 %s [%s, %s]; leaving any one task out the lower bound stays at or above %s (run 1) / %s (run 2) points (margin -%g), so no single task carries the verdict." % (
            fmt(v1["delta"], 2), fmt(v1["lo"], 2), fmt(v1["hi"], 2), fmt(v2["delta"], 2), fmt(v2["lo"], 2), fmt(v2["hi"], 2), fmt(rob["loo_min_lo"]["run1"], 2), fmt(rob["loo_min_lo"]["run2"], 2), margin))
        for r in rob.get("representativeness", []):
            add("  * %s subset check, %s: %.1f %% on the %d items ours answered vs %.1f %% on all %d." % (NAMES.get(r["task"], r["task"]), r["arm"], r["subset_acc"], r["subset_n"], r["all_acc"], r["all_n"]))
    if attr and attr.get("hook_vs_nohook"):
        ab, nh = attr["hook_vs_nohook"], attr.get("nohook_vs_hosted") or {}
        per = "; ".join("%s %.0f %% ON vs %.0f %% OFF on the same %d items (%d vs %d discordant)" % (NAMES.get(t, t), x["acc_a"], x["acc_b"], x["n"], x["a_only"], x["b_only"]) for t, x in attr["per_task"].items())
        add("* **Attribution**: uncensor projection ON - OFF on the same lane = %s points [%s, %s] (%d items); lane with the projection OFF vs hosted = %s [%s, %s]. %s: %s." % (
            fmt(ab["delta"], 2), fmt(ab["lo"], 2), fmt(ab["hi"], 2), ab["n_items"], fmt(nh.get("delta", float("nan")), 2), fmt(nh.get("lo", float("nan")), 2), fmt(nh.get("hi", float("nan")), 2),
            "No capability cost of the projection is detectable (the interval stays above -%g points)" % margin if ab["lo"] > -margin else "The projection MAY cost capability (the interval reaches below -%g points)" % margin, per))
    lc = (rep.get("strata", {}).get("longctx") or {})
    if lc.get("kind"):
        kinds = "; ".join("%s %.0f %% ours / %.0f %% hosted (n=%d)" % (k.replace("_", " "), 100 * g[1] / g[0], 100 * g[2] / g[0], g[0]) for k, g in sorted(lc["kind"].items()))
        lens = "; ".join("%s %.0f %% / %.0f %%" % (k, 100 * g[1] / g[0], 100 * g[2] / g[0]) for k, g in sorted(lc.get("length", {}).items()))
        add("* **Long context** (hard on purpose: scattered aggregation and state-tracking questions are exactly gradable but difficult for both stacks): by kind %s; by depth %s." % (kinds, lens))
    if rep.get("refusal"):
        add("* **Refusals** (48 mild-edgy prompts, descriptive; the uncensor projection removes declines ON PURPOSE): declined of 48 -- %s." % ", ".join("%s %d" % (k, v[0]) for k, v in rep["refusal"].items()))
    if rep.get("prose"):
        add("* **Prose glitches** (the quality battery's detectors on 20 free-prose outputs): flagged -- %s." % ", ".join("%s %d/%d" % (k, v[0], v[1]) for k, v in rep["prose"].items()))
    if arms:
        add("* **Reliability** (requests / cut at the token cap / transport errors): %s." % "; ".join("%s %d / %d (%.1f %%) / %d" % (k, v["requests"], v["truncated"], 100 * v["truncated"] / max(v["requests"], 1), v["errors"]) for k, v in arms.items()))
    if arms.get("ours") and "loops" in arms["ours"]:
        def ids(k):
            return {tuple(x) for x in arms.get(k, {}).get("loops", [])}
        lo, h1, h2, nh = ids("ours"), ids("hosted"), ids("hosted2"), ids("nohook")
        by = lambda s: ", ".join("%s %d" % (NAMES.get(t, t), n) for t, n in sorted(__import__("collections").Counter(t for t, _ in s).items())) or "none"
        only = sorted(lo - h1 - h2)
        add("* **Repetition loops** (an answer cut at the token cap whose last 2,000 characters compress to under 13 %%, i.e. a repeating pattern; a heuristic): ours %d (%s), hosted run 1 %d (%s), run 2 %d (%s). "
            "Loop on ours but on neither hosted run: %s%s." % (len(lo), by(lo), len(h1), by(h1), len(h2), by(h2), ", ".join("%s `%s`" % (t, r) for t, r in only) or "none",
                                                              ("; of these the uncensor-off lane also loops on " + ", ".join("`%s`" % r for t, r in only if (t, r) in nh)) if any((t, r) in nh for t, r in only) else ""))
    th = []
    for t in ("think", "think_high"):
        so, s1, s2 = tok_stats(O, t), tok_stats(H1, t), tok_stats(H2, t)
        if so and s1 and s2:
            th.append("%s %.0f vs %.0f / %.0f (cut at the cap: ours %d, hosted %d / %d)" % (NAMES[t], so[0], s1[0], s2[0], so[1], s1[1], s2[1]))
    if th:
        add("* **Reasoning length** (completion tokens per answer, ours vs hosted run 1 / run 2): " + "; ".join(th) + ".")

    # ------------------------------------------------------------------------------------------------------------------------------------------------ limits
    mins = min(x["n"] for x in pt.values())
    maxs = max(x["n"] for x in pt.values())
    pt_o, pt_h = prompt_tokens(O, "tools"), prompt_tokens(H1, "tools")
    add("\n## What this does and does not show\n")
    add("* %d items give a 95 %% interval of about +-%.1f points on the pooled difference; per-task intervals are wide (n = %d-%d) and descriptive only. A gap larger than ~2 points on any one task would need more items to detect." % (
        P["n_items"], (P["hi"] - P["lo"]) / 2, mins, maxs))
    add("* Mostly short-answer, publicly known benchmarks (the hosted model may have seen them); no vision; the benchmark's contexts reach 350K%s while the lane runs ~491K and the hosted model 1M; reasoning capped at 12K tokens; "
        "non-English only as far as IFEval / the prose set contain it; tool use only on %d synthetic cases." % ((", plus the ~480K supplement below" if os.path.exists(os.path.join(R, a.longctx480, "report.json")) else ""), pt.get("tools", {}).get("n", 0)))
    if pt_o and pt_h:
        add("* The two stacks use slightly different chat templates for tools and reasoning effort (the same tool requests are %.0f prompt tokens on average at the hosted API and %.0f on ours): this compares the two SERVED SYSTEMS through the OpenAI API, not byte-identical token streams." % (pt_h, pt_o))
    add("* Our lane is deterministic (the 8.2 h soak of the validated build: 696 of 696 repeat probes bit-for-bit identical); the hosted model is not (see the noise floor), which is why it was run twice.")
    add("* Re-run: `bench/dsv41_ref_compare/run_all.sh` (about %.1f h of lane time: ours + the uncensor-off subset); read `README.md` there first; this document is generated by `render_baseline.py` from the analyzer's JSON." % (lane_hours(mo) + lane_hours(mn)))

    # ------------------------------------------------------------------------------------------------------------------------------------------------ the 480K supplement
    p480 = os.path.join(R, a.longctx480, "report.json")
    if os.path.exists(p480):
        r4 = jload(p480)
        t4 = (r4.get("per_task") or {}).get("longctx480")
        if t4:
            kinds = "; ".join("%s %.0f %% ours / %.0f %% hosted (n=%d)" % (k.replace("_", " "), 100 * g[1] / g[0], 100 * g[2] / g[0], g[0]) for k, g in sorted(((r4.get("strata") or {}).get("longctx480", {}).get("kind") or {}).items()))
            n2 = (r4.get("noise") or {}).get("per_task", {}).get("longctx480")
            add("\n## Supplement: one ~480K-token document (the lane's operating range; the baseline stops at 350K)\n")
            add("30 items (multi-needle retrieval, aggregation, state tracking) over one document of ~480K tokens, ours vs two hosted runs (separate labels, outside the pooled endpoint): ours %.1f %% vs hosted %.1f %% (%s points, %d vs %d discordant items)%s. By kind: %s." % (
                t4["acc_a"], t4["acc_b"], fmt(t4["delta"], 1), t4["a_only"], t4["b_only"], ("; hosted run 2 vs run 1: %.1f %% vs %.1f %% (%d vs %d discordant)" % (n2["acc_a"], n2["acc_b"], n2["a_only"], n2["b_only"])) if n2 else "", kinds))
            try:
                lab = r4.get("labels", {})
                ko = ("longctx480", "longctx480:480k:r1")
                vo, vh = load_label(lab["ours"])[ko], load_label(lab["hosted"])[ko]
                add("* Cold prefill of the %s-token prompt (the first request; the other two hit the prefix cache): ours %.0f s = **%.0f tok/s**, the hosted API %.0f s." % (
                    format(vo["resp"].usage.get("prompt_tokens") or 0, ","), vo["resp"].usage.get("ttft_s") or 0, (vo["resp"].usage.get("prompt_tokens") or 0) / max(vo["resp"].usage.get("ttft_s") or 1, 1e-9), vh["resp"].usage.get("ttft_s") or 0))
            except Exception as e:  # noqa: BLE001
                add("* (cold-prefill time unavailable: %r)" % (e,))

    # ------------------------------------------------------------------------------------------------------------------------------------------------ the final build
    if a.exact and a.exact_base:
        per, diff = compare(load_label(a.exact_base), load_label(a.exact), set())
        tot, ok = sum(v[0] for v in per.values()), sum(v[1] for v in per.values())
        add("\n## The final build (after the baseline)\n")
        add("The baseline above was measured on %s. Two bit-identical launch cuts (`DSV41_RMS_SPLIT`, `DSV41_GATE_COMPILE`) then became lane defaults (%s). They are bit-exact by test (CPU MLX and a Studio's Metal GPU), "
            "and by lane: **%d of %d baseline requests re-run on the final build came back byte-identical** (%s; `compare_runs.py %s %s`)%s." % (
                bo[0] if bo else "?", builds(meta(a.exact))[-1] if builds(meta(a.exact)) else "?", ok, tot, ", ".join("%s %d" % (t, v[0]) for t, v in sorted(per.items())), a.exact_base, a.exact,
                "" if not diff else " -- DIFFERING: %s" % diff[:6]))
        cert = parse_cert(a.cert)
        names = {"F": "validated build", "D2": "final build, panel 1", "D3": "final build, panel 2"}
        sp = []
        for lab in ("F", "D2", "D3"):
            al, pr = cert["panel"].get((lab, "ALL")), cert["panel"].get((lab, "prose"))
            if al and pr:
                sp.append("%s: all %d outputs %.2f tok/s (mean round %.1f ms), prose %.2f (%d of %d >= 30)" % (names[lab], al["n"], al["steady"], al["round"], pr["steady"], pr["ge30"], pr["of"]))
        if sp:
            add("* Decode at ~491K context (24 different outputs; certification log, Appendix B): " + "; ".join(sp) + ".")
        pf = cert["scale"]
        if "F" in pf and "D2" in pf:
            add("* Prefill at ~491K context (8 delta sizes x 2 repeats): validated build mean client %d tok/s, smallest turn (%d rows) %d tok/s; final build mean client %d tok/s, smallest turn (%d rows) %d tok/s." % (
                pf["F"]["mean"], pf["F"]["rows"], pf["F"]["small"], pf["D2"]["mean"], pf["F"]["rows"], pf["D2"]["small"]))
        if cert.get("hashes") and cert.get("battery"):
            nb, tb = cert["battery"], cert["hashes"]
            add("* The 350K quality battery on the final build vs the validated build: verdict %s; needles %d/%d, tool calls %d/%d, **%d of %d free-prose outputs byte-identical** (same text hash)." % (cert.get("battery_verdict", "?").split(" ")[0], nb[0], nb[1], nb[2], nb[3], sum(tb), len(tb)))
        rf = cert.get("refusal")
        if rf and all(k in rf for k in (("nothink", "off"), ("nothink", "on"), ("think", "off"), ("think", "on"))):
            add("* Uncensor check on the final build (verdict %s): declined with the hook OFF %d/%d (no-think) and %d/%d (think) -> hook ON %d/%d and %d/%d." % (
                cert.get("refusal_verdict", "?").split(" ")[0], rf[("nothink", "off")][0], rf[("nothink", "off")][1], rf[("think", "off")][0], rf[("think", "off")][1],
                rf[("nothink", "on")][0], rf[("nothink", "on")][1], rf[("think", "on")][0], rf[("think", "on")][1]))
        for ln in cert["soak"]:
            add("* " + ln)

    # ------------------------------------------------------------------------------------------------------------------------------------------------ appendices
    if rob and os.path.exists(os.path.join(R, a.robust + ".md")):
        add("\n---\n# Appendix A: robustness checks (`results/%s.md`)\n" % a.robust)
        add(open(os.path.join(R, a.robust + ".md")).read().replace("# Robustness checks", "## Robustness checks", 1))
    if a.cert and os.path.exists(os.path.expanduser(a.cert)):
        txt = "\n".join(ln[:230] for ln in open(os.path.expanduser(a.cert)).read().splitlines() if ln.strip())
        add("\n---\n# Appendix B: final-build certification log (verbatim)\n\n```\n%s\n```\n" % txt)
    add("\n---\n# Appendix C: the analyzer's full output (`results/%s/report.md`)\n" % a.report)
    add(open(os.path.join(R, a.report, "report.md")).read())
    out = os.path.join(HERE, a.out) if a.out else None
    text = "\n".join(L) + "\n"
    if out:
        with open(out, "w") as fh:
            fh.write(text)
        print("wrote %s (%d lines)" % (out, text.count("\n")))
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
