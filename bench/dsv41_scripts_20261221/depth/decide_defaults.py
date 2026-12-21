#!/usr/bin/env python3
"""decide_defaults.py -- the two settings of the final defaults that hang on the last lane arms. stdout = shell assignments (AFFINE=0|1, AGREE=coord|main), stderr = the numbers and the reasoning.

DSV41_AFFINE_FUSE (chainH12 arm AF, compared with arm BD = the same build without the flag):
    1  only if BOTH runners logged ``N projections folded`` with N > 0, at least 20 panel outputs are comparable and ALL of them are text-identical to BD (the fusion is bit-identical on Metal, so a single
       difference is a bug, not noise), the mean round p50 is at least 0.4 ms shorter and the mean steady tok/s is not lower.
EXO_DSV41_GATE_AGREE (chainH13 arms GC = coord agreement, GM = main-group all_sum, both with the same gate):
    main  only if GM's panel is text-identical to BD's, its rank agreement is clean (0 g / accepted mismatches), the gate engaged, the agreement costs at least 0.3 ms less per gated round than GC's and the
          mean steady tok/s is not lower than GC's (minus 0.05 noise).
Anything missing, failed or unclear keeps the safe value (0 / coord) and says why.
"""
import os
import re
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import panel_report as pr  # noqa: E402  (load(label): the successful panel records, server-side stats first)

S = os.path.expanduser("~/.hermes/cache/scratch")


def say(msg: str) -> None:
    print(msg, file=sys.stderr)


def arm_stats(label: str):
    rows = pr.load(label)
    if not rows:
        return None
    return {"n": len(rows), "steady": st.mean(r["steady"] for r in rows.values()), "rms": st.mean(r["rms"] for r in rows.values()), "tpr": st.mean(r["tpr"] for r in rows.values())}


def same(a: str, b: str) -> tuple[int, int]:
    out = subprocess.run([sys.executable, os.path.join(HERE, "ab_same.py"), "panel", a, b], capture_output=True, text=True).stdout
    m = re.search(r"(\d+) compared, (\d+) identical", out)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def read(path: str) -> str:
    try:
        return open(path, errors="replace").read()
    except OSError:
        return ""


def decide_affine() -> int:
    txt = read(S + "/chainH12.out")
    folded = []
    for tag in ("S1", "S2"):
        m = re.search(r"fuse \(%s\):.*?(\d+) projections folded in (\d+) blocks" % tag, txt)
        folded.append(int(m.group(1)) if m else 0)
    bd, af = arm_stats("BD"), arm_stats("AF")
    if not af or not bd:
        say("AFFINE: no panel for %s -> 0" % ("AF" if not af else "BD"))
        return 0
    cmp_n, cmp_same = same("BD", "AF")
    d_rms = bd["rms"] - af["rms"]
    d_ss = af["steady"] - bd["steady"]
    say("AFFINE: folded S1=%d S2=%d | texts %d/%d identical to BD | round ms %.1f -> %.1f (%+.2f) | steady %.2f -> %.2f (%+.2f) | n=%d" % (folded[0], folded[1], cmp_same, cmp_n, bd["rms"], af["rms"], -d_rms, bd["steady"], af["steady"], d_ss, af["n"]))
    if min(folded) <= 0:
        say("AFFINE: the flag did not engage on both runners -> 0")
        return 0
    if cmp_n < 20 or cmp_same != cmp_n:
        say("AFFINE: texts are not all identical to BD (%d of %d) -> 0 (a bit-identical change must not move a token)" % (cmp_same, cmp_n))
        return 0
    if d_rms < 0.4 or d_ss < 0:
        say("AFFINE: no clear gain (round -%.2f ms, steady %+.2f) -> 0" % (d_rms, d_ss))
        return 0
    say("AFFINE: 1")
    return 1


def sections(txt: str) -> dict[str, str]:
    parts = re.split(r"^== arm (\w+) launch", txt, flags=re.M)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def gate_numbers(sec: str):
    ok = re.search(r"RANK AGREEMENT over (\d+) paired rounds: g differs in (\d+), accepted differs in (\d+)", sec)
    gated = re.search(r"gated rounds: (\d+) of (\d+)", sec)
    gag = re.search(r"of which the cross-rank AGREEMENT: mean ([\d.]+) ms", sec)
    return {
        "paired": int(ok.group(1)) if ok else 0,
        "mismatch": (int(ok.group(2)) + int(ok.group(3))) if ok else None,
        "gated": int(gated.group(1)) if gated else 0,
        "never_engaged": "NEVER ENGAGED" in sec,
        "gag": float(gag.group(1)) if gag else None,
    }


def decide_agree() -> str:
    secs = sections(read(S + "/chainH13.out"))
    gc, gm = secs.get("GC"), secs.get("GM")
    if gc is None or gm is None:
        say("AGREE: chainH13 has no %s section -> coord" % ("GC" if gc is None else "GM"))
        return "coord"
    ngc, ngm = gate_numbers(gc), gate_numbers(gm)
    sgc, sgm, bd = arm_stats("GC"), arm_stats("GM"), arm_stats("BD")
    cmp_n, cmp_same = same("BD", "GM")
    say("AGREE: GC %s | GM %s" % (ngc, ngm))
    if not sgc or not sgm or not bd:
        say("AGREE: a panel is missing -> coord")
        return "coord"
    say("AGREE: steady GC %.2f GM %.2f | round ms GC %.1f GM %.1f | GM texts %d/%d identical to BD" % (sgc["steady"], sgm["steady"], sgc["rms"], sgm["rms"], cmp_same, cmp_n))
    if ngm["never_engaged"] or ngm["gated"] < 1000 or ngm["mismatch"] != 0:
        say("AGREE: GM did not run a clean gated lane (engaged=%s gated=%d mismatches=%s) -> coord" % (not ngm["never_engaged"], ngm["gated"], ngm["mismatch"]))
        return "coord"
    if cmp_n < 20 or cmp_same != cmp_n:
        say("AGREE: GM texts differ from BD -> coord")
        return "coord"
    if ngc["gag"] is None or ngm["gag"] is None or ngc["gag"] - ngm["gag"] < 0.3:
        say("AGREE: the main-group agreement is not cheaper by 0.3 ms (GC %s, GM %s) -> coord" % (ngc["gag"], ngm["gag"]))
        return "coord"
    if sgm["steady"] < sgc["steady"] - 0.05:
        say("AGREE: GM is slower overall -> coord")
        return "coord"
    say("AGREE: main")
    return "main"


def main() -> int:
    try:
        affine = decide_affine()
    except Exception as e:  # noqa: BLE001 - never let a parsing problem stop the night: take the safe value
        say("AFFINE: decision failed (%r) -> 0" % (e,))
        affine = 0
    try:
        agree = decide_agree()
    except Exception as e:  # noqa: BLE001
        say("AGREE: decision failed (%r) -> coord" % (e,))
        agree = "coord"
    print("AFFINE=%d" % affine)
    print("AGREE=%s" % agree)
    return 0


if __name__ == "__main__":
    sys.exit(main())
