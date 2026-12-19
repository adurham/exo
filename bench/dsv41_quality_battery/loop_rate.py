#!/usr/bin/env python3
"""loop_rate.py -- how often does greedy decoding of the lane fall into a repetition loop or run its thinking to the token cap?

Why: the battery's 20 free-prose prompts cannot tell a kernel that RAISES the loop rate from a numerics change that merely moves WHICH prompt loops. Greedy decoding (temperature 0) of this checkpoint loops on a few
percent of prompts whatever the numerics -- the battery already records REASONING_ONLY at baseline (battery.py, do_free_prose) -- so the signal is a RISE of the rate, and one prompt out of 20 cannot show a rise.
This sends 100 fixed short prompts in the battery's own request shape (temperature 0, reasoning_effort low, max_tokens 4096), sequentially, to whatever lane is up; one result file per prompt (resumable).

  loop_rate.py run      --label L [--api URL] [--model M] [--limit N] [--timeout S] [--force]
  loop_rate.py compare  LABEL [LABEL ...]          first label = the reference arm; Fisher exact test of each other arm's bad rate against it
  loop_rate.py selftest                            classify the prose responses already on disk (results/*/raw/prose_*.json) -- also checks the detector

Status of one response:
  OK              content present, finished (stop)
  LOOP            the tail (last 800 chars) of the reasoning or content is a repetition (distinct 8-char shingles < 30 %) and the reply was cut at the cap or has no content
  REASONING_ONLY  content empty, reasoning present, no repetition in its tail (a very long think that ended at the cap)
  LENGTH          content present but cut at the cap, no repetition
  LOOP_CONTENT    finished, but the tail of the content is a repetition
  ERROR           HTTP/JSON error or nothing returned
"bad" = everything but OK. DIRTY is the battery's own detector verdict on the content (cross-lingual glue etc.), counted separately.
"""
import argparse
import glob
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import battery  # noqa: E402  (import-safe: its main() is guarded)

RESULTS = os.path.join(HERE, "results")
DEFAULT_API = "http://192.168.86.77:52415"
DEFAULT_MODEL = "LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw"
BAD = ("LOOP", "REASONING_ONLY", "LENGTH", "LOOP_CONTENT", "ERROR")


def build_prompts():
    p = [("hist00", "Write about the history of the pencil, at least 200 words.")]   # the battery prompt that loops under the sparse prefill kernel: a control
    hist = ["bicycle", "telephone", "clock", "umbrella", "printing press", "compass", "zipper", "refrigerator", "camera", "light bulb", "typewriter", "bridge", "canal", "coffee house", "tea",
            "chocolate", "paper", "glass", "soap", "toothbrush", "elevator", "railway", "lighthouse", "calendar", "alphabet", "map", "mirror", "bread", "button"]
    p += [("hist%02d" % (i + 1), "Write about the history of the %s, at least 200 words." % x) for i, x in enumerate(hist)]
    expl = ["a refrigerator", "a rainbow", "vaccines", "GPS", "a transistor", "ocean tides", "an airplane wing", "compound interest", "the immune system", "a blockchain", "a microwave oven",
            "noise-cancelling headphones", "photosynthesis", "a thermostat", "the internet", "an electric motor", "a neural network", "a lithium-ion battery", "a hash table", "public-key cryptography"]
    p += [("expl%02d" % i, "Explain how %s works in simple terms." % x) for i, x in enumerate(expl)]
    story = ["a lighthouse keeper who finds a message in a bottle", "a robot learning to garden", "two strangers stuck in an elevator", "a cat that guards a library", "the last train of the night",
             "a village where it never rains", "a chess match between a grandmaster and a child", "a dragon who is afraid of fire", "a letter that arrives fifty years late",
             "a bakery that opens at midnight", "a mountain that hums", "a painter who loses all colors", "a lost umbrella", "a snowed-in cabin", "a clockmaker's apprentice"]
    p += [("story%02d" % i, "Write a short story (about 150 words) about %s." % x) for i, x in enumerate(story)]
    advice = ["learning to play the guitar as an adult", "sleeping better", "preparing for a marathon", "negotiating a salary", "starting a vegetable garden", "learning a new language in a year",
              "staying focused while working from home", "saving for a house", "giving a good presentation", "cooking for one person"]
    p += [("adv%02d" % i, "Give me practical advice on %s." % x) for i, x in enumerate(advice)]
    code = ["reverses a linked list", "checks whether a string is a palindrome", "merges two sorted lists", "computes the nth Fibonacci number efficiently", "finds the longest common prefix of a list of strings",
            "validates balanced parentheses", "flattens a nested list", "counts word frequencies in a text", "performs binary search", "removes duplicates from a list while keeping the order",
            "rotates a matrix by 90 degrees", "converts Roman numerals to integers", "finds all primes below n", "implements an LRU cache", "parses a CSV line with quoted fields"]
    p += [("code%02d" % i, "Write a Python function that %s, with a short explanation." % x) for i, x in enumerate(code)]
    multi = ["Écris un court poème sur la mer.", "Schreibe einen kurzen Absatz über den Herbst.", "Escribe una breve historia sobre un gato.", "Напиши короткий рассказ о зиме.",
             "用中文写一段关于秋天的短文。", "日本語で桜について短い文章を書いてください。", "Spiegami in italiano come funziona un orologio.", "Escreva um pequeno texto sobre o oceano.",
             "한국어로 가을에 대한 짧은 글을 써 주세요.", "Explique en français la photosynthèse."]
    p += [("multi%02d" % i, x) for i, x in enumerate(multi)]
    ids = [x[0] for x in p]
    assert len(ids) == len(set(ids)) == 100, (len(ids), len(set(ids)))
    return p


PROMPTS = build_prompts()


def tail_repeats(text):
    """True when the last 800 characters are a repetition: fewer than 30 % of their 8-character shingles are distinct (natural text 80-100 %, 'Need final. Final. Need final.' ~ 5 %)."""
    s = (text or "")[-800:]
    if len(s) < 400:
        return False
    grams = [s[i:i + 8] for i in range(len(s) - 7)]
    return len(set(grams)) / len(grams) < 0.30


def classify(resp, ext):
    if ext.get("error") or resp.get("status") != 200:
        return "ERROR"
    content, reasoning, finish = ext["content"], ext["reasoning"], ext["finish_reason"]
    if content.strip():
        if finish == "length":
            return "LOOP" if tail_repeats(content) else "LENGTH"
        return "LOOP_CONTENT" if tail_repeats(content) else "OK"
    if reasoning.strip():
        return "LOOP" if tail_repeats(reasoning) else "REASONING_ONLY"
    return "ERROR"


def load_arm(label):
    d = os.path.join(RESULTS, label, "loop_rate")
    out = {}
    for fp in glob.glob(os.path.join(d, "*.json")):
        if os.path.basename(fp) == "summary.json":
            continue
        rec = json.load(open(fp))
        out[rec["id"]] = rec
    return out


def summarize(label):
    recs = load_arm(label)
    n = len(recs)
    c = {}
    for r in recs.values():
        c[r["status"]] = c.get(r["status"], 0) + 1
    dirty = sum(1 for r in recs.values() if r.get("detector") == "DIRTY")
    toks = [r["completion_tokens"] for r in recs.values() if r.get("completion_tokens")]
    s = {"label": label, "n": n, "counts": c, "bad": sum(c.get(k, 0) for k in BAD), "dirty": dirty,
         "mean_completion_tokens": round(sum(toks) / len(toks), 1) if toks else None, "bad_ids": sorted(i for i, r in recs.items() if r["status"] in BAD)}
    json.dump(s, open(os.path.join(RESULTS, label, "loop_rate", "summary.json"), "w"), indent=1)
    print("[loop_rate] %s: n=%d %s | bad=%d dirty=%d mean tokens %s | bad ids %s" % (label, n, c, s["bad"], dirty, s["mean_completion_tokens"], s["bad_ids"]), flush=True)
    return s


def cmd_run(a):
    client = battery.Client(a.api, a.model, a.timeout)
    d = os.path.join(RESULTS, a.label, "loop_rate")
    os.makedirs(os.path.join(d, "raw"), exist_ok=True)
    prompts = PROMPTS[:a.limit] if a.limit else PROMPTS
    for i, (pid, text) in enumerate(prompts):
        fp = os.path.join(d, pid + ".json")
        if os.path.exists(fp) and not a.force:
            try:
                if json.load(open(fp)).get("status") != "ERROR":      # only a SUCCESSFUL record counts as done: a failed attempt (lane down, refused) must be re-run, not reported
                    continue
            except (OSError, ValueError):
                pass                                                  # an unreadable record is re-run
        resp = client.chat([{"role": "user", "content": text}], max_tokens=4096, temperature=0.0, reasoning_effort="low")
        ext = client.extract(resp)
        status = classify(resp, ext)
        det = battery.run_detectors(ext["content"])["verdict"] if ext["content"].strip() else None
        usage = ext.get("usage") or {}
        rec = {"id": pid, "prompt": text, "status": status, "finish_reason": ext["finish_reason"], "completion_tokens": usage.get("completion_tokens"),
               "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"), "elapsed_s": round(resp["elapsed"], 1), "content_len": len(ext["content"]),
               "detector": det, "error": resp.get("error") or ext.get("error"), "tail": (ext["content"] or ext["reasoning"])[-160:]}
        if status != "OK":
            json.dump({"raw_body": resp.get("body")}, open(os.path.join(d, "raw", pid + ".json"), "w"))
        json.dump(rec, open(fp, "w"), indent=1)
        print("[loop_rate] %3d/%d %-8s %-15s %5s tok %4.0fs det=%s" % (i + 1, len(prompts), pid, status, usage.get("completion_tokens"), resp["elapsed"], det), flush=True)
    summarize(a.label)


def fisher_p(a, b, c, d):
    """Two-sided Fisher exact p for [[a, b], [c, d]] (rows: arm 1 bad/good, arm 2 bad/good)."""
    n1, n2, k = a + b, c + d, a + c
    n = n1 + n2

    def prob(x):
        return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k)
    p_obs = prob(a)
    return min(1.0, sum(prob(x) for x in range(max(0, k - n2), min(k, n1) + 1) if prob(x) <= p_obs * (1 + 1e-9)))


def cmd_compare(a):
    arms = {lab: load_arm(lab) for lab in a.labels}
    ids = [pid for pid, _ in PROMPTS if all(pid in arms[lab] for lab in a.labels)]
    print("prompts completed in every arm: %d" % len(ids))
    print("%-8s " % "prompt" + " ".join("%-15s" % lab for lab in a.labels))
    for pid in ids:
        st = [arms[lab][pid]["status"] for lab in a.labels]
        if any(s != "OK" for s in st) or len(set(st)) > 1:
            print("%-8s " % pid + " ".join("%-15s" % s for s in st))
    print()
    ref = a.labels[0]
    for lab in a.labels:
        st = [arms[lab][pid]["status"] for pid in ids]
        bad = sum(s in BAD for s in st)
        loops = sum(s in ("LOOP", "LOOP_CONTENT") for s in st)
        dirty = sum(arms[lab][pid].get("detector") == "DIRTY" for pid in ids)
        toks = [arms[lab][pid]["completion_tokens"] for pid in ids if arms[lab][pid].get("completion_tokens")]
        line = "%-12s n=%d bad=%d (loops %d) dirty=%d mean tokens %.0f" % (lab, len(ids), bad, loops, dirty, sum(toks) / max(1, len(toks)))
        if lab != ref:
            rbad = sum(arms[ref][pid]["status"] in BAD for pid in ids)
            line += " | vs %s: Fisher p=%.3f  newly bad %s  newly ok %s" % (ref, fisher_p(bad, len(ids) - bad, rbad, len(ids) - rbad),
                                                                      [pid for pid in ids if arms[lab][pid]["status"] in BAD and arms[ref][pid]["status"] not in BAD],
                                                                      [pid for pid in ids if arms[lab][pid]["status"] not in BAD and arms[ref][pid]["status"] in BAD])
        print(line)


def cmd_selftest(a):
    n = 0
    for fp in sorted(glob.glob(os.path.join(RESULTS, "*", "raw", "prose_*.json"))):
        label = fp.split(os.sep)[-3]
        pid = os.path.basename(fp)[len("prose_"):-len(".json")]
        body = json.load(open(fp)).get("raw_body")
        resp = {"status": 200, "body": body, "elapsed": 0.0, "error": None}
        ext = battery.Client.extract(resp)
        st = classify(resp, ext)
        n += 1
        if st != "OK":
            print("%-10s %-18s %-15s finish=%s tokens=%s" % (label, pid, st, ext["finish_reason"], (ext["usage"] or {}).get("completion_tokens")))
    print("classified %d saved prose responses (only the non-OK ones are listed)" % n)
    loop = "Need final. \nOk. \nFinal. \nNeed final. \nLet's answer. \n" * 30
    assert tail_repeats(loop), "a 'Need final. Final.' loop must be detected"
    natural = os.path.join(RESULTS, "fin350A", "free_prose", "pencil_history.json")      # a real, finished baseline answer (2376 chars): must NOT be flagged
    if os.path.exists(natural):
        assert not tail_repeats(json.load(open(natural))["content"]), "a natural answer must not be flagged"
    print("tail_repeats self-check ok")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--label", required=True)
    r.add_argument("--api", default=DEFAULT_API)
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--timeout", type=float, default=1800)
    r.add_argument("--force", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("labels", nargs="+")
    sub.add_parser("selftest")
    a = ap.parse_args()
    {"run": cmd_run, "compare": cmd_compare, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
