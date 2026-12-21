#!/usr/bin/env python3
"""Teacher-forced quality comparison of Qwen4 quantizations on REAL agent transcripts (the R1 corpus). Runs on a Studio with the lane's interpreter;
`compare` needs only numpy and also runs on the workstation.

  plewin_logits.py tokens  --model DIR --corpus corpus.jsonl --out tokens.npz [--length 3072]
  plewin_logits.py run     --model DIR --tokens tokens.npz --out out.npz [--ref ref.npz] [--score-from 1024] [--topk 128] [--windows N]
  plewin_logits.py compare --ref ref.npz --q name=q6.npz [--q name=q5.npz ...]

Method: each window (L tokens of a chat-templated conversation) goes through the model in ONE forward pass without a cache; the logits at positions
score_from-1 .. L-2 predict tokens score_from .. L-1, so every scored token has at least `score_from` tokens of context. The reference run (oQ8e, the
owner's lane) stores per scored position the top-k token ids with their log-probs, its argmax and the log-prob of the true next token. A variant run gets the
reference file and stores ITS log-probs at the reference's top-k ids, its own argmax and the log-prob of the true token. `compare` reports, per variant:
  NLL (nats/token) of the reference and of the variant on the true text and the difference, top-1 agreement with the reference (overall and where the
  reference is confident, p>0.9), and KL(reference || variant) over the reference's top-k ids plus one tail bucket: by the log-sum inequality that is a LOWER
  bound of the true KL, tight where the reference is peaked. Intervals are 95% bootstrap over windows (each window is one conversation slice).
"""
import argparse
import json
import os
import sys
import time

import numpy as np


# ------------------------------------------------------------------------------------------------------------------------------------ tokens
def cmd_tokens(a):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.expanduser(a.model), trust_remote_code=True)
    rows = [json.loads(line) for line in open(a.corpus)]
    per_kind = {"c1k": 0, "c8k": 1, "c32k": 2, "c100k": 5}
    wins, labels, starts, how = [], [], [], set()
    for r in sorted(rows, key=lambda r: r["chain_id"]):
        k = per_kind.get(r.get("kind"), 0)
        if not k:
            continue
        msgs = [{"role": b["role"], "content": b["text"]} for b in r["blocks"] if (b.get("text") or "").strip()]
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            how.add("chat-template")
        except Exception:
            text = "\n\n".join(f"{m['role']}: {m['content']}" for m in msgs)
            how.add("plain-roles")
        ids = np.asarray(tok.encode(text, add_special_tokens=False), dtype=np.int32)
        if len(ids) < a.length:
            continue
        for i in range(k):
            s = int((len(ids) - a.length) * (i + 0.5) / k)
            wins.append(ids[s : s + a.length])
            labels.append(r["chain_id"])
            starts.append(s)
    toks = np.stack(wins)
    np.savez(a.out, tokens=toks, labels=np.array(labels), starts=np.array(starts), length=a.length)
    print(f"{len(wins)} windows x {a.length} tokens from {len(set(labels))} chains ({', '.join(sorted(how))}); chains: {sorted(set(labels))}")


# ---------------------------------------------------------------------------------------------------------------------------------------- run
def cmd_run(a):
    import mlx.core as mx
    from mlx_vlm.utils import load

    data = np.load(a.tokens)
    toks = data["tokens"]
    if a.windows:
        toks = toks[: a.windows]
    n_win, L = toks.shape
    lo = a.score_from
    ref = np.load(a.ref) if a.ref else None
    t0 = time.time()
    model, _proc = load(os.path.expanduser(a.model), trust_remote_code=True)
    lm = model.language_model
    print(f"loaded {a.model} in {time.time() - t0:.0f} s; {n_win} windows x {L} tokens, scoring positions {lo - 1}..{L - 2}", flush=True)
    rec = {k: [] for k in ("ids", "lp", "lp_true", "argmax", "target", "win", "pos", "lp_at_ref")}
    k_top = a.topk
    off = 0
    for w in range(n_win):
        tw = time.time()
        if a.noise == "batch2":  # float-noise control: the SAME window as a batch of two (different kernel shapes), row 0 scored
            ids = mx.array(np.stack([toks[w], toks[w]]).astype(np.int32))
        else:
            ids = mx.array(toks[w][None].astype(np.int32))
        logits = lm(ids).logits[0]  # [L, V]
        target = toks[w][1:].astype(np.int64)
        for s in range(lo - 1, L - 1, 256):
            e = min(s + 256, L - 1)
            lg = logits[s:e].astype(mx.float32)
            n = e - s
            lse = mx.logsumexp(lg, axis=-1)
            tgt = mx.array(target[s:e])
            lp_true = mx.take_along_axis(lg, tgt[:, None], axis=-1)[:, 0] - lse
            rec["lp_true"].append(np.array(lp_true))
            rec["argmax"].append(np.array(mx.argmax(lg, axis=-1)).astype(np.int32))
            rec["target"].append(target[s:e].astype(np.int32))
            rec["win"].append(np.full(n, w, np.int32))
            rec["pos"].append(np.arange(s, e, dtype=np.int32))
            if ref is None:
                cand = mx.argpartition(-lg, kth=k_top, axis=-1)[:, :k_top]
                vals = mx.take_along_axis(lg, cand, axis=-1)
                order = mx.argsort(-vals, axis=-1)
                top = mx.take_along_axis(cand, order, axis=-1)
                rec["ids"].append(np.array(top).astype(np.int32))
                rec["lp"].append(np.array(mx.take_along_axis(lg, top, axis=-1) - lse[:, None]))
            else:
                rid = mx.array(ref["ids"][off : off + n].astype(np.int32))
                rec["lp_at_ref"].append(np.array(mx.take_along_axis(lg, rid, axis=-1) - lse[:, None]))
            off += n
        mx.clear_cache() if hasattr(mx, "clear_cache") else None
        print(f"  window {w + 1}/{n_win} done in {time.time() - tw:.1f} s", flush=True)
    out = {k: np.concatenate(v) for k, v in rec.items() if v}
    if ref is not None:
        assert np.array_equal(out["target"], ref["target"][: len(out["target"])]), "token streams differ between the reference and this run"
    np.savez(a.out, **out)
    print(f"saved {a.out}: {len(out['lp_true'])} scored positions; mean NLL {-out['lp_true'].mean():.4f} nats/token", flush=True)


# ----------------------------------------------------------------------------------------------------------------------------------- compare
def boot_ci(per_win, seed=0, n=4000):
    rng = np.random.default_rng(seed)
    m = len(per_win)
    idx = rng.integers(0, m, (n, m))
    means = per_win[idx].mean(axis=1)
    return float(per_win.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def metrics(ref, q):
    n = min(len(ref["lp_true"]), len(q["lp_true"]))
    win = ref["win"][:n]
    p = np.exp(ref["lp"][:n].astype(np.float64))
    qp = np.exp(q["lp_at_ref"][:n].astype(np.float64))
    kl_top = (p * (ref["lp"][:n] - q["lp_at_ref"][:n])).sum(-1)
    pt = np.clip(1.0 - p.sum(-1), 1e-9, None)
    qt = np.clip(1.0 - qp.sum(-1), 1e-9, None)
    kl = kl_top + pt * (np.log(pt) - np.log(qt))
    dnll = -(q["lp_true"][:n]) + (ref["lp_true"][:n])
    agree = (q["argmax"][:n] == ref["argmax"][:n]).astype(np.float64)
    conf = p[:, 0] > 0.9
    nw = int(win.max()) + 1

    def per_window(x, mask=None):
        out = []
        for w in range(nw):
            m = win == w
            if mask is not None:
                m = m & mask
            if m.any():
                out.append(x[m].mean())
        return np.array(out)

    return {
        "n": n,
        "nll_ref": per_window(-ref["lp_true"][:n].astype(np.float64)),
        "nll_q": per_window(-q["lp_true"][:n].astype(np.float64)),
        "dnll": per_window(dnll.astype(np.float64)),
        "kl": per_window(kl),
        "agree": per_window(agree),
        "agree_conf": per_window(agree, conf),
        "conf_share": float(conf.mean()),
        "tail_ref": float(pt.mean()),
    }


def cmd_compare(a):
    ref = np.load(a.ref)
    print(f"reference: {a.ref}, {len(ref['lp_true'])} scored positions in {int(ref['win'].max()) + 1} windows, top-{ref['ids'].shape[1]}; mean top-k tail mass {float((1 - np.exp(ref['lp'].astype(np.float64)).sum(-1)).mean()):.4f}")
    print()
    print("| variant | NLL ref | NLL variant | delta NLL (nats/token) [95% CI] | top-1 agreement [95% CI] | agreement where ref p>0.9 | KL(ref \\|\\| variant) [95% CI] |")
    print("|---|---|---|---|---|---|---|")
    for spec in a.q:
        name, path = spec.split("=", 1)
        m = metrics(ref, np.load(path))
        d, dl, dh = boot_ci(m["dnll"])
        g, gl, gh = boot_ci(m["agree"])
        k, kl_, kh = boot_ci(m["kl"])
        c, _, _ = boot_ci(m["agree_conf"])
        print(f"| {name} | {m['nll_ref'].mean():.4f} | {m['nll_q'].mean():.4f} | {d:+.4f} [{dl:+.4f}, {dh:+.4f}] | {100 * g:.2f}% [{100 * gl:.2f}, {100 * gh:.2f}] | {100 * c:.2f}% (on {100 * m['conf_share']:.0f}% of tokens) | {k:.4f} [{kl_:.4f}, {kh:.4f}] |")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tokens")
    t.add_argument("--model", required=True)
    t.add_argument("--corpus", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--length", type=int, default=3072)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--tokens", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--ref")
    r.add_argument("--score-from", type=int, default=1024)
    r.add_argument("--topk", type=int, default=128)
    r.add_argument("--windows", type=int, default=0)
    r.add_argument("--noise", choices=["none", "batch2"], default="none", help="batch2 = the same windows as a batch of two (float noise only, same weights)")
    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("--q", action="append", required=True, help="name=path.npz")
    a = ap.parse_args()
    {"tokens": cmd_tokens, "run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
