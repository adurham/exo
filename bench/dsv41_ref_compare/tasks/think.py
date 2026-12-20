"""think -- the THINKING-ON subset: the same kinds of questions as math500 (levels 3-5) and mmlu_pro (math / physics / chemistry / engineering / computer science), run with the reasoning channel ON
(reasoning_effort=low, 8192-token cap, reasoning tokens count towards it), so the paired comparison also covers the reasoning path of both stacks.

Items are graded by the SOURCE task's own grader (the answer is read from `content`, never from the reasoning). A request that hits the 8192 cap is a failure in both arms (the truncation rate is reported).
Small on purpose (a thinking item costs 2-8K generated tokens on a ~27 tok/s serialized lane): it is part of the pooled endpoint but carries few items.
"""
from __future__ import annotations

from common import Request, Response, stable_order

from . import math500, mmlu_pro

NAME = "think"
_GEN = {"max_tokens": 8192, "temperature": 0.0, "thinking": "low"}
_MC_HARD = {"math", "physics", "chemistry", "engineering", "computer science"}


def build(n=None, seed: int = 20261220) -> list:
    m = [r for r in math500.build(None, seed) if r.strata.get("level") in ("3", "4", "5")]
    q = [r for r in mmlu_pro.build(None, seed) if r.strata.get("category") in _MC_HARD]
    m = {r.id: r for r in m}
    q = {r.id: r for r in q}
    mo, qo = stable_order(list(m), seed, "think:m"), stable_order(list(q), seed, "think:q")
    order = []
    for i in range(max(len(mo), len(qo))):                 # interleave: every prefix is half math, half multiple choice
        if i < len(mo):
            order.append(m[mo[i]])
        if i < len(qo):
            order.append(q[qo[i]])
        if n is not None and len(order) >= n:
            break
    order = order if n is None else order[:n]
    out = []
    for r in order:
        out.append(Request(id="think:" + r.id, task=NAME, messages=r.messages, gen=dict(_GEN), gold={"src": r.task, "gold": r.gold, "src_id": r.id}, strata={"src": r.task, **r.strata}, cost_hint=4000))
    return out


def grade(req: Request, resp: Response) -> dict:
    if resp.error or resp.truncated or not (resp.content or "").strip():
        return {i: False for i in req.items}
    g = req.gold or {}
    src = {"math500": math500, "mmlu_pro": mmlu_pro}.get(g.get("src"))
    if src is None:
        return {i: False for i in req.items}
    inner = Request(id=g["src_id"], task=g["src"], messages=[], gen={"max_tokens": 1}, gold=g["gold"])
    ok = src.grade(inner, resp).get(g["src_id"], False)
    return {i: bool(ok) for i in req.items}


def selftest() -> None:
    reqs = build(8)
    assert len(reqs) == 8 and len({r.id for r in reqs}) == 8
    assert [r.id for r in build(4)] == [r.id for r in reqs[:4]], "build(4) must be a prefix of build(8)"
    srcs = [r.gold["src"] for r in reqs]
    assert srcs.count("math500") == 4 and srcs.count("mmlu_pro") == 4, srcs
    for r in reqs:
        assert r.gen["thinking"] == "low" and r.gen["max_tokens"] == 8192 and r.id.startswith("think:")
        gold = r.gold["gold"]
        good = Response(content=("Reasoning done.\n\n\\boxed{%s}" % gold) if r.gold["src"] == "math500" else ("The answer follows.\n\nAnswer: %s" % gold), finish_reason="stop", reasoning="thinking...")
        assert grade(r, good) == {r.id: True}, r.id
        wrong = Response(content="\\boxed{\\text{__wrong__}}" if r.gold["src"] == "math500" else "Answer: Z", finish_reason="stop")
        assert grade(r, wrong) == {r.id: False}
        assert grade(r, Response(content=good.content, finish_reason="length")) == {r.id: False}
        assert grade(r, Response(content="")) == {r.id: False}
        assert grade(r, Response(content=good.content, error="x")) == {r.id: False}
    print("OK think n=%d (math500 %d, mmlu_pro %d)" % (len(reqs), srcs.count("math500"), srcs.count("mmlu_pro")))


if __name__ == "__main__":
    selftest()
