"""think_high -- the same kind of items as `think` (math500 levels 3-5, hard mmlu_pro categories) at reasoning_effort=HIGH with a 12288-token cap: the long-reasoning path the agent actually uses for hard problems
(config: compression / curator run with reasoning_effort=high). Different items than `think` (different sampling salt). A request that hits the cap is a failure in both arms (the truncation rate is reported).
Small and expensive on purpose: high-effort reasoning costs several thousand generated tokens per item on a ~27 tok/s serialized lane.
"""
from __future__ import annotations

from common import Request, Response, stable_order

from . import math500, mmlu_pro
from .think import _MC_HARD
from . import think as _think

NAME = "think_high"
_GEN = {"max_tokens": 12288, "temperature": 0.0, "thinking": "high"}


def build(n=None, seed: int = 20261220) -> list:
    m = {r.id: r for r in math500.build(None, seed) if r.strata.get("level") in ("3", "4", "5")}
    q = {r.id: r for r in mmlu_pro.build(None, seed) if r.strata.get("category") in _MC_HARD}
    mo, qo = stable_order(list(m), seed, "think_high:m"), stable_order(list(q), seed, "think_high:q")
    order = []
    for i in range(max(len(mo), len(qo))):
        if i < len(mo):
            order.append(m[mo[i]])
        if i < len(qo):
            order.append(q[qo[i]])
        if n is not None and len(order) >= n:
            break
    order = order if n is None else order[:n]
    return [Request(id="think_high:" + r.id, task=NAME, messages=r.messages, gen=dict(_GEN), gold={"src": r.task, "gold": r.gold, "src_id": r.id}, strata={"src": r.task, **r.strata}, cost_hint=6000) for r in order]


def grade(req: Request, resp: Response) -> dict:
    return _think.grade(req, resp)                      # the same source-task grading; the source of truth is req.gold


def selftest() -> None:
    reqs = build(8)
    assert len(reqs) == 8 and len({r.id for r in reqs}) == 8 and all(r.gen["thinking"] == "high" and r.gen["max_tokens"] == 12288 for r in reqs)
    assert [r.id for r in build(4)] == [r.id for r in reqs[:4]]
    overlap = {r.gold["src_id"] for r in reqs} & {r.gold["src_id"] for r in _think.build(60)}
    assert not overlap, "think_high must use different items than think: %r" % sorted(overlap)[:3]
    for r in reqs:
        gold = r.gold["gold"]
        good = Response(content=("Done.\n\n\\boxed{%s}" % gold) if r.gold["src"] == "math500" else ("Done.\n\nAnswer: %s" % gold), finish_reason="stop", reasoning="long thinking")
        assert grade(r, good) == {r.id: True}
        assert grade(r, Response(content=good.content, finish_reason="length")) == {r.id: False}
        assert grade(r, Response(content="")) == {r.id: False}
    print("OK think_high n=%d" % len(reqs))


if __name__ == "__main__":
    selftest()
