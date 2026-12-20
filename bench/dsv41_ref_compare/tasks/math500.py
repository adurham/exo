"""MATH-500 (HuggingFaceH4/MATH-500, split test) task module.

Protocol: see ../README.md.  Prompts and answer extraction follow the Artificial
Analysis methodology copied into tasks/_aa.py from bench/exo_eval.py.
"""
from __future__ import annotations

from functools import lru_cache

import math_verify  # noqa: F401  HARD dependency of _aa.check_math_latex_answer: a missing package must stop the run, not score every non-identical answer False
from datasets import load_dataset

from common import Request, Response, stable_order, balanced_pick
from . import _aa

NAME = "math500"

_GEN = {"max_tokens": 3072, "temperature": 0.0, "thinking": "off"}


@lru_cache(maxsize=1)
def _load():
    return load_dataset("HuggingFaceH4/MATH-500", split="test")


def _all_false(req: Request) -> dict[str, bool]:
    item_ids = list(req.items) if req.items else [req.id]
    return {iid: False for iid in item_ids}


def build(n: int | None, seed: int = 20261220) -> list[Request]:
    """Build MATH-500 requests, balanced across difficulty levels 1-5."""
    ds = _load()
    groups: dict[str, list[str]] = {}
    rows: dict[str, dict] = {}
    for row in ds:
        rid = "math500:%s" % row["unique_id"]
        rows[rid] = row
        groups.setdefault(str(row["level"]), []).append(rid)
    picked = balanced_pick(groups, n, seed)
    out: list[Request] = []
    for rid in picked:
        row = rows[rid]
        prompt, gold = _aa.format_math_500_question(row)
        out.append(
            Request(
                id=rid,
                task=NAME,
                messages=[{"role": "user", "content": prompt}],
                gen=dict(_GEN),
                gold=gold,
                strata={"level": str(row["level"]), "subject": str(row["subject"])},
            )
        )
    return out


def grade(req: Request, resp: Response) -> dict[str, bool]:
    if resp.error or resp.truncated:
        return _all_false(req)
    content = resp.content or ""
    if not content.strip():
        return _all_false(req)
    try:
        extracted = _aa.extract_boxed_answer(content)
        ok = bool(extracted) and _aa.check_math_latex_answer(extracted, str(req.gold))
    except Exception:
        ok = False
    item_ids = list(req.items) if req.items else [req.id]
    return {iid: bool(ok) for iid in item_ids}


def selftest() -> None:
    reqs = build(5)
    assert len(reqs) == 5, len(reqs)
    ids_5 = [r.id for r in reqs]
    ids_500 = [r.id for r in build(500)]
    assert ids_5 == ids_500[:5], (ids_5, ids_500[:5])
    assert len(set(ids_5)) == 5
    levels = sorted({r.strata["level"] for r in reqs})
    assert len(levels) == 5, levels  # one from each level 1-5 in round-robin

    for r in reqs:
        assert r.task == NAME
        assert r.id.startswith("math500:")
        assert len(r.messages) == 1 and r.messages[0]["role"] == "user"
        assert r.gen == _GEN
        assert r.items == [r.id]
        assert isinstance(r.gold, str) and r.gold.strip()
        gold = r.gold

        good = Response(
            content="Work...\n\n\\boxed{%s}" % gold, finish_reason="stop"
        )
        assert grade(r, good) == {r.id: True}
        bad = Response(content="\\boxed{\\text{__definitely_wrong__}}", finish_reason="stop")
        assert grade(r, bad) == {r.id: False}
        assert grade(r, Response(content=good.content, finish_reason="length")) == {r.id: False}
        assert grade(r, Response(content="")) == {r.id: False}
        assert grade(r, Response(content=good.content, error="boom")) == {r.id: False}
        assert grade(r, Response(content="no boxed answer here")) == {r.id: False}

    # formatting-equivalent answers must count as correct, different answers must not (the checker once scored every non-identical string False: see _aa.check_math_latex_answer)
    for ext, gold, want in [("1, -2", "-2,1", True), ("(5, \\infty)", "(5,\\infty)", True), ("\\dfrac{3}{4}", "\\frac34", True), ("x^2+1", "x^2 + 1", True), ("12\\text{ cm}", "12", True),
                            ("90^\\circ", "90", True), ("3\\sqrt{2}", "\\sqrt{18}", True), ("56", "28", False), ("(1,2)", "(2,1)", False), ("[0,1)", "[0,1]", False), ("1, 3", "1,2", False)]:
        assert _aa.check_math_latex_answer(ext, gold) is want, (ext, gold, want)
    print("OK %s n=%d levels=%s equivalence-cases=11" % (NAME, len(reqs), ",".join(levels)))


if __name__ == "__main__":
    selftest()
