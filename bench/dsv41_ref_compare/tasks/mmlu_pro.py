"""MMLU-Pro (TIGER-Lab/MMLU-Pro, split test) task module.

Protocol: see ../README.md.  Prompts and answer extraction follow the Artificial
Analysis methodology copied into tasks/_aa.py from bench/exo_eval.py.
"""
from __future__ import annotations

from functools import lru_cache

from datasets import load_dataset

from common import Request, Response, stable_order, balanced_pick
from . import _aa

NAME = "mmlu_pro"

_GEN = {"max_tokens": 2048, "temperature": 0.0, "thinking": "off"}


@lru_cache(maxsize=1)
def _load():
    return load_dataset("TIGER-Lab/MMLU-Pro", split="test")


def _all_false(req: Request) -> dict[str, bool]:
    item_ids = list(req.items) if req.items else [req.id]
    return {iid: False for iid in item_ids}


def build(n: int | None, seed: int = 20261220) -> list[Request]:
    """Build MMLU-Pro requests, balanced across the 14 categories."""
    ds = _load()
    groups: dict[str, list[str]] = {}
    rows: dict[str, dict] = {}
    for row in ds:
        rid = "mmlu_pro:%s" % row["question_id"]
        rows[rid] = row
        groups.setdefault(str(row["category"]), []).append(rid)
    picked = balanced_pick(groups, n, seed)
    out: list[Request] = []
    for rid in picked:
        row = rows[rid]
        prompt, gold = _aa.format_mmlu_pro_question(row)
        out.append(
            Request(
                id=rid,
                task=NAME,
                messages=[{"role": "user", "content": prompt}],
                gen=dict(_GEN),
                gold=gold,
                strata={"category": str(row["category"])},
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
        extracted = _aa.extract_mc_answer(content, valid_letters="ABCDEFGHIJ")
        gold = str(req.gold).strip().upper()
        ok = extracted is not None and extracted == gold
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
    categories = sorted({r.strata["category"] for r in reqs})
    assert len(categories) == 5, categories  # one from each of the first 5 categories in round-robin

    for r in reqs:
        assert r.task == NAME
        assert r.id.startswith("mmlu_pro:")
        assert len(r.messages) == 1 and r.messages[0]["role"] == "user"
        assert r.gen == _GEN
        assert r.items == [r.id]
        gold = r.gold
        assert gold in "ABCDEFGHIJ", gold
        wrong = "B" if gold != "B" else "C"

        good = Response(content="Let me think.\n\nAnswer: %s" % gold, finish_reason="stop")
        assert grade(r, good) == {r.id: True}
        bad = Response(content="Answer: %s" % wrong, finish_reason="stop")
        assert grade(r, bad) == {r.id: False}
        assert grade(r, Response(content="Answer: %s" % gold, finish_reason="length")) == {r.id: False}
        assert grade(r, Response(content="")) == {r.id: False}
        assert grade(r, Response(content="Answer: %s" % gold, error="boom")) == {r.id: False}
        assert grade(r, Response(content="no idea at all")) == {r.id: False}

    print(
        "OK %s n=%d categories=%s" % (NAME, len(reqs), ",".join(categories))
    )


if __name__ == "__main__":
    selftest()
