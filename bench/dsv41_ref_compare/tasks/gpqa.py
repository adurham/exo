"""GPQA-Diamond (198 questions, 4-choice MC) task module.

Protocol: see ../README.md.  Prompts and answer extraction follow the Artificial
Analysis methodology copied into tasks/_aa.py from bench/exo_eval.py.

The original Idavidrein/gpqa repo is gated and there is no HF token here, so
when it is inaccessible we fall back to the ungated public mirror
Wanfq/gpqa (gpqa_diamond.csv), which is the same 198-question diamond CSV with
the original schema (Question, Correct Answer, Incorrect Answer 1-3, Record ID,
High-level domain).  If neither source is available, build() raises
RuntimeError("gpqa unavailable: ...") and selftest() prints SKIP.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from common import Request, Response, stable_order, balanced_pick
from . import _aa

NAME = "gpqa"

_GEN = {"max_tokens": 3072, "temperature": 0.0, "thinking": "off"}

_REQUIRED_COLUMNS = (
    "Question",
    "Correct Answer",
    "Incorrect Answer 1",
    "Incorrect Answer 2",
    "Incorrect Answer 3",
    "High-level domain",
)


@lru_cache(maxsize=1)
def _load() -> tuple[Any, str]:
    errors: list[str] = []

    try:
        ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
        if len(ds) == 198 and all(c in ds.column_names for c in _REQUIRED_COLUMNS):
            return ds, "Idavidrein/gpqa:gpqa_diamond"
        errors.append(
            "Idavidrein/gpqa unexpected shape (len=%d, cols=%s)"
            % (len(ds), ds.column_names)
        )
    except Exception as exc:
        errors.append(
            "Idavidrein/gpqa inaccessible (%s: %s)"
            % (type(exc).__name__, str(exc)[:160])
        )

    try:
        csv_path = hf_hub_download(
            "Wanfq/gpqa", "gpqa_diamond.csv", repo_type="dataset"
        )
        ds = load_dataset("csv", data_files=csv_path, split="train")
        if len(ds) == 198 and all(c in ds.column_names for c in _REQUIRED_COLUMNS):
            return ds, "Wanfq/gpqa:gpqa_diamond.csv"
        errors.append(
            "Wanfq/gpqa fallback unexpected shape (len=%d, cols=%s)"
            % (len(ds), ds.column_names)
        )
    except Exception as exc:
        errors.append(
            "Wanfq/gpqa fallback failed (%s: %s)"
            % (type(exc).__name__, str(exc)[:160])
        )

    raise RuntimeError("gpqa unavailable: " + "; ".join(errors))


def _question_seed(rid: str) -> int:
    """Fixed per-question shuffle seed, stable across runs and dataset order."""
    return int(hashlib.sha1(rid.encode("utf-8")).hexdigest()[:12], 16)


def _all_false(req: Request) -> dict[str, bool]:
    item_ids = list(req.items) if req.items else [req.id]
    return {iid: False for iid in item_ids}


def build(n: int | None, seed: int = 20261220) -> list[Request]:
    """Build GPQA-Diamond requests, balanced across High-level domains."""
    ds, _source = _load()
    groups: dict[str, list[str]] = {}
    rows: dict[str, dict] = {}
    for idx, row in enumerate(ds):
        raw_id = row.get("Record ID")
        if raw_id is None or str(raw_id).strip() == "":
            raw_id = idx
        rid = "gpqa:%s" % raw_id
        rows[rid] = row
        groups.setdefault(str(row["High-level domain"]), []).append(rid)
    picked = balanced_pick(groups, n, seed)
    out: list[Request] = []
    for rid in picked:
        row = rows[rid]
        prompt, gold = _aa.format_gpqa_question(row, _question_seed(rid))
        out.append(
            Request(
                id=rid,
                task=NAME,
                messages=[{"role": "user", "content": prompt}],
                gen=dict(_GEN),
                gold=gold,
                strata={"domain": str(row["High-level domain"])},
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
        extracted = _aa.extract_mc_answer(content, valid_letters="ABCD")
        gold = str(req.gold).strip().upper()
        ok = extracted is not None and extracted == gold
    except Exception:
        ok = False
    item_ids = list(req.items) if req.items else [req.id]
    return {iid: bool(ok) for iid in item_ids}


def selftest() -> None:
    try:
        reqs = build(5)
    except RuntimeError as exc:
        print("SKIP gpqa (%s)" % exc)
        return

    assert len(reqs) == 5, len(reqs)
    ids_5 = [r.id for r in reqs]
    ids_500 = [r.id for r in build(500)]
    assert ids_5 == ids_500[:5], (ids_5, ids_500[:5])
    assert len(set(ids_5)) == 5
    # Full-dataset build keeps the same prompts/shuffles for the same ids.
    full_by_id = {r.id: r for r in build(None)}
    domains = sorted({r.strata["domain"] for r in reqs})

    for r in reqs:
        assert r.task == NAME
        assert r.id.startswith("gpqa:")
        assert len(r.messages) == 1 and r.messages[0]["role"] == "user"
        assert r.gen == _GEN
        assert r.items == [r.id]
        assert r.gold in "ABCD", r.gold
        full_r = full_by_id[r.id]
        assert full_r.messages[0]["content"] == r.messages[0]["content"]
        assert full_r.gold == r.gold
        gold = r.gold
        wrong = "B" if gold != "B" else "C"

        good = Response(content="Reasoning...\n\nAnswer: %s" % gold, finish_reason="stop")
        assert grade(r, good) == {r.id: True}
        bad = Response(content="Answer: %s" % wrong, finish_reason="stop")
        assert grade(r, bad) == {r.id: False}
        assert grade(r, Response(content=good.content, finish_reason="length")) == {r.id: False}
        assert grade(r, Response(content="")) == {r.id: False}
        assert grade(r, Response(content=good.content, error="boom")) == {r.id: False}
        assert grade(r, Response(content="no idea at all")) == {r.id: False}

    _ds, source = _load()
    print(
        "OK %s n=%d source=%s domains=%s"
        % (NAME, len(reqs), source, ",".join(domains))
    )


if __name__ == "__main__":
    selftest()
