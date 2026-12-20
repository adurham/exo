"""HumanEval (openai/openai_humaneval, split test) task module.

Protocol: see ../README.md.  Prompts and answer extraction follow the Artificial
Analysis methodology copied into tasks/_aa.py from bench/exo_eval.py.  Hidden
tests run in an isolated subprocess with a hard timeout (see
_aa.run_humaneval_test).
"""
from __future__ import annotations

from functools import lru_cache

from datasets import load_dataset

from common import Request, Response, stable_order, balanced_pick
from . import _aa

NAME = "humaneval"

_GEN = {"max_tokens": 1024, "temperature": 0.0, "thinking": "off"}


@lru_cache(maxsize=1)
def _load():
    return load_dataset("openai/openai_humaneval", split="test")


def _all_false(req: Request) -> dict[str, bool]:
    item_ids = list(req.items) if req.items else [req.id]
    return {iid: False for iid in item_ids}


def build(n: int | None, seed: int = 20261220) -> list[Request]:
    """Build HumanEval requests in stable order."""
    ds = _load()
    rows: dict[str, dict] = {}
    ids: list[str] = []
    for row in ds:
        rid = "humaneval:%s" % row["task_id"]
        rows[rid] = row
        ids.append(rid)
    ordered = stable_order(ids, seed)
    picked = ordered if n is None else ordered[: max(0, int(n))]
    out: list[Request] = []
    for rid in picked:
        row = rows[rid]
        prompt, meta = _aa.format_humaneval_question(row)
        out.append(
            Request(
                id=rid,
                task=NAME,
                messages=[{"role": "user", "content": prompt}],
                gen=dict(_GEN),
                gold=meta["problem"],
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
        # HumanEval needs preserved indentation (function body completion),
        # matching exo_eval.py's keep_indent=True.
        code = _aa.extract_code_block(content, preserve_indent=True)
        if code is None or not code.strip():
            ok = False
        elif not isinstance(req.gold, dict):
            ok = False
        else:
            passed, _diag = _aa.run_humaneval_test(req.gold, code)
            ok = bool(passed)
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
    canon = {row["task_id"]: row["canonical_solution"] for row in _load()}

    # One task also exercises the subprocess timeout path (10 s default).
    for idx, r in enumerate(reqs):
        assert r.task == NAME
        assert r.id.startswith("humaneval:")
        assert len(r.messages) == 1 and r.messages[0]["role"] == "user"
        assert r.gen == _GEN
        assert r.items == [r.id]
        assert isinstance(r.gold, dict)
        for key in ("task_id", "prompt", "test", "entry_point"):
            assert key in r.gold

        solution = canon[r.gold["task_id"]]
        good = Response(
            content="Here is the function body:\n```python\n%s\n```" % solution,
            finish_reason="stop",
        )
        assert grade(r, good) == {r.id: True}

        bad = Response(
            content="```python\n    raise AssertionError('wrong')\n```",
            finish_reason="stop",
        )
        assert grade(r, bad) == {r.id: False}

        syntax = Response(
            content="```python\n    def broken(:\n```", finish_reason="stop"
        )
        assert grade(r, syntax) == {r.id: False}

        empty_block = Response(content="```python\n```", finish_reason="stop")
        assert grade(r, empty_block) == {r.id: False}

        assert grade(r, Response(content=good.content, finish_reason="length")) == {r.id: False}
        assert grade(r, Response(content="")) == {r.id: False}
        assert grade(r, Response(content=good.content, error="boom")) == {r.id: False}
        assert grade(r, Response(content="no code block here")) == {r.id: False}

        if idx == 0:
            loop = Response(
                content="```python\n    while True:\n        pass\n```",
                finish_reason="stop",
            )
            assert grade(r, loop) == {r.id: False}

    print("OK %s n=%d timeout_ok=True" % (NAME, len(reqs)))


if __name__ == "__main__":
    selftest()
