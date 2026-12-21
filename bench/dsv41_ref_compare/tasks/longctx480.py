"""longctx480 -- the long-context task of longctx.py at ~480K tokens: the lane's operating range is ~491K, the 2026-12-20 baseline stops at 350K (a reviewer's point: nothing was measured between 350K and 491K).

ONE document of ~480K cl100k tokens (the lane's tokenizer counts ~0.5-1 % fewer; the prompt stays under the lane's 491K), the same three request types as longctx.py (r1 multi_needle, r2 aggregation,
r3 state_tracking; 10 questions each = 30 items) sharing one cached prefix (``prefix_group`` = ``longctx480``). Ids: ``longctx480:480k:r1`` .. ``r3``; items ``longctx480:r1:q1`` .. ``longctx480:r3:q10``.

It reuses longctx.py's generator, planner and grader unchanged (the shared module's NAME / LENGTHS / PREFIX_GROUP are switched for the duration of a call, then restored), so the 128K / 350K task, its ids and
its cache are untouched. Run it under its OWN labels (e.g. ours_480, hosted_480a, hosted_480b) so that it stays outside the published pooled endpoint; it is a supplementary, descriptive measurement:
  python run.py --arm hosted --label hosted_480a --tasks longctx480     (and hosted_480b)
  python run.py --arm ours   --label ours_480    --tasks longctx480     (a ~480K prefill is ~25-35 min cold on the lane; requests 2 and 3 hit the prefix cache)
  python analyze.py --ours ours_480 --hosted hosted_480a --hosted2 hosted_480b --tasks longctx480 --out longctx480_report
Self-test: ``python -m tasks.longctx480`` (generates the document once, ~1-3 min; cached afterwards at ``results/_cache/longctx_v1_480k_seed<seed>.json``).
"""
from __future__ import annotations

import contextlib
import time

from common import Request, Response

from . import longctx as _lc

NAME = "longctx480"
LENGTHS = (("480k", 480_000),)
PREFIX_GROUP = {"480k": "longctx480"}


@contextlib.contextmanager
def _rung():
    names = ("NAME", "LENGTHS", "PREFIX_GROUP")
    saved = {k: getattr(_lc, k) for k in names}
    for k, v in (("NAME", NAME), ("LENGTHS", LENGTHS), ("PREFIX_GROUP", PREFIX_GROUP)):
        setattr(_lc, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(_lc, k, v)


def build(n=None, seed: int = _lc.SEED) -> list:
    """n = requests of the one document (None = all 3: r1, r2, r3). build(k) is a subset of build(k + 1)."""
    with _rung():
        return _lc.build(n, seed)


def grade(req: Request, resp: Response) -> dict:
    return _lc.grade(req, resp)                     # depends only on req.gold / req.items, never on the task name


def selftest() -> None:
    t0 = time.time()
    with _rung():
        reqs = _lc.build(None)
        assert [r.id for r in reqs] == ["longctx480:480k:r1", "longctx480:480k:r2", "longctx480:480k:r3"], [r.id for r in reqs]
        assert all(r.task == NAME and r.prefix_group == "longctx480" and r.gen == _lc.GEN and r.tools is None for r in reqs)
        items = [i for r in reqs for i in r.items]
        assert len(items) == 30 and len(set(items)) == 30 and items[0] == "longctx480:r1:q1" and items[-1] == "longctx480:r3:q10", (items[0], items[-1])
        for k in (0, 1, 2):
            assert [r.id for r in _lc.build(k)] == [r.id for r in reqs][:k]
        rec = _lc._doc_record("480k", _lc.SEED)
        _lc._check_record(rec, reqs)                # shared byte-identical prefix, planted notes once each in depth order, gold re-derived from the document alone, token count within 0.3 %
        for r in reqs:
            _lc._check_grading(r)                   # perfect / fenced / python-literal answers graded right; one wrong answer, truncation, errors, empties graded wrong
        toks = rec["doc_tokens"]
    assert _lc.NAME == "longctx" and _lc.LENGTHS == (("128k", 128_000), ("350k", 350_000)) and _lc.PREFIX_GROUP == {"128k": "longctx128", "350k": "longctx350"}, "longctx.py's globals were not restored"
    assert toks <= 481_500, "the prompt would not fit the lane's ~491K context with room for the questions"
    print("OK longctx480: 3 requests / 30 items, doc %d tiktoken tokens (target 480000), %.1fs" % (toks, time.time() - t0))


if __name__ == "__main__":
    selftest()
