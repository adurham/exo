"""Tests for tasks/longctx.py: JSON answer extraction + per-key grading (synthetic requests, no document needed) and the cached documents' invariants.

Run from bench/dsv41_ref_compare:
    /home/adam.durham/.hermes/cache/py313/bin/python -m pytest tests/test_longctx_grading.py -q
The build tests use results/_cache (they generate the documents on first use: one-off corpus download).
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import Request, Response  # noqa: E402
from tasks import longctx as L  # noqa: E402

ANS = {"q1": 482913, "q2": "UM-518D", "q3": 7, "q4": "Horkgrour Crossing", "q5": "OPEN", "q6": 1170, "q7": "pibasdond", "q8": 0,
       "q9": 45, "q10": "Rostifiand Brothers"}
TYP = {k: ("number" if isinstance(v, int) else "string") for k, v in ANS.items()}


def _req() -> Request:
    items = ["longctxT:r9:q%d" % (i + 1) for i in range(10)]
    gold = {"answers": ANS, "types": TYP, "item_ids": {"q%d" % (i + 1): items[i] for i in range(10)}}
    return Request(id="longctx:test:r9", task="longctx", messages=[{"role": "user", "content": "x"}], gen=dict(L.GEN), gold=gold, items=items)


def _g(content: str, **kw) -> dict:
    req = _req()
    return {k.split(":")[-1]: v for k, v in L.grade(req, Response(content=content, finish_reason=kw.pop("finish_reason", "stop"), **kw)).items()}


def test_perfect_and_format_variants_all_true():
    for content in (json.dumps(ANS),
                    "```json\n%s\n```" % json.dumps(ANS, indent=2),
                    "Here you go:\n%s\nDone." % json.dumps(ANS),
                    json.dumps({"answers": ANS}),                                        # nested one level
                    json.dumps({k.upper(): v for k, v in ANS.items()}),                 # Q1 .. Q10
                    "{%s}" % ", ".join("'%s': %r" % (k, v) for k, v in ANS.items())):   # python-literal style
        assert all(_g(content).values()), content


def test_number_and_string_normalisation():
    ok = dict(ANS, q1="482,913", q6="1170 credits", q9=45.0, q4="  horkgrour crossing. ", q5="open", q2='"um-518d"')
    assert all(_g(json.dumps(ok)).values())
    bad = dict(ANS, q1="about 482913", q4="Horkgrour", q5="OPEN or CLOSED", q9=True)
    res = _g(json.dumps(bad))
    assert [k for k, v in res.items() if not v] == ["q1", "q4", "q5", "q9"]


def test_one_wrong_value_only_that_item_false():
    for q in ANS:
        bad = dict(ANS)
        bad[q] = (bad[q] + 1) if TYP[q] == "number" else bad[q] + "x"
        res = _g(json.dumps(bad))
        assert [k for k, v in res.items() if not v] == [q]


def test_last_most_complete_object_wins():
    content = 'Format: {"q1": "<answer>"}\nFinal: %s' % json.dumps(ANS)
    assert all(_g(content).values())
    partial_then_full = json.dumps({"q1": 1}) + " " + json.dumps(ANS)
    assert all(_g(partial_then_full).values())


def test_failures_all_false():
    perfect = json.dumps(ANS)
    for content, kw in ((perfect, {"finish_reason": "length"}), (perfect, {"error": "HTTP 500"}), ("", {}), ("  ", {}),
                        ("no idea", {}), (perfect[:40], {}), (json.dumps(list(ANS.values())), {}), ("", {"reasoning": perfect})):
        assert not any(_g(content, **kw).values()), (content, kw)


def test_build_shape_and_shared_prefix():
    reqs = L.build(None)
    assert [r.id for r in reqs] == ["longctx:128k:r1", "longctx:128k:r2", "longctx:128k:r3", "longctx:350k:r1", "longctx:350k:r2", "longctx:350k:r3"]
    assert [r.id for r in L.build(1)] == ["longctx:128k:r1", "longctx:350k:r1"]
    for length, target in L.LENGTHS:
        group = [r for r in reqs if r.strata["length"] == length]
        doc = L._doc_record(length, L.SEED)["document"]
        assert all(r.messages[0]["content"].startswith(doc) for r in group)
        assert len({r.prefix_group for r in group}) == 1
        assert abs(group[0].strata["doc_tokens_tiktoken"] - target) <= L.TOKEN_TOLERANCE * target + 1
        for r in group:
            assert r.items == ["%s:%s:q%d" % (L.PREFIX_GROUP[length], r.id.split(":")[-1], i) for i in range(1, 11)]
            assert r.gen == {"max_tokens": 700, "temperature": 0.0, "thinking": "off"}
            assert all(L.grade(r, Response(content=json.dumps(r.gold["answers"]), finish_reason="stop")).values())


def test_stored_request_roundtrip_and_odd_outputs():
    """run.py stores the request WITHOUT messages and analyze.py regrades from that: grading must only need gold/items, and never raise."""
    for r in L.build(None):
        stored = {k: v for k, v in r.to_json().items() if k != "messages"}
        stored["messages"] = []
        r2 = Request.from_json(stored)
        assert all(L.grade(r2, Response(content=json.dumps(r.gold["answers"]), finish_reason="stop")).values())
        for content in (None, "{" * 5000, '{"q1": ' * 300, "```json\n```", '{"q1": NaN, "q2": Infinity}', "\x00\ufffd", '{"q99999999999": 1}'):
            out = L.grade(r2, Response(content=content, finish_reason="stop"))
            assert set(out) == set(r.items) and not any(out.values())


def test_selftest():
    L.selftest()
