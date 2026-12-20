"""Cross-module contract tests for the dsv41_ref_compare task modules.

Run from bench/dsv41_ref_compare:
    /home/adam.durham/.hermes/cache/py313/bin/python -m pytest tests/test_aa_tasks.py -q
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import Response
from tasks import _aa, gpqa, humaneval, math500, mmlu_pro

MODULES = [mmlu_pro, math500, humaneval, gpqa]


def test_aa_extraction_and_format_helpers():
    assert _aa.extract_mc_answer("Answer: B", "ABCD") == "B"
    assert _aa.extract_mc_answer("no idea") is None
    assert _aa.extract_boxed_answer(r"so \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert _aa.extract_boxed_answer("nothing") is None
    code = _aa.extract_code_block("```python\n    return 1\n```", preserve_indent=True)
    assert code == "    return 1"
    assert _aa.check_math_latex_answer(r"\frac{1}{2}", "0.5")
    assert not _aa.check_math_latex_answer("1", "2")


def test_build_is_stable_prefix_and_grade_robust():
    for mod in MODULES:
        reqs5 = mod.build(5)
        reqs500 = mod.build(500)
        assert len(reqs5) == 5, mod.NAME
        assert [r.id for r in reqs5] == [r.id for r in reqs500][:5], mod.NAME
        ids = [r.id for r in reqs500]
        assert len(ids) == len(set(ids)), mod.NAME
        assert all(r.id.startswith(mod.NAME + ":") for r in reqs5), mod.NAME
        assert all(r.task == mod.NAME for r in reqs5), mod.NAME
        for r in reqs5:
            assert len(r.messages) == 1 and r.messages[0]["role"] == "user"
            assert r.gen["temperature"] == 0.0 and r.gen["thinking"] == "off"
            assert "max_tokens" in r.gen
            assert r.items == [r.id]
            assert mod.grade(r, Response(content="", error="boom")) == {r.id: False}
            assert mod.grade(r, Response(content="", finish_reason="length")) == {r.id: False}
            assert mod.grade(r, Response(content="")) == {r.id: False}


def test_task_specific_gen_settings():
    assert mmlu_pro.build(1)[0].gen == {
        "max_tokens": 2048,
        "temperature": 0.0,
        "thinking": "off",
    }
    assert math500.build(1)[0].gen == {
        "max_tokens": 3072,
        "temperature": 0.0,
        "thinking": "off",
    }
    assert humaneval.build(1)[0].gen == {
        "max_tokens": 1024,
        "temperature": 0.0,
        "thinking": "off",
    }
    assert gpqa.build(1)[0].gen == {
        "max_tokens": 3072,
        "temperature": 0.0,
        "thinking": "off",
    }


def test_humaneval_known_correct_and_wrong():
    req = humaneval.build(1)[0]
    rows = {row["task_id"]: row for row in humaneval._load()}
    solution = rows[req.gold["task_id"]]["canonical_solution"]
    ok = Response(content="```python\n%s\n```" % solution, finish_reason="stop")
    bad = Response(content="```python\n    raise AssertionError('x')\n```", finish_reason="stop")
    assert humaneval.grade(req, ok) == {req.id: True}
    assert humaneval.grade(req, bad) == {req.id: False}


def test_mc_tasks_known_correct_and_wrong():
    for mod in (mmlu_pro, gpqa):
        req = mod.build(1)[0]
        gold = req.gold
        wrong = "B" if gold != "B" else "C"
        good = Response(content="Answer: %s" % gold, finish_reason="stop")
        bad = Response(content="Answer: %s" % wrong, finish_reason="stop")
        assert mod.grade(req, good) == {req.id: True}
        assert mod.grade(req, bad) == {req.id: False}


def test_math500_known_correct_and_wrong():
    req = math500.build(1)[0]
    good = Response(content=r"\boxed{%s}" % req.gold, finish_reason="stop")
    bad = Response(content=r"\boxed{\text{__definitely_wrong__}}", finish_reason="stop")
    assert math500.grade(req, good) == {req.id: True}
    assert math500.grade(req, bad) == {req.id: False}
