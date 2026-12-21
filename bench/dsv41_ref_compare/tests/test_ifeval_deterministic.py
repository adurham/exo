"""The IFEval grader must grade the SAME response the SAME way every time (it did not: the official checkers are random in two places).

  * ``keywords:letter_frequency`` with a non-letter ``letter`` ('!', '#') draws a RANDOM ASCII letter on every instantiation (upstream quirk);
  * ``change_case:english_*`` calls ``langdetect.detect``, which is randomised unless ``DetectorFactory.seed`` is set.

Found when one report showed hosted IFEval as 88.0 % in one table and 87.3 % in another: 3 of 300 requests flipped between six regrades of identical answers.

Run from bench/dsv41_ref_compare:  ~/.hermes/cache/py313/bin/python -m pytest tests/test_ifeval_deterministic.py -q -p no:cacheprovider
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import tasks.ifeval as m  # noqa: E402
from common import Response  # noqa: E402

#: requests of the 300-request baseline that flipped between regrades: ``#`` / ``!`` letter_frequency and english_lowercase
FLAKY = ("ifeval:1122", "ifeval:1129", "ifeval:1843")
TEXTS = (
    "hello world, this is a test #### !!!!!!!",
    "all lowercase text with no capital letters at all. #tag #tag #tag #tag #tag",
    "\"quoted\" lowercase answer with !!!!!! and ######",
    "tiny",
    "ok #1 #2 #3 #4 !!!!!!",
)


def _reqs() -> list:
    by_id = {r.id: r for r in m.build(None)}
    return [by_id[i] for i in FLAKY]


def test_the_same_response_always_grades_the_same() -> None:
    for r in _reqs():
        for content in TEXTS:
            outs = {m.grade(r, Response(content=content))[r.id] for _ in range(60)}
            assert len(outs) == 1, (r.id, content, outs)


def test_grading_leaves_the_global_random_state_alone() -> None:
    random.seed(20261220)
    before = random.getstate()
    for r in _reqs():
        m.grade(r, Response(content=TEXTS[1]))
    assert random.getstate() == before


def test_a_request_is_graded_with_the_same_letter_whoever_answered() -> None:
    """Both arms of a pair see the same random-letter resolution: a response that satisfies the check keeps satisfying it, and its verdict does not depend on the call order."""
    r = _reqs()[1]                                              # ifeval:1129 -- letter_frequency with letter '!' (>= 6 times) + repeat_prompt
    a = Response(content=r.gold["kwargs"][1]["prompt_to_repeat"])
    first = [m.grade(r, a)[r.id] for _ in range(20)]
    m.grade(r, Response(content="something else entirely"))
    again = [m.grade(r, a)[r.id] for _ in range(20)]
    assert len(set(first)) == 1 and first == again
