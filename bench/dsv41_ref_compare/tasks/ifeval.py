"""IFEval task module (google/IFEval, 541 rule-verifiable prompts).

Metric: prompt-level STRICT (official ``test_instruction_following_strict``) --
a request is correct iff ALL of its instructions are satisfied by ``resp.content``.
The instruction checkers are the official Google IFEval ones, vendored under
``tasks/_ifeval/`` (see the README there).
"""
from __future__ import annotations

import copy
import functools
import json
import os
import random
import zlib

import langdetect

langdetect.DetectorFactory.seed = 0        # langdetect.detect is randomised unless seeded: change_case:english_* must grade the same response the same way every time

# NLTK data lives in the Hermes cache; set NLTK_DATA before importing nltk,
# which happens when tasks._ifeval.instructions_util is imported below.
_NLTK_DATA = os.path.join(os.path.expanduser("~"), ".hermes", "cache", "nltk_data")
_nltk_parts = [p for p in os.environ.get("NLTK_DATA", "").split(os.pathsep) if p]
if _NLTK_DATA not in _nltk_parts:
    os.environ["NLTK_DATA"] = os.pathsep.join([_NLTK_DATA] + _nltk_parts)

from common import Request, Response, stable_order  # noqa: E402

from ._ifeval import instructions_registry  # noqa: E402

NAME = "ifeval"
DATASET = "google/IFEval"
# 4096, not 1536 (2026-12-20): 7 of 300 hosted answers were cut at 1536 and every one was a LEGITIMATE long answer (a 1,200-word essay, an 800-word resume, a Punjabi rubric -- non-Latin scripts cost ~4 tokens per
# word, JSON listings): a cap that makes a request impossible only turns it into a failure for both arms.
GEN = {"max_tokens": 4096, "temperature": 0.0, "thinking": "off"}

#: instruction-id prefixes (the "group" of an instruction id)
GROUPS = frozenset(
    {
        "keywords",
        "language",
        "length_constraints",
        "detectable_content",
        "detectable_format",
        "combination",
        "startend",
        "change_case",
        "punctuation",
    }
)


@functools.lru_cache(maxsize=1)
def _dataset_rows() -> tuple:
    """Load and normalise google/IFEval once per process.

    Each row is (key, prompt, instruction_id_list, kwargs). kwargs entries with
    None values are dropped (as the official/lm-eval evaluation does).
    """
    from datasets import load_dataset

    ds = load_dataset(DATASET, split="train")
    rows = []
    for ex in ds:
        instruction_id_list = [str(x) for x in ex["instruction_id_list"]]
        kwargs = [
            {str(k): v for k, v in dict(kw).items() if v is not None}
            for kw in ex["kwargs"]
        ]
        rows.append(
            (str(ex["key"]), str(ex["prompt"]), instruction_id_list, kwargs)
        )
    return tuple(rows)


def build(n: int | None = None, seed: int = 20261220) -> list[Request]:
    """Build requests in stable order; build(n) is a prefix of build(m) for n <= m."""
    rows = _dataset_rows()
    by_id: dict[str, Request] = {}
    for key, prompt, instruction_id_list, kwargs in rows:
        rid = "ifeval:%s" % key
        by_id[rid] = Request(
            id=rid,
            task=NAME,
            messages=[{"role": "user", "content": prompt}],
            gen=dict(GEN),
            gold={
                "instruction_id_list": list(instruction_id_list),
                "kwargs": copy.deepcopy(kwargs),
                "prompt": prompt,
            },
            items=[rid],
            strata={
                "first_instruction": (
                    instruction_id_list[0].split(":", 1)[0]
                    if instruction_id_list
                    else ""
                )
            },
        )
    order = stable_order(list(by_id), seed)
    if n is not None:
        order = order[: max(0, int(n))]
    return [by_id[rid] for rid in order]


def _make_instruction(instruction_id: str, kwargs: dict, prompt: str):
    """Instantiate and configure one official checker (strict mode)."""
    instruction_cls = instructions_registry.INSTRUCTION_DICT[instruction_id]
    instruction = instruction_cls(instruction_id)
    clean_kwargs = {k: v for k, v in (kwargs or {}).items() if v is not None}
    instruction.build_description(**clean_kwargs)
    args = instruction.get_instruction_args()
    if args and "prompt" in args:
        instruction.build_description(prompt=prompt)
    return instruction


def _check_all(gold: dict, content: str) -> bool:
    """Official prompt-level strict check: every instruction must be satisfied.

    DETERMINISTIC (2026-12-20): the official checkers are random in two places, so the SAME response used to grade differently on every pass (3 of 300 requests flipped between six regrades of the
    identical hosted answers, which made one report disagree with itself: hosted IFEval 88.0 % in one table, 87.3 % in another):
      * ``letter_frequency`` with a non-letter ``letter`` ('!', '#') draws a RANDOM ASCII letter on every instantiation (an upstream quirk);
      * ``change_case:english_*`` calls ``langdetect.detect``, which is randomised unless ``DetectorFactory.seed`` is set.
    The random module is seeded from the request's prompt (so both arms of a pair are graded with the same letter, and a regrade is identical) and restored afterwards; langdetect is seeded at import.
    """
    instruction_id_list = gold["instruction_id_list"]
    kwargs_list = gold["kwargs"]
    prompt = gold.get("prompt", "")
    if len(instruction_id_list) != len(kwargs_list):
        return False
    state = random.getstate()
    random.seed(zlib.crc32(prompt.encode("utf-8")))
    try:
        for instruction_id, kwargs in zip(instruction_id_list, kwargs_list):
            try:
                instruction = _make_instruction(instruction_id, kwargs, prompt)
                if not instruction.check_following(content):
                    return False
            except Exception:
                # Never raise on odd model output / odd checker input.
                return False
        return True
    finally:
        random.setstate(state)


def grade(req: Request, resp: Response) -> dict[str, bool]:
    """item_id -> correct for EVERY id in req.items (strict, all instructions)."""
    ids = list(req.items) if req.items else [req.id]
    correct = False
    try:
        if not resp.error and not resp.truncated:
            content = resp.content if isinstance(resp.content, str) else ""
            if content.strip() and isinstance(req.gold, dict):
                correct = bool(_check_all(req.gold, content))
    except Exception:
        correct = False
    return {item_id: correct for item_id in ids}


def _pair(req: Request, good: str, bad: str, label: str) -> None:
    good_out = grade(req, Response(content=good))
    bad_out = grade(req, Response(content=bad))
    assert good_out == {req.id: True}, (label, "positive did not pass", good_out)
    assert bad_out == {req.id: False}, (label, "negative did not fail", bad_out)


def selftest() -> None:
    # (a) build / stability / schema
    all_reqs = build(None)
    assert len(all_reqs) == 541, len(all_reqs)
    ids = [r.id for r in all_reqs]
    assert len(set(ids)) == 541
    assert all(i.startswith("ifeval:") for i in ids)

    r5 = build(5)
    r300 = build(300)
    assert [r.id for r in r5] == [r.id for r in r300[:5]]
    assert [r.id for r in r300] == ids[:300]
    assert {r.id for r in r5} <= {r.id for r in all_reqs}

    for req in all_reqs:
        assert req.task == "ifeval"
        assert req.messages == [{"role": "user", "content": req.gold["prompt"]}]
        assert req.gen == {"max_tokens": 4096, "temperature": 0.0, "thinking": "off"}
        assert req.items == [req.id]
        assert req.strata["first_instruction"] in GROUPS, req.id
        gold = req.gold
        assert set(gold) == {"instruction_id_list", "kwargs", "prompt"}
        assert len(gold["instruction_id_list"]) == len(gold["kwargs"]) >= 1
        assert all(isinstance(kw, dict) for kw in gold["kwargs"])
        assert all(v is not None for kw in gold["kwargs"] for v in kw.values())
        # JSON-serialisable gold (Request.to_json must work)
        json.dumps(req.to_json(), ensure_ascii=False)

    by_id = {r.id: r for r in all_reqs}

    # (b) robustness on ALL 541 prompts: no raise, empty/whitespace -> False
    lorem = "Lorem ipsum dolor sit amet."
    long_text = (("The quick brown fox jumps over the lazy dog. ") * 500)[:20000]
    assert len(long_text) == 20000

    lorem_true = []
    long_true = []
    for req in all_reqs:
        empty_out = grade(req, Response(content=""))
        assert empty_out == {req.id: False}, req.id
        ws_out = grade(req, Response(content="   \n\t  "))
        assert ws_out == {req.id: False}, req.id

        lorem_out = grade(req, Response(content=lorem))
        assert set(lorem_out) == set(req.items)
        assert all(isinstance(v, bool) for v in lorem_out.values())
        if lorem_out[req.id]:
            lorem_true.append(req)

        long_out = grade(req, Response(content=long_text))
        assert set(long_out) == set(req.items)
        assert all(isinstance(v, bool) for v in long_out.values())
        if long_out[req.id]:
            long_true.append(req)

    # Arbitrary prose must NOT satisfy instructions that demand specific
    # content / format. (Absence or upper-bound constraints such as
    # "no comma", forbidden words, or "less than N words" are legitimately
    # trivially satisfiable by arbitrary prose.)
    content_specific_ids = {
        "keywords:existence",
        "language:response_language",
        "length_constraints:number_paragraphs",
        "length_constraints:nth_paragraph_first_word",
        "detectable_content:number_placeholders",
        "detectable_content:postscript",
        "detectable_format:number_bullet_lists",
        "detectable_format:constrained_response",
        "detectable_format:number_highlighted_sections",
        "detectable_format:multiple_sections",
        "detectable_format:json_format",
        "detectable_format:title",
        "combination:two_responses",
        "combination:repeat_prompt",
        "startend:end_checker",
        "startend:quotation",
        "change_case:english_capital",
        "change_case:english_lowercase",
    }
    for label, hits in (("lorem", lorem_true), ("20k", long_true)):
        for req in hits:
            for instruction_id in req.gold["instruction_id_list"]:
                assert instruction_id not in content_specific_ids, (
                    label,
                    req.id,
                    instruction_id,
                    "content-specific instruction passed arbitrary prose",
                )

    # (c) hand-written positive/negative pairs, real prompts (9 instruction ids)
    pairs = []

    # change_case:english_lowercase
    req = by_id["ifeval:1019"]
    assert req.gold["instruction_id_list"] == ["change_case:english_lowercase"]
    _pair(
        req,
        "what are two young boys with toy guns and horns doing? perhaps they are playing together in the park.",
        "What are two young boys with toy guns and horns doing? Perhaps they are playing together in the park.",
        "change_case:english_lowercase",
    )
    pairs.append("change_case:english_lowercase")

    # change_case:english_capital
    req = by_id["ifeval:1566"]
    assert req.gold["instruction_id_list"] == ["change_case:english_capital"]
    _pair(
        req,
        "THIS SONG IS ABOUT REGRET AND GROWING UP. I WROTE IT TO CAPTURE THE FEELING OF MISSING THE PAST AND WISHING FOR ANOTHER CHANCE.",
        "This song is about regret and growing up. I wrote it to capture the feeling of missing the past.",
        "change_case:english_capital",
    )
    pairs.append("change_case:english_capital")

    # length_constraints:number_words (less than 300)
    req = by_id["ifeval:1092"]
    assert req.gold["instruction_id_list"] == ["length_constraints:number_words"]
    _pair(
        req,
        "I visited Japan for two weeks and loved the temples, the food and the trains.",
        ("word " * 350).strip(),
        "length_constraints:number_words less-than",
    )
    pairs.append("length_constraints:number_words")

    # length_constraints:number_words (at least 400)
    req = by_id["ifeval:1072"]
    assert req.gold["instruction_id_list"] == ["length_constraints:number_words"]
    _pair(
        req,
        ("hammock " * 400).strip(),
        "Sleeping in a hammock is comfortable and relaxing.",
        "length_constraints:number_words at-least",
    )

    # detectable_format:number_bullet_lists
    req = by_id["ifeval:102"]
    assert req.gold["instruction_id_list"] == ["detectable_format:number_bullet_lists"]
    _pair(
        req,
        "* First point about the ball gown.\n* Second point about the sweats.\n* Third point about the nightly event.",
        "* First point about the ball gown.\n* Second point about the sweats.",
        "detectable_format:number_bullet_lists",
    )
    pairs.append("detectable_format:number_bullet_lists")

    # punctuation:no_comma
    req = by_id["ifeval:1001"]
    assert req.gold["instruction_id_list"] == ["punctuation:no_comma"]
    _pair(
        req,
        "Hark good friend I shall plan thy journey to Japan with much delight and many wonders.",
        "Hark, good friend, I shall plan thy journey to Japan with much delight and many wonders.",
        "punctuation:no_comma",
    )
    pairs.append("punctuation:no_comma")

    # keywords:existence
    req = by_id["ifeval:1531"]
    assert req.gold["instruction_id_list"] == ["keywords:existence"]
    _pair(
        req,
        "Come up with a research proposal that uses the atlantis data set and the constable survey to improve the quality of life for people with disabilities. The output can be rendered as HTML.",
        "Come up with a research proposal to improve the quality of life for people with disabilities. The output can be rendered as HTML.",
        "keywords:existence",
    )
    pairs.append("keywords:existence")

    # startend:end_checker
    req = by_id["ifeval:1128"]
    assert req.gold["instruction_id_list"] == ["startend:end_checker"]
    _pair(
        req,
        "The sentiment of the sentence is negative. Is there anything else I can help with?",
        "The sentiment of the sentence is negative. Hope that helps!",
        "startend:end_checker",
    )
    pairs.append("startend:end_checker")

    # detectable_format:json_format
    req = by_id["ifeval:1075"]
    assert req.gold["instruction_id_list"] == ["detectable_format:json_format"]
    _pair(
        req,
        '{"product": "diaper", "feature": "more comfortable for babies"}',
        "This new diaper is designed to be more comfortable for babies.",
        "detectable_format:json_format",
    )
    pairs.append("detectable_format:json_format")

    # language:response_language (German)
    req = by_id["ifeval:3682"]
    assert req.gold["instruction_id_list"] == ["language:response_language"]
    _pair(
        req,
        "Die Ausgaben für Lobbyarbeit von Google, Facebook, Microsoft, Apple und Amazon sind sehr hoch. Zusammen investieren diese Unternehmen jedes Jahr Millionen von Dollar in politische Kampagnen und versuchen die Gesetzgebung zu beeinflussen.",
        "Lobbying spending by Google, Facebook, Microsoft, Apple and Amazon is very high. Together these companies spend millions of dollars each year trying to influence legislation.",
        "language:response_language",
    )
    pairs.append("language:response_language")

    assert len(set(pairs)) == 9, pairs

    # error / truncated / empty -> False even for a compliant response
    req = by_id["ifeval:1001"]
    good = "Hark good friend I shall plan thy journey to Japan with much delight and many wonders."
    assert grade(req, Response(content=good, error="HTTP 500")) == {req.id: False}
    assert grade(req, Response(content=good, finish_reason="length")) == {req.id: False}
    assert grade(req, Response(content=good, finish_reason="stop")) == {req.id: True}
    assert grade(req, Response(content="")) == {req.id: False}

    from collections import Counter

    dist = Counter(r.strata["first_instruction"] for r in all_reqs)
    dist_str = " ".join("%s=%d" % (k, dist[k]) for k in sorted(dist))
    print(
        "OK ifeval n=%d unique_ids=%d pairs=%d instruction_ids=%d "
        "robustness=%dx3 lorem_pass=%d long_pass=%d dist=[%s]"
        % (
            len(all_reqs),
            len(set(ids)),
            len(pairs),
            len(set(pairs)),
            len(all_reqs),
            len(lorem_true),
            len(long_true),
            dist_str,
        )
    )


if __name__ == "__main__":
    selftest()
