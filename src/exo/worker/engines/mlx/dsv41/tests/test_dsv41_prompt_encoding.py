"""Incremental tokenization (prompt_encoding.SegmentedEncoder): equal to the full encode, and a request only pays for the text it has not seen.

The equality tests run on a small byte-level BPE tokenizer built here with the same ``tokenizers`` library the DeepSeek tokenizer runs on: the three chat markers are ADDED special tokens (carved out of the
text before the BPE runs) and the BPE is trained on text whose words and spaces would merge across a marker if the carve-out did not stop them. ``scripts/verify_prompt_encoding.py`` runs the same
comparisons on the real DeepSeek-V4.1 tokenizer files (every boundary of a 491K-token conversation).
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import pytest
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from exo.worker.engines.mlx.dsv41 import prompt_encoding as pe

EOS, USER, ASSIST = "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"
BOS = "<｜begin▁of▁sentence｜>"
MARKERS = [BOS, EOS, USER, ASSIST]


class _Tok:
    """A transformers-like wrapper over a ``tokenizers.Tokenizer`` (``encode(text, add_special_tokens)`` and ``get_added_vocab()``); counts the characters it is asked to encode."""

    def __init__(self, tok: Tokenizer) -> None:
        self._tok = tok
        self.encoded_chars = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        self.encoded_chars += len(text)
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def get_added_vocab(self) -> dict[str, int]:
        return {t.content: i for i, t in self._tok.get_added_tokens_decoder().items()}


def _build(markers: list[str]) -> _Tok:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Split(Regex(r"\p{N}{1,3}|[A-Za-z]+|[^\sA-Za-z\p{N}]+|\s+"), behavior="isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)]
    )
    tok.decoder = decoders.ByteLevel()
    corpus = [
        "the quick brown fox  jumps over the lazy dog 1234 日本語 é\n\n  indented\ttab",
        "def f(x):\n    return x + 1",
        "result of step output tool call think thinking",
        ASSIST + "<tool_result>x</tool_result>" + USER + "<tool_result>",      # punctuation runs that touch a marker: the merges that would span a boundary if it were not carved out
        EOS + USER + "<think>" + ASSIST + "</think>",
        ASSIST + "\n\n" + EOS + USER + "\n",
    ] * 40
    trainer = trainers.BpeTrainer(vocab_size=480, special_tokens=[], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(corpus, trainer)
    tok.add_special_tokens([AddedToken(m, special=True, normalized=False) for m in markers])
    return _Tok(tok)


def _full(tok: _Tok, text: str) -> np.ndarray:
    return np.asarray(tok.encode(text, add_special_tokens=False), dtype=np.int32)


def _convo(n_turns: int, salt: str = "") -> str:
    parts = [BOS + "sys prompt " + salt + USER + "do the thing" + ASSIST]
    for i in range(n_turns):
        parts.append(f"thinking about step {i} </think>call_{i}" + EOS + USER + f"<tool_result>output of step {i} " + "x " * (i % 7) + "</tool_result>" + ASSIST)
    return "".join(parts)


def test_the_helper_tokenizer_really_merges_across_a_marker_if_not_carved() -> None:
    """Guard the test's own premise: without the carve-out the same BPE merges across the boundary, so equality below means something."""
    plain, carved = _build([]), _build(MARKERS)
    assert plain.get_added_vocab() == {}
    for left, right in (("the quick", "<tool_result>"), ("x", "</think>"), ("", "<think>")):
        text = left + ASSIST + right
        glued_plain = np.concatenate([_full(plain, left + ASSIST), _full(plain, right)])
        glued_carved = np.concatenate([_full(carved, left + ASSIST), _full(carved, right)])
        assert not np.array_equal(_full(plain, text), glued_plain), text        # uncarved: the BPE merges across the boundary
        assert np.array_equal(_full(carved, text), glued_carved), text          # carved: it cannot


def test_matches_the_full_encode_and_reuses_segments() -> None:
    tok, enc = _build(MARKERS), pe.SegmentedEncoder()
    a = _convo(20)
    assert np.array_equal(enc.encode(tok, a), _full(tok, a))
    tok.encoded_chars = 0
    b = _convo(21)                                                   # the same conversation plus one more turn
    assert np.array_equal(enc.encode(tok, b), _full(tok, b))
    assert enc.last_hits >= enc.last_segments - 3 and enc.last_encoded_chars < len(b) // 4


def test_a_changed_segment_is_reencoded_and_the_rest_is_not() -> None:
    tok, enc = _build(MARKERS), pe.SegmentedEncoder()
    enc.encode(tok, _convo(10))
    changed = _convo(10).replace("step 4 ", "step four ")
    ids = enc.encode(tok, changed)
    assert np.array_equal(ids, _full(tok, changed))
    assert 0 < enc.last_encoded_chars < len(changed) // 4 and enc.last_segments - enc.last_hits <= 2     # only the edited turn's segments


def test_without_added_markers_it_is_a_plain_encode() -> None:
    tok, enc = _build([]), pe.SegmentedEncoder()
    text = _convo(5)
    assert np.array_equal(enc.encode(tok, text), _full(tok, text))
    assert enc.last_segments == 1


def test_cache_is_bounded() -> None:
    tok, enc = _build(MARKERS), pe.SegmentedEncoder(max_tokens=200)
    for k in range(30):
        enc.encode(tok, _convo(8, salt=str(k)))
    assert enc._tokens <= 200 + 100            # evicts oldest first; one conversation's own segments may exceed the cap by its tail


def test_switch_off_and_verify_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    tok = _build(MARKERS)
    text = _convo(6)
    monkeypatch.setenv("EXO_DSV41_INC_TOKENIZE", "0")
    off = pe.encode_text(tok, text)
    assert np.array_equal(off, _full(tok, text))
    monkeypatch.setenv("EXO_DSV41_INC_TOKENIZE", "1")
    monkeypatch.setenv("EXO_DSV41_INC_TOKENIZE_VERIFY", "1")
    assert np.array_equal(pe.encode_text(tok, text), off)


def test_edge_cases_at_every_marker() -> None:
    """Leading spaces / newlines / combining marks / CJK / digits right after a marker, and runs of markers: segmented == whole."""
    tok, enc = _build(MARKERS), pe.SegmentedEncoder()
    pieces = ["", " ", "  x", "\n", "\n\n", "\t", "é", "e\u0301", "\u0301", "日本語", "😀", "123", ".", " the", "def f():", "<tool_result>", "</think>", "<think>", "ü ", "\u200b", "a\r\nb", "the quick", " brown fox"]
    for left in pieces:
        for marker in (EOS, USER, ASSIST):
            for right in pieces:
                text = f"{BOS}{left}{marker}{right}{marker}{right}{left}"
                assert np.array_equal(enc.encode(tok, text), _full(tok, text)), repr(text)


def test_fuzz() -> None:
    rng = random.Random(7)
    alphabet = ["a", "b", "the", " ", "  ", "\n", "x1", "é", "日", "😀", ".", ",", "(", ")", "{", "}", "def ", "<", ">", "|", "\u0301", "_", "0", "9", "Q", "ß", "—", "\t", "quick", " brown"]
    tok, enc = _build(MARKERS), pe.SegmentedEncoder()
    for _ in range(400):
        text = "".join(rng.choice(alphabet + MARKERS[1:]) for _ in range(rng.randint(1, 60)))
        assert np.array_equal(enc.encode(tok, text), _full(tok, text)), repr(text)


def test_marker_detection_uses_only_present_added_tokens() -> None:
    tok = _build([EOS, ASSIST])                                      # USER is not an added token here
    enc = pe.SegmentedEncoder()
    text = _convo(4)
    assert np.array_equal(enc.encode(tok, text), _full(tok, text))
    pat: Any = enc._split
    assert pat is not None and USER not in pat.pattern.replace("\\", "")


def test_split_after_equals_the_lookbehind_split() -> None:
    """The literal-marker finditer split (35 ms -> 1.3 ms per 1.35M chars) cuts exactly where the old lookbehind-alternation regex cut, on adversarial text too."""
    import re

    markers = (EOS, USER, ASSIST)
    old = re.compile("|".join(f"(?<={re.escape(m)})" for m in markers))
    new = re.compile("|".join(re.escape(m) for m in markers))
    rnd = random.Random(11)
    pieces = [EOS, USER, ASSIST, BOS, "a", "bb", " ", "\n", "<｜", "｜>", "<｜User", "end▁of▁sentence｜>", "日本語", "<｜User｜<｜Assistant｜>", ""]
    for _ in range(4000):
        text = "".join(rnd.choice(pieces) for _ in range(rnd.randint(0, 40)))
        got = pe._split_after(new, text)
        assert got == [s for s in old.split(text) if s], text
        assert "".join(got) == text
    # edges: empty text, text ending exactly on a marker, a marker only, back-to-back markers
    for text in ("", EOS, EOS + USER, "x" + EOS, EOS + "x", USER + ASSIST + EOS + "tail"):
        assert pe._split_after(new, text) == [s for s in old.split(text) if s]

