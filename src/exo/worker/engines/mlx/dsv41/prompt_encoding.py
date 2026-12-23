"""Incremental prompt tokenization for the DeepSeek-V4.1 engine (``EXO_DSV41_INC_TOKENIZE``, default ON).

Every request re-renders the WHOLE conversation through the chat template and re-tokenizes it: 0.43-0.49 s for a 491K-token prompt on a Studio core, on both ranks, before the first GPU kernel runs.
But a conversation grows by appending: all of it except the last assistant turn and the new tool result is byte-identical to the previous request's text.

The tokenizer makes the identical part reusable. DeepSeek's special tokens (``<｜User｜>``, ``<｜Assistant｜>``, ``<｜end▁of▁sentence｜>``) are *added tokens*: the tokenizer carves them out of the text
before its byte-level BPE pre-tokenization and merges run, and each piece between two of them is encoded independently. So encoding the text in segments that END at such a token and concatenating
the ids gives exactly the ids of encoding the whole text (verified on the real tokenizer at every boundary of a 491K-token conversation and by fuzzing: ``tests/test_dsv41_prompt_encoding.py``).
A segment's ids therefore depend only on its own text: they are cached by that text, and a request only pays for segments it has not seen -- the last turn instead of the conversation.

Safety. The split markers are used only if the tokenizer reports them as added tokens; the result is an ``np.int32`` array equal to ``tokenizer.encode(text, add_special_tokens=False)``;
any failure falls back to the plain encode; ``EXO_DSV41_INC_TOKENIZE=0`` disables it. ``EXO_DSV41_INC_TOKENIZE_VERIFY=1`` (diagnostic) also runs the full encode and raises on a mismatch.
"""

from __future__ import annotations

import os
import re
from collections import OrderedDict
from typing import Any, cast

import numpy as np

#: The ``model_type`` this engine renders its prompts as. Its chat format is the DeepSeek-V4 encoder's (the Vision-Exp one), which the engine was built, measured and parked with. exo also has
#: DeepSeek's own V4.1 encoder now (``models/deepseek_v41``, for the generic MLX path), and picks an encoder by model id when it isn't told the type: "deepseek-v4.1" would silently get that one, a
#: different prompt text for every request, and no parked conversation would match its prefix again.
PROMPT_MODEL_TYPE = "deepseek_v4"
#: Added tokens after which a segment may end (DeepSeek-V4 chat format).
_MARKERS = ("<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>")
#: Cached token ids across all segments (~4 bytes each): 16M tokens = 64 MB, about 30 conversations' worth of fresh text.
_MAX_CACHED_TOKENS = 16_000_000
_OFF = ("", "0", "false", "off", "no")


def enabled() -> bool:
    return os.environ.get("EXO_DSV41_INC_TOKENIZE", "1").strip().lower() not in _OFF


def _verify() -> bool:
    return os.environ.get("EXO_DSV41_INC_TOKENIZE_VERIFY", "").strip().lower() not in _OFF


def _added_tokens(tokenizer: Any) -> set[str]:
    """The tokenizer's added-token strings, or an empty set when it cannot say."""
    for obj in (tokenizer, getattr(tokenizer, "_tokenizer", None)):
        fn = getattr(obj, "get_added_vocab", None)
        if callable(fn):
            try:
                return set(cast(dict[str, int], fn()).keys())
            except Exception:  # noqa: BLE001 - fall back to "unknown"
                continue
    return set()


def _split_after(pat: re.Pattern[str], text: str) -> list[str]:
    """``text`` cut right AFTER every match of ``pat`` (the chat markers): non-empty pieces that join back to ``text``.

    Equal to ``[s for s in re.compile("|".join("(?<=" + m + ")" ...)).split(text) if s]`` -- no marker is a prefix, suffix or overlap of another, so the matches never contend.
    """
    out: list[str] = []
    prev = 0
    for m in pat.finditer(text):
        end = m.end()
        if end > prev:
            out.append(text[prev:end])
            prev = end
    if prev < len(text):
        out.append(text[prev:])
    return out


class SegmentedEncoder:
    """``encode(tokenizer, text)`` == ``np.asarray(tokenizer.encode(text, add_special_tokens=False))``, with per-segment memoization."""

    def __init__(self, max_tokens: int = _MAX_CACHED_TOKENS) -> None:
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._tokens = 0
        self._max_tokens = max_tokens
        self._split: re.Pattern[str] | None = None
        self._tokenizer_id: int | None = None
        # telemetry of the last call
        self.last_segments = 0
        self.last_hits = 0
        self.last_encoded_chars = 0

    def _pattern_for(self, tokenizer: Any) -> re.Pattern[str] | None:
        if self._tokenizer_id == id(tokenizer):
            return self._split
        self._tokenizer_id = id(tokenizer)
        self._cache.clear()
        self._tokens = 0
        added = _added_tokens(tokenizer)
        markers = [m for m in _MARKERS if m in added]
        # the markers themselves; a segment ENDS right after each match (see _split_after). A plain literal alternation scans ~25x faster than the equivalent lookbehind alternation
        # ``(?<=m1)|(?<=m2)|...``, which is tried at EVERY character (35 ms vs 1.3 ms per 1.35M chars). No marker known -> no segmentation.
        self._split = re.compile("|".join(re.escape(m) for m in markers)) if markers else None
        return self._split

    def encode(self, tokenizer: Any, text: str) -> np.ndarray:
        pat = self._pattern_for(tokenizer)
        if pat is None:
            self.last_segments, self.last_hits, self.last_encoded_chars = 1, 0, len(text)
            return np.asarray(tokenizer.encode(text, add_special_tokens=False), dtype=np.int32)
        segments = _split_after(pat, text)
        parts: list[np.ndarray] = []
        hits = encoded_chars = 0
        for seg in segments:
            ids = self._cache.get(seg)
            if ids is None:
                ids = np.asarray(tokenizer.encode(seg, add_special_tokens=False), dtype=np.int32)
                encoded_chars += len(seg)
                self._cache[seg] = ids
                self._tokens += int(ids.shape[0])
            else:
                hits += 1
                self._cache.move_to_end(seg)
            parts.append(ids)
        while self._tokens > self._max_tokens and len(self._cache) > 1:
            _old, old_ids = self._cache.popitem(last=False)
            self._tokens -= int(old_ids.shape[0])
        self.last_segments, self.last_hits, self.last_encoded_chars = len(segments), hits, encoded_chars
        return np.concatenate(parts) if parts else np.zeros((0,), dtype=np.int32)


_ENCODER = SegmentedEncoder()


def encode_text(tokenizer: Any, text: str) -> np.ndarray:
    """Token ids of ``text`` as ``np.int32`` (the engine's ``encode_prompt`` equivalent), incrementally when enabled."""
    if not enabled():
        return np.asarray(tokenizer.encode(text, add_special_tokens=False), dtype=np.int32)
    try:
        ids = _ENCODER.encode(tokenizer, text)
    except Exception:  # noqa: BLE001 - an optimisation must never fail a request
        return np.asarray(tokenizer.encode(text, add_special_tokens=False), dtype=np.int32)
    if _verify():
        ref = np.asarray(tokenizer.encode(text, add_special_tokens=False), dtype=np.int32)
        if ids.shape != ref.shape or not np.array_equal(ids, ref):
            raise RuntimeError("incremental tokenization differs from the full encode")
    return ids


def last_stats() -> tuple[int, int, int]:
    """(segments, cache hits, chars actually encoded) of the last ``encode_text`` call."""
    return _ENCODER.last_segments, _ENCODER.last_hits, _ENCODER.last_encoded_chars
