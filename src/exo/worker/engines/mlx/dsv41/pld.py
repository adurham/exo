"""Prompt-lookup ("copy") drafts for the DSv4.1 speculative round.

The DSpark draft head sees a short window of hidden features; text that repeats something far back in the 500K context (a path, an identifier, a JSON key, a quoted line) is invisible
to it. Prompt lookup finds the most recent earlier occurrence of the last ``ngram`` tokens in (prompt + produced) and proposes the ``k`` tokens that followed it. Verification is
exact either way (the proposal only replaces the draft rows), so the output is unchanged; the question is how many proposals are accepted.

This module is host-only (numpy). ``PldShadow`` evaluates proposals against what the model actually went on to produce, on the SAME rounds the DSpark drafts are verified on, so
the two acceptances are paired (EXO_DSV41_PLD_SHADOW=1; logs one ``[PLDSHADOW]`` line per resolved round; no effect on tokens or timing beyond the host search itself).
"""
from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)


class PromptLookup:
    """(prompt + produced) token buffer with a most-recent-occurrence n-gram search."""

    def __init__(self, base: np.ndarray, extra: int = 8192) -> None:
        n0 = int(base.shape[0])
        self.buf = np.empty(n0 + extra, dtype=np.int32)
        self.buf[:n0] = np.asarray(base).astype(np.int32, copy=False)
        self.n = n0

    def extend(self, toks: Sequence[int]) -> None:
        m = len(toks)
        if m == 0:
            return
        if self.n + m > self.buf.shape[0]:
            self.buf = np.concatenate([self.buf, np.empty(max(m, self.buf.shape[0] // 2), dtype=np.int32)])
        self.buf[self.n:self.n + m] = np.asarray(toks, dtype=np.int32)
        self.n += m

    def propose(self, ngram: int, k: int, window: int = 0) -> list[int] | None:
        """The ``k`` tokens that followed the most recent earlier occurrence of the last ``ngram`` tokens, or None. ``window`` > 0 limits the search to the last ``window`` tokens."""
        n = self.n
        lo = max(0, n - window) if window > 0 else 0
        seg = self.buf[lo:n]
        ln = int(seg.shape[0])
        imax = ln - ngram - k                     # the continuation seg[i+ngram : i+ngram+k] must lie inside seg; this also excludes the trivial self-match
        if ngram < 1 or k < 1 or imax < 0:
            return None
        suf = seg[ln - ngram:]
        m = seg[: imax + 1] == suf[0]
        for j in range(1, ngram):
            m &= seg[j: j + imax + 1] == suf[j]
        idx = np.flatnonzero(m)
        if idx.shape[0] == 0:
            return None
        i = int(idx[-1])
        return seg[i + ngram: i + ngram + k].tolist()


#: (name, ngram, window) searched each round by the shadow; window 0 = the whole context
SHADOW_VARIANTS = (("a", 3, 65536), ("b", 2, 65536), ("c", 3, 0), ("d", 4, 0))


class PldShadow:
    """Paired evaluation of prompt-lookup proposals against the DSpark drafts, round by round."""

    def __init__(self, base: np.ndarray, history: Sequence[int], k: int = 3, log=None) -> None:
        self.lookup = PromptLookup(base)
        self.k = k
        self._log = log if log is not None else logger.info      # the runner passes its own (loguru) logger; the stdlib one is not surfaced there
        self._seen = 0
        self._sync(history)
        self.pending: list[tuple[int, int, dict[str, list[int] | None]]] = []
        self.round = 0
        self.rows: list[tuple[int, int, dict[str, int]]] = []

    def _sync(self, history: Sequence[int]) -> None:
        self.lookup.extend(history[self._seen:])
        self._seen = len(history)

    def propose(self, history: Sequence[int]) -> None:
        """Call at the start of a round: ``history`` ends with the anchor (the row the round feeds)."""
        self._sync(history)
        props = {name: self.lookup.propose(ng, self.k, win) for name, ng, win in SHADOW_VARIANTS}
        self.round += 1
        self.pending.append((self.round, len(history), props))

    def observe(self, history: Sequence[int], dspark_accepted: int) -> None:
        """Call after the round committed its tokens (``history`` already extended): resolve every proposal whose ``k`` continuation tokens are now known."""
        # the DSpark acceptance of THIS round belongs to the newest pending entry
        if self.pending:
            r, l0, props = self.pending[-1]
            self.pending[-1] = (r, l0, props)
            self._dsp = getattr(self, "_dsp", {})
            self._dsp[r] = int(dspark_accepted)
        keep = []
        for r, l0, props in self.pending:
            if len(history) >= l0 + self.k:
                truth = list(history[l0:l0 + self.k])
                res = {}
                for name, p in props.items():
                    if p is None:
                        res[name] = -1
                    else:
                        a = 0
                        while a < self.k and p[a] == truth[a]:
                            a += 1
                        res[name] = a
                line = "[PLDSHADOW] r=%d dsp=%d %s" % (r, self._dsp.get(r, -1), " ".join("%s=%d" % (k_, v) for k_, v in res.items()))
                self.rows.append((r, self._dsp.get(r, -1), res))
                self._log(line)
            else:
                keep.append((r, l0, props))
        self.pending = keep
