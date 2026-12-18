"""Prompt lookup: the matcher and the paired shadow bookkeeping (numpy only)."""
import numpy as np

from exo.worker.engines.mlx.dsv41.pld import PldShadow, PromptLookup


def _pl(seq):
    return PromptLookup(np.asarray(seq, dtype=np.int64))


def test_proposes_the_continuation_of_the_most_recent_match():
    #           0  1  2  3  4  5  6  7  8  9 10 11 12 13
    pl = _pl([5, 6, 7, 1, 2, 3, 9, 9, 5, 6, 7, 4, 4, 4, 5, 6, 7])
    # last 3 tokens = 5 6 7 ; earlier occurrences at 0 (-> 1 2 3) and 8 (-> 4 4 4): the most recent wins
    assert pl.propose(3, 3) == [4, 4, 4]


def test_no_match_and_too_short_return_none():
    assert _pl([1, 2, 3, 4, 5, 6, 7, 8]).propose(3, 3) is None
    assert _pl([1, 2]).propose(3, 3) is None


def test_the_trivial_self_match_and_a_truncated_continuation_are_excluded():
    # 7 7 7 7 7: the suffix (7,7) also occurs earlier; the continuation must lie fully before the end
    pl = _pl([7, 7, 7, 7, 7])
    assert pl.propose(2, 2) == [7, 7]
    assert _pl([1, 2, 3, 1, 2]).propose(2, 2) == [3, 1]    # the earlier (1,2) is followed by 3, 1
    assert _pl([1, 2, 3, 4, 1, 2]).propose(2, 3) == [3, 4, 1]
    assert _pl([1, 2, 1, 2]).propose(2, 2) == [1, 2]       # a periodic pattern: the earlier (1,2) is followed by the tokens that are also the suffix
    assert _pl([1, 2, 1, 2]).propose(2, 3) is None         # the continuation would run past the end


def test_window_limits_the_search():
    seq = [9, 8, 7, 1, 1, 1] + [0] * 20 + [9, 8, 7]
    pl = _pl(seq)
    assert pl.propose(3, 3) == [1, 1, 1]                   # whole context
    assert pl.propose(3, 3, window=10) is None             # the earlier occurrence is outside the window


def test_extend_appends_and_grows():
    pl = PromptLookup(np.arange(10), extra=4)
    pl.extend(list(range(100, 110)))
    assert pl.n == 20 and pl.buf[19] == 109


def test_shadow_pairs_proposals_with_the_true_continuation():
    base = [5, 6, 7, 1, 2, 3, 0, 0]
    sh = PldShadow(np.asarray(base), [5, 6, 7], k=3)       # the anchor is 7; the lookup of (5,6,7) proposes 1 2 3
    sh.propose()
    sh.observe([1, 2], dspark_accepted=1)                  # round 1 committed 2 tokens: not resolvable yet (needs 3)
    assert sh.rows == []
    sh.propose()
    sh.observe([9, 9], dspark_accepted=0)                  # truth after the anchor is 1 2 9 -> the first proposal 1 2 3 accepts 2
    assert sh.rows[0][0] == 1 and sh.rows[0][1] == 1
    assert sh.rows[0][2]["a"] == 2 and sh.rows[0][2]["b"] == 2 and sh.rows[0][2]["d"] == -1


def test_shadow_logs_one_line_per_resolved_round():
    out = []
    sh = PldShadow(np.asarray([1, 2, 3, 4, 5]), [1, 2], k=2, log=out.append)
    sh.propose()
    sh.observe([3, 4], dspark_accepted=2)
    assert len(out) == 1 and out[0].startswith("[PLDSHADOW] r=1 dsp=2 ")
