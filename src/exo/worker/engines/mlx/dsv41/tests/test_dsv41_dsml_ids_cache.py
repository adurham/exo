"""``resolve_dsml_v41_ids`` is cached per tokenizer: the ~129K-entry ``get_vocab()`` scan (~20 ms) must not run on every request.

The result is a pure function of the vocab, so the cached value equals the uncached one; a ``get_vocab`` failure must NOT be cached (a transient error would otherwise switch DSML detection to text-only
for the rest of the process); different tokenizers must never share an entry; the cache is bounded.
"""

from __future__ import annotations

from typing import Any

import pytest

from exo.worker.engines.mlx.dsv41 import dsml
from exo.worker.engines.mlx.dsv41.dsml import DSML_V41, resolve_dsml_v41_ids


class _HF:
    """Counts ``get_vocab`` calls; optionally fails the first ``fail_first`` of them."""

    def __init__(self, vocab: dict[str, int], fail_first: int = 0) -> None:
        self._vocab = vocab
        self.calls = 0
        self._fail_first = fail_first

    def get_vocab(self) -> dict[str, int]:
        self.calls += 1
        if self.calls <= self._fail_first:
            raise RuntimeError("transient tokenizer failure")
        return self._vocab


class _Tok:
    """The ``TokenizerWrapper`` shape the resolver reads: an ``_tokenizer`` attribute."""

    def __init__(self, hf: _HF) -> None:
        self._tokenizer = hf


@pytest.fixture(autouse=True)
def _fresh_cache() -> Any:
    dsml._DSML_IDS_CACHE.clear()
    yield
    dsml._DSML_IDS_CACHE.clear()


def test_the_vocab_is_scanned_once_per_tokenizer() -> None:
    hf = _HF({DSML_V41: 128825, "hello": 7})
    tok = _Tok(hf)
    first = resolve_dsml_v41_ids(tok)  # type: ignore[arg-type]
    for _ in range(50):
        assert resolve_dsml_v41_ids(tok) is first  # type: ignore[arg-type]
    assert first == frozenset({128825})
    assert hf.calls == 1


def test_a_tokenizer_without_the_sentinel_resolves_empty_and_is_scanned_once() -> None:
    hf = _HF({"hello": 7})
    tok = _Tok(hf)
    assert resolve_dsml_v41_ids(tok) == frozenset()  # type: ignore[arg-type]
    assert resolve_dsml_v41_ids(tok) == frozenset()  # type: ignore[arg-type]
    assert hf.calls == 1


def test_a_failed_get_vocab_is_not_cached() -> None:
    hf = _HF({DSML_V41: 128825}, fail_first=1)
    tok = _Tok(hf)
    assert resolve_dsml_v41_ids(tok) == frozenset()  # type: ignore[arg-type]   # the failure: text-only detection for THIS request
    assert resolve_dsml_v41_ids(tok) == frozenset({128825})  # type: ignore[arg-type]   # the next request tries again and succeeds
    assert resolve_dsml_v41_ids(tok) == frozenset({128825})  # type: ignore[arg-type]
    assert hf.calls == 2


def test_different_tokenizers_never_share_an_entry() -> None:
    a, b = _HF({DSML_V41: 11}), _HF({DSML_V41: 22})
    ta, tb = _Tok(a), _Tok(b)
    assert resolve_dsml_v41_ids(ta) == frozenset({11})  # type: ignore[arg-type]
    assert resolve_dsml_v41_ids(tb) == frozenset({22})  # type: ignore[arg-type]
    assert resolve_dsml_v41_ids(ta) == frozenset({11})  # type: ignore[arg-type]
    assert (a.calls, b.calls) == (1, 1)


def test_the_cache_is_bounded_and_still_correct_after_a_flush() -> None:
    toks = [_Tok(_HF({DSML_V41: 100 + i})) for i in range(dsml._DSML_IDS_CACHE_MAX + 5)]
    for i, t in enumerate(toks):
        assert resolve_dsml_v41_ids(t) == frozenset({100 + i})  # type: ignore[arg-type]
    assert len(dsml._DSML_IDS_CACHE) <= dsml._DSML_IDS_CACHE_MAX
    for i, t in enumerate(toks):                                    # an evicted tokenizer is simply resolved again
        assert resolve_dsml_v41_ids(t) == frozenset({100 + i})  # type: ignore[arg-type]


def test_the_entry_keeps_its_tokenizer_alive_so_an_id_is_never_reused() -> None:
    tok = _Tok(_HF({DSML_V41: 5}))
    resolve_dsml_v41_ids(tok)  # type: ignore[arg-type]
    held, _ = dsml._DSML_IDS_CACHE[id(tok)]
    assert held is tok
