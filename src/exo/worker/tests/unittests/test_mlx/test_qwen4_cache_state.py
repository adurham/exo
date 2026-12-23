"""Regression tests for Qwen4-MoE serving with exo.

Bug B (prefix snapshot reuse on the 2nd request): exo's KVPrefixCache treated
QSAKVCache as a plain KVCache (it subclasses KVCache), sliced/rebased its K/V
through the radix trie and materialised a bare KVCache() — dropping the raw
indexer keys/positions. The next prefill then crashed in QSAKVCache.update_indexer.

Bug C (thinking controls): exo's wire reasoning_effort vocabulary
(none/minimal/low/medium/high/xhigh) was passed verbatim to Qwen4's tokenizer,
which accepts only xhigh/high/low/off; enable_thinking=False therefore sent
reasoning_effort='none' and raised ValueError.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.qwen4_moe import (
    BatchQSAKVCache,
    QSAKVCache,
    QSAQuantizedKVCache,
    Qwen4LinearCache,
)

from exo.shared.types.common import ModelId
from exo.shared.types.text_generation import TextGenerationTaskParams
from exo.worker.engines.mlx.cache import (
    _SHARED_LEAF_SNAPSHOT_RETENTION,
    KVPrefixCache,
    _copy_arrays_cache,
    _copy_aux_kv_cache,
    _sliceable_layer_mask,
    _snapshot_nbytes,
    is_non_trimmable_cache_entry,
    make_kv_cache,
    snapshot_ssm_states,
    trim_cache,
)
from exo.worker.engines.mlx.utils_mlx import render_chat_template

QWEN4_MODEL = ModelId("mlx-community/Qwen4-35B-A3B-oQ8e-mtp.REAL")


def _qsa_cache(offset: int, head_dim: int = 8, kv_dim: int = 4) -> QSAKVCache:
    cache = QSAKVCache()
    if offset:
        _add_rows(cache, offset, head_dim, kv_dim)
    return cache


def _add_rows(cache: QSAKVCache, rows: int, head_dim: int = 8, kv_dim: int = 4) -> None:
    """What the attention layer does with ``rows`` new tokens."""
    start = cache.offset
    cache.update_indexer(
        mx.zeros((1, rows, head_dim), dtype=mx.float32),
        mx.arange(start, start + rows, dtype=mx.int32)[None],
    )
    new = mx.full((1, 2, rows, kv_dim), start + 1, dtype=mx.float32)
    cache.update_and_fetch(new, new)


def _linear_cache(offset: int) -> Qwen4LinearCache:
    cache = Qwen4LinearCache(size=2)
    if offset:
        cache.cache[0] = mx.zeros((1, offset, 3), dtype=mx.float32)
        cache.cache[1] = mx.zeros((1, 4, 3), dtype=mx.float32)
    return cache


class TestQwen4AuxCacheSurvival:
    def test_snapshot_and_copy_preserve_qsa_indexer_state(self):
        cache = _qsa_cache(4)
        snap = snapshot_ssm_states([cache], token_count=4)

        state = snap.states[0]
        assert isinstance(state, QSAKVCache)
        assert state.index_keys is not None
        assert state.index_position_ids is not None
        assert int(state.index_keys.shape[1]) == 4
        assert int(state.offset) == 4

        # Snapshot must be detached from later mutations of the live cache.
        cache.update_indexer(
            mx.ones((1, 2, 8), dtype=mx.float32),
            mx.arange(4, 6, dtype=mx.int32)[None],
        )
        assert int(state.index_keys.shape[1]) == 4

        # Restored copy must survive an update_indexer call (the crash path).
        restored = snapshot_ssm_states([_qsa_cache(4)], 4).states[0]
        assert isinstance(restored, QSAKVCache)
        restored.update_indexer(
            mx.ones((1, 1, 8), dtype=mx.float32),
            mx.array([[4]], dtype=mx.int32),
        )
        assert int(restored.index_keys.shape[1]) == 5

    def test_kv_prefix_cache_partial_snapshot_hit_keeps_qsa_cache(self):
        """Second request sharing a prefix must materialise QSAKVCache, not KVCache."""
        prefix_cache = KVPrefixCache(None)
        tokens = mx.array([1, 2, 3, 4, 5], dtype=mx.int32)

        # Snapshot at token 4 (as captured at a prefill progress boundary).
        snap4 = snapshot_ssm_states([_qsa_cache(4), _linear_cache(4)], token_count=4)
        full_cache = [_qsa_cache(5), _linear_cache(5)]
        leaf_id = prefix_cache.add_kv_cache(tokens, full_cache, [snap4])

        # Query the full 5-token prompt again: restore at snapshot 4, leaving 1
        # token to prefill — exactly the live 2nd-request path that crashed.
        model = SimpleNamespace(layers=[None, None])
        restored, remaining, matched_leaf, _ = prefix_cache.get_kv_cache(model, tokens)

        assert matched_leaf == leaf_id
        assert int(remaining.shape[0]) == 1
        assert isinstance(restored[0], QSAKVCache), type(restored[0]).__name__
        qsa = restored[0]
        assert qsa.index_keys is not None
        assert qsa.index_position_ids is not None
        assert int(qsa.offset) == 4
        assert int(qsa.index_keys.shape[1]) == 4

        # The one leftover token's forward calls update_indexer on the restored
        # cache; this must work and advance both K/V and indexer state together.
        qsa.update_indexer(
            mx.ones((1, 1, 8), dtype=mx.float32),
            mx.array([[4]], dtype=mx.int32),
        )
        assert int(qsa.index_keys.shape[1]) == 5

    def test_qsa_cache_is_non_sliceable_and_snapshotted(self):
        qsa = _qsa_cache(3)
        linear = _linear_cache(3)
        assert is_non_trimmable_cache_entry(qsa) is True
        assert _sliceable_layer_mask([qsa, linear]) == [False, False]
        snap = snapshot_ssm_states([qsa, linear], token_count=3)
        assert isinstance(snap.states[0], QSAKVCache)
        assert isinstance(snap.states[1], ArraysCache)

    def test_make_kv_cache_does_not_replace_qsa_with_bare_cache(self):
        class FakeModel:
            layers = [None, None]

            def make_cache(self):
                return [_qsa_cache(0), _linear_cache(0)]

        capped = make_kv_cache(FakeModel(), max_kv_size=16)
        assert isinstance(capped[0], QSAKVCache)
        assert isinstance(capped[1], Qwen4LinearCache)

        quantized = make_kv_cache(FakeModel(), kv_cache_bits=8)
        assert isinstance(quantized[0], QSAKVCache)
        assert isinstance(quantized[1], Qwen4LinearCache)

    def test_arrays_cache_copy_preserves_batching_metadata(self):
        ac = Qwen4LinearCache(size=2)
        ac.cache = [mx.ones((2, 3, 4)), None]
        ac.lengths = mx.array([3, 1], dtype=mx.int32)
        ac.left_padding = mx.array([0, 2], dtype=mx.int32)
        copied = _copy_arrays_cache(ac)
        assert copied.lengths is not None
        assert copied.left_padding is not None
        assert copied.lengths.tolist() == [3, 1]
        assert copied.left_padding.tolist() == [0, 2]

    def test_trim_cache_handles_qsa_with_and_without_snapshot(self):
        snap2 = snapshot_ssm_states([_qsa_cache(2)], token_count=2)
        cache = [_qsa_cache(4)]
        trim_cache(cache, 2, snap2)
        assert isinstance(cache[0], QSAKVCache)
        assert int(cache[0].offset) == 2
        assert int(cache[0].index_keys.shape[1]) == 2

        cache = [_qsa_cache(4)]
        trim_cache(cache, 1, None)
        assert isinstance(cache[0], QSAKVCache)
        assert int(cache[0].offset) == 3
        assert int(cache[0].index_keys.shape[1]) == 3

    def test_copy_aux_cache_handles_quantized_and_batch_variants(self):
        # Quantized QSA variant (batch/quantization paths).
        q = _qsa_cache(4, head_dim=32, kv_dim=32)
        qq = q.to_quantized(group_size=32, bits=8)
        copied = _copy_aux_kv_cache(qq)
        assert isinstance(copied, QSAQuantizedKVCache)
        assert int(copied.offset) == 4
        assert copied.index_keys is not None
        assert int(copied.index_keys.shape[1]) == 4
        assert copied.group_size == 32 and copied.bits == 8

        # BatchQSAKVCache (mlx-lm BatchGenerator merged form).
        batch = QSAKVCache.merge([_qsa_cache(4), _qsa_cache(6)])
        copied_batch = _copy_aux_kv_cache(batch)
        assert isinstance(copied_batch, BatchQSAKVCache)
        assert copied_batch.offset.tolist() == [4, 6]
        for row, source in zip(copied_batch.rows, batch.rows, strict=True):
            assert row is not source
            assert row.index_keys.shape == (1, row.offset, 8)


class TestQwen4SnapshotsShareMemory:
    """Before, every stored snapshot of a conversation held its own full copy of the K/V
    buffers (13.6 GB for one 269K-token chat), and each turn made a new one."""

    def _turn(self, prefix_cache: KVPrefixCache, tokens: list[int]):
        """One request as submit() runs it: restore, prefill in chunks with a snapshot at
        each boundary, store, then decode. Returns the restored length and its cache."""
        prompt = mx.array(tokens, dtype=mx.int32)
        model = SimpleNamespace(
            layers=[None, None], make_cache=lambda: [_qsa_cache(0), _linear_cache(0)]
        )
        cache, remaining, leaf_id, _ = prefix_cache.get_kv_cache(model, prompt)
        restored = len(tokens) - int(remaining.shape[0])
        assert int(cache[0].offset) == restored
        snapshots = []
        while cache[0].offset < len(tokens):
            _add_rows(cache[0], min(40, len(tokens) - cache[0].offset))
            cache[1].cache = [mx.zeros((1, 3, 3)), mx.zeros((1, 4, 3))]
            snapshots.append(snapshot_ssm_states(cache, cache[0].offset))
        if leaf_id is None:
            prefix_cache.add_kv_cache(prompt, cache, snapshots)
        else:
            prefix_cache.update_kv_cache(leaf_id, prompt, cache, snapshots, restored)
        for _ in range(5):
            _add_rows(cache[0], 1)
        return restored, cache

    def _new_chat(self, prefix_cache: KVPrefixCache, tokens: int, seed: int) -> int:
        """Store a chat that has nothing in common with the others."""
        start = 10_000 * (seed + 1)
        _, cache = self._turn(prefix_cache, list(range(start, start + tokens)))
        del cache
        return max(prefix_cache._leaves)

    def test_a_long_chat_outlives_many_short_ones(self):
        """It was the least recently used one after eight new chats of side agents, and to
        read 343K tokens again takes 6 minutes."""
        prefix_cache = KVPrefixCache(None, max_sessions=4)
        long = self._new_chat(prefix_cache, 1000, seed=0)
        lives = 0
        for seed in range(1, 60):
            self._new_chat(prefix_cache, 100, seed)
            lives += long in prefix_cache._leaves
        assert len(prefix_cache._leaves) == 4
        assert 20 < lives < 50  # but not forever

    def test_an_old_version_of_a_chat_goes_before_other_chats(self):
        """What it has, the new version has too."""
        prefix_cache = KVPrefixCache(None, max_sessions=3)
        chat = list(range(2000))
        self._turn(prefix_cache, chat)
        old = max(prefix_cache._leaves)
        other = self._new_chat(prefix_cache, 300, seed=1)
        edited = mx.array(chat[:1900] + list(range(5000, 5400)), dtype=mx.int32)
        model = SimpleNamespace(layers=[None] * 2, make_cache=lambda: None)
        cache, rest, donor, _ = prefix_cache.get_kv_cache(model, edited)
        assert donor == old and int(rest.shape[0]) == len(edited) - 1880
        _add_rows(cache[0], len(edited) - 1880)
        snapshot = snapshot_ssm_states(cache, len(edited))
        new = prefix_cache.add_kv_cache(
            edited, cache, [snapshot], started_from=old, restore_pos=1880
        )
        prefix_cache.release_active_leaf()
        fourth = self._new_chat(prefix_cache, 100, seed=2)
        assert set(prefix_cache._leaves) == {other, new, fourth}
        assert self._histories(prefix_cache) and prefix_cache._most_valuable() == new

    def _histories(self, prefix_cache: KVPrefixCache) -> set[int]:
        stored: list[Any] = []
        for leaf in prefix_cache._leaves.values():
            stored += leaf.leaf_layer_caches
            for snapshot in leaf.leaf_snapshots or []:
                stored += snapshot.states
        return {id(c.history) for c in stored if isinstance(c, QSAKVCache)}

    def test_all_turns_of_a_chat_use_one_buffer(self):
        prefix_cache = KVPrefixCache(None)
        chat = list(range(100, 200))
        restored, cache = self._turn(prefix_cache, chat)
        assert restored == 0
        first = cache[0].history
        for turn in range(6):
            del cache  # the request is finished
            old = len(chat)
            chat = chat + list(range(1000 * turn, 1000 * turn + 90))
            restored, cache = self._turn(prefix_cache, chat)
            assert restored == old
            assert cache[0].history is first
        assert self._histories(prefix_cache) == {id(first)}

        # The byte count has the one buffer once, not once per snapshot.
        buffers = sum(int(a.nbytes) for a in first.arrays())
        assert buffers <= prefix_cache._total_bytes() < 1.2 * buffers
        leaf = next(iter(prefix_cache._leaves.values()))
        assert len(leaf.leaf_snapshots) == _SHARED_LEAF_SNAPSHOT_RETENTION
        # and besides it only the small states of the linear layer, one per snapshot
        linear = [s for snap in leaf.leaf_snapshots for s in snap.states[1].cache]
        seen: set[int] = set()
        total = sum(_snapshot_nbytes(s, seen) for s in leaf.leaf_snapshots)
        assert total == buffers + sum(int(a.nbytes) for a in linear)

    def test_an_edited_chat_leaves_one_buffer_too(self):
        prefix_cache = KVPrefixCache(None)
        chat = list(range(100, 300))
        _, cache = self._turn(prefix_cache, chat)
        del cache
        edited = chat[:130] + list(range(5000, 5090))
        restored, cache = self._turn(prefix_cache, edited)
        assert restored == 120  # the last snapshot before the edit
        assert self._histories(prefix_cache) == {id(cache[0].history)}
        # and the stored prompt is the edited one
        keys = cache[0].keys_and_values()[0]
        assert keys[0, 0, 119, 0].item() == 81 and keys[0, 0, 120, 0].item() == 121

    def test_a_side_request_does_not_change_the_running_one(self):
        prefix_cache = KVPrefixCache(None)
        chat = list(range(100, 200))
        _, live = self._turn(prefix_cache, chat)
        before = mx.array(live[0].keys_and_values()[0])
        _, side = self._turn(prefix_cache, chat + [1, 2, 3])
        assert side[0].history is not live[0].history
        _add_rows(live[0], 1)
        assert mx.array_equal(live[0].keys_and_values()[0][:, :, :-1], before)


class _FakeChatTokenizer:
    chat_template = None

    def __init__(self) -> None:
        self.kwargs: dict[str, Any] | None = None

    def apply_chat_template(self, messages, **kwargs):
        self.kwargs = kwargs
        return "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"


def _task_params(**overrides: Any) -> TextGenerationTaskParams:
    defaults: dict[str, Any] = {
        "model": QWEN4_MODEL,
        "input": [],
        "enable_thinking": None,
        "reasoning_effort": None,
    }
    defaults.update(overrides)
    return TextGenerationTaskParams(**defaults)


def _rendered_kwargs(**overrides: Any) -> dict[str, Any]:
    tokenizer = _FakeChatTokenizer()
    render_chat_template(
        tokenizer,  # type: ignore[arg-type]
        [{"role": "user", "content": "Hi"}],
        _task_params(**overrides),
    )
    assert tokenizer.kwargs is not None
    return tokenizer.kwargs


class TestQwen4ThinkingMapping:
    @pytest.mark.parametrize(
        "overrides",
        [
            {"enable_thinking": False},
            {"reasoning_effort": "none"},
            {"reasoning_effort": "minimal"},
            {"enable_thinking": True, "reasoning_effort": "none"},
        ],
    )
    def test_non_thinking_maps_to_off(self, overrides):
        kwargs = _rendered_kwargs(**overrides)
        assert kwargs["enable_thinking"] is False
        assert kwargs["reasoning_effort"] == "off"
        assert "thinking" not in kwargs

    def test_enable_thinking_true_defaults_to_high(self):
        kwargs = _rendered_kwargs(enable_thinking=True)
        assert kwargs["enable_thinking"] is True
        assert kwargs["reasoning_effort"] == "high"

    @pytest.mark.parametrize(
        ("effort", "mapped"),
        [
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
            ("xhigh", "xhigh"),
        ],
    )
    def test_effort_mapping(self, effort, mapped):
        kwargs = _rendered_kwargs(reasoning_effort=effort)
        assert kwargs["reasoning_effort"] == mapped
        assert "enable_thinking" not in kwargs
        assert "thinking" not in kwargs

    def test_enable_thinking_true_with_effort_mapping(self):
        # The API adapter runs resolve_reasoning_params() first, which sets
        # enable_thinking=True for any non-"none" effort. Ensure the pair is
        # accepted (enable_thinking=True + reasoning_effort="high", not
        # "medium").
        kwargs = _rendered_kwargs(enable_thinking=True, reasoning_effort="medium")
        assert kwargs["enable_thinking"] is True
        assert kwargs["reasoning_effort"] == "high"
        assert "thinking" not in kwargs

    def test_default_render_passes_valid_qwen4_effort(self):
        kwargs = _rendered_kwargs()
        assert kwargs["reasoning_effort"] == "high"
        assert "thinking" not in kwargs
