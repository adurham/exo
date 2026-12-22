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
    KVPrefixCache,
    _copy_arrays_cache,
    _copy_aux_kv_cache,
    _sliceable_layer_mask,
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
        cache.keys = mx.zeros((1, 2, offset, kv_dim), dtype=mx.float32)
        cache.values = mx.zeros((1, 2, offset, kv_dim), dtype=mx.float32)
        cache.offset = offset
        cache.update_indexer(
            mx.zeros((1, offset, head_dim), dtype=mx.float32),
            mx.arange(offset, dtype=mx.int32)[None],
        )
    return cache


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
        snap4 = snapshot_ssm_states(
            [_qsa_cache(4), _linear_cache(4)], token_count=4
        )
        full_cache = [_qsa_cache(5), _linear_cache(5)]
        leaf_id = prefix_cache.add_kv_cache(tokens, full_cache, [snap4])

        # Query the full 5-token prompt again: restore at snapshot 4, leaving 1
        # token to prefill — exactly the live 2nd-request path that crashed.
        model = SimpleNamespace(layers=[None, None])
        restored, remaining, matched_leaf, _ = prefix_cache.get_kv_cache(
            model, tokens
        )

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
        batch = BatchQSAKVCache([0, 0])
        batch.state = (
            (
                mx.zeros((2, 1, 4, 32), dtype=mx.float32),
                mx.zeros((2, 1, 4, 32), dtype=mx.float32),
                mx.array([4, 4], dtype=mx.int32),
                mx.array([0, 0], dtype=mx.int32),
                4,
            ),
            mx.zeros((2, 4, 8), dtype=mx.float32),
            mx.zeros((2, 4), dtype=mx.int32),
            None,
            None,
        )
        copied_batch = _copy_aux_kv_cache(batch)
        assert isinstance(copied_batch, BatchQSAKVCache)
        assert int(copied_batch.index_offset) == 4
        assert copied_batch.index_keys is not None
        assert copied_batch.index_keys.shape == (2, 4, 8)
        assert copied_batch.kv_cache.offset.tolist() == [4, 4]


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
