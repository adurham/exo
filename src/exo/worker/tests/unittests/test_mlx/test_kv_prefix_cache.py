# type: ignore
import random
import time
from typing import cast
from unittest.mock import patch

import mlx.core as mx
import pytest
from mlx_lm.models.cache import CacheList, KVCache, PoolingCache, RotatingKVCache
from mlx_lm.sample_utils import make_sampler

from exo.shared.types.common import ModelId
from exo.shared.types.text_generation import InputMessage, TextGenerationTaskParams
from exo.worker.engines.mlx.cache import (
    CacheSnapshot,
    KVPrefixCache,
    _copy_pooling_cache,
    _find_nearest_snapshot,
    _select_spaced_snapshots,
    _thin_snapshots,
    cache_length,
    encode_prompt,
    get_prefix_length,
    has_non_kv_caches,
    is_non_trimmable_cache_entry,
    make_kv_cache,
    snapshot_ssm_states,
)
from exo.worker.engines.mlx.generator.generate import mlx_generate, prefill
from exo.worker.engines.mlx.types import Model
from exo.worker.engines.mlx.utils_mlx import apply_chat_template
from exo.worker.tests.unittests.test_mlx.conftest import (
    DEFAULT_GPT_OSS_CONFIG,
    DEFAULT_GPT_OSS_MODEL_ID,
)


def _check_model_exists() -> bool:
    return DEFAULT_GPT_OSS_CONFIG.model_path.exists()


class TestGetPrefixLength:
    def test_identical_arrays(self):
        a = mx.array([1, 2, 3, 4, 5])
        b = mx.array([1, 2, 3, 4, 5])
        assert get_prefix_length(a, b) == 5

    def test_no_common_prefix(self):
        a = mx.array([1, 2, 3])
        b = mx.array([4, 5, 6])
        assert get_prefix_length(a, b) == 0

    def test_partial_prefix(self):
        a = mx.array([1, 2, 3, 4, 5])
        b = mx.array([1, 2, 3, 7, 8])
        assert get_prefix_length(a, b) == 3

    def test_prompt_longer_than_cached(self):
        a = mx.array([1, 2, 3, 4, 5])
        b = mx.array([1, 2, 3])
        assert get_prefix_length(a, b) == 3

    def test_cached_longer_than_prompt(self):
        a = mx.array([1, 2, 3])
        b = mx.array([1, 2, 3, 4, 5])
        assert get_prefix_length(a, b) == 3

    def test_single_token_match(self):
        a = mx.array([1, 2, 3])
        b = mx.array([1, 5, 6])
        assert get_prefix_length(a, b) == 1

    def test_empty_prompt(self):
        a = mx.array([]).astype(mx.int32)
        b = mx.array([1, 2, 3])
        assert get_prefix_length(a, b) == 0

    def test_empty_cached(self):
        a = mx.array([1, 2, 3])
        b = mx.array([]).astype(mx.int32)
        assert get_prefix_length(a, b) == 0

    def test_both_empty(self):
        a = mx.array([]).astype(mx.int32)
        b = mx.array([]).astype(mx.int32)
        assert get_prefix_length(a, b) == 0


class TestKVPrefix:
    @pytest.fixture
    def mock_tokenizer(self):
        """Create a minimal mock tokenizer for tests that don't need real tokenization."""
        from unittest.mock import MagicMock

        tokenizer = MagicMock()
        tokenizer.encode.return_value = [1, 2, 3]
        return tokenizer

    def test_starts_empty(self, mock_tokenizer):
        cache = KVPrefixCache(None)
        assert len(cache.prompts) == 0
        assert len(cache.caches) == 0

    def test_clear_empties_cache(self, mock_tokenizer):
        cache = KVPrefixCache(None)
        cache.add_kv_cache(mx.array([1, 2, 3]), [KVCache()])
        assert len(cache.prompts) == 1
        cache.clear()
        assert len(cache.prompts) == 0
        assert len(cache.caches) == 0

    def test_clear_on_empty_cache(self, mock_tokenizer):
        cache = KVPrefixCache(None)
        cache.clear()
        assert len(cache.prompts) == 0


def _fake_kv_cache(num_layers: int, num_tokens: int) -> list[KVCache]:
    """Build a KV cache of `num_layers` KVCache entries each holding a small
    but valid K/V tensor covering `num_tokens` tokens along the sequence axis.
    Shape [B=1, H=2, S=num_tokens, D=4].
    """
    caches: list[KVCache] = []
    for layer_idx in range(num_layers):
        c = KVCache()
        k = mx.arange(num_tokens, dtype=mx.float32)
        k = mx.broadcast_to(k.reshape(1, 1, num_tokens, 1), (1, 2, num_tokens, 4))
        # Layer-dependent offset so different layers aren't identical.
        k = k + float(layer_idx)
        v = k + 0.5
        c.keys = mx.array(k)
        c.values = mx.array(v)
        c.offset = num_tokens
        caches.append(c)
    return caches


class TestRadixTrieStorage:
    """Verify that storage is actually deduplicated across sessions sharing a prefix."""

    def test_two_sessions_share_prefix_node(self):
        cache = KVPrefixCache(None)
        # Two prompts sharing [1,2,3,4,5] then diverging.
        shared = [1, 2, 3, 4, 5]
        tokens_a = mx.array(shared + [10, 11], dtype=mx.int32)
        tokens_b = mx.array(shared + [20, 21], dtype=mx.int32)

        id_a = cache.add_kv_cache(tokens_a, _fake_kv_cache(num_layers=2, num_tokens=7))
        id_b = cache.add_kv_cache(tokens_b, _fake_kv_cache(num_layers=2, num_tokens=7))

        # Both leaves reachable under the shared node at depth 5.
        root = cache._root  # pyright: ignore[reportPrivateUsage]
        first = root.children.get(1)
        assert first is not None
        # The first child's edge should cover exactly the shared prefix, then
        # split into two children (10 and 20).
        assert first.depth == 5
        assert first.edge_length == 5
        assert set(first.children.keys()) == {10, 20}
        # Ref count == 2 leaves under the shared node.
        assert first.ref_count == 2
        assert id_a != id_b

    def test_prefix_hit_reuses_stored_kv(self):
        cache = KVPrefixCache(None)
        shared = [1, 2, 3, 4, 5]
        tokens_a = mx.array(shared + [10, 11], dtype=mx.int32)
        cache.add_kv_cache(tokens_a, _fake_kv_cache(num_layers=2, num_tokens=7))

        # Query with a longer prompt sharing the prefix.
        tokens_b = mx.array(shared + [20, 21, 22], dtype=mx.int32)
        # Model mock: _materialize_full_leaf_cache doesn't need the model, and
        # get_kv_cache constructs a fresh cache for remaining tokens via
        # make_kv_cache(model). Provide a stub with .layers that routes to
        # make_kv_cache's fallback branch.
        #
        # In practice, miss case is what matters here: verify the hit branch
        # returns the expected match depth and leaf id.
        from unittest.mock import MagicMock

        model = MagicMock()
        model.layers = [None, None]

        result_cache, remaining, matched_id, is_exact = cache.get_kv_cache(
            model, tokens_b
        )
        assert matched_id == 0
        assert int(remaining.shape[0]) == 3  # [20, 21, 22]
        assert is_exact is False
        # Materialized cache should have 5 tokens along the sequence axis.
        assert result_cache[0].offset == 5

    def test_eviction_of_one_leaf_frees_only_unique_branch(self):
        cache = KVPrefixCache(None, max_sessions=2)
        shared = [1, 2, 3, 4, 5]
        tokens_a = mx.array(shared + [10, 11], dtype=mx.int32)
        tokens_b = mx.array(shared + [20, 21], dtype=mx.int32)
        tokens_c = mx.array(shared + [30, 31], dtype=mx.int32)

        id_a = cache.add_kv_cache(tokens_a, _fake_kv_cache(num_layers=2, num_tokens=7))
        id_b = cache.add_kv_cache(tokens_b, _fake_kv_cache(num_layers=2, num_tokens=7))
        # Adding C forces eviction of A (the LRU non-pinned).
        id_c = cache.add_kv_cache(tokens_c, _fake_kv_cache(num_layers=2, num_tokens=7))

        assert id_a not in cache.prompts
        assert id_b in cache.prompts
        assert id_c in cache.prompts

        # Shared prefix node must still exist (referenced by B and C).
        root = cache._root  # pyright: ignore[reportPrivateUsage]
        first = root.children.get(1)
        assert first is not None
        assert first.ref_count == 2
        # A's unique branch (first token 10) is gone; B and C's branches remain.
        assert set(first.children.keys()) == {20, 30}

    def test_low_priority_leaf_evicted_before_interactive(self):
        """A background (low_priority) leaf is dropped before an interactive
        one, even when the interactive leaf is older (LRU would pick it).

        Mirrors the production scenario: a long-lived conversation (interactive)
        plus a one-shot background aux call (e.g. compression, tagged via a
        non-default service_tier) sharing a capped DSv4 instance. Plain LRU
        would evict the older interactive session; priority-aware eviction must
        drop the background leaf instead.
        """
        cache = KVPrefixCache(None, max_sessions=2)
        # Interactive session added FIRST → it is the LRU by last_used.
        interactive = mx.array([1, 2, 3, 4, 5, 10, 11], dtype=mx.int32)
        background = mx.array([90, 91, 92, 93, 94, 95, 96], dtype=mx.int32)
        third = mx.array([50, 51, 52, 53, 54, 55, 56], dtype=mx.int32)

        id_interactive = cache.add_kv_cache(
            interactive,
            _fake_kv_cache(num_layers=2, num_tokens=7),
            low_priority=False,
        )
        id_background = cache.add_kv_cache(
            background,
            _fake_kv_cache(num_layers=2, num_tokens=7),
            low_priority=True,
        )
        # Adding a third leaf forces ONE eviction (cap=2). LRU alone would pick
        # the interactive leaf (oldest); priority must pick the background leaf.
        cache.add_kv_cache(
            third,
            _fake_kv_cache(num_layers=2, num_tokens=7),
            low_priority=False,
        )

        assert id_interactive in cache.prompts, (
            "interactive session was wrongly evicted before the background leaf"
        )
        assert id_background not in cache.prompts, (
            "background (low_priority) leaf should have been evicted first"
        )

    def test_interactive_leaf_evicted_when_no_low_priority_remains(self):
        """When no low_priority leaf exists, eviction falls back to plain LRU
        over interactive leaves (no starvation / no-op)."""
        cache = KVPrefixCache(None, max_sessions=2)
        a = mx.array([1, 2, 3, 4, 5, 10, 11], dtype=mx.int32)
        b = mx.array([1, 2, 3, 4, 5, 20, 21], dtype=mx.int32)
        c = mx.array([1, 2, 3, 4, 5, 30, 31], dtype=mx.int32)

        id_a = cache.add_kv_cache(a, _fake_kv_cache(num_layers=2, num_tokens=7))
        cache.add_kv_cache(b, _fake_kv_cache(num_layers=2, num_tokens=7))
        cache.add_kv_cache(c, _fake_kv_cache(num_layers=2, num_tokens=7))

        # No low_priority leaves → LRU (oldest = A) is evicted.
        assert id_a not in cache.prompts

    def test_update_kv_cache_refreshes_priority(self):
        """A leaf's priority class follows the latest request: a leaf created
        interactive that is later updated as low_priority becomes evict-first
        (and vice-versa)."""
        cache = KVPrefixCache(None, max_sessions=2)
        conv = mx.array([1, 2, 3, 4, 5, 10, 11], dtype=mx.int32)
        leaf_id = cache.add_kv_cache(
            conv, _fake_kv_cache(num_layers=2, num_tokens=7), low_priority=False
        )
        assert cache._leaves[leaf_id].low_priority is False  # pyright: ignore[reportPrivateUsage]

        # Continue the same conversation but tagged low_priority this turn.
        conv2 = mx.array([1, 2, 3, 4, 5, 10, 11, 12, 13], dtype=mx.int32)
        cache.update_kv_cache(
            leaf_id,
            conv2,
            _fake_kv_cache(num_layers=2, num_tokens=9),
            snapshots=None,
            restore_pos=7,
            low_priority=True,
        )
        assert cache._leaves[leaf_id].low_priority is True  # pyright: ignore[reportPrivateUsage]

    def test_high_priority_leaf_survives_when_normal_competes(self):
        """A protected (high_priority) interactive leaf is NOT evicted to make
        room for an untagged normal leaf, even when the high-priority leaf is the
        LRU. This is the cross-turn protection for the user's hot 100K+ session
        against an untagged co-equal session — the gap that plain low_priority
        tagging (which only the cooperating background caller sets) didn't cover.
        """
        cache = KVPrefixCache(None, max_sessions=2)
        # Protected session added FIRST → it is the LRU by last_used.
        protected = mx.array([1, 2, 3, 4, 5, 10, 11], dtype=mx.int32)
        untagged = mx.array([90, 91, 92, 93, 94, 95, 96], dtype=mx.int32)
        third = mx.array([50, 51, 52, 53, 54, 55, 56], dtype=mx.int32)

        id_protected = cache.add_kv_cache(
            protected,
            _fake_kv_cache(num_layers=2, num_tokens=7),
            high_priority=True,
        )
        cache.add_kv_cache(
            untagged,
            _fake_kv_cache(num_layers=2, num_tokens=7),
        )
        # cap=2; adding a third forces ONE eviction. LRU alone would pick the
        # protected leaf (oldest); priority must pick the untagged normal leaf.
        cache.add_kv_cache(
            third,
            _fake_kv_cache(num_layers=2, num_tokens=7),
        )

        assert id_protected in cache.prompts, (
            "high_priority interactive leaf was wrongly evicted before a normal leaf"
        )

    def test_eviction_order_low_then_normal_then_high(self):
        """Full three-class ordering: low_priority evicts first, then normal,
        then high_priority — each only when the cheaper classes are exhausted."""
        cache = KVPrefixCache(None, max_sessions=3)
        low = mx.array([10, 11, 12, 13, 14, 15, 16], dtype=mx.int32)
        normal = mx.array([20, 21, 22, 23, 24, 25, 26], dtype=mx.int32)
        high = mx.array([30, 31, 32, 33, 34, 35, 36], dtype=mx.int32)
        # Insert high FIRST (oldest), then normal, then low (newest) so that
        # plain LRU would evict high → normal → low, the exact REVERSE of the
        # priority order we require.
        id_high = cache.add_kv_cache(
            high, _fake_kv_cache(num_layers=2, num_tokens=7), high_priority=True
        )
        id_normal = cache.add_kv_cache(
            normal, _fake_kv_cache(num_layers=2, num_tokens=7)
        )
        id_low = cache.add_kv_cache(
            low, _fake_kv_cache(num_layers=2, num_tokens=7), low_priority=True
        )

        # 4th leaf → evict the low_priority leaf first.
        cache.add_kv_cache(
            mx.array([40, 41, 42, 43, 44, 45, 46], dtype=mx.int32),
            _fake_kv_cache(num_layers=2, num_tokens=7),
        )
        assert id_low not in cache.prompts, "low_priority should evict first"
        assert id_normal in cache.prompts and id_high in cache.prompts

        # 5th leaf → no low_priority left → evict the normal leaf next.
        cache.add_kv_cache(
            mx.array([50, 51, 52, 53, 54, 55, 56], dtype=mx.int32),
            _fake_kv_cache(num_layers=2, num_tokens=7),
        )
        assert id_normal not in cache.prompts, (
            "normal should evict before high_priority"
        )
        assert id_high in cache.prompts, "high_priority must survive longest"

    def test_high_priority_evicted_when_only_class_remaining(self):
        """No starvation: a high_priority leaf CAN be evicted when it is the only
        reclaimable (non-active) leaf left — protection is relative, not absolute.
        """
        cache = KVPrefixCache(None, max_sessions=1)
        a = mx.array([1, 2, 3, 4, 5, 10, 11], dtype=mx.int32)
        b = mx.array([1, 2, 3, 4, 5, 20, 21], dtype=mx.int32)
        id_a = cache.add_kv_cache(
            a, _fake_kv_cache(num_layers=2, num_tokens=7), high_priority=True
        )
        # Only one slot; a second leaf forces the high_priority leaf out since it
        # is the sole non-active candidate (no cheaper class exists).
        cache.add_kv_cache(b, _fake_kv_cache(num_layers=2, num_tokens=7))
        assert id_a not in cache.prompts

    def test_update_kv_cache_refreshes_high_priority(self):
        """high_priority follows the latest request, surviving the in-place
        extend AND the rebuild path (via _rebuild_leaf_in_place preservation)."""
        cache = KVPrefixCache(None, max_sessions=2)
        conv = mx.array([1, 2, 3, 4, 5, 10, 11], dtype=mx.int32)
        leaf_id = cache.add_kv_cache(
            conv, _fake_kv_cache(num_layers=2, num_tokens=7), high_priority=False
        )
        assert cache._leaves[leaf_id].high_priority is False  # pyright: ignore[reportPrivateUsage]
        # Continue the same conversation, now tagged high_priority.
        conv2 = mx.array([1, 2, 3, 4, 5, 10, 11, 12, 13], dtype=mx.int32)
        cache.update_kv_cache(
            leaf_id,
            conv2,
            _fake_kv_cache(num_layers=2, num_tokens=9),
            snapshots=None,
            restore_pos=7,
            high_priority=True,
        )
        assert cache._leaves[leaf_id].high_priority is True  # pyright: ignore[reportPrivateUsage]

    def test_pin_prevents_eviction(self):
        cache = KVPrefixCache(None, max_sessions=1)
        tokens_a = mx.array([1, 2, 3, 4, 5], dtype=mx.int32)
        tokens_b = mx.array([6, 7, 8, 9, 10], dtype=mx.int32)
        id_a = cache.add_kv_cache(tokens_a, _fake_kv_cache(num_layers=2, num_tokens=5))
        cache.pin(id_a)
        cache.add_kv_cache(tokens_b, _fake_kv_cache(num_layers=2, num_tokens=5))
        # Pinned A survives; the cap is "soft" under pinning.
        assert id_a in cache.prompts

    def test_active_leaf_survives_memory_pressure_eviction(self, monkeypatch):
        """The in-flight session (marked active by get_kv_cache) must NOT be
        evicted under memory pressure — evicting it guarantees a full re-prefill
        of the exact context being served next turn (the re-prefill loop).

        Repro of the production bug: one large session, memory pegged above the
        eviction threshold. Before the fix, _evict_lru_once picked the only leaf
        (the active one) and dropped it. After the fix, the active leaf is
        excluded and eviction is a clean no-op.
        """
        import exo.worker.engines.mlx.cache as cache_mod

        cache = KVPrefixCache(None)
        # The "big continuing session".
        tokens = mx.array(list(range(1, 51)), dtype=mx.int32)
        leaf_id = cache.add_kv_cache(
            tokens, _fake_kv_cache(num_layers=2, num_tokens=50)
        )
        # Simulate the next turn's lookup hitting this leaf → marks it active.
        cache._active_leaf_id = leaf_id  # pyright: ignore[reportPrivateUsage]

        # Peg memory above threshold so the pressure loop wants to evict.
        monkeypatch.setattr(cache_mod, "get_memory_used_percentage", lambda: 0.99)
        # Also stub mx.clear_cache (no-op) so the test doesn't depend on real
        # Metal buffer reclamation changing the patched pressure value.
        monkeypatch.setattr(cache_mod.mx, "clear_cache", lambda: None)

        cache._evict_if_needed(reserve_slot=False)  # pyright: ignore[reportPrivateUsage]

        # Active leaf must still be present — never self-evicted.
        assert leaf_id in cache.prompts, "active session was wrongly evicted"

    def test_active_leaf_excluded_but_idle_leaf_evicted(self, monkeypatch):
        """Under pressure with multiple sessions, eviction drops the idle LRU
        leaf and spares the active one (graceful order: idle-first, never the
        in-flight session)."""
        import exo.worker.engines.mlx.cache as cache_mod

        cache = KVPrefixCache(None)
        idle = cache.add_kv_cache(
            mx.array([1, 2, 3, 4, 5], dtype=mx.int32),
            _fake_kv_cache(num_layers=2, num_tokens=5),
        )
        active = cache.add_kv_cache(
            mx.array([6, 7, 8, 9, 10], dtype=mx.int32),
            _fake_kv_cache(num_layers=2, num_tokens=5),
        )
        # Make the IDLE leaf the LRU, and mark the other active.
        cache._leaves[idle].last_used = 0  # pyright: ignore[reportPrivateUsage]
        cache._leaves[active].last_used = 100  # pyright: ignore[reportPrivateUsage]
        cache._active_leaf_id = active  # pyright: ignore[reportPrivateUsage]

        # Pressure stays high so the loop evicts until only the protected
        # active leaf remains, then stops (can't evict the active one).
        #
        # Pin the threshold BELOW the patched pressure as well as patching the
        # percentage: the conftest's host_pressure_is_inert fixture pins the
        # threshold to 2.0 so that setup can never evict (which is what made
        # this test host-dependent), so this test must re-pin it to arm the
        # loop for its own explicit call. Without both, the comparison
        # `0.99 > threshold` is False and nothing evicts.
        monkeypatch.setattr(cache_mod, "_MEMORY_THRESHOLD", 0.5)
        monkeypatch.setattr(cache_mod, "get_memory_used_percentage", lambda: 0.99)
        monkeypatch.setattr(cache_mod.mx, "clear_cache", lambda: None)

        cache._evict_if_needed(reserve_slot=False)  # pyright: ignore[reportPrivateUsage]

        assert idle not in cache.prompts, "idle LRU leaf should be evicted"
        assert active in cache.prompts, "active leaf must survive"

    def test_get_kv_cache_hit_marks_active_leaf(self):
        """A get_kv_cache hit sets _active_leaf_id to the matched leaf so the
        subsequent same-turn add/update can't evict it; a fresh lookup clears
        the stale marker first."""
        cache = KVPrefixCache(None)
        tokens = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
        leaf_id = cache.add_kv_cache(tokens, _fake_kv_cache(num_layers=2, num_tokens=6))
        # add does not mark active.
        assert cache._active_leaf_id is None  # pyright: ignore[reportPrivateUsage]
        # A continuing-turn lookup that shares the prefix marks it active.
        # An exact hit materializes from the trie and never touches `model`,
        # so passing None is safe here.
        _cache, _remaining, matched, _exact = cache.get_kv_cache(
            None,  # pyright: ignore[reportArgumentType]
            tokens,
        )
        assert matched == leaf_id
        assert cache._active_leaf_id == leaf_id  # pyright: ignore[reportPrivateUsage]

    def test_update_extends_existing_leaf(self):
        cache = KVPrefixCache(None)
        tokens_short = mx.array([1, 2, 3], dtype=mx.int32)
        id_s = cache.add_kv_cache(
            tokens_short, _fake_kv_cache(num_layers=2, num_tokens=3)
        )
        tokens_long = mx.array([1, 2, 3, 4, 5], dtype=mx.int32)
        cache.update_kv_cache(
            leaf_id=id_s,
            prompt_tokens=tokens_long,
            cache=_fake_kv_cache(num_layers=2, num_tokens=5),
            snapshots=None,
            restore_pos=3,
        )
        assert list(cache.prompts.keys()) == [id_s]
        stored = cache.prompts[id_s]
        assert int(stored.shape[0]) == 5

    def test_update_fast_path_extends_without_touching_prefix(self):
        """Conversation-extending update should attach a suffix edge rather than
        rebuild the trie. The shared-prefix node keeps its identity (same Python
        object) so we know no re-slicing happened.
        """
        cache = KVPrefixCache(None)
        tokens_turn_1 = mx.array([1, 2, 3, 4, 5], dtype=mx.int32)
        id_c = cache.add_kv_cache(
            tokens_turn_1, _fake_kv_cache(num_layers=2, num_tokens=5)
        )
        root = cache._root  # pyright: ignore[reportPrivateUsage]
        original_first_edge = root.children[1]  # node covering [1..5]

        tokens_turn_2 = mx.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=mx.int32)
        cache.update_kv_cache(
            leaf_id=id_c,
            prompt_tokens=tokens_turn_2,
            cache=_fake_kv_cache(num_layers=2, num_tokens=8),
            snapshots=None,
            restore_pos=5,
        )

        # Same shared-prefix node, now with a child edge covering [6,7,8].
        first_edge_after = root.children[1]
        assert first_edge_after is original_first_edge, (
            "extend-in-place must not rebuild the shared prefix node"
        )
        assert set(first_edge_after.children.keys()) == {6}
        suffix_edge = first_edge_after.children[6]
        assert suffix_edge.edge_length == 3  # [6, 7, 8]
        assert int(cache.prompts[id_c].shape[0]) == 8

    def test_update_rebuilds_when_prefix_diverges(self):
        """If the new prompt doesn't start with the old leaf's tokens, the
        leaf's trie anchor must be re-rooted. Cache stays functional.
        """
        cache = KVPrefixCache(None)
        tokens_a = mx.array([1, 2, 3, 4, 5], dtype=mx.int32)
        id_c = cache.add_kv_cache(tokens_a, _fake_kv_cache(num_layers=2, num_tokens=5))
        tokens_b = mx.array([9, 9, 9, 1, 2, 3], dtype=mx.int32)
        cache.update_kv_cache(
            leaf_id=id_c,
            prompt_tokens=tokens_b,
            cache=_fake_kv_cache(num_layers=2, num_tokens=6),
            snapshots=None,
            restore_pos=0,
        )
        assert list(cache.prompts.keys()) == [id_c]
        assert int(cache.prompts[id_c].shape[0]) == 6

    def test_media_region_mismatch_truncates_match(self):
        from exo.worker.engines.mlx.vision import MediaRegion

        cache = KVPrefixCache(None)
        tokens = mx.array([1, 2, 3, 4, 5, 6, 7], dtype=mx.int32)
        regions_a = [MediaRegion(content_hash="img-A", start_pos=2, end_pos=5)]
        cache.add_kv_cache(
            tokens, _fake_kv_cache(num_layers=1, num_tokens=7), media_regions=regions_a
        )

        from unittest.mock import MagicMock

        model = MagicMock()
        model.layers = [None]

        # Query with the same tokens but a different image hash at pos 2.
        regions_b = [MediaRegion(content_hash="img-B", start_pos=2, end_pos=5)]
        _, remaining, matched_index, is_exact = cache.get_kv_cache(
            model, tokens, media_regions=regions_b
        )

        # `_longest_prefix_match` still truncates the match to pos 2 (the start
        # of the mismatching region) -- that logic is unchanged and is what
        # stops the stale img-A KV from being reused for img-B.
        #
        # Phase 4d (2026-09-09) changed what happens NEXT. Restoring that
        # 2-token prefix would leave the image span pending at cache offset 2,
        # and DeepSeek-V4 merges image embeddings ONLY at cache offset 0 -- so
        # the follow-up prefill would hit `_apply_image_visibility`'s
        # ValueError ("image spans must be prefilled in a single chunk"), and
        # `plan_prefill_chunks` rejects the same schedule for the same reason.
        # This assertion previously expected `remaining == 5`, i.e. it encoded
        # that unservable partial restore as correct.
        #
        # `get_kv_cache` now declines a hit that lands before the last image
        # token and serves the request cold, which is the remedy the planner's
        # own error message names. A 2-token "saving" was never worth a hard
        # failure at prefill.
        assert int(remaining.shape[0]) == 7, (
            "a vision request whose hit stops before its image must be served "
            "cold, not restored into an unprefillable cache offset"
        )
        assert matched_index is None
        assert not is_exact

        # CONTROL: the same query with the MATCHING hash must still hit, so
        # this test keeps proving that the truncation is what caused the cold
        # serve above -- without it, "always cold" would pass just as well.
        cache_ok = KVPrefixCache(None)
        cache_ok.add_kv_cache(
            tokens, _fake_kv_cache(num_layers=1, num_tokens=7), media_regions=regions_a
        )
        _, remaining_ok, matched_ok, is_exact_ok = cache_ok.get_kv_cache(
            model, tokens, media_regions=regions_a
        )
        assert int(remaining_ok.shape[0]) == 1
        assert matched_ok is not None
        assert is_exact_ok


def _load_gpt_oss() -> tuple[Model, object]:
    from mlx_lm.utils import load_model

    from exo.worker.engines.mlx.utils_mlx import load_tokenizer_for_model_id

    model_path = DEFAULT_GPT_OSS_CONFIG.model_path
    model_id = ModelId(DEFAULT_GPT_OSS_MODEL_ID)

    model, _ = load_model(model_path, lazy=False)
    tokenizer = load_tokenizer_for_model_id(model_id, model_path)
    return cast(Model, model), tokenizer


@pytest.mark.slow
@pytest.mark.skipif(
    not _check_model_exists(),
    reason=f"GPT-OSS model not found at {DEFAULT_GPT_OSS_CONFIG.model_path}",
)
class TestKVPrefixCacheWithModel:
    @pytest.fixture(scope="class")
    def model_and_tokenizer(self):
        model, tokenizer = _load_gpt_oss()
        return model, tokenizer

    def test_prefill_populates_cache(self, model_and_tokenizer):
        model, tokenizer = model_and_tokenizer

        task = TextGenerationTaskParams(
            model=DEFAULT_GPT_OSS_MODEL_ID,
            input=[InputMessage(role="user", content="Hello!!")],
            max_output_tokens=1,
        )
        prompt = apply_chat_template(tokenizer, task)
        tokens = encode_prompt(tokenizer, prompt)
        cache = make_kv_cache(model)

        _, _, snapshots = prefill(
            model,
            tokenizer,
            make_sampler(0.0),
            tokens,
            cache,
            group=None,
            on_prefill_progress=None,
            distributed_prompt_progress_callback=None,
        )

        # Cache should now hold the prompt tokens minus one
        assert cache_length(cache) == len(tokens) - 1
        # Snapshots should be available for models with non-KV caches
        assert len(snapshots) > 0

    def test_add_and_get_exact_match(self, model_and_tokenizer):
        model, tokenizer = model_and_tokenizer

        task = TextGenerationTaskParams(
            model=DEFAULT_GPT_OSS_MODEL_ID,
            input=[InputMessage(role="user", content="Test exact")],
            max_output_tokens=1,
        )
        prompt = apply_chat_template(tokenizer, task)
        tokens = encode_prompt(tokenizer, prompt)
        cache = make_kv_cache(model)

        _, _, snapshots = prefill(
            model,
            tokenizer,
            make_sampler(0.0),
            tokens,
            cache,
            group=None,
            on_prefill_progress=None,
            distributed_prompt_progress_callback=None,
        )

        kv_prefix_cache = KVPrefixCache(None)
        kv_prefix_cache.add_kv_cache(tokens, cache, snapshots)

        assert len(kv_prefix_cache.prompts) == 1
        stored_length = cache_length(kv_prefix_cache.caches[0])
        assert stored_length > 0

        # Retrieve with same prompt: exact match
        result_cache, remaining_tokens, matched_index, _ = kv_prefix_cache.get_kv_cache(
            model, tokens
        )
        assert matched_index == 0

        # Exact match returns last token(s) — for models with SSM/rotating caches,
        # snapshot availability constrains how far back we can trim, so remaining
        # may be 1 or 2 tokens depending on the model.
        assert len(remaining_tokens) >= 1
        assert mx.array_equal(remaining_tokens, tokens[-len(remaining_tokens) :])

    def test_add_and_get_prefix_match(self, model_and_tokenizer):
        """get_kv_cache with a longer prompt sharing prefix should return partial match."""
        model, tokenizer = model_and_tokenizer

        short_task = TextGenerationTaskParams(
            model=DEFAULT_GPT_OSS_MODEL_ID,
            input=[InputMessage(role="user", content="Hi")],
            max_output_tokens=1,
        )
        short_prompt = apply_chat_template(tokenizer, short_task)
        short_tokens = encode_prompt(tokenizer, short_prompt)
        cache = make_kv_cache(model)

        _, _, snapshots = prefill(
            model,
            tokenizer,
            make_sampler(0.0),
            short_tokens,
            cache,
            group=None,
            on_prefill_progress=None,
            distributed_prompt_progress_callback=None,
        )

        kv_prefix_cache = KVPrefixCache(None)
        kv_prefix_cache.add_kv_cache(short_tokens, cache, snapshots)

        # Query with longer prompt that shares the chat template prefix
        long_task = TextGenerationTaskParams(
            model=DEFAULT_GPT_OSS_MODEL_ID,
            input=[InputMessage(role="user", content="Hi there, how are you?")],
            max_output_tokens=1,
        )
        long_prompt = apply_chat_template(tokenizer, long_task)
        long_tokens = encode_prompt(tokenizer, long_prompt)

        # The prompts share a prefix (chat template preamble + "Hi")
        expected_prefix = get_prefix_length(long_tokens, short_tokens)
        assert expected_prefix > 0, (
            "Prompts should share a prefix from the chat template"
        )

        result_cache, remaining_tokens, matched_index, _ = kv_prefix_cache.get_kv_cache(
            model, long_tokens
        )
        assert matched_index == 0

        # remaining_tokens covers from snapshot restore position to end
        assert len(remaining_tokens) >= len(long_tokens) - expected_prefix

    def test_stored_cache_not_mutated_after_get_and_generation(
        self, model_and_tokenizer
    ):
        """Getting a cache and then mutating it (as generation does) must not corrupt stored cache."""
        model, tokenizer = model_and_tokenizer

        task = TextGenerationTaskParams(
            model=DEFAULT_GPT_OSS_MODEL_ID,
            input=[InputMessage(role="user", content="Mutation test")],
            max_output_tokens=1,
        )
        prompt = apply_chat_template(tokenizer, task)
        tokens = encode_prompt(tokenizer, prompt)
        cache = make_kv_cache(model)

        _, _, snapshots = prefill(
            model,
            tokenizer,
            make_sampler(0.0),
            tokens,
            cache,
            group=None,
            on_prefill_progress=None,
            distributed_prompt_progress_callback=None,
        )

        kv_prefix_cache = KVPrefixCache(None)
        kv_prefix_cache.add_kv_cache(tokens, cache, snapshots)

        stored_length = cache_length(kv_prefix_cache.caches[0])

        # Get cache and mutate it (simulating what generation does)
        result_cache, _, matched_index, _ = kv_prefix_cache.get_kv_cache(model, tokens)
        assert matched_index == 0

        # Simulate generation: feed many additional tokens through the cache
        head_dim = result_cache[0].keys.shape[-1]
        num_heads = result_cache[0].keys.shape[1]
        extra_keys = mx.random.normal((1, num_heads, 50, head_dim))
        extra_values = mx.random.normal((1, num_heads, 50, head_dim))
        for layer_cache in result_cache:
            layer_cache.update_and_fetch(extra_keys, extra_values)
        mx.eval([c.keys for c in result_cache])

        # Stored cache must be unchanged
        assert cache_length(kv_prefix_cache.caches[0]) == stored_length

    def test_stored_cache_survives_repeated_get_mutate_cycles(
        self, model_and_tokenizer
    ):
        """Multiple get+mutate cycles (like repeated user requests) must not corrupt cache."""
        model, tokenizer = model_and_tokenizer

        task = TextGenerationTaskParams(
            model=DEFAULT_GPT_OSS_MODEL_ID,
            input=[InputMessage(role="user", content="Repeat test")],
            max_output_tokens=1,
        )
        prompt = apply_chat_template(tokenizer, task)
        tokens = encode_prompt(tokenizer, prompt)
        cache = make_kv_cache(model)

        _, _, snapshots = prefill(
            model,
            tokenizer,
            make_sampler(0.0),
            tokens,
            cache,
            group=None,
            on_prefill_progress=None,
            distributed_prompt_progress_callback=None,
        )

        kv_prefix_cache = KVPrefixCache(None)
        kv_prefix_cache.add_kv_cache(tokens, cache, snapshots)

        stored_length = cache_length(kv_prefix_cache.caches[0])

        for i in range(3):
            result_cache, _, _, _ = kv_prefix_cache.get_kv_cache(model, tokens)

            head_dim = result_cache[0].keys.shape[-1]
            num_heads = result_cache[0].keys.shape[1]
            extra = mx.random.normal((1, num_heads, 30, head_dim))
            for layer_cache in result_cache:
                layer_cache.update_and_fetch(extra, extra)
            mx.eval([c.keys for c in result_cache])

            assert cache_length(kv_prefix_cache.caches[0]) == stored_length, (
                f"Failed on loop {i}"
            )

    def test_mlx_generate_populates_cache(self, model_and_tokenizer):
        """mlx_generate should save the post-prefill cache (before the decode loop)."""
        model, tokenizer = model_and_tokenizer

        kv_prefix_cache = KVPrefixCache(None)
        task = TextGenerationTaskParams(
            model=DEFAULT_GPT_OSS_MODEL_ID,
            input=[InputMessage(role="user", content="Hello")],
            max_output_tokens=5,
        )
        prompt = apply_chat_template(tokenizer, task)
        prompt_tokens = encode_prompt(tokenizer, prompt)

        # Consume the entire generator so the cache-saving code after yield runs
        for _response in mlx_generate(
            model=model,
            tokenizer=tokenizer,
            task=task,
            prompt=prompt,
            kv_prefix_cache=kv_prefix_cache,
            group=None,
        ):
            pass

        assert len(kv_prefix_cache.prompts) == 1
        assert len(kv_prefix_cache.caches) == 1
        # add_kv_cache is called before the decode loop and stores a deepcopy of
        # the cache as it is just after prefill + trim(2). Generation tokens are
        # never written into the stored entry.
        assert cache_length(kv_prefix_cache.caches[0]) == len(prompt_tokens) - 2

    def test_mlx_generate_second_call_gets_prefix_hit(self, model_and_tokenizer):
        """Second mlx_generate call with same prompt should get a prefix hit from stored cache."""
        model, tokenizer = model_and_tokenizer

        kv_prefix_cache = KVPrefixCache(None)
        task = TextGenerationTaskParams(
            model=DEFAULT_GPT_OSS_MODEL_ID,
            input=[InputMessage(role="user", content="Reuse test")],
            max_output_tokens=5,
        )
        prompt = apply_chat_template(tokenizer, task)
        prompt_tokens = encode_prompt(tokenizer, prompt)

        # First generation populates cache
        for _response in mlx_generate(
            model=model,
            tokenizer=tokenizer,
            task=task,
            prompt=prompt,
            kv_prefix_cache=kv_prefix_cache,
            group=None,
        ):
            pass

        assert len(kv_prefix_cache.prompts) == 1

        # Second call should find a prefix match (the stored cache contains
        # prompt + generated tokens, which shares the prompt prefix)
        result_cache, remaining_tokens, matched_index, _ = kv_prefix_cache.get_kv_cache(
            model, prompt_tokens
        )
        # The stored cache is longer than the prompt (it includes generated tokens),
        # so this is a prefix match where our prompt is fully contained
        assert matched_index == 0
        # Exact match: remaining_tokens is just the last token and the one before
        assert len(remaining_tokens) == 2
        assert mx.array_equal(remaining_tokens, prompt_tokens[-2:])

    def test_mlx_generate_long_prompt_updates_cache_in_place(self, model_and_tokenizer):
        """With a prompt > 1000 tokens, second generation should update the cache entry in-place."""
        model, tokenizer = model_and_tokenizer

        kv_prefix_cache = KVPrefixCache(None)

        # Build a long user message (> 1000 tokens) to exceed _MIN_PREFIX_HIT_TO_UPDATE
        base_text = "The quick brown fox jumps over the lazy dog. "
        base_tokens = tokenizer.encode(base_text)
        repeats = (1200 // len(base_tokens)) + 2
        long_content = base_text * repeats

        task1 = TextGenerationTaskParams(
            model=DEFAULT_GPT_OSS_MODEL_ID,
            input=[InputMessage(role="user", content=long_content)],
            max_output_tokens=5,
        )
        prompt1 = apply_chat_template(tokenizer, task1)
        prompt1_tokens = encode_prompt(tokenizer, prompt1)
        assert len(prompt1_tokens) > 1000, (
            "Prompt must exceed _MIN_PREFIX_HIT_TO_UPDATE"
        )

        # First generation populates the cache (must prefill all tokens)
        t0 = time.perf_counter()
        for _response in mlx_generate(
            model=model,
            tokenizer=tokenizer,
            task=task1,
            prompt=prompt1,
            kv_prefix_cache=kv_prefix_cache,
            group=None,
        ):
            pass
        first_gen_time = time.perf_counter() - t0

        assert len(kv_prefix_cache.prompts) == 1
        first_cache_length = cache_length(kv_prefix_cache.caches[0])

        # Second generation: same long prompt + extra content (simulating multi-turn)
        task2 = TextGenerationTaskParams(
            model=DEFAULT_GPT_OSS_MODEL_ID,
            input=[
                InputMessage(role="user", content=long_content),
                InputMessage(role="assistant", content="Sure, I can help."),
                InputMessage(role="user", content="Tell me more."),
            ],
            max_output_tokens=5,
        )
        prompt2 = apply_chat_template(tokenizer, task2)
        prompt2_tokens = encode_prompt(tokenizer, prompt2)

        # Verify the prompts share a long prefix
        prefix_len = get_prefix_length(prompt2_tokens, prompt1_tokens)
        assert prefix_len > 1000, "Prompts must share > 1000 token prefix"

        # Second generation should reuse the cached prefix (only prefill new tokens)
        t0 = time.perf_counter()
        for _response in mlx_generate(
            model=model,
            tokenizer=tokenizer,
            task=task2,
            prompt=prompt2,
            kv_prefix_cache=kv_prefix_cache,
            group=None,
        ):
            pass
        second_gen_time = time.perf_counter() - t0

        # Second generation should be significantly faster due to prefix cache hit - hopefully not flaky
        assert second_gen_time < first_gen_time * 0.5, (
            f"Expected prefix cache speedup: "
            f"first={first_gen_time:.2f}s, second={second_gen_time:.2f}s"
        )

        # With prefix_hit > 1000, should update in-place (not add a second entry)
        assert len(kv_prefix_cache.prompts) == 1
        # Updated cache should be longer (prompt2 + generated > prompt1 + generated)
        updated_cache_length = cache_length(kv_prefix_cache.caches[0])
        assert updated_cache_length > first_cache_length

    def test_mlx_generate_stored_cache_not_mutated(self, model_and_tokenizer):
        """After mlx_generate saves a cache, a second generation must not corrupt the stored copy."""
        model, tokenizer = model_and_tokenizer

        kv_prefix_cache = KVPrefixCache(None)
        task = TextGenerationTaskParams(
            model=DEFAULT_GPT_OSS_MODEL_ID,
            input=[InputMessage(role="user", content="Immutable test")],
            max_output_tokens=5,
        )
        prompt = apply_chat_template(tokenizer, task)

        # First generation populates cache
        for _response in mlx_generate(
            model=model,
            tokenizer=tokenizer,
            task=task,
            prompt=prompt,
            kv_prefix_cache=kv_prefix_cache,
            group=None,
        ):
            pass

        firstcache_length = cache_length(kv_prefix_cache.caches[0])

        # Second generation gets the cache and mutates it during generation
        for _response in mlx_generate(
            model=model,
            tokenizer=tokenizer,
            task=task,
            prompt=prompt,
            kv_prefix_cache=kv_prefix_cache,
            group=None,
        ):
            pass

        # The first stored cache must not have been mutated by the second generation
        assert cache_length(kv_prefix_cache.caches[0]) == firstcache_length

    def test_evicts_lru_entry_under_memory_pressure(self, model_and_tokenizer):
        """Under memory pressure, adding a new cache entry evicts the least recently used one."""
        model, tokenizer = model_and_tokenizer

        kv_prefix_cache = KVPrefixCache(None)

        # Add three cache entries with different prompts
        prompts = ["First entry", "Second entry", "Third entry"]
        for i, content in enumerate(prompts):
            task = TextGenerationTaskParams(
                model=DEFAULT_GPT_OSS_MODEL_ID,
                input=[InputMessage(role="user", content=content)],
                max_output_tokens=1,
            )
            prompt = apply_chat_template(tokenizer, task)
            tokens = encode_prompt(tokenizer, prompt)
            cache = make_kv_cache(model)
            prefill(
                model,
                tokenizer,
                make_sampler(0.0),
                tokens,
                cache,
                group=None,
                on_prefill_progress=None,
                distributed_prompt_progress_callback=None,
            )
            kv_prefix_cache.add_kv_cache(tokens, cache)
            # Stagger _last_used so LRU order is deterministic
            kv_prefix_cache._last_used[i] = float(i)

        assert len(kv_prefix_cache.prompts) == 3

        # Access the third entry to make it most recently used
        kv_prefix_cache._last_used[2] = 100.0
        # Entry 0 (_last_used=0.0) is LRU, entry 1 (_last_used=1.0) is next

        # Simulate memory pressure: return usage above _MEMORY_THRESHOLD (0.9)
        with patch(
            "exo.worker.engines.mlx.cache.get_memory_used_percentage",
            return_value=0.95,
        ):
            # Trigger eviction by adding a new entry
            task = TextGenerationTaskParams(
                model=DEFAULT_GPT_OSS_MODEL_ID,
                input=[InputMessage(role="user", content="New entry")],
                max_output_tokens=1,
            )
            prompt = apply_chat_template(tokenizer, task)
            tokens = encode_prompt(tokenizer, prompt)
            cache = make_kv_cache(model)
            prefill(
                model,
                tokenizer,
                make_sampler(0.0),
                tokens,
                cache,
                group=None,
                on_prefill_progress=None,
                distributed_prompt_progress_callback=None,
            )
            kv_prefix_cache.add_kv_cache(tokens, cache)

        # LRU entries should have been evicted (entries 0, 1, 2 in order of _last_used)
        # Since fake_active stays above threshold after each eviction (we don't change it),
        # all old entries get evicted, leaving only the newly added one
        assert len(kv_prefix_cache.prompts) == 1
        # The surviving entry should be the newly added one
        assert get_prefix_length(kv_prefix_cache.prompts[0], tokens) == len(tokens)


class TestMultiTurnSnapshotLeak:
    """Regression guard for the DSv4-Flash multi-turn memory leak.

    A continuing conversation on DSv4-Flash (non-trimmable
    ``CacheList(RotatingKVCache, PoolingCache, ...)`` layers) accumulated one
    full per-sparse-layer snapshot set in the leaf EVERY turn. Two sites leaked:

      1. ``update_kv_cache`` merged the leaf's old snapshots with the new turn's
         filtered by ``token_count <= restore_pos``. Since ``restore_pos`` climbs
         monotonically across turns, the filter never dropped anything → the
         leaf's ``leaf_snapshots`` grew unbounded (+1 set/turn).
      2. ``_build_edge_node`` stored a per-layer snapshot on every new suffix
         edge — write-only state (the restore path never reads node snapshots),
         pinning a full PoolingCache set per edge, never pruned while the leaf
         lived.

    On DSv4 each snapshot holds a ``PoolingCache`` per compress_ratio=128 layer,
    so the leak was ~+21 ``(1,P,512)``/``(1,P,128)`` bf16 tensors per turn
    (~0.2-0.4 GB/turn, ~29 GB over a long Hermes session; survived idle AND
    session-end because the leaf lives in the persistent trie).

    These tests use lightweight stand-ins (no model) that reproduce the
    non-trimmable cache shape and assert both the leaf snapshot count and the
    live ``PoolingCache`` object count reach a flat steady state across turns.
    """

    @staticmethod
    def _pooling_cache(p_len: int, ratio: int = 128) -> PoolingCache:
        # Set pooled storage so is_trimmable() -> False (the DSv4 steady state
        # that routes the CacheList through the snapshot path).
        pc = PoolingCache(ratio)
        pc._pool_storage = mx.zeros((1, p_len, 512), dtype=mx.bfloat16)
        pc._pool_offset = p_len
        pc.buf_kv = mx.zeros((1, ratio, 512), dtype=mx.bfloat16)
        pc.buf_gate = mx.zeros((1, ratio, 128), dtype=mx.bfloat16)
        return pc

    @staticmethod
    def _rotating(num_tokens: int) -> RotatingKVCache:
        r = RotatingKVCache(max_size=4096)
        r.keys = mx.zeros((1, 2, num_tokens, 4), dtype=mx.bfloat16)
        r.values = mx.zeros((1, 2, num_tokens, 4), dtype=mx.bfloat16)
        r.offset = num_tokens
        r._idx = num_tokens
        return r

    @classmethod
    def _dsv4_like_cache(cls, num_tokens: int, n_sparse_layers: int = 21):
        p_len = max(1, num_tokens // 128)
        return [
            CacheList(cls._rotating(num_tokens), cls._pooling_cache(p_len))
            for _ in range(n_sparse_layers)
        ]

    @staticmethod
    def _count_live_pooling() -> int:
        import gc

        gc.collect()
        return sum(1 for o in gc.get_objects() if isinstance(o, PoolingCache))

    def test_continuing_conversation_does_not_accumulate_snapshots(self):
        from exo.worker.engines.mlx.cache import (
            _LEAF_SNAPSHOT_RETENTION,
            snapshot_ssm_states,
        )

        cache = KVPrefixCache(None)
        base = list(range(1, 201))
        c0 = self._dsv4_like_cache(len(base))
        leaf_id = cache.add_kv_cache(
            mx.array(base, dtype=mx.int32),
            c0,
            ssm_snapshots=[snapshot_ssm_states(c0, len(base))],
        )

        pooling_trace: list[int] = []
        prompt = list(base)
        for turn in range(1, 8):
            restore_pos = len(prompt)
            prompt = prompt + list(range(1000 + turn * 100, 1000 + turn * 100 + 80))
            new_cache = self._dsv4_like_cache(len(prompt))
            cache.update_kv_cache(
                leaf_id,
                mx.array(prompt, dtype=mx.int32),
                new_cache,
                [snapshot_ssm_states(new_cache, len(prompt))],
                restore_pos=restore_pos,
            )
            pooling_trace.append(self._count_live_pooling())

        leaf = cache._leaves[leaf_id]  # pyright: ignore[reportPrivateUsage]
        n_snaps = len(leaf.leaf_snapshots or [])

        # Snapshot list bounded by retention (was unbounded: +1/turn).
        assert n_snaps <= _LEAF_SNAPSHOT_RETENTION, (
            f"leaf_snapshots unbounded: {n_snaps} > {_LEAF_SNAPSHOT_RETENTION}"
        )
        # Live PoolingCache count reaches a flat steady state — no +21/turn.
        tail = pooling_trace[-3:]
        assert len(set(tail)) == 1, (
            f"PoolingCache still leaking across turns: {pooling_trace}"
        )


def _snap(tc: int) -> CacheSnapshot:
    """A minimal CacheSnapshot at a given token_count (states irrelevant here)."""
    return CacheSnapshot(states=[], token_count=tc)


class TestSpacedSnapshotRetention:
    """Regression tests for _select_spaced_snapshots — the spaced (stride-from-
    tip) retention that replaced deepest-N. The deepest-N bug clustered all
    retained snapshots at the tip, so a prompt that diverged a few thousand
    tokens below the tip (reasoning-trace drop / compaction) found NO snapshot
    at/below the divergence and cold re-prefilled the whole 100K+ prompt.
    """

    def test_under_budget_returns_all(self):
        snaps = [_snap(1000), _snap(2000), _snap(3000)]
        out = _select_spaced_snapshots(snaps, keep=4)
        assert [s.token_count for s in out] == [1000, 2000, 3000]

    def test_keeps_shallowest_and_deepest_endpoints(self):
        # Simulate the observed failure: dense near-tip snapshots from small
        # extends, tip ~112873. Deepest-4 kept [111631,112354,112639,112873] —
        # nothing at/below a 108130 divergence. Even-spread must keep BOTH the
        # shallowest (106670) and deepest (112873), so a below-tip divergence
        # resolves.
        tips = [106670, 107556, 108246, 109787, 111631, 112354, 112639, 112873]
        out = _select_spaced_snapshots([_snap(t) for t in tips], keep=4)
        depths = [s.token_count for s in out]
        assert depths[0] == 106670, depths  # shallowest always kept
        assert depths[-1] == 112873, depths  # deepest always kept
        assert len(depths) == 4
        assert depths == sorted(set(depths))

    def test_divergence_below_tip_now_finds_snapshot(self):
        # End-to-end intent: after spaced selection, _find_nearest_snapshot at
        # the exact observed divergence depth returns a usable restore point
        # (not None) — the whole point of the fix.
        tips = [106670, 107556, 108246, 109787, 111631, 112354, 112639, 112873]
        retained = _select_spaced_snapshots([_snap(t) for t in tips], keep=4)
        snap = _find_nearest_snapshot(retained, 108130)
        assert snap is not None
        assert snap.token_count <= 108130

    def test_even_spacing_bounds_worst_case_gap(self):
        # 20 snapshots at 1000-token spacing (1000..20000), keep=4 → endpoints
        # 1000 & 20000 plus 2 interior; the largest gap between retained
        # snapshots must be bounded near range/(keep-1) ~= 6333, never the whole
        # range. This bounds the worst-case re-prefill.
        snaps = [_snap(1000 * i) for i in range(1, 21)]
        out = _select_spaced_snapshots(snaps, keep=4)
        depths = sorted(s.token_count for s in out)
        assert depths[0] == 1000 and depths[-1] == 20000
        assert len(depths) == 4
        gaps = [b - a for a, b in zip(depths, depths[1:], strict=False)]
        # Allow one snap-to-nearest rounding step (1000) above the ideal.
        assert max(gaps) <= (20000 - 1000) // (4 - 1) + 1000, depths

    def test_sparse_set_backfills_to_full_budget(self):
        # Fewer distinct depths than keep slots after spacing collisions:
        # backfill must still use the full budget with deepest snapshots.
        snaps = [_snap(t) for t in (1000, 1100, 1200, 20000, 20100)]
        out = _select_spaced_snapshots(snaps, keep=4)
        assert len(out) == 4
        assert out[0].token_count == 1000  # shallowest
        assert out[-1].token_count == 20100  # deepest

    def test_keep_one_returns_deepest(self):
        snaps = [_snap(t) for t in (1000, 2000, 3000)]
        out = _select_spaced_snapshots(snaps, keep=1)
        assert [s.token_count for s in out] == [3000]


class TestThinnedSnapshots:
    """What a chat of a cache with shared rows keeps (``_thin_snapshots``)."""

    @staticmethod
    def _chat(seed: int, tip: int = 340_000) -> list[CacheSnapshot]:
        """An agent's chat: a snapshot after each turn, thinned each time."""
        steps = random.Random(seed)
        depth = 30_000
        kept = [_snap(24_592), _snap(depth)]
        while depth < tip:
            depth += steps.choice([300, 600, 1000, 2000, 3000, 5000, 9000])
            kept = _thin_snapshots([*kept, _snap(depth)], keep=10)
        return kept

    @pytest.mark.parametrize("seed", range(10))
    def test_the_way_back_is_short_near_the_end(self, seed: int):
        kept = self._chat(seed)
        assert len(kept) == 10
        assert kept[0].token_count == 24_592  # where other chats leave this one
        tip = kept[-1].token_count
        for changed in (500, 1500, 5000, 20_000):
            snap = _find_nearest_snapshot(kept, tip - changed)
            assert snap is not None
            again = tip - snap.token_count
            assert again <= max(2.5 * changed, changed + 15_000), (changed, again)

    def test_nothing_is_dropped_below_the_limit(self):
        kept = _thin_snapshots([_snap(t) for t in (300, 100, 200)], keep=10)
        assert [s.token_count for s in kept] == [100, 200, 300]
        assert _thin_snapshots([], keep=10) == []

    def test_of_two_at_one_place_the_newer_is_kept(self):
        old, new = _snap(100), _snap(100)
        assert _thin_snapshots([old, new], keep=10) == [new]


class TestStrictSnapshotRestore:
    """Regression guard for the stale-final-cache prefix restore.

    ``snapshot_ssm_states`` stores ``None`` for TRIMMABLE CacheLists — which
    is what DSv4 layers are for SHORT sessions (empty PoolingCache) and in
    early-depth snapshots of long sessions. ``_materialize_cache_to_depth``
    then fell back to ``deepcopy(leaf_layer)`` — the donor leaf's FINAL
    rotating ring at its final offset — while sliceable layers and
    ``restore_pos`` sat at the snapshot depth. The next prefill either
    crashed ([broadcast_shapes] (63,66) vs (1,64,63,190)) or silently
    attended to the donor's stale ring and degenerated (' his his his').

    The fix: a missing per-layer snapshot state on the restore path must
    turn the lookup into a full-prefill MISS, never substitute final state.
    """

    @staticmethod
    def _rotating(num_tokens: int) -> RotatingKVCache:
        r = RotatingKVCache(max_size=4096)
        r.keys = mx.zeros((1, 2, num_tokens, 4), dtype=mx.bfloat16)
        r.values = mx.zeros((1, 2, num_tokens, 4), dtype=mx.bfloat16)
        r.offset = num_tokens
        r._idx = num_tokens
        return r

    @classmethod
    def _short_session_cache(cls, num_tokens: int, n_layers: int = 3):
        # Empty PoolingCache => CacheList.is_trimmable() -> True => the
        # snapshot capture path stores None for the layer.
        return [
            CacheList(cls._rotating(num_tokens), PoolingCache(128))
            for _ in range(n_layers)
        ]

    def test_partial_hit_without_snapshot_state_is_a_miss(self):
        from unittest.mock import MagicMock

        from exo.worker.engines.mlx.cache import snapshot_ssm_states

        prefix_cache = KVPrefixCache(None)
        donor_tokens = list(range(1, 13))  # tiny 'hi'-like session
        donor_cache = self._short_session_cache(len(donor_tokens))
        # Capture exactly as production does: trimmable CacheList => None
        # states.
        snap = snapshot_ssm_states(donor_cache, len(donor_tokens))
        assert all(s is None for s in snap.states)
        prefix_cache.add_kv_cache(
            mx.array(donor_tokens, dtype=mx.int32),
            donor_cache,
            ssm_snapshots=[snap],
        )

        # A longer prompt sharing the first 6 tokens (chat-header-like).
        new_prompt = mx.array(donor_tokens[:6] + list(range(100, 163)), dtype=mx.int32)
        model = MagicMock()
        cache, remaining, leaf_id, is_exact = prefix_cache.get_kv_cache(
            model, new_prompt
        )
        # Must be a full-prefill miss: no leaf claimed, ALL tokens remaining.
        assert leaf_id is None
        assert not is_exact
        assert int(remaining.shape[0]) == int(new_prompt.shape[0])

    def test_partial_hit_with_snapshot_state_still_restores(self):
        from unittest.mock import MagicMock

        from exo.worker.engines.mlx.cache import CacheSnapshot

        prefix_cache = KVPrefixCache(None)
        donor_tokens = list(range(1, 13))
        donor_cache = self._short_session_cache(len(donor_tokens))
        # Hand-build a snapshot WITH per-layer states at depth 6.
        states = [CacheList(self._rotating(6), PoolingCache(128)) for _ in donor_cache]
        snap = CacheSnapshot(states=states, token_count=6)
        prefix_cache.add_kv_cache(
            mx.array(donor_tokens, dtype=mx.int32),
            donor_cache,
            ssm_snapshots=[snap],
        )

        new_prompt = mx.array(donor_tokens[:6] + list(range(100, 163)), dtype=mx.int32)
        model = MagicMock()
        cache, remaining, leaf_id, is_exact = prefix_cache.get_kv_cache(
            model, new_prompt
        )
        assert leaf_id is not None
        assert int(remaining.shape[0]) == int(new_prompt.shape[0]) - 6
        # The restored rotating layers must sit at the snapshot offset,
        # not the donor's final offset.
        for layer in cache:
            if isinstance(layer, CacheList):
                assert layer.caches[0].offset == 6


class TestEvictionTimingInstrumentation:
    """EXO_CACHE_EVICT_TIMING_LOG=1: verifies the timing instrumentation
    around _evict_if_needed / get_memory_used_percentage / add_kv_cache
    accumulates correctly, emits the expected [CACHE_EVICT_TIMING] tags,
    and stays silent when disabled.
    """

    @pytest.fixture
    def caplog(self, caplog: pytest.LogCaptureFixture):
        # cache.py logs via loguru, which does not propagate to stdlib
        # `logging` (and therefore not to pytest's caplog) by default.
        # This test module's directory isn't under exo.shared.tests, which
        # is the only place that bridge is installed globally, so bridge it
        # locally for this class -- same pattern as
        # exo/shared/tests/conftest.py's caplog override.
        from loguru import logger

        handler_id = logger.add(
            caplog.handler,
            format="{message}",
            level=0,
            filter=lambda record: record["level"].no >= caplog.handler.level,
        )
        yield caplog
        logger.remove(handler_id)

    def _reload_cache_with_env(self, monkeypatch, **env):
        import importlib

        import exo.worker.engines.mlx.cache as cache_mod

        for k, v in env.items():
            monkeypatch.setenv(k, v)
        return importlib.reload(cache_mod)

    def test_disabled_by_default_no_log_lines(self, monkeypatch, caplog):
        cache_mod = self._reload_cache_with_env(monkeypatch)
        assert cache_mod._CACHE_EVICT_TIMING_LOG is False
        c = cache_mod.KVPrefixCache(None, max_sessions=2)
        with caplog.at_level("INFO"):
            for i in range(3):
                toks = mx.array([1, 2, 3, i + 10], dtype=mx.int32)
                c.add_kv_cache(toks, _fake_kv_cache(num_layers=1, num_tokens=4))
        assert not any("[CACHE_EVICT_TIMING]" in rec.message for rec in caplog.records)
        assert c._evict_timing is None
        self._reload_cache_with_env(monkeypatch)

    def test_enabled_emits_evict_summary_and_add_kv_cache(self, monkeypatch, caplog):
        cache_mod = self._reload_cache_with_env(
            monkeypatch,
            EXO_CACHE_EVICT_TIMING_LOG="1",
            EXO_CACHE_EVICT_TIMING_MS="0",
        )
        assert cache_mod._CACHE_EVICT_TIMING_LOG is True
        c = cache_mod.KVPrefixCache(None, max_sessions=2)
        with caplog.at_level("INFO"):
            for i in range(3):
                toks = mx.array([1, 2, 3, i + 10], dtype=mx.int32)
                c.add_kv_cache(toks, _fake_kv_cache(num_layers=1, num_tokens=4))
        msgs = [r.message for r in caplog.records]
        evict_summaries = [m for m in msgs if "[CACHE_EVICT_TIMING] evict_summary" in m]
        add_lines = [m for m in msgs if "[CACHE_EVICT_TIMING] add_kv_cache" in m]
        assert len(evict_summaries) >= 1, msgs
        assert len(add_lines) >= 2, msgs
        assert any("get_mem_calls=" in m for m in evict_summaries)
        assert c._evict_timing is None
        self._reload_cache_with_env(monkeypatch)

    def test_get_mem_pct_accumulates_into_evict_ctx(self, monkeypatch):
        cache_mod = self._reload_cache_with_env(
            monkeypatch,
            EXO_CACHE_EVICT_TIMING_LOG="1",
            EXO_CACHE_EVICT_TIMING_MS="0",
        )
        c = cache_mod.KVPrefixCache(None)
        ctx = cache_mod._EvictTimingCtx()
        c._evict_timing = ctx
        for _ in range(5):
            _ = c.get_memory_used_percentage()
        assert ctx.get_mem_calls == 5
        assert ctx.get_mem_total_s >= 0.0
        assert ctx.get_mem_local_total_s >= 0.0
        # group=None path: allgather contributes zero.
        assert ctx.get_mem_allgather_total_s == 0.0
        c._evict_timing = None
        self._reload_cache_with_env(monkeypatch)


class TestCacheListStructuralNonTrimmable:
    """Regression tests for the 2026-07-23 rank-1-always-cold bug.

    Root cause: is_non_trimmable_cache_entry's CacheList branch used to
    check MOMENTARY state (`not c.is_trimmable()`), evaluated on a
    just-constructed, empty cache where every sub-cache's is_trimmable()
    is trivially True (fresh RotatingKVCache.offset=0 < max_size, fresh
    PoolingCache.pooled=None) -- so the check could never actually fire,
    regardless of the model's real architecture. A DeepSeek-V4-Flash PP
    shard whose ENTIRE layer range was CacheList-wrapped (no bare
    RotatingKVCache/ArraysCache layers) got has_non_kv_caches()=False on
    every single request, so it never captured KV-prefix-cache snapshots,
    permanently disabling prefix-cache reuse on that rank. Fixed by
    treating CacheList as unconditionally non-trimmable (structural, by
    TYPE), matching _sliceable_layer_mask's existing treatment.
    """

    def test_fresh_cachelist_of_rotating_and_pooling_is_non_trimmable(self):
        # The exact composition that triggered the bug: a CacheList whose
        # sub-caches are ALL trivially trimmable when fresh/empty.
        cl = CacheList(RotatingKVCache(max_size=128), PoolingCache(4))
        assert is_non_trimmable_cache_entry(cl) is True

    def test_fresh_bare_rotating_kv_cache_is_non_trimmable(self):
        assert is_non_trimmable_cache_entry(RotatingKVCache(max_size=128)) is True

    def test_plain_kv_cache_is_trimmable(self):
        assert is_non_trimmable_cache_entry(KVCache()) is False

    def test_has_non_kv_caches_true_for_cachelist_only_shard(self):
        # Simulates rank 1's shard: every layer is a fresh CacheList, zero
        # bare RotatingKVCache/ArraysCache entries anywhere in the list --
        # exactly the composition that made has_non_kv_caches() silently
        # return False before this fix.
        cache = [
            CacheList(RotatingKVCache(max_size=128), PoolingCache(4)) for _ in range(21)
        ]
        assert has_non_kv_caches(cache) is True

    def test_has_non_kv_caches_true_for_mixed_shard(self):
        # Simulates rank 0's shard: a mix of bare RotatingKVCache (ratio-0
        # layers) and CacheList (ratio-4/128 layers). Was already True
        # before this fix (unconditional bare-type check) -- must stay True.
        cache = [
            RotatingKVCache(max_size=128),
            CacheList(RotatingKVCache(max_size=128), PoolingCache(4)),
        ]
        assert has_non_kv_caches(cache) is True

    def test_has_non_kv_caches_false_for_plain_kv_cache_only(self):
        # Models with no SSM/rotating/pooled layers at all must be
        # unaffected -- has_ssm should stay False, no snapshot overhead.
        cache = [KVCache(), KVCache(), KVCache()]
        assert has_non_kv_caches(cache) is False


class TestSnapshotTokenCountCallerSupplied:
    """Regression tests for the 2026-07-23 rank-1-token-count-4x-too-small
    bug, found immediately after fixing the sibling CacheList-structural-
    non-trimmable bug above.

    Root cause: snapshot_ssm_states used to derive token_count via
    cache_length(cache) = max(_entry_length(c) for c in cache), which for
    CacheList entries falls back to c.size(). CacheList.size() = max of
    each sub-cache's size() -- but RotatingKVCache.size() is WINDOW-CAPPED
    residency (min(offset, max_size)) and PoolingCache.size() is a
    POOLED-SLOT count (~real_tokens/compress_ratio), neither of which is
    "real tokens processed" once context exceeds the window/compression
    boundary. For a PP rank whose entire shard is CacheList-wrapped
    (compress_ratio 4), this made every snapshot's token_count come back
    ~4x too small. Fixed by requiring the caller to pass the real,
    authoritative token position instead of deriving it from the cache.
    """

    def test_token_count_uses_caller_value_not_cache_derived_value(self):
        # A CacheList composed entirely of window-capped/pooled sub-caches
        # -- exactly the composition that produced a ~4x-too-small
        # cache-derived token_count. The real prefill depth (2062) is far
        # beyond both the RotatingKVCache window (128) and what
        # PoolingCache.size() (pooled-slot count) would report.
        cache = [CacheList(RotatingKVCache(max_size=128), PoolingCache(4))]
        snap = snapshot_ssm_states(cache, 2062)
        assert snap.token_count == 2062

    def test_token_count_matches_real_tokens_for_bare_rotating_cache(self):
        # Sanity check on the "used to accidentally work" composition
        # (bare RotatingKVCache, no CacheList wrapping) -- must still
        # report the real caller-supplied value, not a window-capped one.
        cache = [RotatingKVCache(max_size=128)]
        snap = snapshot_ssm_states(cache, 2062)
        assert snap.token_count == 2062

    def test_token_count_is_exactly_the_caller_supplied_value(self):
        # snapshot_ssm_states must not silently recompute or clamp the
        # supplied token_count against anything cache-internal.
        cache = [KVCache()]
        for real_tokens in (0, 1, 512, 4864, 37376, 249981):
            snap = snapshot_ssm_states(cache, real_tokens)
            assert snap.token_count == real_tokens


class TestPoolingCacheSnapshotDetachment:
    """Regression tests for the 2026-07-28 cross-request contamination bug.

    Found via a live hard_eval run against exo's DeepSeek-V4-Flash: several
    trials returned coherent, complete answers to a COMPLETELY DIFFERENT
    task than what was asked (e.g. a request for Dijkstra's algorithm
    returned an unrelated earlier task's LRU-cache implementation). Root
    cause: ``_copy_pooling_cache`` used ``_detached_copy`` (a cheap
    ``mx.array(a)`` COW alias) for a PoolingCache's buffers when snapshotting
    it into the prefix-cache radix trie. That alias is safe against ordinary
    in-place writes, but NOT against
    ``PoolingCache.update_and_fetch_deferred``'s "large pool" path: once
    ``_pool_storage`` exceeds ``_POOL_DEFER_COPY_MAX_BYTES`` (32MiB default),
    that method holds no pre-write reference and DONATES the buffer --
    writing new tokens directly into the SAME backing storage the snapshot's
    alias points at, with no COW fork at all. A "frozen" snapshot captured
    for one request therefore silently absorbs decode tokens written by a
    completely unrelated LATER request once that live cache's pool crosses
    the large-pool threshold -- and any subsequent request that shares the
    cached prefix (e.g. the same long boilerplate system prompt) can restore
    that corrupted snapshot and generate the wrong task's answer.

    Fix: use ``_detached_copy_numpy`` (already used by
    ``copy_rotating_kv_cache`` for the identical class of hazard) instead of
    ``_detached_copy`` for PoolingCache's three buffers, with ``mx.eval`` to
    force materialization before the live cache's next donating write can
    race the copy.
    """

    def test_pooling_cache_snapshot_not_corrupted_by_later_large_pool_write(self):
        """Force the donation path directly (bypassing the need for a real
        model / >32MiB of real KV data) by monkeypatching the defer
        threshold down to zero, so this stays fast and model-free.
        """
        import mlx_lm.models.cache as mlx_cache_mod

        ratio = 4
        pc = PoolingCache(ratio)

        # Force the "large pool, donate the buffer" path on every write by
        # making the defer-copy threshold effectively zero.
        original_threshold = mlx_cache_mod._POOL_DEFER_COPY_MAX_BYTES
        mlx_cache_mod._POOL_DEFER_COPY_MAX_BYTES = 0
        try:
            # First write: allocates storage and writes an initial "token".
            first_px = mx.ones((1, 1, 8), dtype=mx.float32)
            pc.update_and_fetch_deferred(first_px)
            pc.commit_pending()
            mx.eval(pc._pool_storage)

            # Snapshot the cache the way the prefix-cache radix trie does.
            snapshot = _copy_pooling_cache(pc)
            mx.eval(snapshot._pool_storage)
            snapshot_value_before = snapshot._pool_storage[
                :, : snapshot._pool_offset
            ].tolist()

            # Simulate a LATER, UNRELATED request continuing to write into
            # the SAME live PoolingCache (this is what happens in
            # production: the leaf's live cache keeps evolving across
            # requests while old snapshots are expected to stay frozen).
            other_px = mx.full((1, 1, 8), 999.0, dtype=mx.float32)
            pc.update_and_fetch_deferred(other_px)
            pc.commit_pending()
            mx.eval(pc._pool_storage)

            # The EARLIER snapshot must be unaffected by the later write.
            snapshot_value_after = snapshot._pool_storage[
                :, : snapshot._pool_offset
            ].tolist()
            assert snapshot_value_after == snapshot_value_before, (
                "PoolingCache snapshot was mutated by a later, unrelated "
                "write -- this is the cross-request contamination bug "
                "(_copy_pooling_cache must use _detached_copy_numpy, not "
                "_detached_copy, for buffers PoolingCache.update_and_fetch_"
                "deferred can donate-write into)."
            )
            # And it must still reflect the FIRST write's actual values,
            # not e.g. all-zero uninitialized memory. Shape is
            # (batch, seq, dim); flatten fully before comparing scalars.
            flat_before = [
                v for batch in snapshot_value_before for seq in batch for v in seq
            ]
            assert all(v == 1.0 for v in flat_before), (
                "Snapshot did not capture the expected first-write value."
            )
        finally:
            mlx_cache_mod._POOL_DEFER_COPY_MAX_BYTES = original_threshold


class TestLongestPrefixMatchDonorScope:
    """Regression test for the ACTUAL 2026-07-28 cross-request contamination
    bug: ``_longest_prefix_match`` returning the wrong node as the "matched
    node" on a mid-edge partial match.

    This is a pure trie-logic bug with NO dependency on MLX buffer/COW
    semantics -- it reproduces deterministically with plain Python state.
    (The ``_copy_pooling_cache`` fix above addresses a real but separate,
    synthetically-unreproducible hazard; this is the confirmed root cause
    of the live symptom: a later request receiving a coherent, complete
    answer belonging to an earlier, UNRELATED request in the same run.)

    Root cause: when a query's prompt matches partway into an edge
    (``edge_match < child.edge_length``, i.e. the query diverges from an
    existing session's continuation before the end of that edge), the old
    code returned ``node`` -- the last FULLY-consumed ancestor -- as the
    "matched node" instead of ``child``, the node the walk actually reached.
    ``get_kv_cache`` then calls ``_pick_leaf_under(match_node)``, which
    picks the most-recently-used leaf anywhere in ``match_node``'s ENTIRE
    subtree by walking ``_is_ancestor``. When ``node`` has multiple
    children (any branch point -- including the root, which is guaranteed
    to have multiple children once 2+ unrelated sessions exist), this
    scope was far too wide: a totally unrelated session sharing ZERO
    tokens with the query beyond ``node``'s own depth could be picked as
    the donor for restoring non-sliceable (SSM/PoolingCache) layer state,
    purely because it happened to be the most recently touched leaf
    anywhere under that branch point.

    Fix: return ``child`` (the node whose ``edge_tokens`` the query
    actually partially matched) instead of ``node``. Every leaf reachable
    under ``child`` shares the full ``child.edge_tokens`` prefix by trie
    construction, which is a strict superset of the query's actual matched
    tokens -- so restricting the donor search to ``child``'s subtree
    guarantees the donor's own path agrees with the query up to the match
    point.
    """

    def test_donor_leaf_must_share_query_prefix_not_just_a_common_ancestor(self):
        from unittest.mock import MagicMock

        cache = KVPrefixCache(None)
        model = MagicMock()
        model.layers = [None, None, None]

        def make_layered_cache(num_tokens_kv: int, pool_tag: float):
            layers: list[object] = []
            for i in range(2):
                c = KVCache()
                k = mx.broadcast_to(
                    mx.arange(num_tokens_kv, dtype=mx.float32).reshape(
                        1, 1, num_tokens_kv, 1
                    ),
                    (1, 2, num_tokens_kv, 4),
                )
                c.keys = mx.array(k + i)
                c.values = mx.array(k + i + 0.5)
                c.offset = num_tokens_kv
                layers.append(c)
            pc = PoolingCache(ratio=4)
            pc._pool_storage = mx.full((1, 50, 8), pool_tag, dtype=mx.float32)
            pc._pool_offset = 50
            layers.append(CacheList(pc))
            return layers

        shared_len = 200

        # Task A: shares a long prefix with the upcoming query, tagged 111.
        prompt_a = mx.array(
            list(range(shared_len)) + list(range(9000, 9000 + 50)), dtype=mx.int32
        )
        cache_a = make_layered_cache(shared_len + 50, pool_tag=111.0)
        snap_a = snapshot_ssm_states(cache_a, token_count=shared_len)
        cache.add_kv_cache(prompt_a, cache_a, ssm_snapshots=[snap_a])

        # Task C: UNRELATED, shares zero tokens with the query, tagged 999.
        # Inserted last so it is the most-recently-used leaf in the whole
        # cache -- the condition that triggered the bug.
        prompt_c = mx.array(list(range(50000, 50000 + 30)), dtype=mx.int32)
        cache_c = make_layered_cache(30, pool_tag=999.0)
        snap_c = snapshot_ssm_states(cache_c, token_count=30)
        cache.add_kv_cache(prompt_c, cache_c, ssm_snapshots=[snap_c])

        # Query: a NEW task B, sharing the prefix with A, sharing nothing with C.
        prompt_b = mx.array(
            list(range(shared_len)) + list(range(7000, 7000 + 30)), dtype=mx.int32
        )
        result_cache, _remaining, _matched_leaf_id, _is_exact = cache.get_kv_cache(
            model, prompt_b
        )

        restored_layer = result_cache[2]
        inner = (
            restored_layer[0]
            if isinstance(restored_layer, CacheList)
            else restored_layer
        )
        assert inner is not None and inner._pool_storage is not None
        tag = float(inner._pool_storage[0, 0, 0].item())

        assert tag == 111.0, (
            f"Donor leaf's non-sliceable state came from the wrong session "
            f"(tag={tag}). Expected 111.0 (task A, which actually shares "
            f"the query's prefix), not 999.0 (task C, an unrelated session "
            f"that merely happened to be most-recently-used) -- this is the "
            f"cross-request contamination bug: _longest_prefix_match must "
            f"return the node whose edge the query actually partially "
            f"matched, not its parent."
        )


class TestPrefillSnapshotOffset:
    """Regression test for the ACTUAL 2026-07-28 cross-request contamination
    bug, round 3: ``prefill()`` (the local/serial prefill path) captured
    chunk-boundary SSM/PoolingCache snapshots with a ``token_count`` relative
    to the LOCAL call's ``prompt_tokens`` (which, on a partial prefix-cache
    hit, is only the REMAINING post-hit suffix -- starting at index 0),
    instead of the ABSOLUTE position in the full prompt.

    This bug survived the earlier ``_longest_prefix_match`` donor-scope fix
    (2026-07-28, commit ef579c37) because it lives entirely downstream of
    donor selection: the picked donor leaf genuinely DOES share the query's
    prefix (so the donor-integrity assertion in ``get_kv_cache`` never
    fires) -- the corruption is in WHICH SNAPSHOT gets chosen and restored
    for that leaf's non-sliceable layers. A snapshot mis-stamped with too
    small a ``token_count`` can get selected by
    ``_find_nearest_snapshot``/``_resolve_restore_position`` for a LATER,
    completely different request whose ``match_length`` happens to
    coincide with that wrong count -- restoring non-sliceable layer state
    that actually reflects a much deeper position in a PRIOR, unrelated
    request's own generation (well past the shared boilerplate boundary,
    into that other task's unique content). This produces the observed
    symptom: a request effectively resumes decoding from inside an
    unrelated earlier request's own answer, yielding a coherent, complete,
    correctly-formatted response to the WRONG task.

    The sibling ``remote_prefill()`` path already computed and applied this
    offset correctly (via its own ``start_pos`` parameter feeding
    ``final_offset``) -- this asymmetry between the two prefill paths is
    exactly what let this bug through the earlier fix's testing.

    Fix: ``prefill()`` gained a ``snapshot_offset`` parameter, threaded in
    by both call sites (``generate.py``'s ``mlx_generate`` and
    ``batch_generate.py``'s ``ExoBatchGenerator.submit``) as
    ``prefix_hit_length`` -- the exact number of tokens already served from
    cache before this call's local ``prompt_tokens`` begins. Every
    snapshot's ``token_count`` is now ``snapshot_offset + processed``,
    matching ``remote_prefill``'s existing (correct) absolute-position
    contract.

    This test exercises the underlying arithmetic directly via a fake
    model (no real MLX inference) by monkeypatching ``stream_generate``
    to drive ``prompt_progress_callback`` at known chunk boundaries,
    matching the pattern of ``TestMultiTurnSnapshotLeak`` above.
    """

    @staticmethod
    def _pooling_cache(p_len: int, ratio: int = 4) -> PoolingCache:
        pc = PoolingCache(ratio)
        pc._pool_storage = mx.zeros((1, max(p_len, 1), 8), dtype=mx.bfloat16)
        pc._pool_offset = p_len
        pc.buf_kv = mx.zeros((1, ratio, 8), dtype=mx.bfloat16)
        pc.buf_gate = mx.zeros((1, ratio, 8), dtype=mx.bfloat16)
        return pc

    @staticmethod
    def _rotating(num_tokens: int) -> RotatingKVCache:
        r = RotatingKVCache(max_size=4096)
        r.keys = mx.zeros((1, 2, max(num_tokens, 1), 4), dtype=mx.bfloat16)
        r.values = mx.zeros((1, 2, max(num_tokens, 1), 4), dtype=mx.bfloat16)
        r.offset = num_tokens
        r._idx = num_tokens
        return r

    def _dsv4_like_cache(self, num_tokens: int) -> list[CacheList]:
        return [CacheList(self._rotating(num_tokens), self._pooling_cache(1))]

    def test_snapshot_token_count_is_absolute_not_local_to_remaining_suffix(
        self, monkeypatch
    ):
        from unittest.mock import MagicMock

        import exo.worker.engines.mlx.generator.generate as generate_mod

        # A partial-hit call: the trie already served the first
        # PREFIX_HIT_LENGTH tokens, so `prompt_tokens` passed to prefill()
        # here is only the REMAINING suffix (starting at local index 0).
        prefix_hit_length = 18226  # matches production's shared boilerplate length
        remaining_len = 300
        chunk_size = 100

        remaining_tokens = mx.arange(remaining_len, dtype=mx.int32)
        cache = self._dsv4_like_cache(0)

        captured_processed: list[int] = []

        def fake_stream_generate(**kwargs):
            callback = kwargs["prompt_progress_callback"]
            prompt = kwargs["prompt"]
            total = int(prompt.shape[0])
            processed = 0
            while processed < total:
                step = min(chunk_size, total - processed)
                processed += step
                captured_processed.append(processed)
                callback(processed, total)
            # Yield exactly one token, matching stream_generate's real
            # contract for `for _ in _sg: break`.
            yield MagicMock(text="x", token=0)

        monkeypatch.setattr(generate_mod, "stream_generate", fake_stream_generate)
        monkeypatch.setattr(
            generate_mod, "_has_pipeline_communication_layer", lambda model: False
        )
        monkeypatch.setattr(
            generate_mod, "set_pipeline_prefill", lambda model, is_prefill: None
        )
        monkeypatch.setattr(
            generate_mod,
            "set_pipeline_queue_sends",
            lambda model, queue_sends: None,
        )

        model = MagicMock()

        _, _, snapshots = prefill(
            model,
            tokenizer=MagicMock(),
            sampler=MagicMock(),
            prompt_tokens=remaining_tokens,
            cache=cache,
            group=None,
            on_prefill_progress=None,
            distributed_prompt_progress_callback=None,
            prefill_step_size=10_000,  # keep it on the stream_generate path
            snapshot_offset=prefix_hit_length,
        )

        assert captured_processed, "fake stream_generate never called back"
        assert snapshots, "no snapshots captured"

        # Every captured snapshot's token_count must be the ABSOLUTE
        # position in the full prompt (offset + local progress), never
        # just the local progress through the remaining suffix alone.
        captured_local = set(captured_processed)
        for snap in snapshots:
            local_equivalent = snap.token_count - prefix_hit_length
            assert local_equivalent in captured_local, (
                f"snapshot token_count={snap.token_count} does not decode "
                f"to a real local processed value once the offset "
                f"({prefix_hit_length}) is subtracted -- got "
                f"local_equivalent={local_equivalent}, expected one of "
                f"{captured_local}"
            )
            # The specific regression: token_count must NOT equal the bare
            # local processed count (that was the bug -- offset dropped).
            assert snap.token_count not in captured_local or prefix_hit_length == 0, (
                f"snapshot token_count={snap.token_count} matches a LOCAL "
                f"processed value directly -- this is the bug: the "
                f"snapshot_offset ({prefix_hit_length}) was not applied, "
                f"so this snapshot's token_count is wrong by exactly "
                f"{prefix_hit_length} relative to the trie's absolute "
                f"token positions."
            )
