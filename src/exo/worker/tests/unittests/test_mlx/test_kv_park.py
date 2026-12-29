"""KV park: an evicted leaf is written to SSD and comes back when its chat continues."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx_lm.models.qwen4_moe import QSAKVCache, Qwen4LinearCache

from exo.worker.engines.mlx.cache import KVPrefixCache, snapshot_ssm_states
from exo.worker.engines.mlx.kv_park import decode_states, encode_states


def _qsa_cache(offset: int, head_dim: int = 8, kv_dim: int = 4) -> QSAKVCache:
    cache = QSAKVCache()
    if offset:
        cache.update_indexer(
            mx.zeros((1, offset, head_dim), dtype=mx.float32),
            mx.arange(offset, dtype=mx.int32)[None],
        )
        new = mx.full((1, 2, offset, kv_dim), 1.0, dtype=mx.float32)
        cache.update_and_fetch(new, new)
    return cache


def _linear_cache(offset: int) -> Qwen4LinearCache:
    cache = Qwen4LinearCache(size=2)
    if offset:
        cache.cache[0] = mx.zeros((1, offset, 3), dtype=mx.float32)
        cache.cache[1] = mx.zeros((1, 4, 3), dtype=mx.float32)
    return cache


@pytest.fixture
def park_env(tmp_path, monkeypatch):
    monkeypatch.setenv("EXO_KV_PARK_DIR", str(tmp_path))
    monkeypatch.setenv("EXO_KV_PARK_MIN_TOKENS", "1")
    monkeypatch.setenv("EXO_KV_PARK_MAX_GB", "1")
    monkeypatch.setenv("EXO_KV_PARK_ASYNC", "0")  # tests want the write done on return
    return tmp_path


class TestKVPark:
    def test_state_roundtrip_through_arrays(self, tmp_path):
        states = [_qsa_cache(4), _linear_cache(4)]
        arrays, meta = encode_states(states)
        assert any(k.startswith("L0_") for k in arrays)
        assert any(k.startswith("L1_") for k in arrays)
        back = decode_states(arrays, meta)
        assert isinstance(back[0], QSAKVCache) and isinstance(back[1], Qwen4LinearCache)
        assert int(back[0].offset) == 4
        assert int(back[0].index_keys.shape[1]) == 4
        assert int(back[1].cache[0].shape[1]) == 4

    def test_evicted_leaf_is_parked_and_comes_back(self, park_env):
        pc = KVPrefixCache(None, max_sessions=1, park_tag="test/model")
        model = SimpleNamespace(
            layers=[None, None],
            make_cache=lambda: [_qsa_cache(0), _linear_cache(0)],
        )

        # turn 1: chat A (10 tokens)
        a = mx.array(list(range(1, 11)), dtype=mx.int32)
        full = [_qsa_cache(10), _linear_cache(10)]
        pc.add_kv_cache(a, full, [snapshot_ssm_states(full, 10)])

        # turn 2: another chat B evicts A (cap 1) -> A is parked on disk
        b = mx.array(list(range(100, 110)), dtype=mx.int32)
        full_b = [_qsa_cache(10), _linear_cache(10)]
        pc.add_kv_cache(b, full_b, [snapshot_ssm_states(full_b, 10)])
        assert pc._park is not None
        assert [e["ntok"] for e in pc._park.entries()] == [10]
        parked_a = {e["file"] for e in pc._park.entries()}

        # turn 3: chat A continues with 2 more tokens -> unparked, only 2 left to prefill
        a2 = mx.array(list(range(1, 11)) + [50, 51], dtype=mx.int32)
        cache, remaining, matched, _ = pc.get_kv_cache(model, a2)
        assert matched is not None
        assert int(remaining.shape[0]) == 2
        assert isinstance(cache[0], QSAKVCache)
        assert int(cache[0].offset) == 10
        assert cache[0].index_keys is not None
        assert int(cache[0].index_keys.shape[1]) == 10
        # A's file was consumed; B (evicted to make room for the unparked A) is parked instead
        assert all(e["file"] not in parked_a for e in pc._park.entries())

    def test_park_is_skipped_without_a_tag(self, park_env):
        pc = KVPrefixCache(None, max_sessions=1)
        assert pc._park is None
        assert not any(park_env.iterdir())

    def test_partial_prefix_restores_deepest_snapshot_below_it(self, park_env):
        """A next prompt that only shares a prefix (e.g. its tokenization changes a few
        tokens before the end) restores the deepest snapshot at or below the common prefix."""
        pc = KVPrefixCache(None, max_sessions=1, park_tag="test/model")
        model = SimpleNamespace(
            layers=[None, None],
            make_cache=lambda: [_qsa_cache(0), _linear_cache(0)],
        )
        a = mx.array(list(range(1, 11)), dtype=mx.int32)  # 10 tokens
        full = [_qsa_cache(10), _linear_cache(10)]
        snap4 = snapshot_ssm_states([_qsa_cache(4), _linear_cache(4)], 4)
        pc.add_kv_cache(a, full, [snap4])
        b = mx.array(list(range(100, 110)), dtype=mx.int32)
        fb = [_qsa_cache(10), _linear_cache(10)]
        pc.add_kv_cache(b, fb, [snapshot_ssm_states(fb, 10)])  # evicts A -> parked

        # shares 8 tokens with A, then diverges (like the last tokens of a prompt changing)
        c = mx.array(list(range(1, 9)) + [77, 78], dtype=mx.int32)
        cache, remaining, matched, _ = pc.get_kv_cache(model, c)
        assert matched is not None
        assert int(cache[0].offset) == 4
        assert int(remaining.shape[0]) == 6

    def test_byte_cap_evicts_without_a_session_cap(self, park_env):
        pc = KVPrefixCache(None, park_tag="test/model")  # no session cap: bytes bound it
        a = mx.array(list(range(1, 11)), dtype=mx.int32)
        fa = [_qsa_cache(10), _linear_cache(10)]
        pc.add_kv_cache(a, fa, [snapshot_ssm_states(fa, 10)])
        size = pc._total_bytes()
        b = mx.array(list(range(100, 110)), dtype=mx.int32)
        fb = [_qsa_cache(10), _linear_cache(10)]
        pc.add_kv_cache(b, fb, [snapshot_ssm_states(fb, 10)])
        assert len(pc._leaves) == 2
        pc._max_bytes = size
        pc._evict_if_needed()
        assert len(pc._leaves) <= 1

    def test_park_reads_the_deepest_snapshot_not_leaf_layer_caches(self, park_env):
        """A grown leaf's leaf_layer_caches keeps old recurrent-layer objects
        (_extend_leaf_suffix does not refresh them): the park base must be the deepest
        snapshot, all layers at one depth."""
        pc = KVPrefixCache(None, max_sessions=1, park_tag="test/model")
        a = mx.array(list(range(1, 11)), dtype=mx.int32)
        full = [_qsa_cache(10), _linear_cache(10)]
        snap10 = snapshot_ssm_states(full, 10)
        leaf_id = pc.add_kv_cache(a, full, [snap10])
        leaf = pc._leaves[leaf_id]
        leaf.leaf_layer_caches = [_qsa_cache(4), _linear_cache(4)]  # stale objects, depth 4
        b = mx.array(list(range(100, 110)), dtype=mx.int32)
        fb = [_qsa_cache(10), _linear_cache(10)]
        pc.add_kv_cache(b, fb, [snapshot_ssm_states(fb, 10)])  # evicts A -> parked
        entry = pc._park.entries()[0]
        assert entry["ntok"] == 10 and entry["depths"] == [10]
        loaded = pc._park.load(entry)
        assert loaded is not None
        states, snaps = loaded
        assert int(states[0].offset) == 10
        assert [d for d, _ in snaps] == [10]

    def test_async_park_and_prepark_write_in_the_background(self, park_env, monkeypatch):
        import time as _time

        monkeypatch.setenv("EXO_KV_PARK_ASYNC", "1")
        pc = KVPrefixCache(None, max_sessions=None, park_tag="test/model")  # no eviction
        a = mx.array(list(range(1, 11)), dtype=mx.int32)
        fa = [_qsa_cache(10), _linear_cache(10)]
        pc.add_kv_cache(a, fa, [snapshot_ssm_states(fa, 10)])
        b = mx.array(list(range(100, 110)), dtype=mx.int32)
        fb = [_qsa_cache(10), _linear_cache(10)]
        pc.add_kv_cache(b, fb, [snapshot_ssm_states(fb, 10)])  # prepark of A spawns here
        deadline = _time.time() + 5
        while _time.time() < deadline and not pc._park.entries():
            _time.sleep(0.02)
        assert pc._park.entries(), "prepark thread wrote nothing"
        assert len(pc._leaves) == 2  # nothing was evicted: prepark only copies to disk

    def test_fingerprint_for_dir_changes_with_the_checkpoint(self, tmp_path):
        from exo.worker.engines.mlx.kv_park import fingerprint_for_dir

        d = tmp_path / "m"
        d.mkdir()
        (d / "model-00001.safetensors").write_bytes(b"x" * 10)
        (d / "config.json").write_text("{}")
        f1 = fingerprint_for_dir(str(d), "kv_bits=None")
        assert f1 == fingerprint_for_dir(str(d), "kv_bits=None")
        assert f1 != fingerprint_for_dir(str(d), "kv_bits=8")
        (d / "model-00001.safetensors").write_bytes(b"x" * 11)
        assert fingerprint_for_dir(str(d), "kv_bits=None") != f1
