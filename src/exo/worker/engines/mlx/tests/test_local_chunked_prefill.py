"""Tests for LocalChunkedPrefill (decode-during-prefill chunk driver).

Uses a tiny random-weight mlx_lm Llama model (CPU/Metal, no checkpoint load):
the driver's job is to reproduce prefill()'s single-rank cache/snapshot
contract while advancing one chunk per call.  These tests pin chunk cadence,
progress callbacks, snapshot retention/offset, and that decoding from the
driver's cache yields the same tokens as decoding from a full-prompt prefill.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.utils
import pytest
from mlx_lm.generate import BatchGenerator as MlxBatchGenerator
from mlx_lm.models.llama import Model as LlamaModel
from mlx_lm.models.llama import ModelArgs
from mlx_lm.sample_utils import make_sampler

from exo.worker.engines.mlx.cache import CacheSnapshot
from exo.worker.engines.mlx.generator import generate as gen_mod
from exo.worker.engines.mlx.generator.generate import LocalChunkedPrefill

_ARGS = ModelArgs(
    model_type="llama",
    hidden_size=64,
    num_hidden_layers=2,
    intermediate_size=128,
    num_attention_heads=2,
    num_key_value_heads=1,
    rms_norm_eps=1e-6,
    vocab_size=256,
    rope_theta=10000.0,
    tie_word_embeddings=True,
)


def _random_model(seed: int) -> LlamaModel:
    mx.random.seed(seed)
    model = LlamaModel(_ARGS)
    params = model.parameters()
    new_params = mlx.utils.tree_map(
        lambda p: (
            mx.random.normal(shape=p.shape, dtype=p.dtype)
            if isinstance(p, mx.array)
            else p
        ),
        params,
    )
    model.update(new_params)
    mx.eval(model.parameters())
    return model


def _prompt(n: int) -> mx.array:
    return mx.array([(i * 7 + 3) % 256 for i in range(n)], dtype=mx.int32)


def _first_generation_token(
    model: LlamaModel,
    prompt_tokens: list[int],
    cache: list[object] | None,
    *,
    prefill_step_size: int,
) -> tuple[int, int]:
    """Insert ``prompt_tokens`` into mlx-lm's BatchGenerator and return the
    first two generated tokens (finish_reason="length", max_tokens=3)."""
    gen = MlxBatchGenerator(model=model, prefill_step_size=prefill_step_size)
    gen.insert(
        prompts=[prompt_tokens],
        max_tokens=[3],
        caches=[cache] if cache is not None else None,
        samplers=[make_sampler(temp=0.0)],
        logits_processors=[[]],
    )
    tokens: list[int] = []
    for _ in range(32):
        _prompt_responses, responses = gen.next()
        for resp in responses:
            tokens.append(int(resp.token))
            if len(tokens) == 2:
                return tokens[0], tokens[1]
    raise AssertionError("BatchGenerator produced no tokens")


def test_advances_one_chunk_per_call_with_progress() -> None:
    model = _random_model(1)
    prompt = _prompt(11)  # full prompt: 11 tokens -> prefill inputs 10
    cache = model.make_cache()
    seen: list[tuple[int, int]] = []
    driver = LocalChunkedPrefill(
        model,
        prompt[:-1],
        cache,
        None,
        on_prefill_progress=lambda processed, total: seen.append((processed, total)),
        prefill_step_size=4,
    )
    # Construction fires the initial (0, total) progress, like generate_step.
    assert seen == [(0, 10)]
    assert driver.num_tokens == 10

    assert driver.advance(4) is False
    assert seen[-1] == (4, 10)
    assert driver.advance(4) is False
    assert seen[-1] == (8, 10)

    # Third call consumes the last chunk (1 token) + the held-back token.
    assert driver.advance(4) is True
    assert seen == [(0, 10), (4, 10), (8, 10), (9, 10), (10, 10)]

    tps, n, snapshots = driver.result()
    assert n == 10
    assert tps > 0.0
    assert snapshots == []
    # prefill() leaves the cache at len(full prompt) - 2 tokens.
    assert int(cache[0].offset) == 9
    # Idempotent once done.
    assert driver.advance(4) is True
    assert driver.result() == (tps, n, snapshots)


def test_cache_matches_reference_chunk_loop() -> None:
    prompt = _prompt(13)
    prompt_inputs = prompt[:-1]  # 12 tokens

    model_driver = _random_model(5)
    model_ref = _random_model(5)  # identical weights
    cache_driver = model_driver.make_cache()
    driver = LocalChunkedPrefill(
        model_driver, prompt_inputs, cache_driver, None, prefill_step_size=3
    )
    while not driver.advance(3):
        pass

    cache_ref = model_ref.make_cache()
    processed = 0
    total = len(prompt_inputs)
    while total - processed > 1:
        n = min(3, total - processed - 1)
        model_ref(prompt_inputs[processed : processed + n][None], cache=cache_ref)
        mx.eval([c.state for c in cache_ref])
        processed += n
    model_ref(prompt_inputs[processed:][None], cache=cache_ref)
    mx.eval([c.state for c in cache_ref])
    for c in cache_ref:
        c.trim(1)

    assert len(cache_driver) == len(cache_ref) == 2
    for entry_driver, entry_ref in zip(cache_driver, cache_ref, strict=True):
        assert int(entry_driver.offset) == int(entry_ref.offset) == 11
        assert mx.allclose(
            entry_driver.keys[:, :, : entry_driver.offset, :],
            entry_ref.keys[:, :, : entry_ref.offset, :],
        ).item()
        assert mx.allclose(
            entry_driver.values[:, :, : entry_driver.offset, :],
            entry_ref.values[:, :, : entry_ref.offset, :],
        ).item()


def test_decoding_from_driver_cache_matches_full_prompt_prefill() -> None:
    model = _random_model(9)
    prompt = _prompt(12)

    cache = model.make_cache()
    driver = LocalChunkedPrefill(model, prompt[:-1], cache, None, prefill_step_size=5)
    while not driver.advance(5):
        pass

    # exo's submit() inserts last_tokens = prompt_tokens[-2:] with this cache.
    tok_a0, tok_a1 = _first_generation_token(
        model, prompt[-2:].tolist(), cache, prefill_step_size=512
    )
    # Reference: mlx-lm native chunked prefill of the full prompt.
    tok_b0, tok_b1 = _first_generation_token(
        model, prompt.tolist(), None, prefill_step_size=4
    )
    assert (tok_a0, tok_a1) == (tok_b0, tok_b1)


def test_snapshots_follow_prefill_retention_and_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gen_mod, "has_non_kv_caches", lambda _cache: True)

    snapshot_calls: list[int] = []

    def _fake_snapshot(cache: object, token_count: int) -> CacheSnapshot:
        snapshot_calls.append(token_count)
        return CacheSnapshot(states=[None] * len(cache), token_count=token_count)  # type: ignore[arg-type]

    monkeypatch.setattr(gen_mod, "snapshot_ssm_states", _fake_snapshot)

    model = _random_model(3)
    prompt = _prompt(14)  # prefill inputs: 13 tokens, offset starts at 100
    cache = model.make_cache()
    driver = LocalChunkedPrefill(
        model,
        prompt[:-1],
        cache,
        None,
        prefill_step_size=5,
        snapshot_offset=100,
    )
    while not driver.advance(5):
        pass
    _tps, n, snapshots = driver.result()
    assert n == 13
    # prefill() keeps _SNAPSHOT_RETENTION=2 chunk snapshots and returns all
    # but the last: the snapshot at the post-trim cache offset (num_tokens-1).
    assert [s.token_count for s in snapshots] == [100 + 12]
    assert [s.token_count for s in driver.snapshots] == [100 + 12]
    # Intermediate 512-token chunks must NOT deep-copy the QSA/indexer state:
    # only the retained last-chunk boundary and the final position are taken.
    assert snapshot_calls == [100 + 12, 100 + 13]


@pytest.mark.parametrize(
    "places,chunks",
    [([7], [5, 2, 5]), ([5], [5, 5, 2]), ([], [5, 5, 2]), ([7, 3], [3, 4, 5])],
)
def test_snapshots_at_given_places(
    places: list[int], chunks: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The place where this prompt leaves a cached one, for the next one that does."""
    monkeypatch.setattr(gen_mod, "has_non_kv_caches", lambda _cache: True)
    monkeypatch.setattr(
        gen_mod,
        "snapshot_ssm_states",
        lambda cache, n: CacheSnapshot(states=[None] * len(cache), token_count=n),  # type: ignore[arg-type]
    )
    done = [0]
    driver = LocalChunkedPrefill(
        _random_model(3),
        _prompt(14)[:-1],
        _random_model(3).make_cache(),
        None,
        on_prefill_progress=lambda processed, _total: done.append(processed),
        prefill_step_size=5,
        snapshot_offset=100,
        snapshots_at=places,
    )
    while not driver.advance():
        pass
    read = [b - a for a, b in zip(done[1:], done[2:], strict=False)]
    assert read == [*chunks, 1]
    marked = [100 + place for place in sorted(places)]
    assert [s.token_count for s in driver.result()[2]] == [*marked, 112]


def test_zero_token_prompt_finishes_immediately() -> None:
    model = _random_model(4)
    prompt = _prompt(1)  # full prompt 1 token -> prompt_inputs empty
    cache = model.make_cache()
    driver = LocalChunkedPrefill(model, prompt[:-1], cache, None, prefill_step_size=4)
    assert driver.advance(4) is True
    tps, n, snapshots = driver.result()
    assert n == 0
    assert snapshots == []
    assert tps == 0.0
