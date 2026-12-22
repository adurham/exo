"""Offline tests for the Qwen4-MoE MTP speculative path in exo's MLX engine.

Uses a tiny randomly-initialised Qwen4-MoE target + MTP drafter; no real
weights are loaded.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.qwen4_exp_mtp import Model as MTPModel
from mlx_lm.models.qwen4_exp_mtp import ModelArgs as MTPArgs
from mlx_lm.models.qwen4_moe import Model as TargetModel
from mlx_lm.models.qwen4_moe import ModelArgs as TargetArgs

from exo.worker.engines.mlx.speculative.qwen4_mtp import (
    Qwen4MTPBatchGenerator,
    Qwen4MTPPredictor,
    _speculative_walk,
    build_qwen4_mtp_generator,
    is_qwen4_moe_model,
    resolve_qwen4_draft_model_path,
)

TINY_CONFIG = dict(
    hidden_size=64,
    num_hidden_layers=4,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=32,
    linear_num_value_heads=4,
    linear_num_key_heads=2,
    linear_key_head_dim=32,
    linear_value_head_dim=32,
    linear_conv_kernel_dim=4,
    num_experts=4,
    num_experts_per_tok=2,
    shared_expert_intermediate_size=16,
    moe_intermediate_size=16,
    rms_norm_eps=1e-6,
    vocab_size=64,
    max_position_embeddings=128,
    hc_count=4,
    hc_lowrank=8,
    full_attention_interval=4,
    ple_layer_ids=[2],
    ple_embed_dim=32,
    ple_conv_kernel_size=4,
    ngram_size=3,
    heads_per_ngram=2,
    ngram_vocab_size_base=64,
    make_ngram_vocab_size_divisible_by=16,
    split_ngram_parts=4,
    seed=1234,
    indexer_n_heads=2,
    indexer_kv_heads=1,
    indexer_head_dim=32,
    indexer_budget=8,
    indexer_compress_ratio=4,
    output_gate_type="sigmoid",
    hidden_act="silu",
    norm_topk_prob=True,
    eos_token_id=5,
    tie_word_embeddings=False,
    attention_bias=False,
    rope_parameters={
        "type": "default",
        "mrope_section": [11, 11, 10],
        "rope_theta": 10000,
        "partial_rotary_factor": 0.25,
    },
)


def _build_pair(target_seed: int, drafter_seed: int):
    mx.random.seed(target_seed)
    target = TargetModel(TargetArgs(model_type="qwen4_moe", **TINY_CONFIG))
    target.eval()
    mx.eval(target.parameters())
    mx.random.seed(drafter_seed)
    drafter = MTPModel(
        MTPArgs(model_type="qwen4_exp_mtp", **TINY_CONFIG, block_size=4)
    )
    drafter.eval()
    mx.eval(drafter.parameters())
    return target, drafter


def _plain_greedy(target, prompt: list[int], max_tokens: int) -> list[int]:
    cache = target.make_cache()
    tokens = []
    nxt = mx.array([prompt], dtype=mx.int32)
    for _ in range(max_tokens):
        logits = target(nxt, cache=cache)
        nxt = mx.argmax(logits[:, -1, :], axis=-1)[:, None]
        mx.eval(nxt)
        tokens.append(int(nxt.item()))
    return tokens


def _run_generator(gen: Qwen4MTPBatchGenerator, prompt: list[int], max_tokens: int):
    uids = gen.insert(
        prompts=[prompt], max_tokens=[max_tokens], caches=[gen.model.make_cache()]
    )
    assert len(uids) == 1
    uid = uids[0]
    out: list[int] = []
    for _ in range(500):
        prompt_responses, generation_responses = gen.next()
        for response in generation_responses:
            if response.uid == uid:
                out.append(response.token)
        if (
            not gen._unprocessed_sequences
            and not gen._prompt_batch.uids
            and not gen._generation_batch.uids
            and not prompt_responses
            and not generation_responses
        ):
            break
    return out


def test_qwen4_mtp_generator_matches_plain_decode():
    target, drafter = _build_pair(7, 123)
    predictor = Qwen4MTPPredictor(drafter, target)
    gen = Qwen4MTPBatchGenerator(
        model=target,
        mtp_predictor=predictor,
        gamma=3,
        temp=0.0,
        stop_tokens=[[999]],
        prefill_step_size=16,
    )
    prompt = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2]
    generated = _run_generator(gen, prompt, 8)
    plain = _plain_greedy(target, prompt, 8)
    assert generated == plain
    stats = getattr(gen, "_accept_stats", None)
    assert stats is not None and stats["proposed"] > 0


def test_qwen4_mtp_prefill_hooks_and_acceptance():
    target, drafter = _build_pair(7, 3)
    predictor = Qwen4MTPPredictor(drafter, target)
    gen = Qwen4MTPBatchGenerator(
        model=target,
        mtp_predictor=predictor,
        gamma=3,
        temp=0.0,
        stop_tokens=[[999]],
        prefill_step_size=16,
    )
    prompt = [7] * 12
    hidden_width = TINY_CONFIG["hc_count"] * TINY_CONFIG["hidden_size"]

    # Simulate exo's submit() prompt prefill: the hidden capture fills
    # _captured["prompt_pre_norm"], then mtp.predict() advances the drafter.
    pre_cache = target.make_cache()
    mx.eval(target(mx.array([prompt[:-1]], dtype=mx.int32), cache=pre_cache))
    prompt_pre_norm = gen._captured.get("prompt_pre_norm")
    assert prompt_pre_norm is not None
    assert prompt_pre_norm.shape[-1] == hidden_width
    s_pre = prompt_pre_norm.shape[1]
    gen.mtp.reset_cache()
    gen.mtp.predict(
        prompt_pre_norm[:, :-1],
        mx.array([prompt[1:s_pre]], dtype=mx.int32),
    )
    expected_offset = s_pre - 1
    assert gen.mtp.drafter._cache[0].offset == expected_offset

    # Per-uid snapshot/restore is what lets a second submitted request
    # prefill without destroying this request's draft cache.
    gen.mtp.snapshot_for_uid(42)
    gen.mtp.reset_cache()
    assert gen.mtp.drafter._cache[0].offset == 0
    assert gen.mtp.restore_for_uid(42)
    assert gen.mtp.drafter._cache[0].offset == expected_offset
    gen.mtp.drop_snapshot(42)
    assert not gen.mtp.restore_for_uid(42)

    # Acceptance > 0 on a repetitive prompt (same seeds as the mlx-lm test).
    gen2 = Qwen4MTPBatchGenerator(
        model=target,
        mtp_predictor=predictor,
        gamma=3,
        temp=0.0,
        stop_tokens=[[999]],
        prefill_step_size=16,
    )
    generated = _run_generator(gen2, prompt, 24)
    plain = _plain_greedy(target, prompt, 24)
    assert generated == plain
    stats = getattr(gen2, "_accept_stats", None)
    assert stats is not None
    assert stats["accepted"] > 0
    assert sum(drafter.accept_lens) > 0


def test_build_qwen4_mtp_generator_env_gating(monkeypatch, tmp_path):
    target, drafter = _build_pair(7, 123)
    monkeypatch.delenv("EXO_QWEN4_DRAFT_MODEL", raising=False)
    monkeypatch.delenv("EXO_QWEN4_MTP_DRAFT_MODEL", raising=False)

    # Default (EXO_SPECULATIVE=0) path never builds a speculative generator.
    monkeypatch.setenv("EXO_SPECULATIVE", "0")
    assert build_qwen4_mtp_generator(target, stop_tokens=[[999]]) is None

    monkeypatch.setenv("EXO_SPECULATIVE", "1")
    # No drafter path configured.
    assert build_qwen4_mtp_generator(target, stop_tokens=[[999]]) is None
    # Nonexistent path.
    monkeypatch.setenv("EXO_QWEN4_DRAFT_MODEL", str(tmp_path / "missing"))
    assert build_qwen4_mtp_generator(target, stop_tokens=[[999]]) is None
    assert resolve_qwen4_draft_model_path() is None

    # A real (tiny) drafter directory works through the env knob.
    drafter_dir = tmp_path / "drafter"
    drafter_dir.mkdir()
    mx.save_safetensors(
        str(drafter_dir / "model.safetensors"),
        dict(tree_flatten(drafter.parameters())),
    )
    (drafter_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp_mtp",
                "text_config": {"model_type": "qwen4_moe_text", **TINY_CONFIG},
                "block_size": 2,
                "tie_word_embeddings": False,
            }
        )
    )
    monkeypatch.setenv("EXO_QWEN4_DRAFT_MODEL", str(drafter_dir))
    assert resolve_qwen4_draft_model_path() == str(drafter_dir)
    built = build_qwen4_mtp_generator(
        target, stop_tokens=[[999]], prefill_step_size=16
    )
    assert isinstance(built, Qwen4MTPBatchGenerator)

    # Non-Qwen4 models are rejected by the selector.
    other = SimpleNamespace(args=SimpleNamespace(model_type="qwen3_5_moe"))
    assert build_qwen4_mtp_generator(other, stop_tokens=[[999]]) is None


def test_is_qwen4_moe_model():
    target, _ = _build_pair(7, 123)
    assert is_qwen4_moe_model(target)
    assert is_qwen4_moe_model(SimpleNamespace(args=SimpleNamespace(model_type="qwen4_moe")))
    assert not is_qwen4_moe_model(
        SimpleNamespace(args=SimpleNamespace(model_type="qwen3_5_moe"))
    )
    assert not is_qwen4_moe_model(SimpleNamespace(args=None, model=None))


def test_speculative_walk_single_sync_accept_path():
    """Greedy acceptance converts draft/target to host lists once each."""

    class _FakeTokens:
        def __init__(self, values):
            self.values = values
            self.shape = (1, len(values))
            self.tolist_calls = 0

        def reshape(self, *_shape):
            return self

        def tolist(self):
            self.tolist_calls += 1
            return list(self.values)

    draft = _FakeTokens([11, 12, 13])
    target = _FakeTokens([11, 12, 99, 7])
    accepted, new_tokens = _speculative_walk(draft, target, budget=4)
    assert accepted == 2
    assert new_tokens == [11, 12, 99]
    # One host conversion per tensor (one sync point), no per-position .item().
    assert draft.tolist_calls == 1
    assert target.tolist_calls == 1
    # Budget truncation mirrors the fork walk.
    accepted, new_tokens = _speculative_walk(
        _FakeTokens([1, 2, 3]), _FakeTokens([1, 2, 3, 4]), budget=2
    )
    assert accepted == 3 and new_tokens == [1, 2]
