"""Qwen4-MoE native MTP speculative decode glue for the exo MLX engine.

The Qwen4 MTP head lives in ``mlx_lm.models.qwen4_exp_mtp`` (registered as
model type ``qwen4_exp_mtp``).  This module adapts it to the exo
``BatchGenerator`` speculative path:

* :class:`Qwen4MTPPredictor` wraps the loaded drafter and provides the
  interface exo's ``submit()`` prefill hook and generator expect
  (``reset_cache``, ``predict``, ``snapshot_for_uid``, ``draft_tokens``,
  ``accept_verified_tokens``).
* :class:`Qwen4MTPBatchGenerator` reuses ``MTPBatchGenerator``'s buffering and
  response bookkeeping and implements the Qwen4 verify/accept cycle with
  ``Qwen4VerifyTransaction`` (QSA KV trim + linear-attention cache rollback).

The drafter directory is supplied via the ``EXO_QWEN4_DRAFT_MODEL`` env var
(``~/.exo/models/qwen4-35b-a3b-oQ8e-mtp-drafter`` for the current Qwen4-35B
checkpoints).  With ``EXO_SPECULATIVE=0`` (the default) none of this code is
imported or executed.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import mlx.core as mx
from loguru import logger
from mlx_lm.generate import GenerationBatch
from mlx_lm.models.linear import native_batch_linear
from mlx_lm.models.quantized_verifier import decode_quantized_argmax
from mlx_lm.models.speculative_cache import (
    abort_speculative_round,
    commit_speculative_round,
)

from .mtp_batch_generator import MTPBatchGenerator

DEFAULT_QWEN4_GAMMA = 3
DEFAULT_QWEN4_TEMP = 0.0
DEFAULT_QWEN4_ALPHA = 1.0


# ---------------------------------------------------------------------------
# Fork MTP driver helpers (ported from mlx_vlm v0.8.3+adurham.9
# speculative/mtp.py + speculative/common.py)
# ---------------------------------------------------------------------------


class _MTPVerifyResult:
    __slots__ = (
        "hidden",
        "shared_kv_states",
        "target_tokens",
        "rollback_state",
        "committed_shared_kv",
    )

    def __init__(self, hidden, shared_kv_states=None, target_tokens=None, rollback_state=None):
        self.hidden = hidden
        self.shared_kv_states = shared_kv_states or {}
        self.target_tokens = target_tokens
        self.rollback_state = rollback_state
        self.committed_shared_kv = None

    def abort(self):
        abort_speculative_round(self.rollback_state)

    def commit(self, model, caches, accepted, block_size):
        shared_kv = getattr(model, "shared_kv_from_cache", None)
        if callable(shared_kv):
            self.shared_kv_states = {}
        commit_speculative_round(
            model, caches, self.rollback_state, accepted, block_size
        )
        if callable(shared_kv):
            self.committed_shared_kv = shared_kv(caches)


def _mtp_verify_without_logits(lm, verify_input, prompt_cache):
    verify_hidden = getattr(lm, "speculative_verify_hidden", None)
    if callable(verify_hidden):
        result = verify_hidden(verify_input, prompt_cache)
        if isinstance(result, tuple):
            if len(result) == 3:
                hidden, shared_kv_states, gdn_states = result
            elif len(result) == 2:
                hidden, shared_kv_states = result
                gdn_states = None
            else:
                raise ValueError(
                    "speculative_verify_hidden() must return "
                    "(hidden, shared_kv_states) or "
                    "(hidden, shared_kv_states, gdn_states)."
                )
        else:
            hidden = result
            shared_kv_states = {}
            gdn_states = None
        return _MTPVerifyResult(
            hidden=hidden,
            shared_kv_states=shared_kv_states or {},
            rollback_state=gdn_states,
        )
    return None


def _mtp_verify_with_model_method(lm, verify_input, prompt_cache, sampler):
    verify_logits = getattr(lm, "speculative_verify_logits", None)
    if not callable(verify_logits):
        return None
    result = verify_logits(verify_input, prompt_cache, sampler)
    if not isinstance(result, tuple) or len(result) != 4:
        raise ValueError(
            "speculative_verify_logits() must return "
            "(hidden, shared_kv_states, gdn_states, target_tokens)."
        )
    hidden, shared_kv_states, gdn_states, target_tokens = result
    return _MTPVerifyResult(
        hidden=hidden,
        shared_kv_states=shared_kv_states or {},
        target_tokens=target_tokens,
        rollback_state=gdn_states,
    )


def _mtp_logits_from_hidden(lm, hidden):
    project = getattr(lm, "speculative_logits_from_hidden", None)
    if project is None:
        project = getattr(lm, "logits_from_hidden", None)
    if project is not None:
        return project(hidden)
    head = getattr(lm, "lm_head", None)
    if head is None:
        head = lm.model.embed_tokens.as_linear
    return native_batch_linear(head, hidden)


def _mtp_verify_target(
    lm,
    verify_input,
    prompt_cache,
    sampler=None,
    *,
    sample_target_tokens: bool = True,
):
    result = None
    try:
        if sample_target_tokens:
            argmax_from_hidden = getattr(lm, "speculative_argmax_from_hidden", None)
            if callable(argmax_from_hidden):
                result = _mtp_verify_without_logits(lm, verify_input, prompt_cache)
                if result is not None:
                    target_tokens = argmax_from_hidden(result.hidden)
                    if target_tokens is None:
                        project = getattr(lm, "speculative_logits_from_hidden", None)
                        if not callable(project):
                            raise RuntimeError(
                                "Target argmax fallback requires hidden-to-logits projection."
                            )
                        target_tokens = sampler(project(result.hidden))
                    result.target_tokens = target_tokens
                    return result

            result = _mtp_verify_with_model_method(
                lm, verify_input, prompt_cache, sampler
            )
            if result is not None:
                return result

        if hasattr(lm, "speculative_logits_from_hidden"):
            result = _mtp_verify_without_logits(lm, verify_input, prompt_cache)
            if result is not None:
                return result

        raise RuntimeError(
            "Qwen4 target does not expose a speculative verify entry point"
        )
    except BaseException:
        if result is not None:
            result.abort()
        raise


def _mtp_draft_hidden(lm, hidden):
    prepare = getattr(lm, "speculative_draft_hidden", None)
    return prepare(hidden) if callable(prepare) else hidden


def _speculative_walk(draft_tokens, target_tokens, budget):
    """Exact-greedy speculative-decoding walk (fork common._speculative_walk)."""
    n_draft = int(draft_tokens.shape[1])
    draft_row = draft_tokens.reshape(-1).tolist()[:n_draft]
    target_row = target_tokens.reshape(-1).tolist()

    accepted = n_draft
    for i, (draft_tok, target_tok) in enumerate(zip(draft_row, target_row)):
        if draft_tok != target_tok:
            accepted = i
            break

    new_tokens = draft_row[:accepted] + target_row[accepted : accepted + 1]
    return accepted, new_tokens[:budget]


def _mtp_acceptance_walk(lm, verify, draft_tokens, sampler, budget):
    if verify.target_tokens is not None:
        mx.async_eval(verify.target_tokens, verify.hidden)
        return _speculative_walk(draft_tokens, verify.target_tokens, budget)
    # Deferred greedy walk: project target logits one position at a time only
    # until rejection (ports _speculative_walk_deferred_greedy).
    mx.async_eval(verify.hidden)
    n_draft = int(draft_tokens.shape[1])
    draft_list = [int(x) for x in draft_tokens.reshape(-1).tolist()]
    accepted = 0
    new_tokens = []
    for pos in range(n_draft + 1):
        logits = _mtp_logits_from_hidden(lm, verify.hidden[:, pos : pos + 1, :])
        if logits.ndim == 3 and logits.shape[1] == 1:
            logits = logits[:, 0, :]
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        target_token = mx.argmax(logprobs, axis=-1)
        mx.eval(target_token)
        token = int(target_token.reshape(-1).item())
        if pos < n_draft and token == draft_list[pos]:
            accepted += 1
            if len(new_tokens) < budget:
                new_tokens.append(token)
            continue
        if len(new_tokens) < budget:
            new_tokens.append(token)
        break
    return accepted, new_tokens


def _effective_mtp_block_size(
    requested_block_total, configured_block_total, accept_lens, remaining_budget
):
    block_total = min(requested_block_total, remaining_budget)
    configured_block_total = min(configured_block_total, block_total)
    if block_total <= configured_block_total or configured_block_total <= 1:
        return block_total
    if len(accept_lens) < 8:
        return configured_block_total
    recent = accept_lens[-32:]
    configured_draft_count = configured_block_total - 1
    configured_prefix_hits = sum(
        1 for accepted in recent if accepted >= configured_draft_count
    )
    configured_prefix_hit_rate = configured_prefix_hits / len(recent)
    if configured_prefix_hit_rate < 0.65:
        return configured_block_total
    return block_total


def _mtp_next_block_size(
    draft_model, requested_block_total, configured_block_total, remaining_budget
):
    if getattr(draft_model, "prefer_requested_block_size", False):
        return min(requested_block_total, remaining_budget)
    return _effective_mtp_block_size(
        requested_block_total,
        configured_block_total,
        draft_model.accept_lens,
        remaining_budget,
    )


def is_qwen4_moe_model(model: Any) -> bool:
    """Return True for a loaded ``mlx_lm`` Qwen4-MoE text model."""
    args = getattr(model, "args", None)
    if args is None:
        args = getattr(getattr(model, "language_model", None), "args", None)
    if str(getattr(args, "model_type", "")) == "qwen4_moe":
        return True
    inner = getattr(model, "model", None)
    return (
        inner is not None
        and type(inner).__name__ == "Qwen4Model"
        and hasattr(inner, "hyper_connection_mixer")
        and hasattr(inner, "layers")
    )


def resolve_qwen4_draft_model_path(model_id: Optional[str] = None) -> Optional[str]:
    """Resolve the Qwen4 MTP drafter directory.

    ``EXO_QWEN4_DRAFT_MODEL`` (or its alias ``EXO_QWEN4_MTP_DRAFT_MODEL``) is
    the explicit knob.  ``model_id`` is accepted for signature symmetry with
    exo's other resolvers; no implicit download is attempted.
    """
    del model_id
    for key in ("EXO_QWEN4_DRAFT_MODEL", "EXO_QWEN4_MTP_DRAFT_MODEL"):
        value = os.environ.get(key, "").strip()
        if not value:
            continue
        path = Path(value).expanduser()
        if path.exists():
            return str(path)
        logger.warning(f"{key}={value} does not exist; Qwen4 MTP disabled")
        return None
    return None


class Qwen4MTPPredictor:
    """Exo-facing adapter around ``mlx_lm``'s Qwen4 MTP drafter."""

    def __init__(self, drafter: Any, target_model: Any):
        self.drafter = drafter
        self.model = target_model
        self._snapshots: dict[int, dict[str, Any]] = {}
        self.drafter.validate_target_compatibility(target_model)
        self.drafter.bind(target_model)

    # -- prefill hooks used by batch_generate.submit()/submit_batched() ----
    def reset_cache(self) -> None:
        self.drafter.reset_cache()

    def predict(self, hidden: mx.array, tokens: mx.array) -> mx.array:
        return self.drafter.predict(hidden, tokens)

    def snapshot_for_uid(self, uid: int) -> None:
        d = self.drafter
        cache = d._cache[0] if d._cache else None
        snap: dict[str, Any] = {
            "next_position": d._next_position,
            "seed_token": d._seed_token,
            "seed_hidden": d._seed_hidden,
            "seed_prob": d._seed_prob,
            "round_appended": d._round_appended,
        }
        if cache is not None:
            snap["state"] = (
                cache.keys,
                cache.values,
                cache.offset,
                cache.index_keys,
                cache.index_position_ids,
                cache.index_block_keys,
                cache.index_block_ratio,
            )
        self._snapshots[int(uid)] = snap

    def restore_for_uid(self, uid: int) -> bool:
        snap = self._snapshots.get(int(uid))
        if snap is None or "state" not in snap:
            return False
        d = self.drafter
        if not d._cache:
            return False
        cache = d._cache[0]
        (
            cache.keys,
            cache.values,
            cache.offset,
            cache.index_keys,
            cache.index_position_ids,
            cache.index_block_keys,
            cache.index_block_ratio,
        ) = snap["state"]
        cache.offset = snap["state"][2]
        d._next_position = snap["next_position"]
        d._seed_token = snap["seed_token"]
        d._seed_hidden = snap["seed_hidden"]
        d._seed_prob = snap["seed_prob"]
        d._round_appended = snap["round_appended"]
        return True

    def drop_snapshot(self, uid: int) -> None:
        self._snapshots.pop(int(uid), None)

    # -- draft / accept ----------------------------------------------------
    def draft_tokens(
        self,
        hidden: mx.array,
        first_token_arr: mx.array,
        gamma: int,
        temp: float,
    ):
        return self.drafter.draft_tokens(
            hidden, first_token_arr, gamma, temp=temp
        )

    def accept_verified_tokens(
        self,
        verify_hidden: mx.array,
        draft_tokens: mx.array,
        accepted: int,
        new_tokens: Sequence[int],
        sampler=None,
        token_dtype=None,
        greedy: bool = True,
        temp: Optional[float] = None,
    ) -> None:
        if token_dtype is None:
            token_dtype = mx.int32
        if temp is not None:
            self.drafter.accept_verified_tokens(
                verify_hidden,
                draft_tokens,
                accepted,
                new_tokens,
                token_dtype=token_dtype,
                temp=temp,
            )
            return
        self.drafter.accept_verified_tokens(
            verify_hidden,
            draft_tokens,
            accepted,
            new_tokens,
            sampler,
            token_dtype,
            greedy=greedy,
        )


def load_qwen4_mtp_predictor(
    path: str, target_model: Any
) -> Qwen4MTPPredictor:
    from mlx_lm.models.qwen4_exp_mtp import load_qwen4_mtp_drafter

    drafter, _config = load_qwen4_mtp_drafter(path, target_model=target_model)
    drafter.eval()
    return Qwen4MTPPredictor(drafter, target_model)


def build_qwen4_mtp_generator(
    model: Any,
    *,
    model_id: Optional[str] = None,
    group: Any = None,
    stop_tokens: Any = None,
    prefill_step_size: int = 2048,
) -> Optional[Qwen4MTPBatchGenerator]:
    """Build a Qwen4 MTP generator when speculative decoding is enabled.

    Returns ``None`` (caller keeps plain decoding) when ``EXO_SPECULATIVE`` is
    not ``"1"``, the model is not Qwen4-MoE, the run is distributed (group size
    > 1), or no drafter path is configured.  Load failures propagate so the
    caller can log and fall back.
    """
    if os.environ.get("EXO_SPECULATIVE", "0") != "1":
        return None
    if not is_qwen4_moe_model(model):
        return None
    if group is not None and group.size() > 1:
        logger.warning(
            "Qwen4 MTP speculative decoding is single-node only; "
            "falling back to non-speculative decoding."
        )
        return None
    draft_path = resolve_qwen4_draft_model_path(model_id)
    if not draft_path:
        logger.warning(
            "EXO_SPECULATIVE=1 but EXO_QWEN4_DRAFT_MODEL is unset or missing. "
            "Falling back."
        )
        return None
    drafter = load_qwen4_mtp_predictor(draft_path, model)
    gamma = int(
        os.environ.get(
            "EXO_QWEN4_SPECULATIVE_GAMMA",
            os.environ.get("EXO_SPECULATIVE_GAMMA", str(DEFAULT_QWEN4_GAMMA)),
        )
    )
    temp = float(
        os.environ.get("EXO_SPECULATIVE_TEMP", str(DEFAULT_QWEN4_TEMP))
    )
    alpha = float(os.environ.get("EXO_SPECULATIVE_ALPHA", str(DEFAULT_QWEN4_ALPHA)))
    generator = Qwen4MTPBatchGenerator(
        model=model,
        mtp_predictor=drafter,
        gamma=gamma,
        temp=temp,
        alpha=alpha,
        stop_tokens=stop_tokens,
        prefill_step_size=prefill_step_size,
    )
    logger.info(
        "Qwen4 MTP speculative decoding enabled "
        f"(γ={gamma}, T={temp}, drafter={draft_path})"
    )
    return generator


class Qwen4MTPBatchGenerator(MTPBatchGenerator):
    """``MTPBatchGenerator`` with Qwen4-MoE native MTP drafting."""

    def __init__(
        self,
        model: Any,
        mtp_predictor: Qwen4MTPPredictor,
        gamma: int = DEFAULT_QWEN4_GAMMA,
        temp: float = DEFAULT_QWEN4_TEMP,
        alpha: float = DEFAULT_QWEN4_ALPHA,
        **kwargs: Any,
    ) -> None:
        self._qwen4_capture: Any = None
        self._request_logprobs: dict[int, bool] = {}
        self._profile = os.environ.get("EXO_QWEN4_MTP_PROFILE", "0") == "1"
        self._profile_stats: Optional[dict[str, Any]] = None
        super().__init__(
            model,
            mtp_predictor,
            gamma=gamma,
            temp=temp,
            alpha=alpha,
            **kwargs,
        )

    def _setup_hidden_capture(self) -> None:
        from mlx_lm.models.qwen4_exp_mtp import Qwen4HiddenCapture

        self._qwen4_capture = Qwen4HiddenCapture(
            self.model, sink=self._captured
        )
        self._qwen4_capture.install()

    def _first_step_and_capture(
        self, uid: int
    ) -> tuple[list[Any], list[GenerationBatch.Response]]:
        prompt_responses, generation_responses = super()._first_step_and_capture(
            uid
        )
        if uid in self._mtp_prefilled and self.mtp is not None:
            restore = getattr(self.mtp, "restore_for_uid", None)
            restored = bool(restore(uid)) if callable(restore) else False
            if not restored:
                reset = getattr(self.mtp, "reset_cache", None)
                if callable(reset):
                    reset()
        return prompt_responses, generation_responses

    def _cleanup_uid(self, uid: int) -> None:
        super()._cleanup_uid(uid)
        getattr(self, "_request_logprobs", {}).pop(uid, None)
        if self.mtp is not None:
            drop = getattr(self.mtp, "drop_snapshot", None)
            if callable(drop):
                drop(uid)

    def _profile_add(self, name: str, elapsed: float) -> None:
        stats = self._profile_stats
        if stats is None:
            stats = self._profile_stats = {
                "cycles": 0,
                "win_cycles": 0,
                "total": 0.0,
                "draft": 0.0,
                "verify": 0.0,
                "accept": 0.0,
                "commit": 0.0,
                "drafter_accept": 0.0,
                "yielded": 0,
            }
        if name == "total":
            stats["cycles"] += 1
            stats["win_cycles"] += 1
        stats[name] += elapsed

    def _profile_maybe_log(self) -> None:
        stats = self._profile_stats
        if stats is None or stats["win_cycles"] < 64:
            return
        n = stats["win_cycles"]
        tpc = stats["yielded"] / max(n, 1)
        logger.info(
            "[QWEN4 MTP PROFILE] "
            f"cycles={stats['cycles']} total={stats['total'] / n * 1000:.2f}ms "
            f"draft={stats['draft'] / n * 1000:.2f}ms "
            f"verify={stats['verify'] / n * 1000:.2f}ms "
            f"accept={stats['accept'] / n * 1000:.2f}ms "
            f"commit={stats['commit'] / n * 1000:.2f}ms "
            f"drafter_accept={stats['drafter_accept'] / n * 1000:.2f}ms "
            f"tokens/cycle={tpc:.2f} (window={n}cyc)"
        )
        for key in ("total", "draft", "verify", "accept", "commit", "drafter_accept"):
            stats[key] = 0.0
        stats["yielded"] = 0
        stats["win_cycles"] = 0

    def _speculative_next(self, uid: int) -> list[GenerationBatch.Response]:
        gen_batch = self._generation_batch
        idx = gen_batch.uids.index(uid)
        profile = self._profile
        t_cycle0 = time.perf_counter() if profile else 0.0

        y = gen_batch._next_tokens
        if y is None or not gen_batch._next_logprobs:
            return gen_batch.next()

        pre_norm = self._mtp_pre_norm.get(uid)
        if pre_norm is None:
            return gen_batch.next()

        y_val = int(y[0].item())
        y_logprobs = gen_batch._next_logprobs[0]

        gamma = self.gamma
        temp = self._request_temp.get(uid, self.temp)
        alpha = self.alpha
        block_size = gamma + 1
        lm = getattr(self.model, "language_model", self.model)
        draft_model = self.mtp.drafter
        needs_logprobs = bool(
            getattr(self, "_request_logprobs", {}).get(uid, False)
        ) or bool(getattr(self, "_force_logprobs", False))

        next_token_arr = y.reshape(1, 1)

        if temp == 0:
            # ---- fork path: draft -> verify (no logits) -> accept -> commit
            if profile:
                t_draft0 = time.perf_counter()
            draft_tensor = draft_model.draft_block(
                y_val,
                pre_norm,
                None,
                block_size,
                None,
                mx.int32,
                greedy=True,
            )
            if profile:
                mx.eval(draft_tensor)
                now = time.perf_counter()
                self._profile_add("draft", now - t_draft0)
                t_verify0 = now
            verify_input = mx.concatenate(
                [next_token_arr, draft_tensor], axis=1
            )
            verify = None
            try:
                verify = _mtp_verify_target(
                    lm,
                    verify_input,
                    gen_batch.prompt_cache,
                    sampler=None,
                    sample_target_tokens=True,
                )
                if profile:
                    mx.eval(verify.hidden, verify.target_tokens)
                    now = time.perf_counter()
                    self._profile_add("verify", now - t_verify0)
                    t_accept0 = now
                max_tokens_limit = gen_batch.max_tokens[idx]
                budget = max(
                    1, max_tokens_limit - gen_batch._num_tokens[idx] - 1
                )
                n_accepted, new_tokens = _mtp_acceptance_walk(
                    lm, verify, draft_tensor, None, budget
                )
                if profile:
                    now = time.perf_counter()
                    self._profile_add("accept", now - t_accept0)
                    t_drafter0 = now
                self._record_accept_stats(gamma, n_accepted)

                # Logprobs are only materialised when the request asks for them.
                draft_list = [int(v) for v in draft_tensor.reshape(-1).tolist()]
                if needs_logprobs:
                    lp_logits = lm.speculative_logits_from_hidden(
                        verify.hidden[:, : n_accepted + 1, :]
                    )
                    lp_all = lp_logits - mx.logsumexp(
                        lp_logits, axis=-1, keepdims=True
                    )
                    mx.async_eval(lp_all)
                else:
                    lp_all = None

                draft_model.accept_verified_tokens(
                    verify.hidden,
                    draft_tensor,
                    n_accepted,
                    new_tokens,
                    None,
                    mx.int32,
                    greedy=True,
                )
                if profile:
                    seed_arrays = []
                    if draft_model._seed_token is not None:
                        seed_arrays.append(draft_model._seed_token)
                    if draft_model._seed_hidden is not None:
                        seed_arrays.append(draft_model._seed_hidden)
                    for c in draft_model._cache:
                        cached = getattr(c, "cache", None)
                        if isinstance(cached, list):
                            seed_arrays.extend(x for x in cached if x is not None)
                        elif hasattr(c, "state"):
                            seed_arrays.append(c.state)
                    mx.eval(seed_arrays)
                    now = time.perf_counter()
                    self._profile_add("drafter_accept", now - t_drafter0)
                    t_commit0 = now
                verify.commit(lm, gen_batch.prompt_cache, n_accepted, block_size)
                if profile:
                    now = time.perf_counter()
                    self._profile_add("commit", now - t_commit0)
            except BaseException:
                if verify is not None:
                    verify.abort()
                raise

            bonus_val = new_tokens[-1]
            bonus_lp = (
                lp_all[n_accepted] if lp_all is not None else None
            )
            self._mtp_pre_norm[uid] = verify.hidden[
                :, n_accepted : n_accepted + 1, :
            ]
            all_tokens: list[tuple[int, Any]] = [(y_val, y_logprobs)]
            for i in range(n_accepted):
                all_tokens.append(
                    (
                        draft_list[i],
                        lp_all[i] if lp_all is not None else None,
                    )
                )
        else:
            # ---- non-greedy: retain exo's acceptance-ratio implementation on
            # top of the fork's verify transaction / cache rollback.
            if profile:
                t_draft0 = time.perf_counter()
            draft_ids, draft_probs = self.mtp.draft_tokens(
                pre_norm, next_token_arr, gamma, temp
            )
            draft_concat = mx.concatenate(
                [d.reshape(1, 1) for d in draft_ids], axis=1
            )
            draft_list = [int(v) for v in draft_concat[0].tolist()]
            if profile:
                mx.eval(draft_concat)
                now = time.perf_counter()
                self._profile_add("draft", now - t_draft0)
                t_verify0 = now
            verify_input = mx.concatenate(
                [next_token_arr, draft_concat], axis=1
            )
            verify = None
            try:
                verify = _mtp_verify_target(
                    lm,
                    verify_input,
                    gen_batch.prompt_cache,
                    sampler=None,
                    sample_target_tokens=False,
                )
                verify_logits = lm.speculative_logits_from_hidden(verify.hidden)
                if profile:
                    mx.eval(verify_logits, verify.hidden)
                    now = time.perf_counter()
                    self._profile_add("verify", now - t_verify0)
                    t_accept0 = now
                accept_ratios: list[mx.array] = []
                uniforms: Optional[mx.array] = None
                corrections: list[mx.array] = []
                bonus_token: Optional[mx.array] = None
                for i in range(gamma):
                    p = mx.softmax(verify_logits[0, i] / temp, axis=-1)
                    q = draft_probs[i]
                    p_di = p[draft_ids[i].squeeze()]
                    q_di = q[0, draft_ids[i].squeeze()]
                    ratio = p_di / mx.maximum(q_di, 1e-10)
                    accept_ratios.append(mx.minimum(ratio**alpha, 1.0))
                uniforms = mx.random.uniform(shape=(gamma,))
                for i in range(gamma):
                    p = mx.softmax(verify_logits[0, i] / temp, axis=-1)
                    q = draft_probs[i][0]
                    residual = mx.maximum(p - q, 0.0)
                    corrections.append(
                        mx.random.categorical(mx.log(residual + 1e-10))
                    )
                bonus_token = mx.random.categorical(
                    verify_logits[0, gamma] * (1.0 / temp)
                )
                logprobs_all = verify_logits[0] - mx.logsumexp(
                    verify_logits[0], axis=-1, keepdims=True
                )
                mx.async_eval(
                    accept_ratios,
                    uniforms,
                    corrections,
                    bonus_token,
                    logprobs_all,
                    verify.hidden,
                    draft_concat,
                )
                n_accepted = 0
                for i in range(gamma):
                    assert uniforms is not None
                    if uniforms[i].item() < accept_ratios[i].item():
                        n_accepted += 1
                    else:
                        break
                if profile:
                    now = time.perf_counter()
                    self._profile_add("accept", now - t_accept0)
                    t_drafter0 = now
                self._record_accept_stats(gamma, n_accepted)
                if n_accepted == gamma:
                    bonus_val = int(bonus_token.item())
                else:
                    bonus_val = int(corrections[n_accepted].item())
                bonus_lp = logprobs_all[n_accepted]
                self.mtp.accept_verified_tokens(
                    verify.hidden,
                    draft_concat,
                    n_accepted,
                    [bonus_val],
                    temp=temp,
                )
                if profile:
                    seed_arrays = []
                    if draft_model._seed_token is not None:
                        seed_arrays.append(draft_model._seed_token)
                    if draft_model._seed_hidden is not None:
                        seed_arrays.append(draft_model._seed_hidden)
                    for c in draft_model._cache:
                        cached = getattr(c, "cache", None)
                        if isinstance(cached, list):
                            seed_arrays.extend(x for x in cached if x is not None)
                        elif hasattr(c, "state"):
                            seed_arrays.append(c.state)
                    mx.eval(seed_arrays)
                    now = time.perf_counter()
                    self._profile_add("drafter_accept", now - t_drafter0)
                    t_commit0 = now
                verify.commit(lm, gen_batch.prompt_cache, n_accepted, block_size)
                if profile:
                    now = time.perf_counter()
                    self._profile_add("commit", now - t_commit0)
            except BaseException:
                if verify is not None:
                    verify.abort()
                raise
            self._mtp_pre_norm[uid] = verify.hidden[
                :, n_accepted : n_accepted + 1, :
            ]
            all_tokens = [(y_val, y_logprobs)]
            for i in range(n_accepted):
                all_tokens.append((draft_list[i], logprobs_all[i]))

        self._mtp_pre_norm[uid] = _mtp_draft_hidden(
            lm, verify.hidden[:, n_accepted : n_accepted + 1, :]
        )
        mx.async_eval(self._mtp_pre_norm[uid])

        gen_batch._next_tokens = mx.array([bonus_val])
        gen_batch._next_logprobs = [bonus_lp]
        mx.async_eval(gen_batch._next_tokens)

        self._counters.generation_tokens += len(all_tokens)
        self._counters.generation_steps += 1
        if self._counters.generation_steps % 512 == 0:
            mx.clear_cache()

        responses = self._build_yielded_responses(uid, idx, all_tokens)
        if responses and responses[-1].finish_reason is not None:
            self._filter_finished_uid(uid)
            self._cleanup_uid(uid)
        if profile:
            self._profile_add("total", time.perf_counter() - t_cycle0)
            self._profile_add("yielded", len(all_tokens))
            self._profile_maybe_log()
        return responses

    def _record_accept_stats(self, gamma: int, n_accepted: int) -> None:
        acc = getattr(self, "_accept_stats", None)
        if acc is None:
            now0 = time.perf_counter()
            acc = self._accept_stats = {
                "cycles": 0,
                "accepted": 0,
                "proposed": 0,
                "yielded": 0,
                "t0": now0,
                "win_yielded": 0,
                "win_t0": now0,
            }
        acc["cycles"] += 1
        acc["accepted"] += n_accepted
        acc["proposed"] += gamma
        acc["yielded"] += n_accepted + 1
        if acc["cycles"] % 64 == 0:
            now = time.perf_counter()
            win_dt = now - acc["win_t0"]
            win_tok = acc["yielded"] - acc["win_yielded"]
            tps = win_tok / win_dt if win_dt > 0 else 0.0
            rate = acc["accepted"] / max(acc["proposed"], 1)
            tpc = acc["yielded"] / acc["cycles"]
            life_dt = now - acc["t0"]
            life_tps = acc["yielded"] / life_dt if life_dt > 0 else 0.0
            logger.info(
                f"[QWEN4 MTP ACCEPT] gamma={gamma} cycles={acc['cycles']} "
                f"accept_rate={rate:.3f} tokens/cycle={tpc:.2f} "
                f"decode_tok/s={tps:.1f} (window=64cyc) "
                f"lifetime_tok/s={life_tps:.1f}"
            )
            acc["win_yielded"] = acc["yielded"]
            acc["win_t0"] = now
