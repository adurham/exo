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

from .mtp_batch_generator import MTPBatchGenerator

DEFAULT_QWEN4_GAMMA = 3
DEFAULT_QWEN4_TEMP = 0.0
DEFAULT_QWEN4_ALPHA = 1.0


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
        temp: float = 0.0,
    ) -> None:
        self.drafter.accept_verified_tokens(
            verify_hidden,
            draft_tokens,
            accepted,
            new_tokens,
            temp=temp,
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
        if self.mtp is not None:
            drop = getattr(self.mtp, "drop_snapshot", None)
            if callable(drop):
                drop(uid)

    def _speculative_next(self, uid: int) -> list[GenerationBatch.Response]:
        from mlx_lm.models.qwen4_exp_mtp import Qwen4VerifyTransaction

        gen_batch = self._generation_batch
        idx = gen_batch.uids.index(uid)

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

        next_token_arr = y.reshape(1, 1)
        draft_ids, draft_probs = self.mtp.draft_tokens(
            pre_norm, next_token_arr, gamma, temp
        )
        draft_concat = mx.concatenate(
            [d.reshape(1, 1) for d in draft_ids], axis=1
        )
        verify_input = mx.concatenate(
            [next_token_arr, draft_concat], axis=1
        )

        tx = Qwen4VerifyTransaction(
            self.model, gen_batch.prompt_cache, self._qwen4_capture
        )
        try:
            verify_logits = self.model(verify_input, cache=gen_batch.prompt_cache)
            verify_hidden = self._qwen4_capture.last
            if verify_hidden is None:
                raise RuntimeError(
                    "Qwen4 MTP verify forward did not capture target hidden state"
                )

            target_tokens = mx.argmax(verify_logits[:, :gamma, :], axis=-1)
            accept_ratios: list[mx.array] = []
            uniforms: Optional[mx.array] = None
            corrections: list[mx.array] = []
            bonus_token: Optional[mx.array] = None
            matches: Optional[mx.array] = None
            all_next: Optional[mx.array] = None

            if temp == 0:
                matches = mx.equal(target_tokens, draft_concat).squeeze(0)
                all_next = mx.argmax(verify_logits[0], axis=-1)
                logprobs_all = verify_logits[0] - mx.logsumexp(
                    verify_logits[0], axis=-1, keepdims=True
                )
                mx.async_eval(
                    matches, all_next, logprobs_all, verify_hidden, draft_concat
                )
            else:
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
                    verify_hidden,
                    draft_concat,
                )

            n_accepted = 0
            for i in range(gamma):
                if temp == 0:
                    assert matches is not None
                    if matches[i].item():
                        n_accepted += 1
                    else:
                        break
                else:
                    assert uniforms is not None
                    if uniforms[i].item() < accept_ratios[i].item():
                        n_accepted += 1
                    else:
                        break

            self._record_accept_stats(gamma, n_accepted)
            tx.commit(n_accepted, gamma + 1)
        except BaseException:
            tx.abort()
            raise

        bonus_val, bonus_lp = self._select_bonus(
            temp,
            gamma,
            n_accepted,
            all_next,
            bonus_token,
            corrections,
            logprobs_all,
        )
        pos = gamma if n_accepted == gamma else n_accepted
        self._mtp_pre_norm[uid] = verify_hidden[:, pos : pos + 1, :]
        mx.async_eval(self._mtp_pre_norm[uid])

        # Advance the drafter cache/seed to the accepted prefix + bonus.
        self.mtp.accept_verified_tokens(
            verify_hidden,
            draft_concat,
            n_accepted,
            [bonus_val],
            temp=temp,
        )

        draft_int_values = [int(v) for v in draft_concat[0].tolist()]
        all_tokens: list[tuple[int, mx.array]] = [(y_val, y_logprobs)]
        for i in range(n_accepted):
            all_tokens.append((draft_int_values[i], logprobs_all[i]))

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
        return responses

    @staticmethod
    def _select_bonus(
        temp: float,
        gamma: int,
        n_accepted: int,
        all_next: Optional[mx.array],
        bonus_token: Optional[mx.array],
        corrections: list[mx.array],
        logprobs_all: mx.array,
    ) -> tuple[int, mx.array]:
        if n_accepted == gamma:
            if temp == 0:
                assert all_next is not None
                return int(all_next[gamma].item()), logprobs_all[gamma]
            assert bonus_token is not None
            return int(bonus_token.item()), logprobs_all[gamma]
        if temp == 0:
            assert all_next is not None
            return int(all_next[n_accepted].item()), logprobs_all[n_accepted]
        return int(corrections[n_accepted].item()), logprobs_all[n_accepted]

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
