# pyright: reportAny=false, reportUnknownVariableType=false
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportArgumentType=false
"""A Qwen4 lane on one Mac as the owner's agent uses it: a long chat, side requests.

The real engine and prefix cache with a small random model. Every answer must be the one
that a new engine gives for the same prompt, and a cached prompt must not be read again.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import pytest
from mlx_lm.models.qwen4_moe import Model, ModelArgs, QSAKVCache
from mlx_lm.tokenizer_utils import TokenizerWrapper
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from exo.shared.types.common import ModelId
from exo.shared.types.text_generation import TextGenerationTaskParams
from exo.worker.engines.mlx.cache import KVPrefixCache
from exo.worker.engines.mlx.generator.batch_generate import ExoBatchGenerator

VOCAB = 128
STEP = 256  # tokens per prefill chunk


def _model() -> Model:
    mx.random.seed(3)
    model = Model(
        ModelArgs(
            model_type="qwen4_moe",
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            num_experts=4,
            num_experts_per_tok=2,
            shared_expert_intermediate_size=16,
            moe_intermediate_size=16,
            vocab_size=VOCAB,
            hc_lowrank=8,
            full_attention_interval=2,
            ple_layer_ids=[1],
            ple_embed_dim=32,
            heads_per_ngram=2,
            ngram_vocab_size_base=64,
            make_ngram_vocab_size_divisible_by=16,
            split_ngram_parts=4,
            indexer_n_heads=4,
            indexer_head_dim=32,
            indexer_budget=64,
            indexer_compress_ratio=4,
            eos_token_id=0,
            rope_parameters={
                "type": "default",
                "mrope_section": [2, 1, 1],
                "rope_theta": 10000,
                "partial_rotary_factor": 0.25,
            },
        )
    )
    model.eval()
    mx.eval(model.parameters())
    return model


def _tokenizer() -> TokenizerWrapper:
    words = {f"t{i}": i for i in range(VOCAB)}
    tokenizer = Tokenizer(models.WordLevel(words, unk_token="t1"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="t0")
    return TokenizerWrapper(fast)


def _text(tokens: list[int]) -> str:
    return " ".join(f"t{t}" for t in tokens)


def _tokens(n: int, seed: int) -> list[int]:
    drawn = mx.random.randint(2, VOCAB, (n,), key=mx.random.key(seed))
    return [int(t) for t in drawn.tolist()]


class _Lane:
    def __init__(self, model: Model) -> None:
        self.prefix_cache = KVPrefixCache(None, max_sessions=8)
        self.engine = ExoBatchGenerator(
            model=model,
            tokenizer=_tokenizer(),
            group=None,
            kv_prefix_cache=self.prefix_cache,
            prefill_step_size=STEP,
        )
        self.answers: dict[int, list[int]] = {}
        self.cached: dict[int, int] = {}
        self.done: list[int] = []

    @staticmethod
    def task(prompt: list[int], n: int, request_class: str = "interactive") -> Any:
        params = TextGenerationTaskParams(
            model=ModelId("test-model"),
            input=[],
            max_output_tokens=n,
            temperature=0.0,
            seed=0,
            request_class=request_class,
        )
        return (params, _text(prompt), None, None, None)

    def submit(self, *tasks: Any) -> list[int]:
        if len(tasks) > 1:
            return self.engine.submit_batched(list(tasks))
        return [self.engine.submit(*tasks[0])]

    def step(self) -> None:
        for uid, response in self.engine.step():
            self.answers.setdefault(uid, []).append(int(response.token))
            if response.usage is not None:
                details = response.usage.prompt_tokens_details
                self.cached[uid] = details.cached_tokens
                self.done.append(uid)

    def finish(self, *uids: int) -> list[list[int]]:
        for _ in range(2000):
            if all(uid in self.done for uid in uids):
                return [self.answers[uid] for uid in uids]
            self.step()
        raise AssertionError(f"no answer for {set(uids) - set(self.done)}")

    def ask(self, prompt: list[int], n: int = 6) -> tuple[list[int], int]:
        (uid,) = self.submit(self.task(prompt, n))
        (answer,) = self.finish(uid)
        return answer, self.cached[uid]

    def histories(self) -> int:
        stored: list[Any] = []
        for leaf in self.prefix_cache._leaves.values():
            stored += leaf.leaf_layer_caches
            for snapshot in leaf.leaf_snapshots or []:
                stored += snapshot.states
        return len({id(c.history) for c in stored if isinstance(c, QSAKVCache)})


@pytest.fixture(scope="module")
def model() -> Model:
    return _model()


@pytest.fixture(autouse=True)
def _without_metal(monkeypatch: pytest.MonkeyPatch) -> None:
    if not hasattr(mx.metal, "gpu_time_ns"):
        monkeypatch.setattr(mx.metal, "gpu_time_ns", lambda: 0, raising=False)


def _cold(model: Model, prompt: list[int], n: int = 6) -> list[int]:
    answer, cached = _Lane(model).ask(prompt, n)
    assert cached == 0
    return answer


def test_every_turn_of_a_chat_continues_the_last(model: Model) -> None:
    lane = _Lane(model)
    chat = _tokens(1300, seed=1)
    known = 0
    for turn in range(5):
        want = _cold(model, chat)
        answer, cached = lane.ask(chat)
        assert answer == want
        assert cached == known
        known = len(chat) - 2  # the next turn adds the answer and a new message
        chat = chat + answer + _tokens(70, seed=10 + turn)
    # two sparse layers, one buffer each for all snapshots of the chat
    assert lane.histories() == 2


def test_two_requests_at_once_both_continue_their_chat(model: Model) -> None:
    lane = _Lane(model)
    chats = [_tokens(1300, seed=1), _tokens(1100, seed=2)]
    for chat in chats:
        answer, _ = lane.ask(chat)
        chat += answer + _tokens(30, seed=len(chat))
    uids = lane.submit(*[lane.task(chat, 6) for chat in chats])
    answers = lane.finish(*uids)
    assert [lane.cached[uid] for uid in uids] == [1298, 1098]
    assert answers == [_cold(model, chat) for chat in chats]
    # and the prompts are stored for the next turn
    for chat in chats:
        assert lane.ask(chat)[1] == len(chat) - 2


def test_a_request_can_end_when_it_arrives_with_another(model: Model) -> None:
    """The batched path banned the end token for all requests, not only in benchmarks."""
    eos_first = Model(model.args)
    eos_first.update(model.parameters())
    head = mx.zeros_like(model.language_model.lm_head.weight)
    eos_first.language_model.lm_head.weight = head  # all logits equal: token 0, the end
    eos_first.eval()
    lane = _Lane(eos_first)
    uids = lane.submit(*[lane.task(_tokens(40, seed), 50) for seed in (1, 2)])
    assert [len(answer) for answer in lane.finish(*uids)] == [1, 1]


def test_a_short_request_does_not_wait_for_a_long_prompt(model: Model) -> None:
    lane = _Lane(model)
    long, short = _tokens(STEP * 8, seed=1), _tokens(20, seed=2)
    (slow,) = lane.submit(lane.task(long, 6))
    lane.step()
    assert slow not in lane.answers
    (fast,) = lane.submit(lane.task(short, 6))
    lane.finish(fast)
    assert slow not in lane.answers
    lane.finish(slow)
    assert lane.answers == {slow: _cold(model, long), fast: _cold(model, short)}


def test_a_side_request_and_the_next_turn_share_the_chat(model: Model) -> None:
    """Both start from the same stored prompt while the first is still written."""
    lane = _Lane(model)
    chat = _tokens(1300, seed=1)
    answer, _ = lane.ask(chat)
    turn, side = chat + answer + _tokens(40, 5), chat + _tokens(30, 6)
    (first,) = lane.submit(lane.task(turn, 40))
    for _ in range(5):
        lane.step()
    (second,) = lane.submit(lane.task(side, 12))
    answers = lane.finish(first, second)
    assert lane.cached == {**lane.cached, first: 1298, second: 1298}
    assert answers == [_cold(model, turn, 40), _cold(model, side, 12)]
    # The chat's stored prompt is still good at least up to where the two part.
    after, cached = lane.ask(turn)
    assert after == answers[0][:6] and cached >= 1298
