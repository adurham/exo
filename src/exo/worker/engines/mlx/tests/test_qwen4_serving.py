# pyright: reportAny=false, reportUnknownVariableType=false
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportArgumentType=false
"""A Qwen4 lane on one Mac as the owner's agent uses it: a long chat, side requests.

The real engine and prefix cache with a small random model. Every answer must be the one
that a new engine gives for the same prompt, and a cached prompt must not be read again.
"""

from __future__ import annotations

import gc
from typing import Any

import mlx.core as mx
import pytest
from mlx_lm.models import qwen4_qsa
from mlx_lm.models.qwen4_moe import Model, ModelArgs, QSAKVCache
from mlx_lm.tokenizer_utils import TokenizerWrapper
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from exo.shared.types.common import ModelId
from exo.shared.types.text_generation import TextGenerationTaskParams
from exo.worker.engines.mlx import cache as cache_module
from exo.worker.engines.mlx.cache import KVPrefixCache
from exo.worker.engines.mlx.generator import batch_generate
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

    def histories(self) -> list[int]:
        """How many buffers the snapshots of each stored prompt use. No two prompts share."""
        used: list[set[int]] = []
        for leaf in self.prefix_cache._leaves.values():
            stored = list(leaf.leaf_layer_caches)
            for snapshot in leaf.leaf_snapshots or []:
                stored += snapshot.states
            used.append({id(c.history) for c in stored if isinstance(c, QSAKVCache)})
        assert len(set().union(*used)) == sum(len(one) for one in used)
        return [len(one) for one in used]


@pytest.fixture(scope="module")
def model() -> Model:
    return _model()


@pytest.fixture(autouse=True)
def _without_metal(monkeypatch: pytest.MonkeyPatch) -> None:
    if not hasattr(mx.metal, "gpu_time_ns"):
        monkeypatch.setattr(mx.metal, "gpu_time_ns", lambda: 0, raising=False)


@pytest.fixture
def copies(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The rows of every copy that a cache makes of its history."""
    rows: list[int] = []
    copy_of = qwen4_qsa._History.copy_of

    def counted(history: Any, kv_rows: int, index_rows: int) -> Any:
        rows.append(kv_rows)
        return copy_of(history, kv_rows, index_rows)

    monkeypatch.setattr(qwen4_qsa._History, "copy_of", counted)
    return rows


# The model has two sparse layers, so there are two histories for each chat.
def _cold(model: Model, prompt: list[int], n: int = 6) -> list[int]:
    answer, cached = _Lane(model).ask(prompt, n)
    assert cached == 0
    return answer


def test_every_turn_of_a_chat_continues_the_last(
    model: Model, copies: list[int]
) -> None:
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
    assert lane.histories() == [2] and copies == []


@pytest.mark.parametrize(
    "ending,known,slots",
    [(2, [0, 1300, 1370, 1440, 1510], 1), (4, [0, 0, 1024, 1024, 1024], 2)],
)
def test_a_chat_whose_prompts_have_an_ending_keeps_its_slot(
    model: Model, copies: list[int], ending: int, known: list[int], slots: int
) -> None:
    """The template ends each prompt with "<think>", or with "<think></think>" if there is to be
    no reasoning. The next turn has other tokens there. No snapshot has the last two tokens, but
    the one at the end has more of the longer ending, so the chat starts from a mark."""
    lane = _Lane(model)
    chat, end = _tokens(1300, seed=1), _tokens(ending, seed=2)
    cached: list[int] = []
    for turn in range(5):
        answer, hit = lane.ask(chat + end)
        assert answer == _cold(model, chat + end)
        cached.append(hit)
        chat += _tokens(70, seed=10 + turn)
    assert cached == known
    assert len(lane.prefix_cache.prompts) == slots and copies == []


@pytest.fixture
def _small_ladder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch_generate, "_MIN_MARKED_TOKENS", 64)
    monkeypatch.setattr(batch_generate, "_MARK_BEFORE_END", 128)


@pytest.mark.usefixtures("_small_ladder")
def test_a_chat_that_was_read_at_once_can_take_back_its_last_steps(
    model: Model,
) -> None:
    """After a restart, the first turn of a chat reads all of it. With one snapshot at the end
    only, a change before that meant to read all of it again, 6 minutes for 360K tokens."""
    lane = _Lane(model)
    chat = _tokens(3000, seed=1)
    lane.ask(chat)
    assert lane.histories() == [2]
    for back, kept in ((100, 3000 - 128), (400, 3000 - 512), (1500, 3000 - 2048)):
        rewritten = chat[:-back] + _tokens(50, seed=back)
        answer, cached = lane.ask(rewritten)
        assert (answer, cached) == (_cold(model, rewritten), kept)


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


def test_a_side_request_and_the_next_turn_share_the_chat(
    model: Model, copies: list[int]
) -> None:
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
    assert copies == [1298] * 2  # only the second one needs its own
    # The chat's stored prompt is still good at least up to where the two part.
    after, cached = lane.ask(turn)
    assert after == answers[0][:6] and cached >= 1298


def test_a_chat_whose_last_steps_were_rewritten_keeps_its_cache(
    model: Model, copies: list[int]
) -> None:
    """An agent takes back its last two steps. With evenly spaced snapshots, that was 288K of
    338K tokens to read again: the next snapshot below was the one of the second turn."""
    lane = _Lane(model)
    chat = _tokens(1300, seed=1)
    ends: list[int] = []
    for turn in range(12):
        answer, _ = lane.ask(chat)
        ends.append(len(chat) - 2)
        chat = chat + answer + _tokens(70, seed=10 + turn)
    rewritten = chat[: ends[-3] + 20] + _tokens(120, seed=99)
    answer, cached = lane.ask(rewritten)
    assert cached == ends[-3]
    assert answer == _cold(model, rewritten)
    # One chat in one slot, and the new end was written in the place of the old one
    assert lane.histories() == [2] and copies == []


def test_a_cancelled_rewrite_leaves_a_good_cache(model: Model) -> None:
    """The new end overwrites the rows of the old one before the request is cancelled."""
    lane = _Lane(model)
    chat = _tokens(1300, seed=1)
    for turn in range(3):
        answer, _ = lane.ask(chat)
        before, chat = chat, chat + answer + _tokens(400, seed=10 + turn)
    lane.ask(chat)
    (uid,) = lane.submit(lane.task(before[:-9] + _tokens(1000, seed=99), 6))
    for _ in range(3):
        lane.step()
    lane.engine.cancel([uid])
    answer, cached = lane.ask(chat + _tokens(30, seed=5))
    assert answer == _cold(model, chat + _tokens(30, seed=5))
    assert 1298 <= cached < len(before)


@pytest.mark.parametrize("same_slot", [True, False])
def test_a_prompt_takes_over_only_what_it_has_in_common(
    model: Model, monkeypatch: pytest.MonkeyPatch, same_slot: bool
) -> None:
    """The next turn of a chat is read while a shorter version of the chat takes its slot. What
    the slot holds then is not what the turn started from: the end of the shorter version lies
    before that place, but the turn has other tokens there."""
    lane = _Lane(model)
    chat = _tokens(1100, seed=1)
    for turn in range(3):
        answer, _ = lane.ask(chat)
        chat += answer + _tokens(200, seed=10 + turn)
    lane.ask(chat)  # stored: 1718 tokens, with snapshots at the end of each turn
    (slow,) = lane.submit(lane.task(chat + _tokens(STEP * 5, seed=3), 6))
    lane.step()
    shorter = chat[:1550] + _tokens(60, seed=4)
    (fast,) = lane.submit(lane.task(shorter, 6))
    lane.finish(fast)
    assert slow not in lane.done and lane.cached[fast] == 1510
    assert [len(prompt) for prompt in lane.prefix_cache.prompts.values()] == [1610]
    if not same_slot:
        monkeypatch.setattr(cache_module, "_MAX_REWRITTEN_TOKENS", 0)
    lane.finish(slow)
    assert len(lane.prefix_cache.prompts) == (1 if same_slot else 2)
    # This one leaves the long turn between the end of the shorter version and its own start
    probe = chat[:1650] + _tokens(40, seed=5)
    assert lane.ask(probe)[0] == _cold(model, probe)


@pytest.fixture
def _small_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch_generate, "_MIN_MARKED_TOKENS", 256)
    monkeypatch.setattr(batch_generate, "_MARK_EVERY", 64)
    monkeypatch.setattr(cache_module, "_ENDING_TOKENS", 8)


@pytest.mark.usefixtures("_small_scale")
@pytest.mark.parametrize("system", [700, 1100])
@pytest.mark.parametrize("first_message", [600, 40])
def test_a_new_chat_starts_after_the_system_prompt_of_another(
    model: Model, system: int, first_message: int, copies: list[int]
) -> None:
    """The second chat marks the place where it leaves the first one, and the third starts
    there. None of them takes the slot of another."""
    lane = _Lane(model)
    start = _tokens(system, seed=1)
    chats = [start + _tokens(first_message, seed=20 + i) for i in range(4)]
    cached: list[int] = []
    for chat in chats:
        answer, known = lane.ask(chat)
        assert answer == _cold(model, chat)
        cached.append(known)
        chat += answer + _tokens(40, seed=len(chat))
    mark = system // 64 * 64
    assert cached == [0, 0, mark, mark]
    assert copies == [mark] * 4  # two chats, two layers
    assert lane.histories() == [2] * 4
    if first_message > 500:
        for chat in chats:
            assert lane.ask(chat)[1] == system + first_message - 2


@pytest.mark.usefixtures("_small_scale")
def test_young_chats_of_two_kinds_keep_their_slots(model: Model) -> None:
    """The subagents have other tools than the main chat. So there is a snapshot where the kinds
    part, before the one at the end of the system prompt, and a chat that starts from the second
    is still a new one."""
    lane = _Lane(model)
    start, kinds = _tokens(512, seed=1), [_tokens(600, seed=2), _tokens(640, seed=3)]
    chats = [start + kinds[i % 2] + _tokens(40, seed=20 + i) for i in range(6)]
    known = [0] * 6
    for turn in range(3):
        for i, chat in enumerate(chats):
            answer, cached = lane.ask(chat)
            assert answer == _cold(model, chat)
            assert cached == known[i] or turn == 0
            known[i] = len(chat) - 2
            chat += answer + _tokens(40, seed=100 * turn + i)
    assert len(lane.prefix_cache.prompts) == 6


@pytest.mark.usefixtures("_small_scale")
def test_a_new_version_of_a_chat_replaces_the_old_one(model: Model) -> None:
    """Room is made before the new version is stored. Without it, the old one looked like the
    most valuable prompt, and another chat was dropped."""
    lane = _Lane(model)
    lane.prefix_cache._max_sessions = 2
    chat, other = _tokens(1300, seed=1), _tokens(900, seed=2)
    for prompt in (other, chat):
        lane.ask(prompt)
    new = chat[:1000] + _tokens(400, seed=3)
    lane.ask(new)
    assert list(map(len, lane.prefix_cache.prompts.values())) == [900, 1400]


def _pressure(monkeypatch: pytest.MonkeyPatch, total: int) -> None:
    """The system stays at 95 % whatever is freed: macOS shows that up to a second later."""
    monkeypatch.setattr(cache_module, "get_memory_used_percentage", lambda: 0.95)
    monkeypatch.setattr(cache_module, "_total_memory", lambda: total)
    monkeypatch.setattr(cache_module, "_MEMORY_THRESHOLD", 0.85)


def test_memory_pressure_drops_no_more_prompts_than_needed(
    model: Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It dropped all of them, since it did not see what it had freed. The prompts of a chat of
    343K and one of 278K tokens went that way, both times for a health check of 25 tokens."""
    lane = _Lane(model)
    for seed in range(5):
        lane.ask(_tokens(1300, seed=seed))
    size = lane.prefix_cache._total_bytes() // 5
    gc.collect()  # what earlier tests left would count as freed
    _pressure(monkeypatch, total=round(size * 1.5 / 0.1))  # two prompts are enough
    lane.ask(_tokens(25, seed=9))
    kept = sorted(len(prompt) for prompt in lane.prefix_cache.prompts.values())
    assert kept == [25, 1300, 1300, 1300]


def test_memory_pressure_does_not_drop_the_chat(
    model: Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane = _Lane(model)
    chat = _tokens(1300, seed=1)
    lane.ask(_tokens(1200, seed=2))
    answer, _ = lane.ask(chat)
    _pressure(monkeypatch, total=2**60)  # nothing that is freed helps
    lane.ask(_tokens(25, seed=9), 6)
    assert [len(p) for p in lane.prefix_cache.prompts.values()] == [1300, 25]
    assert lane.ask(chat + answer + _tokens(30, seed=3))[1] == 1298


def test_a_chat_that_grows_alone_drops_others_under_pressure(
    model: Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a new prompt looked at the memory, and an agent can work for hours without one."""
    lane = _Lane(model)
    chat = _tokens(300, seed=1)
    answer, _ = lane.ask(chat)
    lane.ask(_tokens(1200, seed=2))
    lane.ask(_tokens(1300, seed=3))
    _pressure(monkeypatch, total=2**60)
    chat += answer + _tokens(30, seed=4)
    assert lane.ask(chat)[1] == 298
    # The chat that goes on now stays, and so does the one that is worth the most
    assert sorted(len(p) for p in lane.prefix_cache.prompts.values()) == [336, 1300]


@pytest.mark.parametrize("more", [0, 1, 2, 3])
@pytest.mark.parametrize("busy", [False, True])
def test_a_prompt_that_ends_at_a_snapshot_of_a_longer_one(
    model: Model, more: int, busy: bool
) -> None:
    """All of it is in the cache then, but the answer needs its last token computed. There
    was nothing left to do, and that was an error."""
    lane = _Lane(model)
    chat = _tokens(600, 1)
    lane.ask(chat[:300])
    lane.ask(chat)
    (leaf,) = lane.prefix_cache._leaves.values()
    depths = [s.token_count for s in leaf.leaf_snapshots or []]
    assert depths == [298, 598]
    uids = lane.submit(lane.task(_tokens(700, 2), 40)) if busy else []
    prompt = chat[: depths[-1] + more] + _tokens(max(0, more - 2), 3)
    answer, cached = lane.ask(prompt)
    assert answer == _cold(model, prompt)
    assert cached == (298 if more == 0 else 598)
    lane.finish(*uids)


def test_the_same_prompt_again_takes_no_other_slot(model: Model) -> None:
    """The health check sends the same 25 tokens every 5 minutes."""
    lane = _Lane(model)
    for _ in range(3):
        lane.ask(_tokens(25, seed=9))
    assert len(lane.prefix_cache.prompts) == 1


@pytest.mark.usefixtures("_small_scale")
def test_a_dropped_chat_leaves_nothing_behind(model: Model) -> None:
    """Chats with the same system prompt start from the snapshots of each other. When one is
    dropped, or its request is cancelled, nothing of the others may hold its buffers."""
    lane = _Lane(model)
    start = _tokens(512, seed=1)
    first = start + _tokens(300, seed=2)
    lane.ask(first)
    lane.ask(start + _tokens(5000, seed=3))
    (uid,) = lane.submit(lane.task(start + _tokens(5000, seed=4), 6))
    for _ in range(4):
        lane.step()
    lane.engine.cancel([uid])
    big = lane.prefix_cache._total_bytes()
    assert lane.prefix_cache._evict_lru_once(
        "test"
    )  # the first is worth less: 300 tokens
    assert [len(p) for p in lane.prefix_cache.prompts.values()] == [5512]
    lane.ask(first)
    lane.prefix_cache.release_active_leaf()  # it started from the other one
    lane.prefix_cache._leaves[1].low_priority = True
    assert lane.prefix_cache._evict_lru_once("test")
    assert [len(p) for p in lane.prefix_cache.prompts.values()] == [len(first)]
    assert lane.prefix_cache._total_bytes() < big / 4
    assert lane.histories() == [2]
    assert lane.ask(first)[1] == len(first) - 2
