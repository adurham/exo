# pyright: reportAny=false, reportUnknownVariableType=false, reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false, reportArgumentType=false, reportPrivateUsage=false
"""A small Qwen4, alone or split over ranks on one machine (a process each, ring backend), and
exo's engine on them, for the tests of a split Qwen4.

What comes from outside reaches the ranks of an instance at different moments: a request, and its
cancellation. Their clocks differ too. A script says when each of these is there, rank by rank; the
ranks must go on in step all the same, or they wait for each other for good."""

import json
import multiprocessing as mp
import os
import queue
import socket
import tempfile
import time
import traceback
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Self, final

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models.qwen4_moe import Model, ModelArgs

VOCAB = 96
# Seconds. A script takes one or two
STUCK_AFTER = float(os.environ.get("EXO_TEST_STUCK_AFTER", "60"))
# The first ids of the vocabulary: the end of an answer, and the marks around its thoughts
END, THINK, THOUGHT = 0, 2, 3


def small_qwen4(*, quantized: bool = False, spread: float = 0.1) -> Model:
    """The same random weights on every call and every rank. Quantized as the real checkpoint is:
    8 bits, and the n-gram table in groups of 32."""
    mx.random.seed(11)
    model = Model(
        ModelArgs(
            model_type="qwen4_moe",
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=64,
            linear_value_head_dim=64,
            num_experts=8,
            num_experts_per_tok=2,
            shared_expert_intermediate_size=128,
            moe_intermediate_size=128,
            vocab_size=VOCAB,
            hc_lowrank=64,
            full_attention_interval=2,
            ple_layer_ids=[1],
            ple_embed_dim=128,
            heads_per_ngram=2,
            ngram_vocab_size_base=2048,
            make_ngram_vocab_size_divisible_by=16,
            split_ngram_parts=4,
            indexer_n_heads=4,
            indexer_head_dim=64,
            indexer_budget=64,
            indexer_compress_ratio=4,
            eos_token_id=END,
            rope_parameters={
                "type": "default",
                "mrope_section": [3, 3, 2],
                "rope_theta": 10000,
                "partial_rotary_factor": 0.25,
            },
        )
    )
    params: list[tuple[str, mx.array]] = tree_flatten(model.parameters())
    model.load_weights(
        [
            (name, mx.random.normal(value.shape) * spread)
            if mx.issubdtype(value.dtype, mx.floating) and value.ndim > 1
            else (name, value)
            for name, value in params
        ]
    )
    if quantized:
        predicate = model.quant_predicate

        def how(path: str, module: nn.Module) -> bool | dict[str, Any]:
            return hasattr(module, "to_quantized") and predicate(path, module)

        nn.quantize(model, group_size=64, bits=8, class_predicate=how)
    model.eval()
    mx.eval(model.parameters())
    return model


def split(
    model: Model,
    group: mx.distributed.Group,
    cut: int | None = None,
    rank: int | None = None,
) -> tuple[Model, int]:
    """As exo does it: its registry knows the model, and takes progress from the generator.
    By layers if `cut` says which one is the second rank's first, else each layer (tensor
    parallelism). Returns the model, and for how many of its layers progress was reported."""
    from exo.worker.engines.mlx import auto_parallel

    if cut is None:
        loading = auto_parallel.tensor_auto_parallel(model, group)
    else:
        loading = auto_parallel.pipeline_auto_parallel(
            model, group, _shard(model, group.rank() if rank is None else rank, cut)
        )
    layers = 0
    while True:
        try:
            next(loading)
            layers += 1
        except StopIteration as stop:
            return stop.value, layers


def _shard(model: Model, rank: int, cut: int) -> Any:
    from exo.shared.models.model_cards import ModelCard, ModelId, ModelTask
    from exo.shared.types.backends import Backend
    from exo.shared.types.memory import Memory
    from exo.shared.types.worker.shards import PipelineShardMetadata

    count = len(model.layers)
    return PipelineShardMetadata(
        model_card=ModelCard(
            model_id=ModelId("test/small-qwen4"),
            storage_size=Memory.from_mb(1),
            n_layers=count,
            hidden_size=model.args.hidden_size,
            supports_tensor=True,
            tasks=[ModelTask.TextGeneration],
            backends=[Backend.MlxMetal],
        ),
        device_rank=rank,
        world_size=2,
        start_layer=0 if rank == 0 else cut,
        end_layer=cut if rank == 0 else count,
        n_layers=count,
    )


@dataclass(frozen=True)
class Ask:
    """A request that reaches rank r before its step at[r] (an instance alone: at[0])"""

    name: str
    prompt: Sequence[int]
    tokens: int = 6
    at: tuple[int, int] = (0, 0)
    request_class: str = "interactive"
    seed: int = 0
    temperature: float = 0.0
    # Its client wants to see log-probabilities
    logprobs: bool = False
    # Words that end the answer, as text
    stop: Sequence[str] = ()


@dataclass(frozen=True)
class Cancel:
    """5: it is there as step 5 begins. 5.5: it comes in the middle of step 5."""

    name: str
    at: tuple[float, float]


@dataclass(frozen=True)
class Forget:
    """The rank loses its cached prompts before this step (a failure of its own)"""

    rank: int
    at: int


@dataclass(frozen=True)
class Miss:
    """A prompt that the rank stores in this step is gone again at once"""

    rank: int
    at: int


@dataclass(frozen=True)
class Slip:
    """The rank writes other words than the other one in this step"""

    rank: int
    at: int


@dataclass(frozen=True)
class Script:
    asks: Sequence[Ask]
    cancels: Sequence[Cancel] = ()
    forgets: Sequence[Forget] = ()
    misses: Sequence[Miss] = ()
    slips: Sequence[Slip] = ()
    # A clock that shows this many seconds more after each step, at its rank's own rate
    seconds_per_step: float | None = None
    clock_rates: tuple[float, float] = (1.0, 1.0)
    # Set in the engine's modules while the script runs: "module.NAME"
    patches: Mapping[str, object] = field(default_factory=dict)
    keep_cache: bool = False
    # The most that cached prompts may take (maxPrefixBytes of an instance)
    cache_bytes: int | None = None
    # How full each rank's memory seems to be, from 0 to 1
    memory_used: tuple[float, float] | None = None
    # At which step a rank of two makes an exchange more than the other, or says that it is about
    # another text
    strays: Sequence[Slip] = ()
    others: Sequence[Slip] = ()


@dataclass
class Record:
    """What one rank did"""

    answers: dict[str, list[int]] = field(default_factory=dict)
    # Of a request that wants them: its tokens' log-probabilities, and the likeliest ones'
    logprobs: dict[str, list[list[float]]] = field(default_factory=dict)
    ended: dict[str, str] = field(default_factory=dict)
    # Which step gave a request's first token, and its end
    first_step: dict[str, int] = field(default_factory=dict)
    last_step: dict[str, int] = field(default_factory=dict)
    cached: dict[str, int] = field(default_factory=dict)
    # Why each answer ended: "length", "stop", or None if it was cancelled
    why: dict[str, str | None] = field(default_factory=dict)
    steps: int = 0
    # In which steps a prompt was to be stored
    stores: list[int] = field(default_factory=list)
    # How often the engine made the ranks forget all prompts, because they had different ones
    forgot: int = 0
    # The rows in each step's batch: with different ones the ranks' sums can't match
    rows: list[int] = field(default_factory=list)
    # Of all replies the steps, the drafted tokens that were checked, and the right ones
    drafts: tuple[int, int, int] = (0, 0, 0)
    # What the client is told of its reply: tokens, and the drafted ones that it has and hasn't
    usage: dict[str, tuple[int, int, int]] = field(default_factory=dict)


def _tokenizer() -> Any:
    from mlx_lm.tokenizer_utils import TokenizerWrapper
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = {f"t{i}": i for i in range(VOCAB) if i not in (THINK, THOUGHT)}
    words |= {"<think>": THINK, "</think>": THOUGHT}
    tokenizer = Tokenizer(models.WordLevel(words, unk_token="t1"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token=f"t{END}")
    return TokenizerWrapper(fast)


def _word(token: int) -> str:
    return {THINK: "<think>", THOUGHT: "</think>"}.get(token, f"t{token}")


@final
class _Clock:
    """In place of the engine modules' `time`"""

    def __init__(self, lane: "_Lane", seconds_per_step: float, rate: float) -> None:
        self.monotonic = lambda: 1000.0 + lane.now * seconds_per_step * rate

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


@final
class _Lane:
    """The engine as an instance's runner has it, on one rank"""

    def __init__(self, model: Model, group: mx.distributed.Group | None) -> None:
        from exo.shared.types.common import ModelId
        from exo.worker.engines.mlx.cache import KVPrefixCache
        from exo.worker.runner.llm_inference import batch_generator

        self.rank = 0 if group is None else group.rank()
        self.now = 0.0
        self._open: list[Cancel] = []
        self._group = group
        self.prefix_cache = KVPrefixCache(group, max_sessions=8)
        self._lose_all, self._forgot = self.prefix_cache.clear, 0
        self._misses: Sequence[Miss] = ()
        self._stores: list[int] = []
        self.prefix_cache.clear = self._forget_all
        for name in ("add_kv_cache", "update_kv_cache"):
            setattr(
                self.prefix_cache,
                name,
                self._store(getattr(self.prefix_cache, name)),
            )

        class Sink:
            def send(self, _event: object) -> None: ...

        def prompt_of(_tokenizer: object, params: Any, _model: object) -> str:
            return str(params.input[0].content)

        batch_generator._render_prompt = prompt_of
        self.engine = batch_generator.BatchGenerator(
            model=model,
            tokenizer=_tokenizer(),
            group=group,
            kv_prefix_cache=self.prefix_cache,
            tool_parser=None,
            model_id=ModelId("test/small-qwen4"),
            device_rank=self.rank,
            cancel_receiver=self,
            event_sender=Sink(),
            prefill_step_size=256,
        )
        self._slips: Sequence[Slip] = ()
        self._strays: Sequence[Slip] = ()
        self._others: Sequence[Slip] = ()
        decode = self.engine._gen.step

        def step() -> list[tuple[int, Any]]:
            self._go_astray(model)
            results = decode()
            if Slip(self.rank, int(self.now)) not in self._slips:
                return results
            return [
                (uid, it.model_copy(update={"token": (it.token + 1) % VOCAB}))
                for uid, it in results
            ]

        self.engine._gen.step = step

    def _go_astray(self, model: Model) -> None:
        now = Slip(self.rank, int(self.now))
        if now in self._strays:
            model.model.from_the_second(mx.array([1], dtype=mx.uint32), 1)
        if now in self._others:
            model.model.exchanges._digest ^= 1

    def _forget_all(self) -> None:
        self._forgot += 1
        self._lose_all()

    def _store(self, store: Any) -> Any:
        def stored(*args: Any, **kwargs: Any) -> Any:
            self._stores.append(int(self.now))
            result = store(*args, **kwargs)
            if Miss(self.rank, int(self.now)) in self._misses:
                leaves = self.prefix_cache._leaves
                newest = max(leaves.values(), key=lambda leaf: leaf.last_used)
                self.prefix_cache._decrement_ref_count(newest.node)
                del leaves[newest.leaf_id]
            return result

        return stored

    def collect(self) -> list[str]:
        """The runner's pipe of cancellations. The engine looks as a step begins, and may again"""
        due = [it for it in self._open if it.at[self.rank] <= self.now]
        self._open = [it for it in self._open if it not in due]
        self.now = int(self.now) + 0.5
        return [self._id(it.name) for it in due]

    def _id(self, name: str) -> str:
        return f"{self._names.index(name):036d}"

    def _task(self, ask: Ask) -> Any:
        from exo.shared.types.common import CommandId
        from exo.shared.types.tasks import TaskId, TextGeneration
        from exo.shared.types.text_generation import (
            InputMessage,
            InputMessageContent,
            TextGenerationTaskParams,
        )
        from exo.shared.types.worker.instances import InstanceId

        text = " ".join(_word(token) for token in ask.prompt)
        return TextGeneration(
            task_id=TaskId(self._id(ask.name)),
            command_id=CommandId(ask.name),
            instance_id=InstanceId("instance"),
            task_params=TextGenerationTaskParams(
                model=self.engine.model_id,
                input=[InputMessage(role="user", content=InputMessageContent(text))],
                max_output_tokens=ask.tokens,
                temperature=ask.temperature,
                seed=ask.seed,
                request_class=ask.request_class,
                logprobs=ask.logprobs,
                stop=list(ask.stop) or None,
                top_logprobs=3 if ask.logprobs else None,
            ),
        )

    def run(self, script: Script) -> Record:
        from exo.shared.types.chunks import TokenChunk
        from exo.shared.types.worker.runner_response import (
            CancelledResponse,
            FinishedResponse,
        )

        undo = self._prepare(script)
        record, step = Record(), 0
        try:
            while len(record.ended) < len(script.asks):
                self.now = float(step)
                for forget in script.forgets:
                    if (forget.rank, forget.at) == (self.rank, step):
                        self._lose_all()
                for ask in script.asks:
                    if ask.at[self.rank] == step:
                        self.engine.submit(self._task(ask))
                for task_id, result in self.engine.step():
                    name = self._names[int(str(task_id))]
                    if isinstance(result, (CancelledResponse, FinishedResponse)):
                        record.ended[name] = type(result).__name__
                        record.last_step[name] = step
                        continue
                    assert hasattr(result, "token_id"), f"{name}: {result}"
                    record.answers.setdefault(name, []).append(result.token_id)
                    if (usage := result.usage) is not None:
                        more = usage.completion_tokens_details
                        record.usage[name] = (
                            usage.completion_tokens,
                            more.accepted_prediction_tokens,
                            more.rejected_prediction_tokens,
                        )
                    if isinstance(result, TokenChunk) and result.logprob is not None:
                        likeliest = [it.logprob for it in result.top_logprobs or ()]
                        record.logprobs.setdefault(name, []).append(
                            [result.logprob, *likeliest]
                        )
                    record.first_step.setdefault(name, step)
                    record.why[name] = result.finish_reason
                    if result.usage is not None:
                        details = result.usage.prompt_tokens_details
                        record.cached[name] = details.cached_tokens
                record.rows.append(len(self.engine._active_tasks))
                step += 1
                assert step < 3000, f"no end of {self._names}: {record}"
        finally:
            for module, name, value in undo:
                setattr(module, name, value)
        record.steps, record.forgot, record.stores = step, self._forgot, self._stores
        if (drafted := self.engine._gen._drafted) is not None:
            tally = drafted.tally
            record.drafts = tally.steps, tally.checked, tally.right
            tally.steps = tally.checked = tally.right = 0
        return record

    def _prepare(self, script: Script) -> list[tuple[ModuleType, str, object]]:
        from exo.worker.engines.mlx import cache
        from exo.worker.engines.mlx.generator import batch_generate, generate

        self._names = [ask.name for ask in script.asks]
        self._open = list(script.cancels)
        self._slips, self._misses = script.slips, script.misses
        self._strays, self._others = script.strays, script.others
        self._forgot, self._stores = 0, []
        self.prefix_cache._max_bytes = script.cache_bytes
        if not script.keep_cache:
            self._lose_all()
        modules = {"batch_generate": batch_generate, "generate": generate}
        patches: list[tuple[ModuleType, str, object]] = []
        for path, value in script.patches.items():
            module, name = path.split(".")
            patches.append((modules[module], name, value))
        if script.seconds_per_step is not None:
            clock = _Clock(self, script.seconds_per_step, script.clock_rates[self.rank])
            patches += [(module, "time", clock) for module in modules.values()]
        if script.memory_used is not None:
            used = script.memory_used[self.rank]
            patches.append((cache, "get_memory_used_percentage", lambda: used))
        undo = [(module, name, getattr(module, name)) for module, name, _ in patches]
        for module, name, value in patches:
            setattr(module, name, value)
        return undo


class _ControlChannel:
    """What the ranks agree on goes over a connection of its own on the Studios (TCP, beside RDMA),
    which waits for nothing else. The ring backend has none, so this is one, for two ranks."""

    def __init__(self, rank: int, port: int) -> None:
        self._rank = rank
        if rank == 0:
            with socket.create_server(("127.0.0.1", port)) as server:
                self._peer, _ = server.accept()
        else:
            self._peer = self._reach(port)
        self._peer.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    @staticmethod
    def _reach(port: int) -> socket.socket:
        while True:
            try:
                return socket.create_connection(("127.0.0.1", port))
            except ConnectionRefusedError:
                time.sleep(0.05)

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return 2

    def everybodys(self, mine: np.ndarray) -> list[np.ndarray]:
        """Of each rank, in their order. They have to say the same amount"""
        self._peer.sendall(mine.tobytes())
        said = b""
        while len(said) < mine.nbytes:
            more = self._peer.recv(mine.nbytes - len(said))
            if not more:
                raise ConnectionError("the other rank is gone")
            said += more
        other = np.frombuffer(said, mine.dtype).reshape(mine.shape)
        return [mine, other] if self._rank == 0 else [other, mine]


def _as_on_the_studios(control: _ControlChannel) -> None:
    """JACCL (RDMA) does everything that goes over the model's group in the order in which it was
    started, on a queue of its own: beside the GPU's work, and beside the control channel."""
    queue = mx.new_stream(mx.cpu)
    combine: dict[str, Callable[[list[np.ndarray]], np.ndarray]] = {
        "all_sum": lambda said: np.sum(said, axis=0),
        "all_min": lambda said: np.min(said, axis=0),
        "all_max": lambda said: np.max(said, axis=0),
        "all_gather": lambda said: np.concatenate([np.atleast_1d(it) for it in said]),
    }

    def routed(name: str) -> Callable[..., mx.array]:
        over_the_group = getattr(mx.distributed, name)

        def call(x: mx.array, *, group: Any = None, stream: Any = None) -> mx.array:
            if group is control:
                return mx.array(combine[name](control.everybodys(np.array(x))))
            return over_the_group(x, group=group, stream=queue)

        return call

    for name in combine:
        setattr(mx.distributed, name, routed(name))


def start_rank(rank: int, hostfile: str, control_port: int) -> mx.distributed.Group:
    """This process as one of two ranks"""
    from exo.worker.engines.mlx import utils_mlx

    os.environ |= {"MLX_HOSTFILE": hostfile, "MLX_RANK": str(rank)}
    group = mx.distributed.init(backend="ring", strict=True)
    control = _ControlChannel(rank, control_port)
    _as_on_the_studios(control)
    utils_mlx._COORD_GROUP_CACHE[id(group)] = control
    return group


# How often the head of `_with_drafts` is wrong, in percent. Not set: there is no head
WRONG = "EXO_TEST_WRONG_DRAFTS"


def _with_drafts(wrong: int) -> None:
    """The small model gets a draft head that knows what the model says next, and is wrong now and
    then. For that it needs all tokens of a reply and of its prompt, from wherever these come: so it
    keeps them in the rows that a cached prompt brings along. It also looks whether the hidden
    states that it gets are those of the tokens that it gets with them."""
    from exo.download import download_utils
    from exo.worker.engines.mlx.models.qwen4 import draft, writer

    @final
    class Knowing(draft.DraftHead):
        def __init__(self) -> None:
            self._model = small_qwen4()
            self._model.model.hyper_connection_mixer.__class__ = writer._Mixer
            # After some tokens: the caches, what the last layer made of the last one, and the next
            self._known: dict[tuple[int, ...], tuple[Any, np.ndarray, int]] = {}
            self._history: list[tuple[int, ...]] = []

        def parameters(self) -> list[mx.array]:
            return []

        def after(self, tokens: tuple[int, ...]) -> tuple[Any, np.ndarray, int]:
            if tokens in self._known:
                return self._known[tokens]
            start = len(tokens) - 1
            while start and tokens[:start] not in self._known:
                start -= 1
            cache = self._model.make_cache()
            if start:
                there = self._known[tokens[:start]][0]
                cache = [
                    it.share() if hasattr(it, "history") else it.extract(0)
                    for it in there
                ]
            while start < len(tokens):
                stop = min(len(tokens), start + 256)
                logits = self._model(mx.array([tokens[start:stop]]), cache=cache)
                start = stop
            mixer = self._model.model.hyper_connection_mixer
            hidden = np.array(mixer.__dict__.pop("seen")[0, -1].astype(mx.float32))
            found = cache, hidden, int(mx.argmax(logits[0, -1]).item())
            self._known[tokens] = found
            while len(self._known) > 200:
                del self._known[next(iter(self._known))]
            return found

        def read(self, cache: Any, hidden: mx.array, tokens: mx.array) -> None:
            if cache.offset == 0 and cache.open is None:
                # Nothing comes before it, so it has no row
                cache.first = int(tokens[0, 0].item())
            super().read(cache, hidden, tokens)

        def _fuse(self, tokens: mx.array, hidden: mx.array) -> mx.array:
            behind = tokens[..., None].astype(mx.float32)
            return mx.concatenate([behind, hidden.astype(mx.float32)], axis=-1)

        def _append(self, cache: Any, fused: mx.array) -> None:
            cache.append(fused[:, None], fused[:, None, :, :1])

        def _layer(self, x: mx.array, caches: Any, what: Any) -> mx.array:
            # `what`: whose the rows are; or for each reply the guesses before this one
            is_own = isinstance(what, list)
            spans = [(n, n + 1) for n in range(len(caches))]
            self._history, said = [], []
            for n, (cache, (start, stop)) in enumerate(
                zip(caches, spans if is_own else what.spans(), strict=True)
            ):
                guessed = mx.zeros((1, 0))
                if is_own:
                    token = x[:, start:stop, 0]
                    before = guessed if what[n] is None else what[n][0]
                    guessed = mx.concatenate([before, token], axis=1)
                    what[n] = (guessed, guessed)
                else:
                    self._append(cache, x[:, start:stop])
                rows = np.array(cache.keys_and_values()[0][0, 0])
                tokens = (
                    cache.first,
                    *(int(it) for it in rows[:, 0]),
                    *(int(it) for it in np.array(guessed)[0]),
                )
                if not is_own:
                    # The last one's is the one before `tokens[-1]`
                    right = self.after(tokens[:-1])[1]
                    if not np.allclose(rows[-1, 1:], right, rtol=2e-2, atol=2e-2):
                        near = [
                            float(
                                np.abs(
                                    rows[n, 1:] - self.after(tokens[: n + 1])[1]
                                ).max()
                            )
                            for n in range(len(rows))
                        ]
                        raise AssertionError(
                            f"this hidden state is another token's: {len(tokens)=} {start=} {stop=} "
                            f"rows={len(rows)} first={cache.first} last tokens={tokens[-6:]} "
                            f"differences={[round(it, 3) for it in near[:8]]} .. {[round(it, 3) for it in near[-8:]]}"
                        )
                self._history.append(tokens)
                said.append(0.0)
            return mx.array([said])[..., None]

        def _choose(self, hidden: mx.array) -> tuple[mx.array, mx.array]:
            best: list[int] = []
            chances: list[float] = []
            for tokens in self._history:
                luck = zlib.crc32(repr(tokens).encode())
                bad = luck % 100 < wrong
                best.append((self.after(tokens)[2] + bad) % VOCAB)
                chances.append((0.2, 0.6, 0.95, 0.99)[luck // 100 % 4])
            return mx.array(best, dtype=mx.uint32), mx.array(chances)

    draft.load = lambda _directory, _model: Knowing()
    download_utils.build_model_path = lambda _model_id: Path("/nowhere")


def _rank(
    rank: int,
    ring: tuple[str, int] | None,
    environment: dict[str, str],
    cut: int | None,
    jobs: Any,
    done: Any,
) -> None:
    os.environ.update(environment)
    try:
        # As a runner does before anything else: without them mlx-lm's own step runs
        from exo.worker.engines.mlx.patches import apply_mlx_patches

        apply_mlx_patches()
        if not hasattr(mx.metal, "gpu_time_ns"):
            mx.metal.gpu_time_ns = lambda: 0
        group = None if ring is None else start_rank(rank, *ring)
        model = small_qwen4()
        if group is not None:
            model, _ = split(model, group, cut)
        if WRONG in environment:
            _with_drafts(int(environment[WRONG]))
        lane = _Lane(model, group)
        while (script := jobs.get()) is not None:
            done.put((rank, lane.run(script), None))
    except BaseException:
        done.put((rank, None, traceback.format_exc()))
        raise


def free_ports(count: int) -> list[int]:
    sockets = [socket.socket() for _ in range(count)]
    for it in sockets:
        it.bind(("127.0.0.1", 0))
    ports = [it.getsockname()[1] for it in sockets]
    for it in sockets:
        it.close()
    return ports


def write_hostfile(folder: Path) -> tuple[str, int]:
    """Of a ring of two, and the port for their control channel"""
    *ring, control = free_ports(3)
    path = folder / "hosts.json"
    path.write_text(json.dumps([f"127.0.0.1:{port}" for port in ring]))
    return str(path), control


@final
class Ranks:
    """An instance of the small model on `count` ranks, split by layers with a `cut`. One whose
    ranks got stuck, or failed, is started again for the next script."""

    def __init__(
        self, count: int, environment: Mapping[str, str], cut: int | None = None
    ) -> None:
        self.count = count
        self.environment = dict(environment)
        self.cut = cut
        self._processes: list[Any] = []
        self._folder = tempfile.TemporaryDirectory()
        self._jobs: list[Any] = []
        self._done: Any = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self._stop()
        self._folder.cleanup()

    def _start(self) -> None:
        context = mp.get_context("spawn")
        ring = write_hostfile(Path(self._folder.name)) if self.count > 1 else None
        self._done = context.Queue()
        self._jobs = [context.Queue() for _ in range(self.count)]
        self._processes = [
            context.Process(
                target=_rank,
                args=(rank, ring, self.environment, self.cut, jobs, self._done),
            )
            for rank, jobs in enumerate(self._jobs)
        ]
        for it in self._processes:
            it.start()

    def _stop(self) -> None:
        for it in self._processes:
            it.kill()
            it.join()
        self._processes = []

    def failures(self, script: Script, within: float = 30.0) -> list[str]:
        """How each rank ends that doesn't get through it: with an error, or none it can tell.
        Raises if one goes on, or hangs."""
        if not self._processes:
            self._start()
            within += 60.0
        for jobs in self._jobs:
            jobs.put(script)
        ends = ["" for _ in self._processes]
        try:
            for it in self._processes:
                it.join(timeout=within)
                assert it.exitcode, (
                    "a rank goes on as if nothing had happened, or hangs"
                )
            while not self._done.empty():
                rank, _, error = self._done.get()
                ends[rank] = error or "no error"
        finally:
            self._stop()
        return ends

    def run(self, script: Script, within: float = STUCK_AFTER) -> list[Record]:
        """What each rank did. Raises if one fails, or if they aren't done in time."""
        if not self._processes:
            self._start()
            within += 60.0
        for jobs in self._jobs:
            jobs.put(script)
        records: dict[int, Record] = {}
        try:
            for _ in range(self.count):
                rank, record, error = self._done.get(timeout=within)
                if error is not None:
                    raise AssertionError(f"rank {rank} failed:\n{error}")
                records[rank] = record
        except queue.Empty:
            self._stop()
            raise AssertionError(
                f"the ranks are stuck: {sorted(records)} of {self.count} are done"
            ) from None
        except AssertionError:
            self._stop()
            raise
        return [records[rank] for rank in range(self.count)]
