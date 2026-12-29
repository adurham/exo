import contextlib
import os
from collections.abc import Generator
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.download.download_utils import build_model_path
from exo.shared.types.common import ModelId
from exo.shared.types.events import RunnerEvent
from exo.shared.types.tasks import TaskId
from exo.shared.types.worker.instances import BoundInstance
from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.utils.channels import MpReceiver, MpSender
from exo.worker.engines.base import Builder, Engine
from exo.worker.engines.mlx.models.registry import architecture_for_model
from exo.worker.runner.bootstrap import logger
from exo.worker.runner.context_length import read_model_context_length
from exo.worker.runner.llm_inference.batch_generator import (
    BatchGenerator,
    SequentialGenerator,
)
from exo.worker.runner.llm_inference.tool_parsers import make_mlx_parser

from .cache import KVPrefixCache
from .types import Model
from .utils_mlx import (
    initialize_mlx,
    load_mlx_items,
    use_generation_stream_by_default,
)
from .vision import VisionProcessor


def generates_in_batches(model: nn.Module) -> bool:
    """Whether requests share batched decode steps (BatchGenerator) or run one at a time
    (SequentialGenerator): batching is off with EXO_NO_BATCH, or for a model family whose
    cache can't be batched."""
    if os.environ.get("EXO_NO_BATCH"):
        return False
    architecture = architecture_for_model(model)
    return architecture is None or architecture.batched_generation


@dataclass
class MlxBuilder(Builder):
    model_id: ModelId
    event_sender: MpSender[RunnerEvent]
    cancel_receiver: MpReceiver[TaskId]
    inference_model: Model | None = None
    tokenizer: TokenizerWrapper | None = None
    group: mx.distributed.Group | None = None
    vision_processor: VisionProcessor | None = None
    # Captured during connect/load so build() can read instance-level
    # caps (max_prefix_sessions, max_prefix_bytes, max_kv_tokens,
    # kv_cache_bits) when constructing the prefix cache.
    bound_instance: BoundInstance | None = None
    # The longest context the loaded model takes; 0 if unknown
    context_length: int = 0

    def __post_init__(self) -> None:
        # upstream #2391. adurham fork: EXO_SINGLE_GPU_STREAM=0 skips it (kill switch,
        # restores the pre-merge default-stream behavior without a deploy).
        if os.environ.get("EXO_SINGLE_GPU_STREAM", "1") != "0":
            use_generation_stream_by_default()

    def connect(self, bound_instance: BoundInstance) -> None:
        self.group = initialize_mlx(bound_instance)
        self.bound_instance = bound_instance
        self._probe_data_path()

    def _probe_data_path(self) -> None:
        """Exercise the RDMA data path end-to-end BEFORE the model load.

        On this hardware a freshly established jaccl QP pair intermittently
        comes up with the UC data path silently dead (all_recv=0 on both
        ranks for the full reliable-deadline window; TCP side-channel fine;
        observed repeatedly on 2026-07-06, including on a freshly rebooted
        OS). When that happens, the failure previously surfaced only in
        WARMUP — after a multi-minute model load — so every dice roll on QP
        setup cost a full load cycle. Probe here with two collectives that
        mirror warmup's failing shapes (1-chunk tiny and ~128 KB multi-chunk
        at sz=2); on a reliable-deadline throw, group.reconnect() re-creates
        the QPs and the probe retries — each roll costs at most ~2×15 s and
        no load. Both ranks run connect() together, and observed failures
        are symmetric (both deadline), so both reach reconnect()'s
        coordinator barrier together.
        """
        group = self.group
        if group is None or group.size() < 2:
            return
        # Retry budget depends on what reconnect() actually rebuilds. The
        # dead data path survives QP-only recreation (3/3 in-process
        # reconnects failed 2026-07-06) but clears with a fresh ibv device
        # context. With MLX_JACCL_RECONNECT_FRESH=1 (jaccl e399ecfb9+),
        # reconnect() reopens the device contexts in-process — each retry is
        # then a REAL fresh-context roll, so retrying here (default 3) beats
        # a runner respawn. Without fresh mode, in-process retries are
        # futile: default 1, then fail fast to the supervisor re-place loop
        # (process respawn = fresh context). Probe runs pre-load either way,
        # so no roll ever costs a model load.
        _fresh = os.environ.get("MLX_JACCL_RECONNECT_FRESH") == "1"
        attempts = int(
            os.environ.get("EXO_JACCL_CONNECT_PROBE_ATTEMPTS", "3" if _fresh else "1")
        )
        for attempt in range(attempts + 1):
            try:
                small = mx.distributed.all_sum(mx.array([1.0]), group=group)
                mx.eval(small)
                large = mx.distributed.all_sum(
                    mx.zeros((32768,), dtype=mx.float32), group=group
                )
                mx.eval(large)
                if attempt > 0:
                    logger.info(
                        f"jaccl data-path probe passed after {attempt} reconnect(s)"
                    )
                return
            except Exception as probe_err:
                if attempt >= attempts or not hasattr(group, "reconnect"):
                    raise
                logger.warning(
                    f"jaccl data-path probe failed "
                    f"(attempt {attempt + 1}/{attempts + 1}): {probe_err}. "
                    "Reconnecting QPs and retrying."
                )
                group.reconnect()  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]

    def load(self, bound_instance: BoundInstance) -> Generator[ModelLoadingResponse]:
        self.bound_instance = bound_instance
        (
            self.inference_model,
            self.tokenizer,
            self.vision_processor,
        ) = yield from load_mlx_items(bound_instance, self.group)
        card = bound_instance.bound_shard.model_card
        self.context_length = read_model_context_length(
            build_model_path(card.model_id), card.context_length
        )
        logger.info(f"model takes up to {self.context_length} tokens of context")

    def close(self) -> None:
        with contextlib.suppress(NameError, AttributeError):
            del self.inference_model
        with contextlib.suppress(NameError, AttributeError):
            del self.tokenizer
        with contextlib.suppress(NameError, AttributeError):
            del self.group

    def build(
        self,
    ) -> Engine:
        assert self.inference_model
        assert self.tokenizer

        vision_processor = self.vision_processor

        tool_parser = None
        logger.info(
            f"model has_tool_calling={self.tokenizer.has_tool_calling} using tokens {self.tokenizer.tool_call_start}, {self.tokenizer.tool_call_end}"
        )
        if (
            self.tokenizer.tool_call_start
            and self.tokenizer.tool_call_end
            and self.tokenizer.tool_parser  # type: ignore
        ):
            tool_parser = make_mlx_parser(
                self.tokenizer.tool_call_start,
                self.tokenizer.tool_call_end,
                self.tokenizer.tool_parser,  # type: ignore
            )

        # Plumb instance-level caps to the prefix cache. Without this
        # max_sessions stayed None and the trie grew unbounded — the
        # eviction code at cache.py:_evict_if_needed only fires on a
        # cap, so a missing cap meant 100% no-op. Was the root cause
        # of repeated OOM wedges as Hermes accumulated leaves across
        # turns.
        instance = self.bound_instance.instance if self.bound_instance else None
        # Park files are keyed by the checkpoint they were computed from: a
        # re-quantized or replaced model under the same id must not restore old KV
        # (Fable consult). name + size + mtime of the .safetensors/.json files + the
        # KV cache bits, 12 hex chars.
        park_tag = str(self.model_id)
        try:
            from exo.worker.engines.mlx.kv_park import fingerprint_for_dir

            kv_bits = getattr(instance, "kv_cache_bits", None)
            park_tag = (
                str(self.model_id)
                + "-"
                + fingerprint_for_dir(build_model_path(str(self.model_id)), f"kv_bits={kv_bits}")
            )
        except Exception as ex:  # no fingerprint: keep the plain id
            logger.warning(f"kv_park: no model fingerprint: {ex}")
        kv_prefix_cache = KVPrefixCache(
            self.group,
            max_sessions=getattr(instance, "max_prefix_sessions", None),
            max_bytes=getattr(instance, "max_prefix_bytes", None),
            max_kv_tokens=getattr(instance, "max_kv_tokens", None),
            kv_cache_bits=getattr(instance, "kv_cache_bits", None),
            park_tag=park_tag,
        )

        device_rank = 0 if self.group is None else self.group.rank()
        if not generates_in_batches(self.inference_model):
            logger.info("using SequentialGenerator (batching disabled)")
            return SequentialGenerator(
                model=self.inference_model,
                tokenizer=self.tokenizer,
                group=self.group,
                tool_parser=tool_parser,
                kv_prefix_cache=kv_prefix_cache,
                model_id=self.model_id,
                device_rank=device_rank,
                cancel_receiver=self.cancel_receiver,
                event_sender=self.event_sender,
                vision_processor=vision_processor,
                context_length=self.context_length,
            )
        else:
            logger.info("using BatchGenerator")
            return BatchGenerator(
                model=self.inference_model,
                tokenizer=self.tokenizer,
                group=self.group,
                tool_parser=tool_parser,
                kv_prefix_cache=kv_prefix_cache,
                model_id=self.model_id,
                device_rank=device_rank,
                cancel_receiver=self.cancel_receiver,
                event_sender=self.event_sender,
                vision_processor=vision_processor,
                context_length=self.context_length,
            )
