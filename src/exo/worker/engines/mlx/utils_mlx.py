import json
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable, Generator
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from exo.worker.engines.mlx.vision import VisionProcessor

# Monkey-patch for transformers 5.x compatibility
# Kimi's tokenization_kimi.py imports bytes_to_unicode from the old location
# which was moved in transformers 5.0.0rc2
try:
    import transformers.models.gpt2.tokenization_gpt2 as gpt2_tokenization
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    if not hasattr(gpt2_tokenization, "bytes_to_unicode"):
        gpt2_tokenization.bytes_to_unicode = bytes_to_unicode  # type: ignore[attr-defined]
except ImportError:
    pass  # transformers < 5.0 or bytes_to_unicode not available

from mlx_lm.models.cache import KVCache
from mlx_lm.models.deepseek_v3 import DeepseekV3Model
from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.shared.models.model_cards import ModelId
from exo.worker.engines.mlx.constants import TRUST_REMOTE_CODE

try:
    from mlx_lm.tokenizer_utils import load_tokenizer
except ImportError:
    from mlx_lm.tokenizer_utils import load as load_tokenizer
import contextlib

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import generation_stream
from mlx_lm.utils import load_model
from pydantic import RootModel

from exo.download.download_utils import build_model_path
from exo.shared.types.common import Host
from exo.shared.types.memory import Memory
from exo.shared.types.tasks import TaskId, TextGeneration
from exo.shared.types.text_generation import ChatTemplateValue, TextGenerationTaskParams
from exo.shared.types.worker.instances import (
    BoundInstance,
    MlxJacclInstance,
    MlxRingInstance,
)
from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.shared.types.worker.shards import (
    CfgShardMetadata,
    PipelineShardMetadata,
    ShardMetadata,
    TensorShardMetadata,
)
from exo.worker.engines.mlx.auto_parallel import (
    get_inner_model,
    get_layers,
    pipeline_auto_parallel,
    tensor_auto_parallel,
)
from exo.worker.engines.mlx.types import Model
from exo.worker.runner.bootstrap import logger


def get_weights_size(model_shard_meta: ShardMetadata) -> Memory:
    return Memory.from_float_kb(
        (model_shard_meta.end_layer - model_shard_meta.start_layer)
        / model_shard_meta.n_layers
        * model_shard_meta.model_card.storage_size.in_kb
        / (
            1
            if isinstance(model_shard_meta, PipelineShardMetadata)
            else model_shard_meta.world_size
        )
    )


class HostList(RootModel[list[str]]):
    @classmethod
    def from_hosts(cls, hosts: list[Host]) -> "HostList":
        return cls(root=[str(host) for host in hosts])


# jaccl init retry-with-backoff. A runner SIGKILLed mid-RDMA (the c>=2 peer
# wedge path) leaks its QPs; the Thunderbolt RDMA driver reaps them
# ASYNCHRONOUSLY, so the very next runner's `queue_pair_rtr` hits errno 16
# (EBUSY) and crashes. Without backoff the master re-places instantly with a
# FRESH instance_id (placement.py mints a new one each time), resetting the
# per-instance retry budget — so the loop hammers <1s apart forever, keeping the
# device saturated and never letting the leaked QPs drain (instance stuck
# PREPARING until a full redeploy). Retrying init IN-PROCESS with backoff fixes
# it at the source: a failed init RAII-destroys its own QPs (Connection::
# ~Connection -> ibv_destroy_qp), so retries don't accumulate, and the wait lets
# the prior runner's leaked QPs get reaped -> a later attempt succeeds, usually
# WITHOUT the runner ever crashing (no re-place cycle at all). Total worst-case
# wait stays under the supervisor's 180s bring-up watchdog.
_JACCL_INIT_MAX_ATTEMPTS = int(os.environ.get("EXO_JACCL_INIT_MAX_ATTEMPTS", "6"))
_JACCL_INIT_BACKOFF_BASE = float(os.environ.get("EXO_JACCL_INIT_BACKOFF_BASE", "3.0"))
_JACCL_INIT_BACKOFF_CAP = float(os.environ.get("EXO_JACCL_INIT_BACKOFF_CAP", "30.0"))


def _init_jaccl_with_backoff(rank: int) -> mx.distributed.Group:
    """mx.distributed.init(jaccl) with backoff over transient RDMA-busy init
    failures (leaked-QP EBUSY from a prior runner's ungraceful teardown)."""
    for attempt in range(_JACCL_INIT_MAX_ATTEMPTS):
        try:
            group = mx.distributed.init(backend="jaccl", strict=True)
            if attempt > 0:
                logger.info(
                    f"rank {rank} jaccl init succeeded on attempt {attempt + 1}"
                )
            return group
        except Exception as e:
            if attempt + 1 >= _JACCL_INIT_MAX_ATTEMPTS:
                raise
            delay = min(
                _JACCL_INIT_BACKOFF_CAP, _JACCL_INIT_BACKOFF_BASE * (2.0**attempt)
            )
            logger.warning(
                f"rank {rank} jaccl init attempt {attempt + 1}/"
                f"{_JACCL_INIT_MAX_ATTEMPTS} failed: {e}. Likely leaked-QP EBUSY "
                f"from a prior runner's RDMA teardown; backing off {delay:.0f}s to "
                f"let the device drain, then retrying."
            )
            time.sleep(delay)
    # Unreachable: the final attempt either returns or raises above.
    raise RuntimeError("jaccl init retry loop exited unexpectedly")


def mlx_distributed_init(
    bound_instance: BoundInstance,
) -> mx.distributed.Group:
    """
    Initialize MLX distributed.
    """
    rank = bound_instance.bound_shard.device_rank
    logger.info(f"Starting initialization for rank {rank}")

    with tempfile.TemporaryDirectory() as tmpdir:
        coordination_file = str(
            Path(tmpdir) / f"hosts_{bound_instance.instance.instance_id}_{rank}.json"
        )
        # TODO: singleton instances
        match bound_instance.instance:
            case MlxRingInstance(hosts_by_node=hosts_by_node, ephemeral_port=_):
                hosts_for_node = hosts_by_node[bound_instance.bound_node_id]
                hosts_json = HostList.from_hosts(hosts_for_node).model_dump_json()

                with open(coordination_file, "w") as f:
                    _ = f.write(hosts_json)

                logger.info(
                    f"rank {rank} hostfile: {coordination_file} hosts: {hosts_json}"
                )

                os.environ["MLX_HOSTFILE"] = coordination_file
                os.environ["MLX_RANK"] = str(rank)
                # os.environ["MLX_RING_VERBOSE"] = "1"  # NOTE: we don't use it enough to care (turn on again if need to)

                group = mx.distributed.init(backend="ring", strict=True)

            case MlxJacclInstance(
                jaccl_devices=jaccl_devices, jaccl_coordinators=jaccl_coordinators
            ):
                assert all(
                    jaccl_devices[i][i] is None for i in range(len(jaccl_devices))
                )
                # Use RDMA connectivity matrix
                jaccl_devices_json = json.dumps(jaccl_devices)

                with open(coordination_file, "w") as f:
                    _ = f.write(jaccl_devices_json)

                jaccl_coordinator = jaccl_coordinators[bound_instance.bound_node_id]

                logger.info(
                    f"rank {rank} MLX_IBV_DEVICES: {coordination_file} with devices: {jaccl_devices_json}"
                )
                logger.info(f"rank {rank} MLX_JACCL_COORDINATOR: {jaccl_coordinator}")
                os.environ["MLX_IBV_DEVICES"] = coordination_file
                os.environ["MLX_RANK"] = str(rank)
                os.environ["MLX_JACCL_COORDINATOR"] = jaccl_coordinator
                group = _init_jaccl_with_backoff(rank)

        logger.info(f"Rank {rank} mlx distributed initialization complete")

        return group


def initialize_mlx(
    bound_instance: BoundInstance,
) -> mx.distributed.Group:
    # should we unseed it?
    # TODO: pass in seed from params
    mx.random.seed(42)

    assert len(bound_instance.instance.shard_assignments.node_to_runner) > 1, (
        "Tried to initialize mlx for a single node instance"
    )
    return mlx_distributed_init(bound_instance)


def load_mlx_items(
    bound_instance: BoundInstance,
    group: mx.distributed.Group | None,
) -> Generator[
    ModelLoadingResponse, None, tuple[Model, TokenizerWrapper, "VisionProcessor | None"]
]:
    set_wired_limit_for_model(get_weights_size(bound_instance.bound_shard))

    if group is None:
        logger.info(f"Single device used for {bound_instance.instance}")
        model_path = build_model_path(bound_instance.bound_shard.model_card.model_id)
        start_time = time.perf_counter()
        # Capture the post-sanitize weight key set while the real load runs
        # (no second load — see _RecordLoadedWeightKeys), then hand it to the
        # strict=False guard below. Without this the guard must skip
        # sanitize()-defining architectures, DSv4 included.
        with _RecordLoadedWeightKeys() as _loaded_keys:
            model, _ = load_model(model_path, lazy=True, strict=False)
        # 2026-09-15 audit: strict=False here means a checkpoint/model
        # mismatch would otherwise silently proceed with default-init
        # params for whatever didn't load -- the same failure shape as the
        # DSpark checkpoint-key-mismatch incident, just on the main model
        # load instead of an optional draft head. See
        # _run_strict_false_load_guard's own docstring for the full
        # rationale, and _RecordLoadedWeightKeys for why the sanitize-aware
        # skip is now a fallback rather than the only behaviour.
        _run_strict_false_load_guard(model, model_path, _loaded_keys)
        # Eval layers one by one for progress reporting
        try:
            inner = get_inner_model(model)
            layers = get_layers(inner)
            total = len(layers)
            for i, layer in enumerate(layers):
                mx.eval(layer)  # type: ignore
                yield ModelLoadingResponse(layers_loaded=i, total=total)
        except ValueError as e:
            logger.opt(exception=e).debug(
                "Model architecture doesn't support layer-by-layer progress tracking",
            )
        mx.eval(model)
        end_time = time.perf_counter()
        logger.info(f"Time taken to load model: {(end_time - start_time):.2f}s")
        from exo.worker.engines.mlx.patches import maybe_apply_patches

        maybe_apply_patches(model, model_path)
        tokenizer = get_tokenizer(model_path, bound_instance.bound_shard)

    else:
        logger.info("Starting distributed init")
        start_time = time.perf_counter()
        model, tokenizer = yield from shard_and_load(
            bound_instance.bound_shard,
            group=group,
        )
        end_time = time.perf_counter()
        logger.info(
            f"Time taken to shard and load model: {(end_time - start_time):.2f}s"
        )

        # --- Non-rank-0 nodes: pull MTP q4 from rank 0 after barrier ---
        shard_meta = bound_instance.bound_shard
        _is_pp_r0 = (
            isinstance(shard_meta, PipelineShardMetadata)
            and shard_meta.device_rank == 0
        )
        if not _is_pp_r0 and os.environ.get("EXO_SPECULATIVE", "0") == "1":
            try:
                import hashlib

                from .generator.batch_generate import ExoBatchGenerator

                _resolver = ExoBatchGenerator.__new__(ExoBatchGenerator)
                _resolver.model = model
                _resolver.model_id = shard_meta.model_card.model_id
                _mtp_repo = _resolver._detect_mtp_repo()
                if _mtp_repo:
                    _cache_dir = Path.home() / ".cache" / "exo" / "mtp_weights"
                    _cache_dir.mkdir(parents=True, exist_ok=True)
                    _cache_key = hashlib.md5(_mtp_repo.encode()).hexdigest()[:12]
                    _q4_path = _cache_dir / f"mtp_{_cache_key}_q4.safetensors"

                    if not _q4_path.exists():
                        _q4_filename = _q4_path.name
                        from exo.shared.constants import EXO_FILE_SERVER_PORT

                        _peer_ips = _find_peer_ips()
                        _downloaded = False
                        for _ip in _peer_ips:
                            _url = f"http://{_ip}:{EXO_FILE_SERVER_PORT}/mtp_cache/{_q4_filename}"
                            try:
                                import urllib.request

                                logger.info(f"Downloading MTP q4 from peer: {_url}")
                                urllib.request.urlretrieve(_url, str(_q4_path))
                                logger.info(f"MTP q4 downloaded via P2P: {_q4_path}")
                                _downloaded = True
                                break
                            except Exception as e:
                                logger.warning(
                                    f"P2P MTP download from {_ip} failed: {e}"
                                )

                        if not _downloaded:
                            _resolver._resolve_mtp_weights()
                    else:
                        logger.info(f"MTP weights ready (cached): {_q4_path}")
            except Exception as e:
                logger.warning(f"MTP preparation failed on non-rank-0: {e}")

    set_wired_limit_for_model(get_weights_size(bound_instance.bound_shard))

    mx.clear_cache()

    vision_config = bound_instance.bound_shard.model_card.vision

    if vision_config is not None:
        from exo.worker.engines.mlx.vision import VisionProcessor

        vision_start_time = time.perf_counter()
        try:
            vision_processor: VisionProcessor | None = VisionProcessor(
                vision_config, bound_instance.bound_shard.model_card.model_id
            )
            vision_processor.load()
            logger.info(
                f"Time taken to load vision weights: {(time.perf_counter() - vision_start_time):.2f}s"
            )
        except Exception as e:
            logger.opt(exception=e).error(
                "Failed to load vision weights — disabling vision for this runner"
            )
            vision_processor = None
    else:
        vision_processor = None

    return cast(Model, model), tokenizer, vision_processor


def shard_and_load(
    shard_metadata: ShardMetadata,
    group: mx.distributed.Group,
) -> Generator[ModelLoadingResponse, None, tuple[nn.Module, TokenizerWrapper]]:
    model_path = build_model_path(shard_metadata.model_card.model_id)

    # --- Prepare MTP weights BEFORE model load (rank 0 only, no OOM risk) ---
    _is_pp_for_mtp = (
        isinstance(shard_metadata, PipelineShardMetadata)
        and shard_metadata.device_rank == 0
    )
    if _is_pp_for_mtp and os.environ.get("EXO_SPECULATIVE", "0") == "1":
        try:
            _prepare_mtp_weights(shard_metadata.model_card.model_id, model_path)
        except Exception as e:
            logger.warning(f"MTP weight preparation failed: {e}")

    with _RecordLoadedWeightKeys() as _loaded_keys:
        model, _ = load_model(model_path, lazy=True, strict=False)
    logger.debug(model)
    # 2026-09-15 audit: same strict=False visibility gap as the
    # single-device path above (load_mlx_items) -- see
    # _run_strict_false_load_guard's own docstring for the full rationale.
    # This IS the production distributed-serving load path (TP/PP), so this
    # call site matters at least as much as the single-device one.
    _run_strict_false_load_guard(model, model_path, _loaded_keys)

    # Optionally overlay the DEDICATED mlx-community DSv4 MTP head onto the
    # native (checkpoint-bundled) mtp[0], BEFORE tensor sharding. The dedicated
    # head (mlx-community/DeepSeek-V4-Flash-MTP-bf16) is the same trained MTP
    # weights re-packaged (fused switch_mlp, decoder.* prefix, affine-8bit).
    # We overlay here while the module is still unsharded so the subsequent
    # tensor_auto_parallel shards it identically to the native head. Gated by
    # EXO_DSV4_MTP_DEDICATED=1 so the proven native path stays the default.
    if (
        os.environ.get("EXO_DSV4_MTP", "0") == "1"
        and os.environ.get("EXO_DSV4_MTP_DEDICATED", "0") == "1"
    ):
        try:
            _overlay_dsv4_dedicated_mtp(model, model_path)
        except Exception as e:
            logger.warning(
                f"DSv4 dedicated MTP overlay failed ({e}); keeping native MTP head."
            )

    # DSpark 3-stage draft head (task #19, arXiv:2607.05147). Attached BEFORE
    # tensor sharding so its DeepseekV4MoE ffns shard exactly like the native
    # mtp head's. Draft-phase swap in dsv4_mtp is separately gated on the
    # module being present.
    #
    # EXO_DSV4_DSPARK_NATIVE=1 (2026-08-04) selects the checkpoint's OWN
    # bundled mtp.0/1/2.* DSpark head instead of the separately-converted
    # local head (EXO_DSV4_DSPARK_DIR) — use this for checkpoints (e.g.
    # deepseek-ai/DeepSeek-V4-Flash-0731) that ship their own trained draft
    # weights, so verify runs against a head actually trained on THIS
    # checkpoint's hidden-state distribution rather than a different
    # (e.g. preview) checkpoint's. Falls back to the local-head overlay if
    # unset, preserving prior behavior.
    # DSPARK HEAD-LOAD GATE (P4v2 milestone M0, 2026-08-24). Attaching the
    # head costs ~10 GB of resident unified memory per node (measured: the
    # local head's model.safetensors is 10,876,789,654 B on disk) and holds
    # it for the process lifetime. On 128 GB nodes documented at ~125 GB
    # co-resident weights, that is the single largest recoverable resource
    # in the config — IF nothing can use it.
    #
    # Two, and only two, runtime consumers of ``model.model.dspark`` exist:
    #
    #   (a) TP: ``DSv4MTPBatchGenerator._speculative_next``'s DSpark draft
    #       branch. Reaching it needs the generator to be CONSTRUCTED, which
    #       needs ``EXO_SPECULATIVE=1`` (batch_generate.__post_init__:813)
    #       AND ``is_dsv4_with_mtp``, i.e. ``hasattr(inner,"mtp")``, which
    #       only exists when ``EXO_DSV4_MTP=1`` (deepseek_v4.py:6500-6507).
    #       Both flags, not either.
    #   (b) PP: ``pp_dspark_decode_loop``, selected inside the
    #       ``_pp_spec_active`` block, which needs ``EXO_SPECULATIVE=1`` +
    #       a non-empty ``EXO_PP_DRAFT_MODEL`` + genuine Pipeline sharding
    #       (``get_pipeline_info`` non-None). It does NOT need
    #       ``EXO_DSV4_MTP``.
    #
    # Live production before this change was ``EXO_SPECULATIVE=1
    # EXO_DSV4_MTP=0`` under Tensor sharding — path (a) blocked by MTP=0,
    # path (b) blocked by Tensor sharding. The head loaded, warmed, held
    # ~10 GB, and could never draft. This gate encodes exactly the
    # disjunction above, so every configuration that CAN draft still loads
    # the head bit-identically; only the provably-dead configurations skip
    # it. ``EXO_DSV4_DSPARK_FORCE_LOAD=1`` overrides (e.g. to measure the
    # head's own load/memory cost deliberately).
    #
    # RANK CONSISTENCY: every input is an env var that start_cluster.sh
    # propagates identically to all nodes, plus the shard-metadata type,
    # which is the same class on both ranks in either sharding mode. So all
    # ranks take the same branch. The all_sum guard below still covers a
    # per-rank overlay ATTEMPT failure.
    _dspark_env_on = os.environ.get("EXO_DSV4_DSPARK", "0") == "1"
    _spec_on = os.environ.get("EXO_SPECULATIVE", "0") == "1"
    _dspark_force = os.environ.get("EXO_DSV4_DSPARK_FORCE_LOAD", "0") == "1"
    _tp_consumer = _spec_on and os.environ.get("EXO_DSV4_MTP", "0") == "1"
    _pp_consumer = (
        _spec_on
        and bool(os.environ.get("EXO_PP_DRAFT_MODEL", ""))
        and isinstance(shard_metadata, PipelineShardMetadata)
    )
    _dspark_usable = _tp_consumer or _pp_consumer or _dspark_force
    if _dspark_env_on and not _dspark_usable:
        logger.warning(
            "DSpark head load SKIPPED (~10 GB/node reclaimed): "
            "EXO_DSV4_DSPARK=1 but no runtime consumer is reachable — "
            f"EXO_SPECULATIVE={os.environ.get('EXO_SPECULATIVE', '0')} "
            f"EXO_DSV4_MTP={os.environ.get('EXO_DSV4_MTP', '0')} "
            f"sharding={type(shard_metadata).__name__}. The TP draft branch "
            "needs SPECULATIVE=1 AND MTP=1; the PP decode loop needs "
            "SPECULATIVE=1 + EXO_PP_DRAFT_MODEL + Pipeline sharding. Set "
            "EXO_DSV4_DSPARK_FORCE_LOAD=1 to attach anyway."
        )
    if _dspark_env_on and _dspark_usable:
        _dspark_ok = 1
        _use_native = os.environ.get("EXO_DSV4_DSPARK_NATIVE", "0") == "1"
        try:
            if _use_native:
                _overlay_dsv4_dspark_native(model, model_path)
            else:
                _overlay_dsv4_dspark(model)
        except Exception as e:
            _dspark_ok = 0
            logger.warning(
                f"DSv4 DSpark overlay failed ({e}); falling back to MTP-1 draft."
            )
        # RANK-CONSISTENCY GUARD (2026-07-12, field incident): a rank with a
        # missing/partial head dir falls back to MTP-1 while its peer attaches
        # DSpark — the two ranks then run DIFFERENT draft paths and desync the
        # TP collectives on the first spec cycle. Agree across the group: if
        # ANY rank failed, ALL ranks detach and fall back together.
        if group is not None and group.size() > 1:
            _agree = mx.distributed.all_sum(
                mx.array([_dspark_ok], dtype=mx.int32), group=group
            )
            mx.eval(_agree)
            if int(_agree.item()) < group.size() and _dspark_ok:
                inner_m = getattr(model, "model", None)
                if inner_m is not None and hasattr(inner_m, "dspark"):
                    del inner_m.dspark
                from mlx_lm.models.deepseek_v4 import set_dspark_taps

                set_dspark_taps([])
                logger.warning(
                    "DSpark overlay succeeded locally but failed on a peer "
                    "rank; detaching for rank consistency (MTP-1 fallback)."
                )

    if hasattr(model, "model") and isinstance(model.model, DeepseekV3Model):  # type: ignore
        pass
        # TODO: See if we should quantize the model.
        # def is_attention_layer(path: str) -> bool:
        #     path = path.lower()

        #     return "self_attn" in path and "layernorm" not in path

        # def quant_predicate(path: str, module: nn.Module):
        #     if not isinstance(module, nn.Linear):
        #         return False

        #     return is_attention_layer(path)
        # model, config = quantize_model(
        #        model, config, group_size=KV_GROUP_SIZE, bits=ATTENTION_KV_BITS, quant_predicate=quant_predicate, mode=QUANTIZE_MODEL_MODE
        #    )

    assert isinstance(model, nn.Module)

    tokenizer = get_tokenizer(model_path, shard_metadata)

    logger.info(f"Group size: {group.size()}, group rank: {group.rank()}")

    match shard_metadata:
        case TensorShardMetadata():
            logger.info(f"loading model from {model_path} with tensor parallelism")
            model = yield from tensor_auto_parallel(model, group)
        case PipelineShardMetadata():
            logger.info(f"loading model from {model_path} with pipeline parallelism")
            model = yield from pipeline_auto_parallel(model, group, shard_metadata)
            mx.eval(model.parameters())
            # Phase 0.5 opt-in path (batched-PP sharding design,
            # docs/hybrid-pp-prefill-tp-decode-design-2026-08-04.md).
            # Swaps today's ambient-mutable-state PipelineFirstLayer/
            # PipelineLastLayer for the new metadata-framed transport
            # (pp_metaframe.py) — validated locally (simulated 2-rank,
            # exact parity, 9/9 tests) but NOT yet A/B'd on the real
            # cluster. Default OFF (production stays on today's trusted
            # transport unless explicitly opted in); still
            # single-request-only either way — this flag does not
            # enable concurrency, only swaps the transport mechanism
            # underneath the same concurrency=1 constraint. The startup
            # handshake fails loudly (not silently hangs) if the two
            # nodes disagree on this flag.
            if os.environ.get("EXO_PP_METAFRAME", "0") == "1":
                from exo.worker.engines.mlx.pp_metaframe import (
                    handshake_metaframe_protocol,
                    install_metaframed_pipeline_layers,
                )

                handshake_metaframe_protocol(True, group)
                # Phase 1 opt-in path (batched-PP decode design, same
                # doc, Section 9 Phase 1). EXO_PP_BATCHED_DECODE
                # installs the BATCHED metaframe layers
                # (BatchedMetaFramedPipelineFirstLayer/LastLayer,
                # pp_batched_decode_layers.py) instead of Phase 0.5's
                # single-request ones -- REQUIRES EXO_PP_METAFRAME=1
                # (batched decode is built ON TOP of the metaframe
                # wire format, not a replacement for it). Default OFF.
                # NOTE: installing these layers is necessary but NOT
                # sufficient for real N=2 concurrent decode -- nothing
                # in ExoBatchGenerator (generator/batch_generate.py)
                # dispatches into BatchedDecodeSession/
                # RankOneMirrorSession yet (deliberately not wired,
                # see docs/hybrid-pp-prefill-tp-decode-design-2026-08-04.md
                # Section 9's explicit reasoning), and
                # EXO_MAX_CONCURRENT_REQUESTS is separately forced to 1
                # for Pipeline mode in start_cluster.sh regardless of
                # this flag. Setting EXO_PP_BATCHED_DECODE=1 today only
                # changes which layer classes are installed; it does
                # NOT by itself enable any new behavior end-to-end.
                if os.environ.get("EXO_PP_BATCHED_DECODE", "0") == "1":
                    from exo.worker.engines.mlx.pp_batched_decode_layers import (
                        install_batched_decode_pipeline_layers,
                    )

                    install_batched_decode_pipeline_layers(model, group)
                else:
                    # Concurrency=1 today regardless of this flag (see
                    # comment above) — the UID only needs to be a stable,
                    # consistent value for this single in-flight request's
                    # lifetime, not globally unique across requests, since
                    # Phase 1+'s real per-request UID plumbing is out of
                    # scope for this transport-only phase.
                    install_metaframed_pipeline_layers(model, group, request_uid=1)
            elif group.size() > 1:
                # Symmetric handshake call so a rank running WITHOUT the
                # flag still participates in the agreement check — a
                # peer rank that mistakenly HAS the flag set would
                # otherwise hang waiting for a handshake this rank never
                # initiates.
                from exo.worker.engines.mlx.pp_metaframe import (
                    handshake_metaframe_protocol,
                )

                handshake_metaframe_protocol(False, group)
        case CfgShardMetadata():
            raise ValueError(
                "CfgShardMetadata is not supported for text model loading - "
                "this metadata type is only for image generation models"
            )

    # TODO: Do we need this?
    mx.eval(model)

    # Apply model-type kernel-fusion patches (MoE switch_mlp gate+up fusion
    # for DSv4, batched fused kernels for Qwen3.5 MoE, etc.) AFTER sharding
    # so any fused-weight buffers the patches build (e.g. BatchedSwitchGLU's
    # concatenated gate+up) are constructed from the sharded weights. The
    # single-device load path calls maybe_apply_patches in load_mlx_items;
    # the distributed path previously did NOT, so no patches applied on TP
    # clusters (a pre-existing gap). Apply to the inner model form returned
    # by tensor_auto_parallel — maybe_apply_patches / apply_dsv4_moe_patches
    # handle both wrapper and inner-model layouts.
    try:
        from exo.worker.engines.mlx.patches import maybe_apply_patches

        maybe_apply_patches(model, model_path)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"maybe_apply_patches failed on distributed path: {e}")

    # Convert bf16 → fp16 for Qwen3.5 MoE if COMPUTE_DTYPE is fp16
    config_path = model_path / "config.json"
    if config_path.exists():
        import json

        with open(config_path) as f:
            _cfg = json.load(f)
        if _cfg.get("model_type") == "qwen3_5_moe":
            from exo.worker.engines.mlx.patches.qwen3_5_moe.common import (
                convert_model_to_compute_dtype,
            )

            convert_model_to_compute_dtype(model)

    logger.debug("SHARDED")
    logger.debug(model)

    # --- Load draft model for PP speculation (device_rank 0 only, before barrier) ---
    # Use device_rank (stable, assigned by master) not group.rank() (JACCL, non-deterministic)
    # Skip draft model when MTP is available — MTP replaces it and saves ~1-2 GB.
    _draft_path = os.environ.get("EXO_PP_DRAFT_MODEL", "")
    _is_pp_rank0 = (
        isinstance(shard_metadata, PipelineShardMetadata)
        and shard_metadata.device_rank == 0
    )
    _has_mtp = (
        os.environ.get("EXO_SPECULATIVE", "0") == "1"
        and any(
            (Path.home() / ".cache" / "exo" / "mtp_weights").glob(
                "mtp_*_q4.safetensors"
            )
        )
        if (Path.home() / ".cache" / "exo" / "mtp_weights").exists()
        else False
    )
    if not _has_mtp and _draft_path and _is_pp_rank0:
        try:
            from .pp_speculation import load_draft_model

            _draft_result = load_draft_model(_draft_path)
            if _draft_result is not None:
                model._pp_draft_model, model._pp_draft_cache = _draft_result  # type: ignore
                logger.info(f"PP draft model loaded on rank 0: {_draft_path}")
        except Exception as e:
            logger.warning(f"PP draft model load error: {e}")
    elif _has_mtp and _draft_path and _is_pp_rank0:
        logger.info("Skipping draft model load — MTP is available (saves ~1-2 GB)")

    # Synchronize processes before generation to avoid timeout
    # (rank 1 waits here while rank 0 finishes loading draft model + MTP quantization)
    mx_barrier(group)

    return model, tokenizer


def _overlay_dsv4_dedicated_mtp(model: Any, model_path: Path) -> None:
    """Overlay mlx-community/DeepSeek-V4-Flash-MTP-bf16 onto model.model.mtp[0].

    Must run BEFORE tensor sharding (module still has full, unsharded weights).
    The dedicated head ships the SAME trained MTP weights as the checkpoint-
    bundled native head, re-packaged with a ``decoder.`` prefix and affine-8bit
    quantization (fused switch_mlp). We:
      1. resolve/download the head's single model.safetensors,
      2. strip the ``decoder.`` prefix,
      3. quantize mtp[0] to affine-8bit only where the head provides ``.scales``,
      4. load_weights(strict=False) — the head omits zero affine biases, which
         is fine.
    """
    import json

    import mlx.core as mx
    import mlx.nn as nn
    from huggingface_hub import hf_hub_download

    inner = getattr(model, "model", None)
    mtp_list = getattr(inner, "mtp", None) if inner is not None else None
    if not mtp_list:
        raise RuntimeError("model has no model.mtp[] to overlay")
    mtp0 = mtp_list[0]

    repo = "mlx-community/DeepSeek-V4-Flash-MTP-bf16"
    sf = hf_hub_download(repo, "model.safetensors")
    raw = mx.load(sf)
    # Strip the decoder. prefix → matches DeepseekV4MTPModule's own param tree.
    remap = {
        (k[len("decoder.") :] if k.startswith("decoder.") else k): v
        for k, v in raw.items()
    }

    # Quantize mtp0 only on submodules the head ships quantized (i.e. has a
    # matching ``<path>.scales``), and quantize EACH layer to match the head's
    # ACTUAL on-disk packing rather than a single hardcoded scheme.
    #
    # The canonical mlx-community/DeepSeek-V4-Flash-MTP-bf16 head is NOT uniform
    # affine: every quantized layer ships uint8 scales with NO biases (true mxfp
    # packing), where the routed experts (ffn.switch_mlp.*) are mxfp4 and all
    # other projections (attn.*, e_proj, h_proj, ffn.shared_experts.*) are
    # mxfp8 — all group_size=32. Previously this overlay force-quantized mtp0 to
    # affine group_size=64, which synthesizes bf16 biases and a 64-wide scale
    # tensor. Loading the head's mxfp8 weights (uint8 scales, 128-wide,
    # group_size=32, no biases) onto that affine layer then crashed at MTP
    # predict with "[quantized_matmul] Scales and biases should have the same
    # shape. Received scales (4096,128) and biases (4096,64)" (e_proj/h_proj).
    #
    # Infer the per-layer scheme directly from the on-disk tensors:
    #   - uint8 scales + no biases  -> mxfp; bits from weight/scale width ratio
    #       ratio = packed_weight.shape[-1]*(32//bits_guess)... computed below
    #       as 4 -> mxfp4, 8 -> mxfp8; group_size = in_features / scale_groups.
    #   - non-uint8 scales (bf16/fp16/fp32) -> affine; group_size from scales.
    # This mirrors mlx_lm's own DSv4 packing conventions per layer.
    import mlx.core as _mx

    def _infer_quant_params(path: str) -> dict[str, Any] | None:
        w = remap.get(f"{path}.weight")
        s = remap.get(f"{path}.scales")
        if w is None or s is None:
            return None
        b = remap.get(f"{path}.biases")
        in_packed = int(w.shape[-1])
        scale_groups = int(s.shape[-1])
        if s.dtype == _mx.uint8 and b is None:
            # mxfp: uint32-packed weights hold (32 // bits) values per word.
            # in_features = in_packed * (32 // bits); group_size =
            # in_features / scale_groups. mxfp group_size is always 32, so
            # bits = 32 // (in_packed * 32 / scale_groups / 32)
            #      = scale_groups * 32 // in_packed ... resolve via the two
            # supported mxfp widths (4, 8) by matching group_size == 32.
            for cand_bits in (4, 8):
                in_features = in_packed * (32 // cand_bits)
                if in_features % scale_groups:
                    continue
                if in_features // scale_groups == 32:
                    return {
                        "group_size": 32,
                        "bits": cand_bits,
                        "mode": "mxfp4" if cand_bits == 4 else "mxfp8",
                    }
            return None
        # affine: group_size = in_features / scale_groups, bf16/fp16/fp32 scales.
        # in_features for affine uint32 packing = in_packed * (32 // bits); the
        # head's affine layers (if any) follow the model config's bits.
        cfg_bits = int(bits)
        in_features = in_packed * (32 // cfg_bits)
        grp = in_features // scale_groups if scale_groups else int(gs)
        return {"group_size": grp, "bits": cfg_bits, "mode": "affine"}

    cfg = json.loads((model_path / "config.json").read_text())
    q = cfg.get("quantization", {}) or {}
    gs = int(q.get("group_size", 64))
    bits = int(q.get("bits", 8))
    scale_paths = {k[: -len(".scales")] for k in remap if k.endswith(".scales")}
    _qparams: dict[str, dict[str, Any]] = {}
    for _p in scale_paths:
        _ip = _infer_quant_params(_p)
        if _ip is not None:
            _qparams[_p] = _ip

    def _qpred(path: str, m: Any) -> Any:
        if not (hasattr(m, "to_quantized") and path in scale_paths):
            return False
        # Return a per-layer params dict so each layer is packed to match the
        # head's on-disk format (mxfp4 experts / mxfp8 rest / affine fallback).
        return _qparams.get(path, {"group_size": gs, "bits": bits, "mode": "affine"})

    nn.quantize(mtp0, group_size=gs, bits=bits, class_predicate=_qpred)

    # strict=False: the head omits all-zero affine biases (.biases) — harmless.
    mtp0.load_weights(list(remap.items()), strict=False)
    mx.eval(mtp0.parameters())
    logger.info(
        f"Overlaid dedicated DSv4 MTP head from {repo} "
        f"({len(remap)} tensors) onto mtp[0]."
    )


def _overlay_dsv4_dspark(model: Any) -> None:
    """Attach + load the DSpark 3-stage draft head as ``model.model.dspark``.

    Loads the locally converted dedicated head (built by the DSpark
    converter from deepseek-ai/DeepSeek-V4-Flash-DSpark's mtp.* shards;
    recipe-matched to the serving checkpoint: mxfp4 experts / mxfp8
    projections at group 32, bf16 markov heads, f32 confidence/hc). Also
    arms the ctx-capture taps at ``dspark_target_layer_ids``.
    """
    import json as _json
    import re as _re

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.deepseek_v4 import (
        DeepseekV4DSparkModule,
        set_dspark_taps,
    )

    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "args"):
        raise RuntimeError("model has no inner DSv4 model/args")

    head_dir = Path(
        os.environ.get(
            "EXO_DSV4_DSPARK_DIR",
            str(Path.home() / ".exo/models/local--DeepSeek-V4-Flash-DSpark-MTP"),
        )
    )
    head_cfg = _json.loads((head_dir / "config.json").read_text())
    for _k in (
        "dspark_block_size",
        "dspark_markov_rank",
        "dspark_noise_token_id",
        "dspark_target_layer_ids",
        "n_mtp_layers",
    ):
        if _k in head_cfg:
            setattr(inner.args, _k, head_cfg[_k])

    raw = mx.load(str(head_dir / "model.safetensors"))

    _specials = {
        "main_proj": "main_proj",
        "main_norm": "main_norm",
        "norm": "norm",
        "hc_head": "hc_head",
        "markov_head.markov_w1": "markov_w1",
        "markov_head.markov_w2": "markov_w2",
        "confidence_head.proj": "confidence_proj",
    }

    def _remap(k: str) -> str:
        m = _re.match(r"decoder\.(\d+)\.(.*)", k)
        st, rest = m.group(1), m.group(2)
        for pre, dst in _specials.items():
            if rest == pre or rest.startswith(pre + "."):
                return dst + rest[len(pre) :]
        return f"stages.{st}.{rest}"

    weights = {_remap(k): v for k, v in raw.items()}

    mod = DeepseekV4DSparkModule(inner.args)

    # Per-layer scheme inference (same convention as the dedicated-MTP
    # overlay): uint8 scales with no biases -> mxfp; bits from the u32
    # packing ratio at group 32.
    schemes: dict[str, dict[str, Any]] = {}
    for k, v in weights.items():
        if not k.endswith(".scales"):
            continue
        base = k[: -len(".scales")]
        w = weights[base + ".weight"]
        in_packed = int(w.shape[-1])
        n_groups = int(v.shape[-1])
        for cand_bits in (4, 8):
            in_features = in_packed * (32 // cand_bits)
            if (
                n_groups
                and in_features % n_groups == 0
                and in_features // n_groups == 32
            ):
                schemes[base] = {
                    "group_size": 32,
                    "bits": cand_bits,
                    "mode": "mxfp4" if cand_bits == 4 else "mxfp8",
                }
                break
        else:
            raise RuntimeError(f"cannot infer quant scheme for {base}")

    def _qpred(path: str, m: Any) -> Any:
        if not (hasattr(m, "to_quantized") and path in schemes):
            return False
        return schemes[path]

    nn.quantize(mod, group_size=32, bits=8, class_predicate=_qpred)
    mod.load_weights(list(weights.items()), strict=True)
    mx.eval(mod.parameters())

    inner.dspark = mod
    set_dspark_taps(mod.target_layer_ids)
    logger.info(
        f"DSpark draft head attached from {head_dir} "
        f"({len(weights)} tensors, {len(mod.stages)} stages, "
        f"block_size={mod.block_size}, taps={mod.target_layer_ids})."
    )
    _log_dspark_load_guard(
        mod,
        inner,
        provenance="local",
        source=str(head_dir),
        serving_model_path=None,
    )


def _overlay_dsv4_dspark_native(model: Any, model_path: Path) -> None:
    """Attach + load the checkpoint's OWN bundled 3-stage DSpark head.

    Unlike ``_overlay_dsv4_dspark`` (which overlays a separately-converted
    head built from a DIFFERENT checkpoint's mtp.* shards, e.g. the preview
    checkpoint's weights onto -0731), this reads ``mtp.0/1/2.*`` directly
    from the currently-loading checkpoint's own safetensors shards — the
    draft head actually trained alongside these exact target weights.

    Reuses ``Model.sanitize()``'s existing generic transform pipeline
    (fp8->mxfp8 dequant/repack, flat->nested hyper-connection rename,
    per-stage expert-weight stacking, wo_a 2D->3D reshape) via its new
    ``n_mtp_override`` param — bypasses the EXO_DSV4_MTP-gated
    num_nextn_predict_layers stage count entirely, since DSpark's 3 draft
    stages are a structurally separate concept from MTP-1 self-chaining
    even though both live under the checkpoint's ``mtp.`` key prefix.

    Validated standalone (2026-08-04, see docs/dsv4-0731-dspark-native-head-plan
    handoff + warm memory) against deepseek-ai/DeepSeek-V4-Flash-0731's real
    shards: sanitize(n_mtp_override=3) + this remap produces an EXACT key/shape
    match against DeepseekV4DSparkModule's param tree (0 missing, 0 extra),
    nn.quantize infers 25 mxfp8 + 9 mxfp4 layers correctly from on-disk
    .scales dtype/shape, load_weights(strict=True) succeeds, and a real
    forward pass (mod.draft()) produces correctly-shaped output.
    """
    import json as _json
    import re as _re

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.deepseek_v4 import (
        DeepseekV4DSparkModule,
        set_dspark_taps,
    )
    from mlx_lm.models.deepseek_v4 import (
        Model as _DSv4Model,
    )

    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "args"):
        raise RuntimeError("model has no inner DSv4 model/args")

    n_stages = int(getattr(inner.args, "n_mtp_layers", 3))

    # Load only the mtp.* keys from the checkpoint's own shards. Scan the
    # safetensors index for shards that actually contain an "mtp." key
    # rather than mx.load()-ing the whole ~167GB checkpoint a second time.
    index_path = model_path / "model.safetensors.index.json"
    if not index_path.exists():
        raise RuntimeError(f"no model.safetensors.index.json at {model_path}")
    weight_map = _json.loads(index_path.read_text())["weight_map"]
    mtp_shards = sorted({v for k, v in weight_map.items() if k.startswith("mtp.")})
    if not mtp_shards:
        raise RuntimeError(
            f"checkpoint at {model_path} has no mtp.* weights — "
            "cannot attach native DSpark head"
        )

    raw: dict[str, mx.array] = {}
    for shard in mtp_shards:
        raw.update(mx.load(str(model_path / shard)))
    mtp_only = {k: v for k, v in raw.items() if k.startswith("mtp.")}

    # Reuse Model.sanitize()'s generic transform pipeline. sanitize() only
    # ever reads self.args (not self.model/self.lm_head), so a lightweight
    # stand-in avoids allocating a second full model.
    class _SanitizeSelf:
        def __init__(self, args: Any) -> None:
            self.args = args

    sanitized = _DSv4Model.sanitize(
        _SanitizeSelf(inner.args), mtp_only, n_mtp_override=n_stages
    )
    mtp_sanitized = {k: v for k, v in sanitized.items() if k.startswith("model.mtp.")}

    _specials = {
        "main_proj": "main_proj",
        "main_norm": "main_norm",
        "norm": "norm",
        "hc_head": "hc_head",
        "markov_head.markov_w1": "markov_w1",
        "markov_head.markov_w2": "markov_w2",
        "confidence_head.proj": "confidence_proj",
    }

    def _remap(k: str) -> str:
        m = _re.match(r"model\.mtp\.(\d+)\.(.*)", k)
        st, rest = m.group(1), m.group(2)
        for pre, dst in _specials.items():
            if rest == pre or rest.startswith(pre + "."):
                return dst + rest[len(pre) :]
        return f"stages.{st}.{rest}"

    weights = {_remap(k): v for k, v in mtp_sanitized.items()}

    mod = DeepseekV4DSparkModule(inner.args)

    # Per-layer scheme inference — identical convention to the other two
    # overlays: uint8 scales with no biases -> mxfp; bits from the u32
    # packing ratio at group 32. sanitize() already repacked the checkpoint's
    # native fp8 e4m3 into this mxfp8 uint32-packed form (its generic
    # ".scale"-suffix dequant/repack branch), so the SAME inference logic
    # that reads the dedicated-head overlays' on-disk mxfp packing applies
    # unchanged here — sanitize()'s output format is the common target.
    schemes: dict[str, dict[str, Any]] = {}
    for k, v in weights.items():
        if not k.endswith(".scales"):
            continue
        base = k[: -len(".scales")]
        w = weights[base + ".weight"]
        in_packed = int(w.shape[-1])
        n_groups = int(v.shape[-1])
        for cand_bits in (4, 8):
            in_features = in_packed * (32 // cand_bits)
            if (
                n_groups
                and in_features % n_groups == 0
                and in_features // n_groups == 32
            ):
                schemes[base] = {
                    "group_size": 32,
                    "bits": cand_bits,
                    "mode": "mxfp4" if cand_bits == 4 else "mxfp8",
                }
                break
        else:
            raise RuntimeError(f"cannot infer quant scheme for {base}")

    def _qpred(path: str, m: Any) -> Any:
        if not (hasattr(m, "to_quantized") and path in schemes):
            return False
        return schemes[path]

    nn.quantize(mod, group_size=32, bits=8, class_predicate=_qpred)
    mod.load_weights(list(weights.items()), strict=True)
    mx.eval(mod.parameters())

    # EXO_DSV4_LMHEAD_MXFP8 (P05, 2026-08-30): markov_w2 is deliberately
    # NOT quantized under this knob. The P05 studio microbench
    # (tmp/p05-lmhead-mxfp8-20260830/studio_lmhead_microbench.json) measured
    # mxfp8 markov_w2 at 0.98x vs BF16 (260 -> 131 GB/s — the 34 MB weight
    # is latency-bound on both kernels, so halving bytes buys nothing) while
    # adding logit noise to the draft path. Pure risk, zero reward: skipped.

    inner.dspark = mod
    set_dspark_taps(mod.target_layer_ids)
    logger.info(
        f"DSpark draft head attached from {model_path} (NATIVE checkpoint-"
        f"bundled head, {len(weights)} tensors, {len(mod.stages)} stages, "
        f"block_size={mod.block_size}, taps={mod.target_layer_ids})."
    )
    _log_dspark_load_guard(
        mod,
        inner,
        provenance="native",
        source=str(model_path),
        serving_model_path=str(model_path),
    )


def _log_dspark_load_guard(
    mod: Any,
    inner: Any,
    *,
    provenance: str,
    source: str,
    serving_model_path: str | None,
) -> None:
    """Emit the P4v2 §D.3 silent-partial-load guard line, unconditionally.

    ``strict=True`` on both DSpark overlays already catches key/shape
    mismatch. The failure it CANNOT catch is a shape-compatible,
    distribution-mismatched head — one converted from a different
    checkpoint's mtp shards, which loads cleanly, drafts confidently, and
    simply has depressed acceptance. That is exactly the state production
    is in today (local head converted from the PREVIEW checkpoint, serving
    ``-0731``), and it would silently corrupt every acceptance number the
    P4v2 measurement produces.

    So log, on every load, the three facts a reader needs to decide whether
    an acceptance number is trustworthy:

      1. **Provenance** — which overlay ran and from where. For the native
         path, whether the head source IS the serving checkpoint path.
      2. **Param-tree count** — ``len(tree_flatten(mod.parameters()))``
         against a freshly-constructed ``DeepseekV4DSparkModule(args)``,
         reported as ``0 missing / 0 extra`` set-equality. The count is
         ASSERTED, never hardcoded: the "81 params" figure in circulation
         did not reproduce (the ``-0731`` index carries 4,705 on-disk
         ``mtp.*`` keys), so any remembered constant is untrustworthy.
      3. **Config** — ``block_size`` / ``markov_rank`` / ``target_layer_ids``
         / stage count, which must match what ``set_dspark_taps`` armed and
         what ``_speculative_next`` reads.

    Never raises: a guard that can crash a model load is worse than the
    hazard it reports.
    """
    try:
        from mlx.utils import tree_flatten
        from mlx_lm.models.deepseek_v4 import DeepseekV4DSparkModule

        # Compare LIKE WITH LIKE. ``mod`` has already been through
        # nn.quantize, which ADDS a ``.scales`` key per quantized projection
        # (and, under some modes, ``.biases``); a freshly-constructed module
        # has none. Diffing them directly reported the quantization keys as
        # ``extra`` and flipped the assert to FAIL on EVERY load of a
        # quantized head -- while ``missing=0`` (the fact that actually
        # matters: did every needed parameter arrive?) was passing. Observed
        # 2026-09-27 on Vision-Exp: param_tree=118/84, missing=0, extra=34,
        # and 118-84 == 34 == the overlay's own "25 mxfp8 + 9 mxfp4" tally,
        # with every reported extra ending in ``.scales``.
        #
        # So: normalize the quantization artifacts away on BOTH sides before
        # the diff. The quantized form of ``X.weight`` is ``X.scales`` +
        # ``X.weight`` (the packed value), so a dropped quantization suffix
        # maps to ``X.weight`` -- NOT to a bare ``X``. A genuine key mismatch
        # (a wrong-architecture head) still shows up as missing/extra.
        _quant_suffixes = (".scales", ".biases")

        def _norm_quant(keys: set[str]) -> tuple[set[str], int]:
            """Map quantization keys onto the weight they quantize."""
            out: set[str] = set()
            n = 0
            for k in keys:
                for sfx in _quant_suffixes:
                    if k.endswith(sfx):
                        out.add(k[: -len(sfx)] + ".weight")
                        n += 1
                        break
                else:
                    out.add(k)
            return out, n

        loaded_all: set[str] = {str(k) for k, _ in tree_flatten(mod.parameters())}
        loaded, n_quant_keys = _norm_quant(loaded_all)
        expected_raw: set[str] = {
            str(k)
            for k, _ in tree_flatten(DeepseekV4DSparkModule(inner.args).parameters())
        }
        expected, _ = _norm_quant(expected_raw)
        missing = expected - loaded
        extra = loaded - expected
        tree_ok = not missing and not extra

        mismatch = ""
        if provenance == "local":
            # The local head is a conversion of a DIFFERENT checkpoint's
            # mtp shards. Flag it loudly — this is the live hazard, not a
            # hypothetical one.
            mismatch = (
                " CHECKPOINT_PROVENANCE=UNVERIFIED"
                " (locally-converted head; not proven to be trained against"
                " the serving checkpoint — acceptance numbers from this head"
                " are a LOWER BOUND on the native head's)"
            )
        elif serving_model_path is not None and source == serving_model_path:
            mismatch = " CHECKPOINT_PROVENANCE=MATCHED"

        logger.warning(
            f"[DSPARK-GUARD] provenance={provenance} source={source} "
            f"param_tree={len(loaded_all)}/{len(expected_raw)} "
            f"missing={len(missing)} extra={len(extra)} "
            f"quant_keys={n_quant_keys} "
            f"param_tree_assert={'PASS' if tree_ok else 'FAIL'} "
            f"block_size={mod.block_size} markov_rank={mod.markov_rank} "
            f"n_stages={len(mod.stages)} taps={mod.target_layer_ids} "
            f"noise_token_id={mod.noise_token_id}{mismatch}"
        )
        if not tree_ok:
            logger.warning(
                f"[DSPARK-GUARD] param-tree mismatch — missing={sorted(missing)[:8]} "
                f"extra={sorted(extra)[:8]}"
            )
    except Exception as guard_err:  # never break a model load
        logger.warning(f"[DSPARK-GUARD] guard failed: {guard_err}")


#: Bound on how many individual key names get spelled out in one
#: [STRICT-FALSE-LOAD-GUARD] log line. A genuinely wrong-architecture load
#: could mismatch thousands of keys; the point of this guard is a discoverable
#: SIGNAL (counts + a representative sample), not an unreadable full dump.
_STRICT_FALSE_LOAD_GUARD_MAX_KEYS_LOGGED = 12


def _diff_strict_false_load_keys(
    model_keys: set[str], checkpoint_keys: set[str]
) -> tuple[set[str], set[str]]:
    """Pure set-diff: (missing, extra) between what the model's param tree
    expects and what the checkpoint actually provided.

    ``missing`` = keys the model has but the checkpoint never supplied (these
    silently keep the model's random/default init under ``strict=False`` —
    the exact DSpark-incident failure shape, just on the main model load
    instead of an optional draft head). ``extra`` = keys the checkpoint
    supplied that the model's param tree never asked for (usually benign —
    e.g. training-only buffers — but worth seeing).

    Split out as its own pure function (no mlx/model dependency) so the diff
    LOGIC is unit-testable without constructing a real model or touching
    mx.array at all.
    """
    return model_keys - checkpoint_keys, checkpoint_keys - model_keys


def _log_strict_false_load_guard(
    model_keys: set[str], checkpoint_keys: set[str], model_path_label: str,
    source: str = "raw-on-disk",
) -> None:
    """Loud, unconditional visibility into what a ``strict=False`` main
    model load actually did — the missing half of the strict=False story
    that ``_log_dspark_load_guard`` already provides for the optional
    DSpark head overlays.

    WHY THIS EXISTS (2026-09-15 audit). exo's primary production model load
    (``load_mlx_items`` / ``shard_and_load`` in this file) calls
    ``load_model(model_path, lazy=True, strict=False)`` — mlx-lm's own
    ``load()`` API defaults ``strict=True``; exo overrides to ``False`` at
    BOTH its call sites with no explanation and (before this fix) no
    post-load visibility into what was actually missing or extra. That is
    the exact same "trust a fallback that could be silently degrading
    without ever checking" shape as the two confirmed incidents this audit
    responds to (DSpark's checkpoint-key-mismatch silently falling back to
    weak MTP-1 drafting; the lm_head mxfp8-fallback fix missing a second
    call site) — except here the blast radius is 100% of production traffic,
    any model, every load.

    Deliberately NOT converted to ``strict=True``: that risks turning a
    currently-healthy, high-mileage production path into an outage on the
    next model load, on the strength of an UNCONFIRMED hypothesis (from
    git-blame archaeology of a sibling function's comment, not this call
    site) that some benign all-zero-bias omission is the real reason
    ``strict=False`` exists here. A hard failure worse than the silent
    degradation it would prevent is not a fix. This guard instead converts
    the open question into an ANSWERABLE one: log exactly what mismatched,
    every load, so the next reader can tell at a glance whether today's
    ``strict=False`` is masking something real or is genuinely inert.

    Contract, mirroring ``_log_dspark_load_guard`` exactly: NEVER raises (a
    guard that can crash a model load is worse than the hazard it reports),
    and stays SILENT on a clean load (no behavior-changing noise added to
    every production load when there is nothing to report).
    """
    try:
        missing, extra = _diff_strict_false_load_keys(model_keys, checkpoint_keys)
        if not missing and not extra:
            return  # clean load — nothing to report, stay silent
        logger.error(
            f"[STRICT-FALSE-LOAD-GUARD] {model_path_label}: strict=False "
            f"model load did NOT exactly match the {'checkpoint' if source == 'raw-on-disk' else 'post-sanitize weight set'}"
            f"'s keys — missing={len(missing)} extra={len(extra)} "
            f"(model expects {len(model_keys)} keys total, "
            f"{'checkpoint provided' if source == 'raw-on-disk' else 'the sanitized set carried'} "
            f"{len(checkpoint_keys)}; source={source}). Missing keys silently keep "
            "the model's random/default init for that parameter — this is "
            "the SAME failure shape as the DSpark checkpoint-key-mismatch "
            "incident, just on the main model load. Sample missing="
            f"{sorted(missing)[:_STRICT_FALSE_LOAD_GUARD_MAX_KEYS_LOGGED]} "
            f"extra={sorted(extra)[:_STRICT_FALSE_LOAD_GUARD_MAX_KEYS_LOGGED]}"
        )
    except Exception as guard_err:  # never break a model load
        logger.warning(f"[STRICT-FALSE-LOAD-GUARD] guard failed: {guard_err}")


def _load_checkpoint_key_set(model_path: Path) -> set[str] | None:
    """Read every on-disk safetensors key for a checkpoint WITHOUT loading
    any tensor data — only the safetensors headers (a few KB per shard),
    same technique this file's own ``_peek_mtp_hidden_size`` /
    ``_overlay_dsv4_dspark_native`` already use for their own shard scans.

    Returns ``None`` (never raises) if the checkpoint has no
    ``model.safetensors.index.json`` (e.g. a single-shard checkpoint with no
    index) — the strict=False guard treats that as "cannot check", same
    spirit as ``_mtp_compatible_with_model``'s documented "either side
    undeterminable -> don't false-positive" contract.
    """
    import json as _json
    import struct as _struct

    index_path = model_path / "model.safetensors.index.json"
    if not index_path.exists():
        return None
    try:
        weight_map = _json.loads(index_path.read_text())["weight_map"]
        shard_names = sorted(set(weight_map.values()))
        keys: set[str] = set()
        for shard_name in shard_names:
            shard_path = model_path / shard_name
            with open(shard_path, "rb") as f:
                header_size_bytes = f.read(8)
                if len(header_size_bytes) < 8:
                    continue
                header_size = _struct.unpack("<Q", header_size_bytes)[0]
                header = _json.loads(f.read(header_size))
            keys.update(k for k in header if k != "__metadata__")
        return keys
    except Exception:
        return None


class _RecordLoadedWeightKeys:
    """Context manager that records the EXACT key set ``load_weights``
    receives during a model load — i.e. AFTER ``sanitize()`` has renamed,
    dequantized, stacked and dropped keys.

    WHY THIS SHAPE. The guard previously skipped every ``sanitize``-defining
    architecture, which included DeepSeek-V4 — the production model this
    cluster serves, and the very model whose incident the guard exists to
    catch. The documented follow-up was "hook sanitize() itself to capture
    its key-rename map". Hooking ``load_weights`` is strictly better: it
    needs no knowledge of WHAT sanitize does, and it is the same namespace
    mlx-lm itself compares against in ``strict=True``.

    THE REAL LOAD IS THE ONLY LOAD. This wraps the existing
    ``load_model(...)`` call, so the capture costs one dict comprehension
    while the weights are already in hand — no second construction, no
    additional tensor I/O. (An earlier draft of this function called
    ``load_model`` a second time to observe it; on this cluster that would
    have re-read ~156 GB per load. Do not restore that shape.)

    Usage::

        with _RecordLoadedWeightKeys() as captured:
            model, _ = load_model(model_path, lazy=True, strict=False)
        _run_strict_false_load_guard(model, model_path, captured)

    ``captured.get("keys")`` is absent/empty if no usable ``load_weights``
    call was observed (never raises — the guard treats that as "cannot
    check", i.e. it falls back to the raw on-disk set or stays quiet).
    """

    def __init__(self) -> None:
        self.captured: dict[str, set[str]] = {}
        # Concrete Callable type (not Any): the patch below reads a method off
        # an untyped library class, and a real signature here keeps the
        # ``reportAny`` ledger at its pre-existing baseline instead of leaking
        # ``Any`` through three call sites.
        self._original: Callable[..., object] | None = None

    def __enter__(self) -> dict[str, set[str]]:
        from mlx.utils import tree_flatten

        # NOTE ON TYPES: this deliberately patches an untyped library boundary
        # (mlx's ``nn.Module.load_weights``). ``cast`` narrows the read; the
        # one attribute-assignment suppression is scoped to the patch line.
        self._original = cast("Callable[..., object]", nn.Module.load_weights)
        original = self._original
        captured = self.captured

        def _recording_load_weights(
            mod: nn.Module, file_or_weights: object, strict: bool = True
        ) -> object:
            try:
                weights: object = file_or_weights
                if isinstance(weights, str):
                    weights = list(cast("dict[str, object]", mx.load(weights)).items())
                if isinstance(weights, (list, tuple)):
                    # UNION, not replace: if a load path ever calls
                    # ``load_weights`` more than once (main + auxiliary), the
                    # question this guard answers is "did every parameter get
                    # filled", so the union of everything delivered is the
                    # right set. Replace-semantics would keep only the last
                    # call and false-alarm on the rest.
                    captured.setdefault("keys", set()).update(
                        k for k, _ in cast("list[tuple[str, object]]", weights)
                    )
            except Exception:  # noqa: BLE001 — recording must never break the load
                captured.setdefault("keys", set())

            # Params read BEFORE the real call — the same instant mlx's
            # own strict=True branch snapshots ``curr_weights`` (it reads
            # the tree, compares, and only THEN updates). Reading them
            # afterwards opens two false paths: post-load tree mutation
            # (e.g. EXO_DSV4_LMHEAD_MXFP8=1 quantizes lm_head in place
            # AFTER load_weights, adding lm_head.scales/.biases) and an
            # update that adds keys the tree never asked for.
            #
            # ``destination={}`` makes tree_flatten return a DICT (this is
            # exactly how mlx's own strict branch calls it); WITHOUT it the
            # function returns a list of (key, value) tuples instead. Do not
            # "simplify" this by iterating the result as pairs — that raises
            # inside the try below.
            try:
                # cast: tree_flatten's declared return is a union (list | dict)
                # selected by whether `destination` was passed. We always pass
                # it, so the dict form is guaranteed at runtime.
                captured.setdefault("params", set()).update(
                    cast(
                        "dict[str, object]",
                        tree_flatten(mod.parameters(), destination={}),
                    ).keys()
                )
            except Exception as cap_err:  # noqa: BLE001 — never break the load
                # NOT a silent suppress: the params side is the PRIMARY path
                # when both captures are present, so losing it must be visible
                # rather than quietly downgrading the guard to its fallback.
                logger.warning(
                    f"[STRICT-FALSE-LOAD-GUARD] param-key capture failed "
                    f"({cap_err}); falling back to the on-disk key set"
                )

            return original(mod, file_or_weights, strict=strict)

        nn.Module.load_weights = _recording_load_weights  # type: ignore[method-assign]
        return self.captured

    def __exit__(self, *exc: object) -> None:
        with contextlib.suppress(Exception):  # never mask a load failure
            nn.Module.load_weights = self._original  # type: ignore[method-assign]


def _run_strict_false_load_guard(
    model: Any, model_path: Path, captured: dict[str, set[str]] | None = None
) -> None:
    """Wire ``_log_strict_false_load_guard`` up to a real loaded model.

    Called right after ``load_model(model_path, lazy=True, strict=False)``
    at BOTH of this file's call sites. Reads the checkpoint's on-disk keys
    (header-only, no tensor I/O — cheap enough to run unconditionally on
    every load) and diffs them against the model's real, post-construction
    param tree.

    This function is the "second half": it diffs the model's real param tree
    against the weight key set the load path ACTUALLY delivered (captured by
    ``_RecordLoadedWeightKeys`` around the ``load_model`` call), falling back
    to the raw on-disk key set when no capture is available.

    ARCHITECTURE GATE — now a FALLBACK, not a skip. A raw on-disk-vs-param
    diff is only trustworthy when the checkpoint's keys and the model's
    parameter names share a namespace; DSv4's ``sanitize()`` renames
    (``.hc_attn.`` -> ``.attn_hc.``, ``embed.weight`` ->
    ``model.embed_tokens.weight``) so a raw diff would report a large
    EXPECTED mismatch. An earlier version therefore SKIPPED every
    ``sanitize``-defining architecture — which included DeepSeek-V4, the
    production model, i.e. the guard was disabled on precisely the model it
    exists to protect. With the load-time capture the skip is unnecessary:
    the captured key set is post-sanitize by construction, so the diff is
    meaningful for any architecture. The gate now only decides whether we
    can trust the RAW set, and is consulted solely when no capture exists.

    A first version of this guard would have logged a large ERROR-level
    "mismatch" on literally every DSv4 load — worse than shipping nothing:
    a diagnostic guaranteed to cry wolf on its primary target teaches
    operators to ignore every OTHER genuine ERROR-level guard line.
    """
    try:
        captured_keys = (captured or {}).get("keys") or None
        captured_params = (captured or {}).get("params") or None

        if captured_keys is not None and captured_params is not None:
            # BEST PATH: both sides from the same instant, i.e. exactly the
            # comparison mlx's own strict=True branch performs. No namespace
            # assumptions, no post-load-mutation skew. This is what makes the
            # check meaningful for sanitize()-defining architectures such as
            # DeepSeek-V4 -- the model this cluster serves.
            model_keys, weight_keys = captured_params, captured_keys
            source = "post-sanitize"
        elif hasattr(model, "sanitize"):
            logger.info(
                f"[STRICT-FALSE-LOAD-GUARD] {model_path}: no load-time key "
                "capture available and this architecture defines "
                "Model.sanitize(), which renames checkpoint keys before load "
                "(e.g. DeepSeek-V4's .hc_attn./.attn_hc. + top-level remaps), "
                "so a raw on-disk-vs-param-tree diff would report a large "
                "EXPECTED mismatch that is not a real bug. Skipping the raw "
                "diff — the post-sanitize capture (see "
                "_RecordLoadedWeightKeys) is what makes this check work for "
                "such architectures."
            )
            return
        else:
            weight_keys = _load_checkpoint_key_set(model_path)
            if weight_keys is None:
                return  # no index to check against — cannot verify, don't guess
            source = "raw-on-disk"
            # Only on this fallback path do we read the LIVE tree; when both
            # captures are present we use the load-instant pair above instead.
            from mlx.utils import tree_flatten

            model_keys = {k for k, _ in tree_flatten(model.parameters())}

        _log_strict_false_load_guard(
            model_keys=model_keys,
            checkpoint_keys=weight_keys,
            model_path_label=str(model_path),
            source=source,
        )
    except Exception as guard_err:  # never break a model load
        logger.warning(f"[STRICT-FALSE-LOAD-GUARD] wiring failed: {guard_err}")


def _prepare_mtp_weights(model_id: str, model_path: Path) -> None:
    """Download + quantize MTP weights before model is loaded (no OOM risk).

    Detects MTP support from config.json, resolves weights, auto-quantizes.
    Runs on rank 0 only, before the barrier.
    """
    import hashlib
    import json

    # Detect model_type from config.json (no model load needed)
    config_path = model_path / "config.json"
    if not config_path.exists():
        return
    config = json.loads(config_path.read_text())
    model_type = config.get("model_type", "") or config.get("text_config", {}).get(
        "model_type", ""
    )
    if "qwen3_5" not in model_type:
        return  # Only Qwen3.5 models have MTP

    from .generator.batch_generate import ExoBatchGenerator

    # Map model_id to HF repo
    mtp_repo = ExoBatchGenerator._model_id_to_hf_repo(model_id)
    if not mtp_repo:
        return

    cache_dir = Path.home() / ".cache" / "exo" / "mtp_weights"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.md5(mtp_repo.encode()).hexdigest()[:12]
    q4_path = cache_dir / f"mtp_{cache_key}_q4.safetensors"

    if q4_path.exists():
        logger.info(f"MTP weights ready (rank 0): {q4_path}")
        return

    # Resolve bf16 weights (download from HF if needed)
    bf16_path = cache_dir / f"mtp_{cache_key}.safetensors"
    if not bf16_path.exists():
        # Check local model for MTP weights
        _resolver = ExoBatchGenerator.__new__(ExoBatchGenerator)
        _resolver.model_id = model_id

        # Dummy model attribute for _extract_mtp_from_local
        local_path = _resolver._extract_mtp_from_local(model_path, cache_dir, cache_key)
        if not local_path:
            try:
                local_path = _resolver._extract_mtp_from_hf(mtp_repo)
            except Exception as e:
                logger.warning(f"MTP download failed: {e}")
                return
        if local_path:
            bf16_path = Path(local_path)

    if bf16_path.exists():
        # Auto-quantize (model not loaded yet, plenty of memory)
        q4 = ExoBatchGenerator._auto_quantize_mtp(bf16_path, q4_path)
        if q4:
            logger.info(f"MTP weights ready (rank 0): {q4}")
        else:
            logger.info(f"MTP weights ready (rank 0, bf16): {bf16_path}")


def _find_peer_ips() -> list[str]:
    """Find peer IPs from EXO_DISCOVERY_PEERS for P2P file transfer."""
    import re

    peers = os.environ.get("EXO_DISCOVERY_PEERS", "")
    # Format: /ip4/192.168.x.x/tcp/52415/p2p/...
    return re.findall(r"/ip4/([\d.]+)/", peers)


def get_tokenizer(model_path: Path, shard_metadata: ShardMetadata) -> TokenizerWrapper:
    """Load tokenizer for a model shard. Delegates to load_tokenizer_for_model_id."""
    return load_tokenizer_for_model_id(
        shard_metadata.model_card.model_id,
        model_path,
        trust_remote_code=shard_metadata.model_card.trust_remote_code,
    )


def get_eos_token_ids_for_model(model_id: ModelId) -> list[int] | None:
    """
    Get the EOS token IDs for a model based on its ID.

    Some models require explicit EOS token configuration that isn't in their
    tokenizer config. This function returns the known EOS token IDs for such models.

    Args:
        model_id: The HuggingFace model ID

    Returns:
        List of EOS token IDs, or None if the model uses standard tokenizer config
    """
    model_id_lower = model_id.lower()
    if "kimi-k2" in model_id_lower:
        return [163586]
    elif "glm-5" in model_id_lower:
        # 154820: <|endoftext|>, 154827: <|user|>, 154829: <|observation|>
        return [154820, 154827, 154829]
    elif "glm" in model_id_lower:
        # For GLM-4.7 and older
        return [151336, 151329, 151338]
    elif "gpt-oss" in model_id_lower:
        return [200002, 200012]
    elif (
        "qwen3.5" in model_id_lower
        or "qwen-3.5" in model_id_lower
        or "qwen3.6" in model_id_lower
        or "qwen-3.6" in model_id_lower
        or "qwen4" in model_id_lower
        or "qwen-4" in model_id_lower
    ):
        # For Qwen3.5 / Qwen3.6 / Qwen4: 248046 (<|im_end|>), 248044 (<|endoftext|>)
        return [248046, 248044]
    elif "gemma-4" in model_id_lower or "gemma-3" in model_id_lower:
        return [1, 106, 50]
    return None


def _load_qwen4_tokenizer(
    model_path: Path, eos_token_ids: list[int] | None
) -> TokenizerWrapper:
    """Load Qwen4's dynamic tokenizer directly, bypassing AutoTokenizer.

    tokenization_qwen4.py imports ``from .encoding_qwen4 import ...`` and also
    (inside an optional grammar helper) ``xgrammar``; transformers' dynamic
    module import check rejects that import when xgrammar isn't installed, so
    load the two sibling files as an explicit package instead.
    """
    import importlib.util
    import types

    package_name = "exo_qwen4_tokenizer"
    package = types.ModuleType(package_name)
    package.__path__ = [str(model_path)]  # type: ignore[attr-defined]
    sys.modules[package_name] = package
    for module_name in ("encoding_qwen4", "tokenization_qwen4"):
        module_path = model_path / f"{module_name}.py"
        spec = importlib.util.spec_from_file_location(
            f"{package_name}.{module_name}", module_path
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load Qwen4 tokenizer module: {module_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[f"{package_name}.{module_name}"] = module
        spec.loader.exec_module(module)
    tokenizer_cls = sys.modules[f"{package_name}.tokenization_qwen4"].Qwen4Tokenizer
    hf_tokenizer: Any = tokenizer_cls.from_pretrained(str(model_path))  # type: ignore[attr-defined]
    # Qwen4 leaves tokenizer_config.chat_template unset (it renders the prompt
    # in the tokenizer class), so mlx_lm's infer_tool_parser finds nothing and
    # the builder wires no parser -> tool calls came back as raw <tool_call>
    # text. Wire the Qwen3-Coder/Qwen4 XML parser explicitly (same parser name
    # the fork's MLX_VLM_TOOL_PARSER_DEFAULT uses); EXO_QWEN4_TOOL_PARSER=none
    # restores the old raw-text behaviour.
    from exo.worker.runner.llm_inference.tool_parsers import qwen4_tool_parser_kwargs

    return TokenizerWrapper(
        hf_tokenizer, eos_token_ids=eos_token_ids, **qwen4_tool_parser_kwargs()
    )


def load_tokenizer_for_model_id(
    model_id: ModelId, model_path: Path, *, trust_remote_code: bool = TRUST_REMOTE_CODE
) -> TokenizerWrapper:
    """
    Load tokenizer for a model given its ID and local path.

    This is the core tokenizer loading logic, handling special cases for different
    model families (Kimi, GLM, etc.) and transformers 5.x compatibility.

    Args:
        model_id: The HuggingFace model ID (e.g., "moonshotai/Kimi-K2-Instruct")
        model_path: Local path where the model/tokenizer files are stored

    Returns:
        TokenizerWrapper instance configured for the model
    """
    model_id_lower = model_id.lower()
    eos_token_ids = get_eos_token_ids_for_model(model_id)

    # Qwen4 ships a custom tiktoken tokenizer with relative imports and an
    # optional xgrammar import that AutoTokenizer's dynamic-module check trips on.
    is_qwen4 = "qwen4" in model_id_lower or "qwen-4" in model_id_lower
    if not is_qwen4:
        qwen4_config_path = model_path / "tokenizer_config.json"
        if qwen4_config_path.exists():
            try:
                qwen4_config = json.loads(qwen4_config_path.read_text())
                is_qwen4 = "Qwen4Tokenizer" in str(
                    qwen4_config.get("tokenizer_class")
                ) or "tokenization_qwen4" in str(qwen4_config.get("auto_map"))
            except (OSError, json.JSONDecodeError):
                pass
    if is_qwen4:
        return _load_qwen4_tokenizer(model_path, eos_token_ids)

    # Kimi uses a custom TikTokenTokenizer that transformers 5.x can't load via AutoTokenizer
    if "kimi-k2" in model_id_lower:
        import importlib.util
        import types

        sys.path.insert(0, str(model_path))

        # Load tool_declaration_ts first (tokenization_kimi imports it with relative import)
        tool_decl_path = model_path / "tool_declaration_ts.py"
        if tool_decl_path.exists():
            spec = importlib.util.spec_from_file_location(
                "tool_declaration_ts", tool_decl_path
            )
            if spec and spec.loader:
                tool_decl_module = importlib.util.module_from_spec(spec)
                sys.modules["tool_declaration_ts"] = tool_decl_module
                spec.loader.exec_module(tool_decl_module)

        # Load tokenization_kimi with patched source (convert relative to absolute import)
        tok_path = model_path / "tokenization_kimi.py"
        source = tok_path.read_text()
        source = source.replace("from .tool_declaration_ts", "from tool_declaration_ts")
        spec = importlib.util.spec_from_file_location("tokenization_kimi", tok_path)
        if spec:
            tok_module = types.ModuleType("tokenization_kimi")
            tok_module.__file__ = str(tok_path)
            sys.modules["tokenization_kimi"] = tok_module
            exec(compile(source, tok_path, "exec"), tok_module.__dict__)  # noqa: S102
            TikTokenTokenizer = tok_module.TikTokenTokenizer  # type: ignore[attr-defined]  # noqa: N806
        else:
            from tokenization_kimi import TikTokenTokenizer  # type: ignore[import-not-found]  # noqa: I001

        hf_tokenizer: Any = TikTokenTokenizer.from_pretrained(model_path)  # pyright: ignore[reportUnknownVariableType,reportUnknownMemberType]

        # Patch encode to use internal tiktoken model directly
        # transformers 5.x has a bug in the encode->pad path for slow tokenizers
        def _patched_encode(text: str, **_kwargs: object) -> list[int]:
            # Pass allowed_special="all" to handle special tokens like <|im_user|>
            return list(hf_tokenizer.model.encode(text, allowed_special="all"))  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]

        hf_tokenizer.encode = _patched_encode
        return TokenizerWrapper(
            hf_tokenizer,
            eos_token_ids=eos_token_ids,
            tool_call_start="<|tool_calls_section_begin|>",
            tool_call_end="<|tool_calls_section_end|>",
            tool_parser=_parse_kimi_tool_calls,
        )

    # We should really consider going back to mlx lm load to get tokenizer
    tokenizer = load_tokenizer(
        model_path,
        tokenizer_config_extra={"trust_remote_code": trust_remote_code},
        eos_token_ids=eos_token_ids,
    )

    return tokenizer


def _normalize_tool_calls(msg_dict: dict[str, Any]) -> None:
    """Normalize tool_calls in a message dict.

    OpenAI format has tool_calls[].function.arguments as a JSON string,
    but some chat templates (e.g., GLM) expect it as a dict.
    """
    tool_calls = msg_dict.get("tool_calls")
    if not tool_calls or not isinstance(tool_calls, list):
        return

    for tc in tool_calls:  # pyright: ignore[reportUnknownVariableType]
        if not isinstance(tc, dict):
            continue
        func = tc.get("function")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        if not isinstance(func, dict):
            continue
        args = func.get("arguments")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        if isinstance(args, str):
            with contextlib.suppress(json.JSONDecodeError):
                func["arguments"] = json.loads(args)


def _collect_nested_property_names(schema: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    properties: dict[str, Any] = schema.get("properties", {})  # type: ignore[reportAny]
    for prop_spec in properties.values():  # pyright: ignore[reportAny]
        if not isinstance(prop_spec, dict):
            continue
        if prop_spec.get("type") == "array":  # type: ignore[reportAny]
            items: dict[str, Any] | None = prop_spec.get("items")  # type: ignore[reportAny]
            if isinstance(items, dict) and items.get("type") == "object":  # type: ignore[reportAny]
                inner_props: dict[str, Any] = items.get("properties", {})  # type: ignore[reportAny]
                for k in inner_props:  # pyright: ignore[reportUnknownVariableType]
                    names.add(str(k))  # pyright: ignore[reportUnknownArgumentType]
                names.update(_collect_nested_property_names(items))  # pyright: ignore[reportUnknownArgumentType]
    return names


def _schemas_lost_in_prompt(prompt: str, tools: list[dict[str, Any]]) -> bool:
    """Return True if nested property names from any tool schema are absent."""
    for tool in tools:
        fn: dict[str, Any] = tool.get("function", {})  # type: ignore
        params: dict[str, Any] = fn.get("parameters", {})  # type: ignore
        nested = _collect_nested_property_names(params)
        if nested and not all(name in prompt for name in nested):
            return True
    return False


_LOSSY_TEMPLATE_PATTERN = re.compile(
    r"""inner_type\s*==\s*["']object \| object["']\s*or\s*inner_type\|length\s*>\s*\d+""",
)


def _patch_lossy_chat_template(template: str) -> str | None:
    """Patch chat templates that collapse nested object schemas to ``any[]``.

    Some templates (e.g., GPT-OSS) have a guard like::

        inner_type == "object | object" or inner_type|length > 50

    The length check silently drops complex array-of-object schemas.
    We remove the length guard, keeping only the object-union check.
    Returns the patched template, or *None* if no patch was needed.
    """
    patched, n = _LOSSY_TEMPLATE_PATTERN.subn(
        lambda m: m.group(0).split(" or ")[0],  # keep only the object-union check
        template,
    )
    return patched if n > 0 else None


def _needs_dsml_encoding(task_params: TextGenerationTaskParams) -> bool:
    return "deepseek-v3.2" in task_params.model.lower()


def _needs_v4_encoding(task_params: TextGenerationTaskParams) -> bool:
    return "deepseek-v4" in task_params.model.lower()


def _is_qwen4_tokenizer(
    tokenizer: TokenizerWrapper, task_params: TextGenerationTaskParams
) -> bool:
    model_id = task_params.model.lower()
    if "qwen4" in model_id or "qwen-4" in model_id:
        return True
    inner = getattr(tokenizer, "_tokenizer", None)
    return type(inner).__name__ == "Qwen4Tokenizer"


def _qwen4_thinking_kwargs(
    task_params: TextGenerationTaskParams,
) -> dict[str, Any]:
    """Translate exo's reasoning vocabulary to Qwen4 tokenizer controls.

    Exo's wire schema uses ``none/minimal/low/medium/high/xhigh`` while
    Qwen4's Qwen4ChatEncoder accepts only ``xhigh/high/low/off`` (and raises
    ValueError on anything else). Mapping:
      * enable_thinking=False, or effort none/minimal -> enable_thinking=False,
        reasoning_effort="off" (no thinking; closed  block)
      * effort low -> low; xhigh -> xhigh
      * effort medium/high (and default unset) -> high (Qwen4's default)
    Both conflicting inputs (e.g. enable_thinking=False + effort low) resolve
    toward no-thinking so ``enable_thinking: false`` always works cleanly.
    """
    effort = task_params.reasoning_effort
    enabled = task_params.enable_thinking
    if enabled is False or effort in ("none", "minimal"):
        return {"enable_thinking": False, "reasoning_effort": "off"}
    if effort == "low":
        mapped = "low"
    elif effort == "xhigh":
        mapped = "xhigh"
    else:
        mapped = "high"
    kwargs: dict[str, Any] = {"reasoning_effort": mapped}
    if enabled is not None:
        kwargs["enable_thinking"] = bool(enabled)
    return kwargs


def _v4_reasoning_effort(task_params: TextGenerationTaskParams) -> str | None:
    effort = task_params.reasoning_effort
    if effort == "xhigh":
        return "max"
    if effort == "high":
        return "high"
    return None


def _strip_v4_thinking_markers(content: str) -> str:
    """Remove `<think>…</think>` blocks and any stray `<think>`/`</think>` tags
    from prior-turn assistant content.

    The V4 encoder drops `reasoning_content` for older turns when
    `drop_thinking=True`"""
    block = re.compile(r"<think>.*?</think>", re.DOTALL)
    if not content:
        return content
    cleaned = block.sub("", content)
    return cleaned.replace("<think>", "").replace("</think>", "")


def consolidate_system_messages(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    System messages almost exclusively must go at the start of a message
    and there must only be a single one.

    Also, Codex sends "developer" messages which are just system prompts.
    """
    system_parts: list[str] = []
    non_system: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") in ("system", "developer"):
            content = cast(str, msg.get("content", ""))
            if content:
                system_parts.append(content)
        else:
            non_system.append(msg)
    formatted_messages = non_system
    if system_parts:
        formatted_messages.insert(
            0, {"role": "system", "content": "\n".join(system_parts)}
        )
    return formatted_messages


def render_chat_template(
    tokenizer: TokenizerWrapper,
    messages: list[dict[str, Any]],
    task_params: TextGenerationTaskParams,
) -> str:
    """
    Convert TextGenerationTaskParams to a chat template prompt.

    Converts the internal format (input + instructions) to a messages list
    that can be processed by the tokenizer's chat template.

    When chat_template_messages is available (from Chat Completions API),
    uses those directly to preserve tool_calls, thinking, and other fields.
    """
    formatted_messages = consolidate_system_messages(messages)

    # For assistant prefilling, append content after templating to avoid a closing turn token.
    partial_assistant_content: str | None = None
    if formatted_messages and formatted_messages[-1].get("role") == "assistant":
        partial_assistant_content = cast(str, formatted_messages[-1].get("content", ""))
        formatted_messages = formatted_messages[:-1]

    if _needs_dsml_encoding(task_params):
        from exo.worker.engines.mlx.vendor.dsml_encoding import encode_messages

        prompt = encode_messages(
            messages=formatted_messages,
            # Only use chat mode if enable thinking is explicitly Fakse.
            thinking_mode="chat"
            if task_params.enable_thinking is False
            else "thinking",
            tools=task_params.tools,
        )
        if partial_assistant_content:
            prompt += partial_assistant_content
        return prompt

    if _needs_v4_encoding(task_params):
        from exo.worker.engines.mlx.vendor.deepseek_v4_encoding import (
            encode_messages as encode_messages_v4,
        )

        v4_messages = [dict(m) for m in formatted_messages]
        for msg in v4_messages:
            if msg.get("role") == "assistant":
                content = msg.get("content")
                if isinstance(content, str):
                    msg["content"] = _strip_v4_thinking_markers(content)
        if task_params.tools:
            for msg in v4_messages:
                if msg.get("role") in ("system", "developer"):
                    msg["tools"] = task_params.tools
                    break
            else:
                v4_messages.insert(
                    0, {"role": "system", "content": "", "tools": task_params.tools}
                )

        # Phase 4a: the refreshed Vision-Exp encoder's `encode_messages` is now
        # a vision-aware wrapper returning `Any` -- `str` for a text-only call
        # (this one), `(prompt, media_data)` only when
        # `return_multi_modal_data=True`, which this call does not pass. Narrow
        # it back to `str` here so the annotation matches what this branch can
        # actually receive.
        prompt = cast(
            str,
            encode_messages_v4(
                messages=v4_messages,
                thinking_mode="chat"
                if task_params.enable_thinking is False
                else "thinking",
                reasoning_effort=_v4_reasoning_effort(task_params),
            ),
        )
        if partial_assistant_content:
            prompt += partial_assistant_content
        return prompt

    for msg in formatted_messages:
        _normalize_tool_calls(msg)

    # Put reasoning content in thinking block for GPT OSS
    if "gpt-oss" in task_params.model.lower():
        for msg in formatted_messages:
            if msg.get("role") == "assistant" and "thinking" not in msg:
                rc = msg.get("reasoning_content")
                if isinstance(rc, str) and rc:
                    msg["thinking"] = rc

    extra_kwargs: dict[str, Any] = {}
    if _is_qwen4_tokenizer(tokenizer, task_params):
        extra_kwargs.update(_qwen4_thinking_kwargs(task_params))
    else:
        if task_params.enable_thinking is not None:
            # Qwen3 and GLM use "enable_thinking"; DeepSeek uses "thinking".
            # Jinja ignores unknown variables, so passing both is safe.
            extra_kwargs["enable_thinking"] = task_params.enable_thinking
            extra_kwargs["thinking"] = task_params.enable_thinking
        if task_params.reasoning_effort is not None:
            extra_kwargs["reasoning_effort"] = task_params.reasoning_effort

    patched_template: str | None = None
    if task_params.tools:
        original_template: str | None = getattr(tokenizer, "chat_template", None)
        if isinstance(original_template, str):
            patched_template = _patch_lossy_chat_template(original_template)
            if patched_template is not None:
                logger.info(
                    "Patched lossy chat template (removed inner_type length guard)"
                )

    prompt: str = tokenizer.apply_chat_template(
        formatted_messages,
        tokenize=False,
        add_generation_prompt=True,
        tools=task_params.tools,
        **({"chat_template": patched_template} if patched_template is not None else {}),
        **extra_kwargs,
    )

    if task_params.tools and _schemas_lost_in_prompt(prompt, task_params.tools):
        logger.warning("Chat template lost nested tool schemas even after patching")

    if partial_assistant_content:
        prompt += partial_assistant_content

    return prompt


def apply_chat_template(
    tokenizer: TokenizerWrapper,
    task_params: TextGenerationTaskParams,
) -> str:
    messages: list[dict[str, ChatTemplateValue]] = []

    def _flatten_content(content: Any) -> Any:
        if isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text_parts.append(str(part.get("text", "")))
            return "\n\n".join(text_parts) if text_parts else ""
        return content

    if task_params.chat_template_messages is not None:
        # Use pre-formatted messages that preserve tool_calls, thinking, etc.
        for msg in task_params.chat_template_messages:
            flattened_msg = msg.copy()
            if "content" in flattened_msg and isinstance(
                flattened_msg["content"], list
            ):
                flattened_msg["content"] = _flatten_content(flattened_msg["content"])
            messages.append(flattened_msg)
    else:
        # Add system message (instructions) if present
        if task_params.instructions:
            messages.append({"role": "system", "content": task_params.instructions})

        # Convert input to messages
        for msg in task_params.input:
            if not msg.content:
                logger.warning("Received message with empty content, skipping")
                continue
            messages.append(
                {"role": msg.role, "content": _flatten_content(msg.content)}
            )

    prompt = render_chat_template(tokenizer, messages, task_params)
    # The full prompt used to be logged here: at a 491K-token context that is 1.5 MB of text formatted and written (twice) per request, ~30 ms on the request's critical path and ~3 MB of log per turn.
    logger.debug(f"chat template rendered: {len(prompt)} chars; head={prompt[:200]!r} tail={prompt[-200:]!r}")

    return prompt


def system_prompt_token_count(
    task_params: TextGenerationTaskParams,
    tokenizer: TokenizerWrapper,
) -> int:
    """Approximate token count of the system prompt portion of the input."""
    parts: list[str] = []
    if task_params.chat_template_messages is not None:
        for msg in task_params.chat_template_messages:
            if msg.get("role") in ("system", "developer"):
                content = msg.get("content", "")
                if isinstance(content, str):
                    parts.append(content)
    else:
        if task_params.instructions:
            parts.append(task_params.instructions)
        for msg in task_params.input:
            if msg.role in ("system", "developer"):
                parts.append(msg.content)
    if len(parts) == 0:
        return 0
    return len(tokenizer.encode(" ".join(parts), add_special_tokens=False))


def detect_thinking_prompt_suffix(prompt: str, tokenizer: TokenizerWrapper) -> bool:
    """
    Detect if prompt ends with a thinking opening tag that should be
    prepended to the output stream.
    """
    think_token = tokenizer.think_start

    return think_token is not None and prompt.rstrip().endswith(think_token)


def fix_unmatched_think_end_tokens(
    tokens: mx.array, tokenizer: TokenizerWrapper
) -> mx.array:
    if not tokenizer.has_thinking:
        return tokens
    # Newer mlx-lm (>= #1114) exposes plural think_*_tokens sequences for
    # multi-token thinking markers; the version pinned in uv.lock only has
    # the singular think_*_id ints. Fall back to wrapping the single ids.
    raw_start = getattr(tokenizer, "think_start_tokens", None)
    raw_end = getattr(tokenizer, "think_end_tokens", None)
    if raw_start is None or raw_end is None:
        raw_start = (tokenizer.think_start_id,)
        raw_end = (tokenizer.think_end_id,)
    think_start_tokens: list[int] = list(raw_start)
    think_end_tokens: list[int] = list(raw_end)
    token_list: list[int] = cast(list[int], tokens.tolist())
    result: list[int] = []

    depth = 0
    accumulated_think_start_length = 0
    accumulated_think_end_length = 0

    for token in token_list:
        if token == think_start_tokens[accumulated_think_start_length]:
            accumulated_think_start_length += 1
            if accumulated_think_start_length == len(think_start_tokens):
                depth += 1
                accumulated_think_start_length = 0

        elif token == think_end_tokens[accumulated_think_end_length]:
            accumulated_think_end_length += 1
            if accumulated_think_end_length == len(think_end_tokens):
                if depth == 0:
                    result.extend(think_start_tokens)
                else:
                    depth -= 1
                accumulated_think_end_length = 0

        else:
            accumulated_think_start_length = 0
            accumulated_think_end_length = 0

        result.append(token)
    return mx.array(result)


class NullKVCache(KVCache):
    """
    A KVCache that pretends to exist but holds zero tokens.
    It satisfies .state/.meta_state and never allocates real keys/values.
    """

    def __init__(self, dtype: mx.Dtype = mx.float16):
        super().__init__()
        # zero-length K/V so shapes/dtypes are defined but empty
        self.keys = mx.zeros((1, 1, 0, 1), dtype=dtype)
        self.values = mx.zeros((1, 1, 0, 1), dtype=dtype)
        self.offset = 0

    @property
    def state(self) -> tuple[mx.array, mx.array]:
        # matches what mx.save_safetensors / mx.eval expect
        assert self.keys is not None and self.values is not None
        return self.keys, self.values

    @state.setter
    def state(self, v: tuple[mx.array, mx.array]) -> None:
        raise NotImplementedError("We should not be setting a NullKVCache.")


def mlx_force_oom(size: int = 200000) -> None:
    """
    Force an Out-Of-Memory (OOM) error in MLX by performing large tensor operations.
    """
    mx.set_default_device(mx.gpu)
    a = mx.random.uniform(shape=(size, size), dtype=mx.float32)
    b = mx.random.uniform(shape=(size, size), dtype=mx.float32)
    mx.eval(a, b)
    c = mx.matmul(a, b)
    d = mx.matmul(a, c)
    e = mx.matmul(b, c)
    f = mx.sigmoid(d + e)
    mx.eval(f)


def set_wired_limit_for_model(model_size: Memory):
    """
    A context manager to temporarily change the wired limit.

    Note, the wired limit should not be changed during an async eval.  If an
    async eval could be running pass in the streams to synchronize with prior
    to exiting the context manager.
    """
    if not mx.metal.is_available():
        return

    max_rec_size = Memory.from_bytes(
        int(mx.device_info()["max_recommended_working_set_size"])
    )
    if model_size > 0.9 * max_rec_size:
        logger.warning(
            f"Generating with a model that requires {model_size.in_float_mb:.1f} MB "
            f"which is close to the maximum recommended size of {max_rec_size.in_float_mb:.1f} "
            "MB. This can be slow. See the documentation for possible work-arounds: "
            "https://github.com/ml-explore/mlx-lm/tree/main#large-models"
        )
    mx.set_wired_limit(max_rec_size.in_bytes)
    logger.info(f"Wired limit set to {max_rec_size}.")


def mlx_cleanup(
    model: Model | None,
    tokenizer: TokenizerWrapper | None,
    group: mx.distributed.Group | None,
) -> None:
    del model, tokenizer, group
    mx.clear_cache()
    import gc

    gc.collect()


def mx_any(bool_: bool, group: mx.distributed.Group | None) -> bool:
    if group is None:
        return bool_
    num_true = mx.distributed.all_sum(
        mx.array(bool_), group=group, stream=mx.default_stream(mx.Device(mx.cpu))
    )
    mx.eval(num_true)
    return num_true.item() > 0


def mx_min_int(value: int, group: mx.distributed.Group | None) -> int:
    """Return the minimum of ``value`` across all ranks in ``group``.

    Used to make per-rank branch decisions collective: when a control-flow
    gate depends on a local integer (e.g. ``len(self._queue)``) that can
    legally differ across ranks for a window, branching on the raw local
    value lets ranks take divergent paths — the rank that enters a batched
    collective issues a TP all_reduce the other rank never matches, and the
    cluster wedges on JACCL forever. Agreeing on the MIN first guarantees
    every rank makes the identical branch decision.

    Routes through the CPU stream and uses ``mx.eval`` exactly like
    ``mx_any`` so the small control-plane reduce never aliases a bf16 decode
    buffer on the GPU stream. Call on the coord subgroup (``get_coord_group``)
    so it doesn't share the model TP group's ``next_call_id_`` counter.
    """
    if group is None:
        return value
    reduced = mx.distributed.all_min(
        mx.array(value), group=group, stream=mx.default_stream(mx.Device(mx.cpu))
    )
    mx.eval(reduced)
    return int(reduced.item())


# Per-process cache of coordination subgroups. Built off the model TP
# group exactly once per parent so all non-model-forward collectives
# (agree_on_tasks, agree_on_cancellations, has_work gate, upstream uid
# sync, MTP draft broadcast, etc.) get an isolated `next_call_id_`
# counter and an isolated transport, separate from the model TP group.
#
# Why: at c=2 with frequent step()s, the runner's small CPU-side mx_any
# collectives interleave with the model forward's TP all_sum collectives
# in the encoder dispatch queue. They share a single atomic call_id
# counter on the parent group; tiny scheduling differences across ranks
# cause call_id N to encode op A on rank 0 (e.g. 1-byte mx_any) and op
# B on rank 1 (e.g. 16384-byte bf16 all_sum). UC FIFO matching surfaces
# that as IBV_WC_LOC_LEN_ERR / silent buffer corruption (max_tasks
# bit-flipped to ~1B → 152 GB metal::malloc OOM at c=2). Diagnosed via
# JACCL_TRACE_HASH=1 2026-05-07.
#
# ROOT-CAUSE FIX (2026-08-21) — this used to call ``group.split()``, which
# builds a full RDMA-backed sibling MeshGroup with its own
# connections_/ack_connections_ queue pairs. On this hardware that can
# NEVER work: `ibv_devinfo -v` reports **max_qp=3 per device**, and under
# Tensor sharding the top-level group already holds all three
# (connections_, ack_connections_, pool_connections_). split() therefore
# threw `[jaccl] Couldn't create queue pair` on every single call, and the
# bare `except RuntimeError: sub = group` below silently degraded to
# returning the PARENT group as the "coord group" — meaning every
# coord-subgroup collective in production has always actually been running
# on the shared model group, colliding call_ids with live forward-pass
# traffic. That is the confirmed root cause of the deterministic warmup
# `all_gather STALLED ... call_id=2375`, and a latent correctness hazard on
# the per-decode-step mx_any / MTP token-count collectives that share the
# identical mechanism.
#
# This is a hard hardware ceiling, not a leak — no retry or backoff can
# make split() succeed. The fix is architectural: a coord subgroup used
# purely for tiny control-plane collectives has no business owning queue
# pairs at all. ``split_tcp_coord()`` (mlx: jaccl/coord_group.h) returns a
# QP-LESS group whose all_sum/all_max/all_min/all_gather run entirely over
# a dedicated, reliable, framed TCP socket, with its own call_id namespace
# and an in-band per-op desync tripwire. It calls no ibverbs verb at all,
# so it can never hit the QP ceiling in any sharding mode. It also borrows
# no ibv_context from the parent, so — unlike split() — it does NOT set
# jaccl's `has_split_`, and the parent keeps unrestricted
# `reconnect_fresh()`, the only recovery that clears a dead-UC wedge.
#
# Every coord call site in exo moves tens-to-hundreds of bytes (a 3-int32
# agreement vector, a per-request presence array, 36-byte task-id UUIDs, a
# small MTP draft-token broadcast, a 1-float KV-pressure gather), so TCP is
# entirely adequate; jaccl bounds the payload and throws on anything large
# rather than silently becoming a throughput cliff.
#
# Keyed by id(parent_group). Color = 0xC00D ("coord") is just a stable
# arbitrary value; both ranks must call with the same color.
_COORD_GROUP_CACHE: dict[int, mx.distributed.Group | None] = {}
_COORD_GROUP_COLOR: int = 0xC00D

# Substring of the error jaccl/MLX raises when the active backend has no
# TCP-only coord group at all (i.e. the ring backend, whose GroupImpl uses
# the base-class default). Matched narrowly ON PURPOSE: the ring backend is
# pure TCP with no RDMA and therefore no QP-budget problem, and PP mode
# already disables coord collectives outright, so degrading to the shared
# group there is a genuine, long-standing, safe fallback. ANY other failure
# — including a jaccl failure — must NOT be degraded, because degrading is
# precisely the bug this change exists to remove.
_NO_TCP_COORD_SUPPORT = "does not support a TCP-only coord group"


def get_coord_group(
    group: mx.distributed.Group | None,
) -> mx.distributed.Group | None:
    """Return the sibling coord group for ``group``, creating it once on
    first use. Returns ``group`` itself when there's no need for one
    (single-rank). Both ranks must call this in matching order — same code
    path on both ranks at the same point.

    Under jaccl this is a QP-LESS, TCP-backed group (``split_tcp_coord``);
    see the module-level comment above for why the previous RDMA
    ``group.split()`` could never work on this hardware and why its silent
    fallback was actively harmful.

    PP mode (EXO_PP_NO_COORD_COLLECTIVE=1): returns None so that mx_any /
    agree_on_* calls become local-only no-ops. Both PP ranks serve the same
    request so the collective gate is unnecessary — the p2p handoff in
    PipelineFirstLayer/PipelineLastLayer already synchronizes the ranks.

    Raises whatever the backend raises if coord-group creation fails for any
    reason other than "this backend has no such mechanism". A failure here
    is a real fault: silently continuing on the shared model group is the
    bug, not the safe option.
    """
    if group is None or group.size() <= 1:
        return group
    if os.environ.get("EXO_PP_NO_COORD_COLLECTIVE") == "1":
        return None
    cached = _COORD_GROUP_CACHE.get(id(group))
    if cached is not None:
        return cached
    try:
        # cast: split_tcp_coord is new in the fork's mlx (jaccl/coord_group.h)
        # and basedpyright resolves mlx's Group against whatever stub the
        # INSTALLED wheel ships, which lags a submodule bump. The call itself
        # is checked at runtime -- a backend without it raises RuntimeError
        # from the C++ GroupImpl base, handled immediately below.
        sub = cast(
            "mx.distributed.Group",
            cast(Any, group).split_tcp_coord(_COORD_GROUP_COLOR),
        )
    except RuntimeError as e:
        if _NO_TCP_COORD_SUPPORT not in str(e):
            # Deliberately NOT swallowed. The previous bare
            # `except RuntimeError: sub = group` is what made a hard,
            # deterministic QP-allocation failure present as a silent
            # degrade to the shared model group for months. If the
            # TCP coord group genuinely can't be built, that is a real
            # fault and the runner should fail loudly and be re-placed.
            raise
        # Backend has no TCP coord mechanism at all — the ring backend.
        # Pure TCP, no RDMA, no QP budget to exhaust, and PP mode already
        # short-circuits above; sharing the parent group here is the
        # long-standing, intentional behaviour.
        logger.warning(
            f"get_coord_group: backend has no TCP-only coord group ({e!r}); "
            "using the full group for control-plane collectives. Expected "
            "on the ring backend only."
        )
        sub = group
    _COORD_GROUP_CACHE[id(group)] = sub
    return sub


def pipeline_agree_prefix_hit_length(
    local_hit_length: int,
    group: mx.distributed.Group | None,
    request_tag: int,
) -> int:
    """Agree on a single KV-prefix-cache hit-length across all PP ranks.

    PP mode (EXO_PP_NO_COORD_COLLECTIVE=1) has no coord-collective channel
    (see ``get_coord_group``'s docstring) — a coord all_sum queued behind a
    blocked p2p recv on the shared transport can deadlock. This function
    does NOT use mx_any/mx_min_int/get_coord_group; instead it does a plain
    linear reduce (leaves → rank 0) + broadcast (rank 0 → leaves) over the
    SAME raw ``group`` object PipelineFirstLayer/PipelineLastLayer already
    use for the per-layer hidden-state handoff, using the identical
    send/recv_like + mx.eval discipline already proven in production for
    PP+MTP's token/tag exchange (pp_speculation.py) — not a new transport
    pattern.

    MUST be called as a discrete pre-step strictly before any prefill chunk
    sends begin for the request identified by ``request_tag``, so there is
    no in-flight p2p traffic this could queue behind or be paired with by
    mistake. Every rank must call this exactly once per request, in the
    same order, with the same ``request_tag`` — a per-process monotonic
    counter incremented once per ``submit()`` call works because PP mode
    processes exactly one request at a time in lockstep across ranks
    (EXO_MAX_CONCURRENT_REQUESTS=1 is enforced under Pipeline sharding).

    Each rank's independently-maintained ``KVPrefixCache`` SHOULD reach an
    identical local hit-length for the same request in the common case:
    every rank processes the same sequence of add/update calls with
    identical token boundaries every turn, so their tries/snapshots stay
    naturally in lockstep. This function verifies that with a cheap
    min+max reduce rather than assuming it, and returns 0 (forcing a
    uniform cold prefill on every rank) whenever the ranks disagree —
    e.g. one rank evicted a leaf the other didn't, or a crash/reconnect
    left one rank's cache cold. Reconciling a MISMATCH by trimming a
    rank's already-materialized non-sliceable-layer state (RotatingKVCache/
    ArraysCache — sliding-window/SSM-style caches) down to some smaller
    agreed depth isn't generally safe: those layers can only be restored
    to a depth where a snapshot actually exists, and forcing an arbitrary
    target can silently fall back further than the OTHER rank's, exactly
    the class of asymmetric-hit-length bug this exists to prevent (see
    references/jaccl-reconnect-crash-loop-and-git-reset-trap.md bug #3).
    "Unanimous or cold" is the only safe-by-construction rule here — a rare
    disagreement costs one extra cold prefill, never a desync.

    Wire format: fixed-shape ``(3,)`` int32 array
    ``[request_tag, running_min, running_max]`` in both directions — int32,
    NOT bf16 (bf16's 8-bit mantissa silently rounds integers above 256, and
    hit-lengths here run into the tens of thousands). A tag mismatch on
    receipt raises immediately (protocol invariant violated — p2p channel
    desync between ranks) rather than silently pairing with a stale or
    foreign message; the caller should NOT treat that as a locally
    recoverable condition, same as any other p2p fault.

    Returns the agreed hit-length: the unanimous local value if every rank
    reported the same one, else 0.
    """
    if group is None or group.size() <= 1:
        return local_hit_length

    rank = group.rank()
    world_size = group.size()

    def _send(min_v: int, max_v: int, dst: int) -> None:
        wire = mx.array([request_tag, min_v, max_v], dtype=mx.int32)
        mx.eval(wire)
        sent = mx.distributed.send(wire, dst, group=group)
        mx.eval(sent)

    def _recv(src: int) -> tuple[int, int]:
        wire = mx.distributed.recv_like(mx.zeros(3, dtype=mx.int32), src, group=group)
        mx.eval(wire)
        raw = cast(list[int], wire.tolist())
        tag, min_v, max_v = (int(v) for v in raw)
        if tag != request_tag:
            raise RuntimeError(
                f"pipeline_agree_prefix_hit_length: tag mismatch on rank "
                f"{rank} (expected {request_tag}, got {tag}) — p2p channel "
                "desync between ranks; treating as a hard fault rather "
                "than silently proceeding with a possibly-mispaired value."
            )
        return min_v, max_v

    # Phase 1: linear reduce, leaves -> rank 0.
    running_min = local_hit_length
    running_max = local_hit_length
    if rank != world_size - 1:
        peer_min, peer_max = _recv(rank + 1)
        running_min = min(running_min, peer_min)
        running_max = max(running_max, peer_max)
    if rank != 0:
        _send(running_min, running_max, rank - 1)

    # Phase 2: broadcast the agreed (min, max) back down, rank 0 -> leaves.
    if rank == 0:
        agreed_min, agreed_max = running_min, running_max
        if world_size > 1:
            _send(agreed_min, agreed_max, 1)
    else:
        agreed_min, agreed_max = _recv(rank - 1)
        if rank != world_size - 1:
            _send(agreed_min, agreed_max, rank + 1)

    return agreed_min if agreed_min == agreed_max else 0


def pipeline_agree_cancel(
    local_cancel: bool,
    group: mx.distributed.Group | None,
    request_tag: int,
    cycle_n: int = -1,
) -> bool:
    """Agree on a single cancel/abort decision across all PP ranks, IN-BAND
    with the exchange schedule -- i.e. this call itself is the synchronization
    point both ranks rendezvous at before either one is allowed to decide the
    round is over. Section 43 root cause (2026-08-11): PP-spec decode-loop
    cancellation was previously decided UNILATERALLY per rank (each rank's
    ExoBatchGenerator.cancel() independently called ._close_pp_spec_gen(),
    which runs a purely-local `finally:` cleanup with zero wire I/O). That is
    safe ONLY if both ranks are guaranteed to be at the identical point in the
    per-cycle exchange schedule when they decide to stop -- which they are
    NOT: MLX's lazy graph dispatch means a rank can have ALREADY POSTED the
    next cycle's recv (its compute graph is one step ahead) by the time the
    cancel command is observed, while the peer rank is still finishing the
    PREVIOUS cycle and, on seeing cancel, quiesces without ever sending that
    already-posted recv's matching frame. Confirmed on real 2-node RDMA
    hardware: rank1 sent its last frame at seq=90, cleanly went idle
    ("runner idle: reclaimed MLX allocator pool") the same tick a cancel was
    processed; rank0 had already posted a recv for seq=91 one exchange round
    earlier and was left spin-polling inside MLX's interruptible Event::wait
    for up to MLX_EVENT_WAIT_TIMEOUT_MS (1800s in PP mode) waiting for a frame
    that would never arrive -- CPU never converged to idle, and the runner
    was left in a state where the NEXT request's warmup handshake also
    stalled (jaccl drain_acks_exchange STALLED, generic 8s timeout), followed
    by SIGKILL + re-place, surfacing as an HTTP 500 on the health-check
    request.

    Fix: cancellation must be an IN-BAND, AGREED decision made at a shared
    checkpoint BEFORE either rank commits to a wire op for the NEXT cycle --
    exactly analogous to ``pipeline_agree_prefix_hit_length`` above (same
    module, same raw send/recv-over-pp_group pattern, same tag-mismatch
    hard-fault discipline), not the coord-subgroup mx_any/agree_on_* path
    (disabled in PP mode via EXO_PP_NO_COORD_COLLECTIVE -- see
    ``get_coord_group``'s docstring -- and even if it were enabled, a
    SEPARATE collective wouldn't help: the race is about ORDERING relative to
    the p2p exchange's own lazy-dispatched graph nodes on THIS SAME group,
    not about visibility of the cancel signal itself).

    MUST be called by BOTH ranks at the START of every decode cycle, before
    either rank issues ANY send/recv for that cycle's batch exchange -- so
    if either rank wants to stop, BOTH ranks agree to stop at the SAME
    round boundary and neither posts a wire op the other won't match.

    Wire format: fixed-shape ``(3,)`` int32 ``[request_tag, cycle_n,
    local_cancel]``. Same tag-mismatch-raises invariant as
    ``pipeline_agree_prefix_hit_length`` (a request_tag mismatch means the
    p2p channel is desynced between ranks -- a hard fault, not something to
    silently paper over). cycle_n is an ADDITIONAL tripwire specific to this
    function (2026-08-11 `consult` review): every one of this decode loop's
    three variants runs a plain ``while n < max_tokens:`` with a single
    Python-level iteration per exchange cycle, so both ranks SHOULD reach
    this checkpoint with an identical ``n`` every time -- but if any future
    change to the consume-cycle / draft-ahead-yield logic ever makes one
    rank's loop iterate an extra (or fewer) times than its peer for the same
    logical cycle, a cycle_n mismatch converts what would otherwise be a
    SILENT desync (this call's own fixed-shape (request_tag, cancel) payload
    would still tag-match and get silently consumed by the wrong logical
    cycle, reintroducing a variant of the very race this function exists to
    close) into an IMMEDIATE, loud RuntimeError instead. Callers that don't
    track a meaningful per-rank cycle count can pass the default -1 on both
    ranks, which always matches and disables this specific check (falls back
    to request_tag-only verification) -- but every current caller in this
    codebase DOES track it (the decode loops' own ``n``) and passes it.

    Returns True iff EITHER rank wants to cancel (OR-reduce) -- if either
    side is done, both stop together at this boundary rather than one rank
    trying to keep going alone.
    """
    if group is None or group.size() <= 1:
        return local_cancel

    rank = group.rank()
    world_size = group.size()

    def _send(val: bool, dst: int) -> None:
        wire = mx.array([request_tag, cycle_n, int(val)], dtype=mx.int32)
        mx.eval(wire)
        sent = mx.distributed.send(wire, dst, group=group)
        mx.eval(sent)

    def _recv(src: int) -> bool:
        wire = mx.distributed.recv_like(mx.zeros(3, dtype=mx.int32), src, group=group)
        mx.eval(wire)
        raw = cast(list[int], wire.tolist())
        tag, recv_cycle_n, val = (int(v) for v in raw)
        if tag != request_tag:
            raise RuntimeError(
                f"pipeline_agree_cancel: tag mismatch on rank {rank} "
                f"(expected {request_tag}, got {tag}) -- p2p channel desync "
                "between ranks; treating as a hard fault rather than "
                "silently proceeding with a possibly-mispaired value."
            )
        if cycle_n != -1 and recv_cycle_n != -1 and recv_cycle_n != cycle_n:
            raise RuntimeError(
                f"pipeline_agree_cancel: cycle_n mismatch on rank {rank} "
                f"(local cycle_n={cycle_n}, peer cycle_n={recv_cycle_n}, "
                f"request_tag={request_tag}) -- the two ranks' decode loops "
                "have desynced on which logical exchange cycle this is, "
                "even though the request_tag matched; treating as a hard "
                "fault rather than silently agreeing to cancel at "
                "mismatched cycle boundaries."
            )
        return bool(val)

    # Same linear-reduce (leaves -> rank 0) + broadcast (rank 0 -> leaves)
    # shape as pipeline_agree_prefix_hit_length, OR instead of min/max.
    #
    # ROOT-CAUSE FIX (2026-08-10, Section 43 continued -- real-hardware
    # deadlock traced to THIS exact line): `agreed = agreed or _recv(...)`
    # is a Python short-circuit bug. `_recv()` is NOT a pure expression --
    # it has a mandatory network side effect (posting/consuming this
    # rank's half of the p2p_retry_exchange for that (peer, seq) pair,
    # which the PEER's matching _send() blocks on forever until it's
    # posted). Whenever `agreed` (seeded from `local_cancel`) is already
    # True -- i.e. THIS rank independently wants to cancel -- `or`
    # short-circuits and `_recv(rank + 1)` is simply never called. The
    # peer's unconditional _send() to this rank then has no matching
    # receive posted, ever, and retries into the void until the 300s
    # jaccl StallWatch fires and reconnect_fresh() resets the wedge.
    # Confirmed via full jaccl-p2p EXCHANGE_ENTER/REJECT + CQE trace on
    # real 2-node hardware: exactly one rank's send() call for a cancel-
    # checkpoint direction gets zero matching activity from its peer,
    # correlated 1:1 with that peer's local_cancel already being True at
    # entry. Fix: always call _recv() when the topology requires this
    # rank to participate in that hop -- never let its execution depend
    # on the running `agreed` value. `or` is only safe for combining pure
    # booleans; a call with a required side effect must never be
    # short-circuited away.
    agreed = local_cancel
    if rank != world_size - 1:
        peer_wants_cancel = _recv(rank + 1)
        agreed = agreed or peer_wants_cancel
    if rank != 0:
        _send(agreed, rank - 1)

    if rank == 0:
        if world_size > 1:
            _send(agreed, 1)
    else:
        agreed = _recv(rank - 1)
        if rank != world_size - 1:
            _send(agreed, rank + 1)

    return agreed


def prewarm_coord_group(group: mx.distributed.Group | None) -> None:
    """Eagerly create the coord subgroup at a known lockstep sync point
    (typically end of runner warmup) so both ranks call split() in
    matching order before any coord-routed traffic. Then run a tiny
    mx_any to verify the subgroup actually transfers — surfaces any
    QP-exchange wedge as a fast warmup failure rather than a silent
    decode-time deadlock.
    """
    if group is None or group.size() <= 1:
        return
    coord = get_coord_group(group)
    # Verification probe — single-byte all_sum on the coord subgroup.
    _ = mx_any(False, coord)


#: Largest value representable as a signed int32.
_INT32_MAX = (1 << 31) - 1


def _sanitize_int32(value: Any) -> int:
    """Coerce one collective-payload int into the non-negative int32 range.

    Any value outside ``[0, 2**31-1]`` (a corrupt/absurd generation number, a
    negative sentinel, a non-integer) is mapped to ``0`` -- a safe sentinel the
    park/restore codecs interpret as "nothing"/COLD, never as a raise. See
    :func:`mx_all_gather_ints` for why a raise before the collective is the
    hazard this closes.
    """
    try:
        v = int(value)
    except (TypeError, ValueError):
        return 0
    return v if 0 <= v <= _INT32_MAX else 0


def mx_all_gather_ints(
    values: list[int], group: mx.distributed.Group | None
) -> list[list[int]]:
    """All-gather a FIXED-WIDTH int32 row from every rank in ``group``.

    Returns one row per rank, in rank order. Every rank must call this at the
    same program point with a row of the same length (the DSv4.1 park/restore
    coordinator, ``dsv41/coord.py``, uses constant widths, so no count
    agreement round is needed). ``group=None`` -> ``[values]`` (local-only;
    ``all_gather(group=None)`` would silently use the DEFAULT group).

    Same discipline as ``mx_any``/``mx_all_gather_tasks``: CPU stream + an
    immediate ``mx.eval`` (one collective, eval'd in program order on every
    rank, never aliasing a GPU decode buffer). Call it on the coord subgroup
    (``get_coord_group``), never the model TP group.

    Every value is coerced into the non-negative int32 range BEFORE
    ``mx.array`` is built: a value >= 2**31 makes ``mx.array(..., int32)``
    raise, and because that construction happens BEFORE the collective is
    issued, only the offending rank raises -- its peer then blocks until the
    coord deadline and the shared coord group's call_id counters desync
    permanently. The park/restore codecs only ever emit non-negative 30/31-bit
    values, so anything else is corrupt; it is mapped to 0 (a safe sentinel that
    can only force a COLD / no-prune decision, never a raise).
    """
    row = [_sanitize_int32(v) for v in values]
    if group is None:
        return [row]
    _cpu = mx.default_stream(mx.Device(mx.cpu))
    gathered = mx.distributed.all_gather(
        mx.array(row, dtype=mx.int32), group=group, stream=_cpu
    )
    mx.eval(gathered)
    flat = cast(list[int], gathered.tolist())
    width = len(row)
    world = group.size()
    if width == 0 or len(flat) != world * width:
        return [[] for _ in range(world)]
    return [flat[r * width:(r + 1) * width] for r in range(world)]


def use_generation_stream_by_default() -> None:
    """Make mlx-lm's generation stream this thread's default GPU stream, so every GPU op the runner
    makes, mlx-lm's and exo's, runs on that one stream.

    With MLX_METAL_FAST_SYNCH, a GPU op that needs the result of one on another GPU stream spins on
    the GPU until it is there. In a tensor-parallel eval, whose GPU work also spins waiting on the
    communication stream, two GPU streams waiting on each other like this deadlock. exo's own ops
    (prefix cache copies, snapshots, trims) ran on the default stream while mlx-lm runs the model on
    its generation stream, so both streams met in the model's evals."""
    with mx.stream(generation_stream):
        stream = mx.default_stream(mx.default_device())
    mx.set_default_stream(stream)


def mx_barrier(group: mx.distributed.Group | None):
    if group is None:
        return
    mx.eval(
        mx.distributed.all_sum(
            mx.array(1.0), group=group, stream=mx.default_stream(mx.Device(mx.cpu))
        )
    )


def _parse_kimi_tool_calls(text: str):
    import regex as re

    # kimi has a fixed function naming scheme, with a json formatted arg
    #   functions.multiply:0<|tool_call_argument_begin|>{"a": 2, "b": 3}
    _func_name_regex = re.compile(
        r"^\s*((?:functions\.)?(.+?):\d+)\s*<\|tool_call_argument_begin\|>", re.DOTALL
    )
    _func_arg_regex = re.compile(r"<\|tool_call_argument_begin\|>\s*(.*)\s*", re.DOTALL)
    _tool_call_split_regex = re.compile(
        r"<\|tool_call_begin\|>(.*?)<\|tool_call_end\|>", re.DOTALL
    )

    def _parse_single_tool(text: str) -> dict[str, Any]:
        func_name_match = _func_name_regex.search(text)
        if func_name_match is None:
            raise ValueError("No tool call found.")
        tool_call_id = func_name_match.group(1)  # e.g. "functions.get_weather:0"
        func_name = func_name_match.group(2)  # e.g. "get_weather"

        func_args_match = _func_arg_regex.search(text)
        if func_args_match is None:
            raise ValueError("No tool call arguments found.")
        func_args = func_args_match.group(1)
        arg_dct = json.loads(func_args)  # pyright: ignore[reportAny]

        return dict(id=tool_call_id, name=func_name, arguments=arg_dct)  # pyright: ignore[reportAny]

    tool_matches = _tool_call_split_regex.findall(text)
    if tool_matches:
        return [_parse_single_tool(match) for match in tool_matches]  # pyright: ignore[reportAny]
    else:
        return [_parse_single_tool(text)]


def mx_all_gather_tasks(
    tasks: list[TextGeneration],
    group: mx.distributed.Group | None,
) -> tuple[list[TextGeneration], list[TextGeneration]]:
    def encode_task_id(task_id: TaskId) -> list[int]:
        utf8_task_id = task_id.encode()
        return [
            int.from_bytes(utf8_task_id[i : i + 1]) for i in range(len(utf8_task_id))
        ]

    def decode_task_id(encoded_task_id: list[int]) -> TaskId:
        return TaskId(
            bytes.decode(b"".join((x).to_bytes(length=1) for x in encoded_task_id))
        )

    uuid_byte_length = 36

    n_tasks = len(tasks)
    # group=None (PP mode with EXO_PP_NO_COORD_COLLECTIVE): skip the collective
    # entirely. mx.distributed.all_gather with group=None uses the DEFAULT
    # group (the full PP group), not "no group" — so calling it would still
    # do a 2-rank collective, defeating the purpose. Return local-only.
    if group is None:
        agreed = list(tasks)
        different: list[TextGeneration] = []
        return agreed, different
    my_rank = group.rank()
    # Route through the CPU stream (same as mx_any). On the default GPU
    # stream this all_gather aliases its output buffer with whatever bf16
    # decode op happened to land there last, and we read back float-bit
    # patterns as garbage int32s in the billions (e.g. 0x3E983B5F).
    # mx_any does this correctly — match it.
    _cpu = mx.default_stream(mx.Device(mx.cpu))
    all_counts = cast(
        list[int],
        mx.distributed.all_gather(
            mx.array([n_tasks]), group=group, stream=_cpu
        ).tolist(),
    )
    max_tasks = max(all_counts)
    world_size: int = 1 if group is None else group.size()

    if max_tasks == 0:
        return [], []

    # Sanity guard against JACCL transport corruption: if the all_gather
    # return buffer was bit-flipped, max_tasks can come back as a garbage
    # int in the billions. Without this guard, the next mx.array(padded)
    # silently asks Metal for ~152 GB and crashes the runner mid-collective,
    # taking the peer rank down with it via the unfinished RDMA call.
    # No realistic workload submits more than a handful of pending tasks at
    # once, so any value over 1024 is almost certainly garbage.
    #
    # We also log local n_tasks alongside all_counts[my_rank] so we can
    # localize the corruption: if they differ, JACCL clobbered our own
    # slot in the gather output (transport bug); if they match, the
    # corruption is in our local Python state (rare).
    if max_tasks > 1024:
        local_vs_received = (
            all_counts[my_rank] if my_rank < len(all_counts) else "<oob>"
        )
        raise RuntimeError(
            f"mx_all_gather_tasks: implausible max_tasks={max_tasks} from "
            f"all_counts={all_counts!r} (rank={my_rank}, local n_tasks={n_tasks}, "
            f"received self={local_vs_received}) — JACCL all_gather likely "
            f"returned a corrupted buffer. Crashing the runner cleanly so "
            f"the supervisor can restart it (better than a 152 GB metal::malloc)."
        )

    padded = [encode_task_id(task.task_id) for task in tasks] + [
        [0] * uuid_byte_length
    ] * (max_tasks - n_tasks)

    assert all(len(encoded_task_id) == uuid_byte_length for encoded_task_id in padded)

    gathered = cast(
        list[list[list[int]]],
        mx.distributed.all_gather(mx.array(padded), group=group, stream=_cpu)
        .reshape(world_size, max_tasks, -1)
        .tolist(),
    )
    all_task_ids: list[list[TaskId]] = [
        [decode_task_id(encoded_task_id) for encoded_task_id in rank_tasks[:count]]
        for rank_tasks, count in zip(gathered, all_counts, strict=True)
    ]

    agreed_ids = set[TaskId].intersection(*(set(tids) for tids in all_task_ids))

    local_tasks = {task.task_id: task for task in tasks}
    agreed = [local_tasks[tid] for tid in sorted(agreed_ids)]
    different = [task for task in tasks if task.task_id not in agreed_ids]
    return agreed, different
