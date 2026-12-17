"""Switching the DeepSeek-V4.1 loader to streamed routed experts (engine step R3a-2, part 4).

Off by default: the lane is the stock all-resident one unless ``EXO_DSV41_STREAM_SLOTS`` is set to the number of expert slots to keep PER LAYER (the 59% line of the
tap study is 226 of 384; 64 is the smallest pool ``ExpertCache`` accepts, 384 keeps everything but still loads on first touch). While the model is built, the mlx-lm
fork's ``exl3_build.EXPERTS_FACTORY`` hook (branch ``stream/experts-factory-20261217``) is pointed at a factory that creates one ``PooledExperts`` per MoE layer over
ONE shared ``ExpertSource`` of the checkpoint; the dense weights, the shared expert and the DSpark draft MoE are built as before. Afterwards the hook is put back.

  ``EXO_DSV41_STREAM_SLOTS``            slots per layer (unset/0 = off)
  ``EXO_DSV41_STREAM_PROTECTED_SHARE``  segmented-LRU protected share, default 0.7 (0 = plain LRU)
  ``EXO_DSV41_STREAM_NOCACHE``          1 (default) reads experts with F_NOCACHE, 0 uses the page cache
  ``EXO_DSV41_STREAM_READ_WORKERS``     threads that read experts in parallel for a prefill chunk or a burst of misses (default 4; 1 = sequential)
  ``EXO_DSV41_STREAM_PREFILL``          1 (default) runs prefill chunks (more than 8 rows) on the shared scratch; 0 sends them through the pool (fails when a chunk needs more
                                        experts than the pool has slots: tests only)

Memory: ``slots * rank_bytes`` per layer (226 slots of 6.36 MiB = 1.40 GiB per layer and rank, 56 GiB for 40 layers at 59%).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from .expert_cache import ExpertCache

__all__ = [
    "collect_stream_stats",
    "make_experts_factory",
    "stream_settings",
    "streamed_experts",
]

ENV_SLOTS = "EXO_DSV41_STREAM_SLOTS"
ENV_SHARE = "EXO_DSV41_STREAM_PROTECTED_SHARE"
ENV_NOCACHE = "EXO_DSV41_STREAM_NOCACHE"
ENV_WORKERS = "EXO_DSV41_STREAM_READ_WORKERS"
ENV_PREFILL = "EXO_DSV41_STREAM_PREFILL"


@dataclass(frozen=True)
class StreamSettings:
    slots: int = 0  # per layer; 0 = streaming off
    protected_share: float = 0.7
    nocache: bool = True
    read_workers: int = 4
    prefill_scratch: bool = True


def stream_settings(env: Mapping[str, str] | None = None) -> StreamSettings:
    """The streaming settings from the environment; ``slots == 0`` means streaming is off."""
    env = os.environ if env is None else env
    raw = env.get(ENV_SLOTS, "").strip()
    if not raw or raw == "0":
        return StreamSettings()
    try:
        slots = int(raw)
    except ValueError as e:
        raise ValueError(f"{ENV_SLOTS}={raw!r} is not an integer") from e
    if slots < ExpertCache.MIN_CAPACITY:
        raise ValueError(
            f"{ENV_SLOTS}={slots}: the pool needs at least {ExpertCache.MIN_CAPACITY} slots (one decode pass touches up to 24 distinct experts per layer, a verify more)"
        )
    try:
        share = float(env.get(ENV_SHARE, "0.7"))
    except ValueError as e:
        raise ValueError(f"{ENV_SHARE}={env.get(ENV_SHARE)!r} is not a number") from e
    if not 0.0 <= share <= ExpertCache.MAX_PROTECTED_SHARE:
        raise ValueError(
            f"{ENV_SHARE}={share}: must be within [0, {ExpertCache.MAX_PROTECTED_SHARE}]"
        )
    try:
        workers = int(env.get(ENV_WORKERS, "4"))
    except ValueError as e:
        raise ValueError(
            f"{ENV_WORKERS}={env.get(ENV_WORKERS)!r} is not an integer"
        ) from e
    if not 1 <= workers <= 64:
        raise ValueError(f"{ENV_WORKERS}={workers}: must be within [1, 64]")
    return StreamSettings(
        slots=slots,
        protected_share=share,
        nocache=env.get(ENV_NOCACHE, "1").strip() != "0",
        read_workers=workers,
        prefill_scratch=env.get(ENV_PREFILL, "1").strip() != "0",
    )


def make_experts_factory(
    model_dir: str, cfg: StreamSettings
) -> Callable[[Any, int, int, int], Any]:
    """``(ck, layer_id, rank, world) -> PooledExperts`` for ``exl3_build.EXPERTS_FACTORY``.

    Every layer shares one ``ExpertSource`` per (rank, world) and one ``ScratchProvider`` (the prefill scratch stacks, one per bit width).
    """
    sources: dict[tuple[int, int], Any] = {}
    shared: dict[str, Any] = {}

    def factory(ck: Any, layer_id: int, rank: int, world: int) -> Any:
        from .expert_pool import PooledExperts, ScratchProvider
        from .expert_source import ExpertSource

        src = sources.get((rank, world))
        if src is None:
            src = sources[(rank, world)] = ExpertSource(
                model_dir, rank=rank, world=world, nocache=cfg.nocache
            )
        n = src.n_experts(layer_id)
        if cfg.slots > n:
            raise ValueError(
                f"layer {layer_id} has {n} routed experts, fewer than the {cfg.slots} slots asked for"
            )
        scratch = None
        if cfg.prefill_scratch:
            scratch = shared.get("scratch")
            if scratch is None:
                scratch = shared["scratch"] = ScratchProvider()
        return PooledExperts(
            src,
            layer_id,
            cfg.slots,
            protected_share=cfg.protected_share,
            scratch=scratch,
            read_workers=cfg.read_workers,
        )

    return factory


@contextmanager
def streamed_experts(
    exl3_build: Any, model_dir: str, env: Mapping[str, str] | None = None
) -> Iterator[int]:
    """While the body runs, ``exl3_build`` builds routed experts as pools (when ``EXO_DSV41_STREAM_SLOTS`` asks for it); yields the slots per layer, 0 when off."""
    cfg = stream_settings(env)
    if not cfg.slots:
        yield 0
        return
    if not hasattr(exl3_build, "EXPERTS_FACTORY"):
        raise RuntimeError(
            f"{ENV_SLOTS} is set but this mlx-lm has no exl3_build.EXPERTS_FACTORY hook "
            "(needs the adurham/mlx-lm branch stream/experts-factory-20261217)"
        )
    previous = exl3_build.EXPERTS_FACTORY
    exl3_build.EXPERTS_FACTORY = make_experts_factory(model_dir, cfg)
    try:
        yield cfg.slots
    finally:
        exl3_build.EXPERTS_FACTORY = previous


def _pools(model: Any) -> list[Any]:
    out = []
    for blk in getattr(model, "layers", None) or []:
        sg = getattr(getattr(getattr(blk, "ffn", None), "experts", None), "_sg", None)
        if sg is not None and hasattr(sg, "cache") and hasattr(sg, "stats"):
            out.append(sg)
    return out


def collect_stream_stats(model: Any) -> dict[str, Any]:
    """Totals over every pooled layer of ``model`` ({} when the model is all-resident)."""
    pools = _pools(model)
    if not pools:
        return {}
    hits = sum(p.cache.hits for p in pools)
    misses = sum(p.cache.misses for p in pools)
    return {
        "layers": len(pools),
        "slots_per_layer": pools[0].slots,
        "calls": sum(p.stats.calls for p in pools),
        "hits": hits,
        "misses": misses,
        "miss_rate": misses / max(1, hits + misses),
        "first_touch": sum(p.cache.first_touch for p in pools),
        "evictions": sum(p.cache.evictions for p in pools),
        "read_s": sum(p.stats.read_s for p in pools),
        "write_s": sum(p.stats.write_s for p in pools),
        "sync_s": sum(p.stats.sync_s for p in pools),
        "bytes_read": sum(p.stats.bytes_read for p in pools),
        "prefill_calls": sum(p.stats.prefill_calls for p in pools),
        "prefill_experts": sum(p.stats.prefill_experts for p in pools),
        "prefill_copied": sum(p.stats.prefill_copied for p in pools),
        "prefill_read": sum(p.stats.prefill_read for p in pools),
        "prefill_read_s": sum(p.stats.prefill_read_s for p in pools),
        "prefill_write_s": sum(p.stats.prefill_write_s for p in pools),
    }
