"""Switching the DeepSeek-V4.1 loader to streamed routed experts (engine step R3a-2, part 4).

Off by default: the lane is the stock all-resident one unless ``EXO_DSV41_STREAM_SLOTS`` is set to the number of expert slots to keep PER LAYER (the 59% line of the
tap study is 226 of 384; 64 is the smallest pool ``ExpertCache`` accepts, 384 keeps everything but still loads on first touch). While the model is built, the mlx-lm
fork's ``exl3_build.EXPERTS_FACTORY`` hook (branch ``stream/experts-factory-20261217``) is pointed at a factory that creates one ``PooledExperts`` per MoE layer over
ONE shared ``ExpertSource`` of the checkpoint; the dense weights, the shared expert and the DSpark draft MoE are built as before. Afterwards the hook is put back.

  ``EXO_DSV41_STREAM_SLOTS``            slots per layer (unset/0 = off)
  ``EXO_DSV41_STREAM_PROTECTED_SHARE``  segmented-LRU protected share, default 0.7 (0 = plain LRU)
  ``EXO_DSV41_STREAM_NOCACHE``          1 (default) reads experts with F_NOCACHE, 0 uses the page cache
  ``EXO_DSV41_STREAM_READ_WORKERS``     threads that read experts in parallel for a prefill chunk or a burst of misses (default 4; 1 = sequential)
  ``EXO_DSV41_STREAM_REPACK_DIR``       a per-rank repack made by ``expert_repack`` (one aligned ~6 MiB read per miss instead of the checkpoint's 12.7 MiB range); layers it does not
                                        have, or all of it when it does not match this rank / checkpoint, read the checkpoint as before (warned in the log, shown in the stats)
  ``EXO_DSV41_STREAM_REPACK_STRICT``    1: a repack that does not match is an error instead of a fallback
  ``EXO_DSV41_STREAM_PREFILL``          ``pool`` (default): prefill chunks (more than 8 rows) run THROUGH the pool in rounds, so a prompt leaves the pool holding what it used;
                                        ``scratch``: chunks run on a shared scratch stack and the pool is never touched (2.4 GiB + 1.6 GiB of scratch)

Memory: ``slots * rank_bytes`` per layer (226 slots of 6.36 MiB = 1.40 GiB per layer and rank, 56 GiB for 40 layers at 59%).
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from .expert_cache import ExpertCache

__all__ = [
    "StreamSettings",
    "collect_stream_stats",
    "make_experts_factory",
    "start_stats_reporter",
    "stream_settings",
    "streamed_experts",
]

ENV_SLOTS = "EXO_DSV41_STREAM_SLOTS"
ENV_SHARE = "EXO_DSV41_STREAM_PROTECTED_SHARE"
ENV_NOCACHE = "EXO_DSV41_STREAM_NOCACHE"
ENV_WORKERS = "EXO_DSV41_STREAM_READ_WORKERS"
ENV_PREFILL = "EXO_DSV41_STREAM_PREFILL"
ENV_REPACK = "EXO_DSV41_STREAM_REPACK_DIR"
ENV_REPACK_STRICT = "EXO_DSV41_STREAM_REPACK_STRICT"
ENV_STATS_DIR = (
    "EXO_DSV41_STREAM_STATS_DIR"  # read by load.py: where start_stats_reporter writes
)


@dataclass(frozen=True)
class StreamSettings:
    slots: int = 0  # per layer; 0 = streaming off
    protected_share: float = 0.7
    nocache: bool = True
    read_workers: int = 4
    prefill: str = "pool"
    repack_dir: str = ""  # a per-rank expert repack to read from ("" = none)
    repack_strict: bool = False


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
    prefill = env.get(ENV_PREFILL, "pool").strip() or "pool"
    if prefill not in ("pool", "scratch"):
        raise ValueError(f"{ENV_PREFILL}={prefill!r}: must be 'pool' or 'scratch'")
    repack = os.path.expanduser(env.get(ENV_REPACK, "").strip())
    if repack and not os.path.isdir(repack):
        raise ValueError(f"{ENV_REPACK}={repack!r} is not a directory")
    return StreamSettings(
        slots=slots,
        protected_share=share,
        nocache=env.get(ENV_NOCACHE, "1").strip() != "0",
        read_workers=workers,
        prefill=prefill,
        repack_dir=repack,
        repack_strict=env.get(ENV_REPACK_STRICT, "0").strip() not in ("", "0"),
    )


def make_experts_factory(
    model_dir: str, cfg: StreamSettings, log: Callable[[str], None] | None = None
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
                model_dir,
                rank=rank,
                world=world,
                nocache=cfg.nocache,
                repack_dir=cfg.repack_dir or None,
                repack_strict=cfg.repack_strict,
            )
            rp = src.repack_summary()
            if log is not None and rp is not None:
                if rp["problem"] or rp["refused"]:
                    log(
                        f"[DSV41] expert repack {rp['dir']} NOT fully used (rank {rank} of {world}): {rp['problem'] or ''} "
                        f"{'refused layers ' + str(rp['refused']) if rp['refused'] else ''}; {rp['layers']} layer(s) served from it, the rest read the checkpoint"
                    )
                else:
                    log(
                        f"[DSV41] expert repack {rp['dir']}: {rp['layers']} of {len(src.layers)} layers serve rank {rank} of {world} from one aligned read per expert"
                    )
        n = src.n_experts(layer_id)
        if cfg.slots > n:
            raise ValueError(
                f"layer {layer_id} has {n} routed experts, fewer than the {cfg.slots} slots asked for"
            )
        scratch = None
        if cfg.prefill == "scratch":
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
            prefill=cfg.prefill,
        )

    return factory


@contextmanager
def streamed_experts(
    exl3_build: Any,
    model_dir: str,
    env: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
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
    exl3_build.EXPERTS_FACTORY = make_experts_factory(model_dir, cfg, log)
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
    src = getattr(pools[0], "source", None)
    repack = src.repack_summary() if hasattr(src, "repack_summary") else None
    return {
        "repack": repack,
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
        "prefill_hits": sum(p.stats.prefill_hits for p in pools),
        "prefill_misses": sum(p.stats.prefill_misses for p in pools),
    }


def start_stats_reporter(
    model: Any,
    directory: str,
    rank: int,
    *,
    interval: float = 5.0,
    log: Callable[[str], None] | None = None,
) -> tuple[threading.Thread, threading.Event] | None:
    """Write ``collect_stream_stats(model)`` (plus per-layer hits/misses/evictions) to ``<directory>/stream_stats_rank<rank>.json`` every ``interval`` seconds.

    A daemon thread; the counters are plain integers updated by the forward, so reading them from here needs no lock. A failing write is swallowed: statistics must
    never reach the serving path. ``log`` gets one line per minute while the pools are being used. Returns (thread, stop event), or None for an all-resident model.
    """
    pools = _pools(model)
    if not pools:
        return None
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"stream_stats_rank{rank}.json")
    experts_path = os.path.join(directory, f"stream_experts_rank{rank}.json")
    stop = threading.Event()

    def run() -> None:
        last_calls, last_log, last_experts = -1, 0.0, 0.0
        while not stop.wait(interval):
            try:
                s = collect_stream_stats(model)
                s["time"] = time.time()
                s["per_layer"] = [
                    [p.cache.hits, p.cache.misses, p.cache.evictions] for p in pools
                ]
                tmp = path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump(s, f)
                os.replace(tmp, path)
                if (
                    s["time"] - last_experts >= 30
                ):  # per expert: how often each was asked for and how often it had to be read (selects what is worth repacking, replays policies)
                    last_experts = s["time"]
                    tmp = experts_path + ".tmp"
                    with open(tmp, "w") as f:
                        json.dump(
                            {
                                "time": s["time"],
                                "slots": s["slots_per_layer"],
                                "lookups": [
                                    p.stats.lookup_by_expert.tolist() for p in pools
                                ],
                                "misses": [
                                    p.stats.miss_by_expert.tolist() for p in pools
                                ],
                                "prefill_misses": [
                                    p.stats.prefill_miss_by_expert.tolist()
                                    for p in pools
                                ],
                            },
                            f,
                        )
                    os.replace(tmp, experts_path)
                if (
                    log is not None
                    and s["calls"] != last_calls
                    and s["time"] - last_log >= 60
                ):
                    last_calls, last_log = s["calls"], s["time"]
                    log(
                        f"[DSV41] stream pools: {s['calls']} layer-passes, miss rate {s['miss_rate']:.3f}, "
                        f"{s['bytes_read'] / 2**30:.1f} GiB read, read {s['read_s']:.1f}s write {s['write_s']:.1f}s sync {s['sync_s']:.1f}s, "
                        f"prefill {s['prefill_calls']} chunk-layers ({s['prefill_copied']} held / {s['prefill_read']} read)"
                    )
            except Exception:  # noqa: BLE001 -- never let statistics touch serving
                pass

    t = threading.Thread(target=run, name="dsv41-stream-stats", daemon=True)
    t.start()
    return t, stop
