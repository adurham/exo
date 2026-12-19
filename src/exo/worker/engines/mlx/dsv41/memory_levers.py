"""Allocator / residency levers around the prefill -> decode boundary (DeepSeek V4.1 at depth).

Two measured effects at ~491K on the 2x M4 Max Studios (see the skill reference ``dsv41-depth-500k.md``, Round 5):

* ``EXO_DSV41_PRE_ROUND_CLEAR`` (default ON): release MLX's allocator cache BEFORE decode round 1. After a delta prefill the cache holds 3.7-5.4 GB of prefill-sized buffers and
  (active + cache) sits at the allocator's gc limit, so round 1's first cache misses release it buffer by buffer while command buffers are in flight (613-1290 ms). Done up front with the
  GPU idle it costs 5-9 ms.
* ``EXO_DSV41_RESIDENCY_FREEZE`` (default OFF; needs ``MLX_RESIDENCY_SETS=1``, and ``MLX_RESIDENCY_SET_MAX_PCT=100`` for ONE set): pin the model weights in a standing Metal residency set and
  freeze it after warmup. Without it the weights' GPU residency lapses across the 12 s prefill and is re-established during round 1 (~25 ms per layer on one rank, ~300 ms in total); with it the
  first round is ~40 ms over steady. ``ResidencySets::insert`` skips any buffer that would push the wired total past ``capacity_`` (the wired limit), so lowering the limit to the current
  active bytes after load means later allocations are tracked but never added to a set: no per-allocation commit (+5.5 ms per steady round with 20 sets, +3.5 with a frozen 20, 0 with one
  frozen set) and no exposure to Apple's IOGPUMetalResidencySet abort (docs/iogpu-residency-set-abort.md: addAllocation near capacity under dense allocation).
"""

from __future__ import annotations

import os
from typing import Any, Callable

_OFF = ("", "0", "false", "off", "no")
_ON = ("1", "true", "on", "yes")


def pre_round_clear_enabled() -> bool:
    """``EXO_DSV41_PRE_ROUND_CLEAR``: default ON, any of 0/false/off/no (or empty) disables."""
    return os.environ.get("EXO_DSV41_PRE_ROUND_CLEAR", "1").strip().lower() not in _OFF


def freeze_mode() -> str | None:
    """``EXO_DSV41_RESIDENCY_FREEZE``: unset/0 = off; 1 = ``limit`` (lower MLX's wired limit to the active bytes: caps the set but, measured, does NOT stop the add/remove/commit calls: a tracked buffer freed
    after the freeze reopens headroom and later allocations are inserted again); ``shim`` = ask the injected interposer (tools/residency_counter, ``EXO_RESIDENCY_COUNTER=<dylib>``) to stop forwarding
    MLX's later set calls to Apple at all (``rc_freeze``): the weights stay pinned and Apple's set is never touched again."""
    v = os.environ.get("EXO_DSV41_RESIDENCY_FREEZE", "").strip().lower()
    if v == "shim":
        return "shim"
    return "limit" if v in _ON else None


def residency_freeze_requested() -> bool:
    """``EXO_DSV41_RESIDENCY_FREEZE``: default OFF."""
    return freeze_mode() is not None


def residency_freeze_point() -> str:
    """Where the freeze happens: ``load`` (default; right after the weights are evaluated, so ONLY weights are in the set) or ``warmup`` (after the warmup generation, which also pins the ~4 GB of
    warmup-session buffers: when those are freed later the set's headroom reopens and later allocations get inserted again). ``EXO_DSV41_RESIDENCY_FREEZE_AT``."""
    raw = os.environ.get("EXO_DSV41_RESIDENCY_FREEZE_AT", "load").strip().lower()
    return "warmup" if raw == "warmup" else "load"


def residency_sets_enabled() -> bool:
    """MLX's own gate: residency sets exist only when ``MLX_RESIDENCY_SETS=1`` (this fork disables them otherwise)."""
    return os.environ.get("MLX_RESIDENCY_SETS", "") == "1"


def freeze_residency_at(site: str, mx_mod: Any, log: Callable[[str], None] | None = None, weights_bytes: int | None = None) -> tuple[int, int] | None:
    """``freeze_residency`` when ``site`` ("load" or "warmup") is the configured freeze point, else a no-op (each site calls this; only one acts)."""
    if site != residency_freeze_point():
        return None
    return freeze_residency(mx_mod, log, weights_bytes)


def freeze_clear_enabled() -> bool:
    """``EXO_DSV41_RESIDENCY_FREEZE_CLEAR``: default OFF. Before reading the active bytes, run gc, synchronize and ``mx.clear_cache()`` so freed-but-cached buffers (which are still tracked by the
    residency set) do not sit in the set when the limit lands; otherwise the set can start above its new capacity and MLX's shrink walk removes allocations in arbitrary order."""
    return os.environ.get("EXO_DSV41_RESIDENCY_FREEZE_CLEAR", "").strip().lower() in _ON


def freeze_diag_enabled() -> bool:
    """``EXO_DSV41_RESIDENCY_FREEZE_DIAG``: default OFF. Adds the model's parameter bytes to the freeze log (they cover only the ~3 GB of registered parameters, not the trellis weights, so the number
    is of little use) and keeps ``model.parameters()`` out of the load path unless asked: the pin runs that executed it were slower."""
    return os.environ.get("EXO_DSV41_RESIDENCY_FREEZE_DIAG", "").strip().lower() in _ON


def param_bytes(model: Any) -> int | None:
    """Bytes of the model's parameter arrays (diagnostic for the freeze log: active bytes far above this mean non-weight buffers are in the set); ``None`` if it cannot be computed."""
    try:
        from mlx.utils import tree_flatten  # pyright: ignore[reportMissingImports]

        return sum(int(v.nbytes) for _, v in tree_flatten(model.parameters()) if hasattr(v, "nbytes"))
    except Exception:  # noqa: BLE001 - diagnostic only
        return None


def interposer_path() -> str:
    """The residency_counter dylib the process was started with: ``EXO_RESIDENCY_COUNTER`` if the launcher passed it, else the entry of ``DYLD_INSERT_LIBRARIES`` that names it (start_cluster.sh sets only
    the latter for the runners), else ``""``."""
    p = os.environ.get("EXO_RESIDENCY_COUNTER", "").strip()
    if p:
        return p
    for entry in os.environ.get("DYLD_INSERT_LIBRARIES", "").split(":"):
        if "residency_counter" in entry:
            return entry.strip()
    return ""


def _freeze_via_shim(mx_mod: Any, say: Callable[[str], None]) -> tuple[int, int] | None:
    path = interposer_path()
    if not path:
        say("[RESFREEZE] EXO_DSV41_RESIDENCY_FREEZE=shim needs the interposer dylib (EXO_RESIDENCY_COUNTER or DYLD_INSERT_LIBRARIES naming residency_counter, tools/residency_counter): nothing frozen")
        return None
    try:
        import ctypes

        lib = ctypes.CDLL(path)
        lib.rc_live.restype = ctypes.c_long
        if freeze_clear_enabled():
            import gc

            gc.collect()
            mx_mod.synchronize()
            mx_mod.clear_cache()
        active = int(mx_mod.get_active_memory())
        cache = int(mx_mod.get_cache_memory())
        lib.rc_freeze()
        frozen = bool(lib.rc_is_frozen())
        live = int(lib.rc_live())
    except Exception as exc:  # noqa: BLE001 - diagnostic-grade lever, never fatal
        say(f"[RESFREEZE] shim freeze failed: {exc!r}")
        return None
    say(
        f"[RESFREEZE] shim: residency set frozen in the interposer (frozen={frozen}, {live} buffers really in the set, active {active / 1e9:.2f} GB, cache {cache / 1e9:.2f} GB, "
        f"clear={'on' if freeze_clear_enabled() else 'off'}); MLX's wired limit untouched, later set calls are swallowed"
    )
    return (0, 0)


def freeze_residency(mx_mod: Any, log: Callable[[str], None] | None = None, weights_bytes: int | None = None) -> tuple[int, int] | None:
    """Lower MLX's wired limit to the current active bytes (+ ``EXO_DSV41_RESIDENCY_FREEZE_MARGIN_MB``) so the residency sets stop growing.

    Returns ``(previous_limit, new_limit)`` in bytes, or ``None`` when the lever is off, residency sets are not enabled (the call would be a no-op in MLX and the log line would lie), or the
    limit could not be set. Never raises: this is an optimisation, a failure must leave serving exactly as it was.
    """
    say = log or (lambda _msg: None)
    if not residency_freeze_requested():
        return None
    if not residency_sets_enabled():
        say("[RESFREEZE] EXO_DSV41_RESIDENCY_FREEZE is set but MLX_RESIDENCY_SETS != 1: residency sets are disabled in this MLX build, nothing to freeze")
        return None
    if freeze_mode() == "shim":
        return _freeze_via_shim(mx_mod, say)
    try:
        if freeze_clear_enabled():
            import gc

            gc.collect()
            mx_mod.synchronize()
            mx_mod.clear_cache()
        active = int(mx_mod.get_active_memory())
        cache = int(mx_mod.get_cache_memory())
        margin = int(float(os.environ.get("EXO_DSV41_RESIDENCY_FREEZE_MARGIN_MB", "0")) * (1 << 20))
        new_limit = active + max(0, margin)
        prev = int(mx_mod.set_wired_limit(new_limit))
    except Exception as exc:  # noqa: BLE001 - diagnostic-grade lever, never fatal
        say(f"[RESFREEZE] failed: {exc!r}")
        return None
    w = f", weights {weights_bytes / 1e9:.2f} GB (active-weights {(active - weights_bytes) / 1048576:.0f} MiB)" if weights_bytes is not None else ""
    say(
        f"[RESFREEZE] wired limit {prev / 1e9:.2f} -> {new_limit / 1e9:.2f} GB (active {active / 1e9:.2f} GB, cache {cache / 1e9:.2f} GB, margin {max(0, margin) >> 20} MiB, "
        f"clear={'on' if freeze_clear_enabled() else 'off'}{w})"
    )
    return prev, new_limit
