"""Slot allocator and replacement policy for the streamed routed experts of the DeepSeek-V4.1 lane (engine step R3a-2).

The streaming lane keeps only a fraction of the 40 x 384 routed experts in RAM, in ONE flat slot pool (``pool[slot]`` holds the tensors of one expert).
Every layer pass the router's indices are pulled to the host, ``resolve`` maps each (layer, expert) to a slot, and the engine stages the misses from NVMe
into the slots named here before that layer's expert matmuls run. This module only decides WHICH expert owns WHICH slot; it holds no MLX and moves no bytes.

Policy. One cache shared by all layers (global recency over ``layer * n_experts + expert``), segmented LRU: a new expert enters a probation segment, a second
touch promotes it to a protected segment (at most ``protected_share`` of the capacity), a full protected segment demotes its least recently used expert back to
probation, and victims come from probation first. ``protected_share=0`` is exactly plain LRU (a promoted key is demoted again at once). This is the policy the
tap study simulated (``m0_tap_cachepolicy.sim_slru`` / ``sim_lru``, 13 recorded conversations): segmented LRU beat LRU by 0.3-0.6 tok/s on agent traffic at
49-59% resident, while pinning popular experts and decayed-frequency eviction gained nothing and Belady's offline optimum (which needs the future) is out of
reach. ``test_expert_cache.py`` replays random traces against independent list-based references and ``m0_cache_vs_sim.py`` replays the recorded traces
against the simulators themselves: the miss counts match to the unit.

Elastic. ``set_capacity`` is the hook for the arbiter that holds the expert budget against Qwen4's KV growth (about 1.1 points of residency per GiB). Growing
adds free slots. Shrinking evicts in policy order and then MOVES the residents that sit in the discarded tail into free low slots, so the engine can copy
those experts on-device (no SSD read) and then slice the pool down to ``capacity``.

Contract with the engine.
  * ``resolve(layer, experts)`` takes the distinct experts of ONE layer pass in the order the engine wants them touched (sorted ascending in the study), and
    returns ``slots[i]`` for ``experts[i]`` plus ``misses`` = (expert, slot) pairs to stage BEFORE the matmuls. A slot is never taken from an expert
    resolved earlier in the same call, so every slot in ``slots`` holds the right expert once the misses are staged. A call needs room for all its distinct
    experts at once; otherwise ``CapacityError``. A decode pass touches at most 4 rows x 6 experts = 24, hence ``MIN_CAPACITY``. Prefill does NOT go through
    this cache (layer-major prefill stages into scratch), so the decode cache is never flushed by a prompt.
  * An expert that appears later in the same call may lose its slot to an earlier miss of that call and is then served as a miss: the same rule as the
    simulator, and rare (the victim is the coldest resident).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["CapacityError", "ExpertCache", "Resize", "Resolved"]


class CapacityError(RuntimeError):
    """One layer pass needs more distinct experts than the cache can hold at once."""


@dataclass(frozen=True)
class Resolved:
    """Result of one ``resolve`` call."""

    slots: np.ndarray  # int32, slots[i] serves experts[i]
    misses: list[
        tuple[int, int]
    ]  # (expert, slot): stage these into the pool before the layer's matmuls
    evicted: list[
        int
    ]  # keys (layer * n_experts + expert) that lost their slot during the call


@dataclass(frozen=True)
class Resize:
    """Plan returned by ``set_capacity``; the engine applies it before touching the pool."""

    capacity: int
    evicted: tuple[int, ...]  # keys that left the cache (their slots are free again)
    moves: tuple[
        tuple[int, int, int], ...
    ]  # (key, src_slot, dst_slot): copy pool[src] -> pool[dst] on-device, then slice the pool to `capacity`


class ExpertCache:
    MIN_CAPACITY = 64
    MAX_PROTECTED_SHARE = 0.9

    def __init__(
        self,
        n_layers: int,
        n_experts: int,
        capacity: int,
        *,
        max_slots: int | None = None,
        protected_share: float = 0.7,
    ) -> None:
        if n_layers < 1 or n_experts < 1:
            raise ValueError("n_layers and n_experts must be positive")
        if not 0.0 <= protected_share <= self.MAX_PROTECTED_SHARE:
            raise ValueError(
                f"protected_share must be in [0, {self.MAX_PROTECTED_SHARE}]"
            )
        max_slots = capacity if max_slots is None else max_slots
        if not self.MIN_CAPACITY <= capacity <= max_slots:
            raise ValueError(
                f"capacity must be in [{self.MIN_CAPACITY}, max_slots={max_slots}], got {capacity}"
            )
        self.n_layers = n_layers
        self.n_experts = n_experts
        self.max_slots = max_slots
        self._cap = capacity
        self._share = protected_share
        self._pcap = int(protected_share * capacity)
        self._prob: OrderedDict[int, int] = (
            OrderedDict()
        )  # probation, LRU first: key -> slot
        self._prot: OrderedDict[int, int] = OrderedDict()  # protected, LRU first
        self._free = list(
            range(capacity - 1, -1, -1)
        )  # a stack: pop() hands out the lowest free slot
        self._seen = bytearray(n_layers * n_experts)
        self.hits = 0
        self.misses = 0
        self.first_touch = 0  # misses on an expert this cache had never held
        self.evictions = 0
        self.misses_by_layer = np.zeros(n_layers, np.int64)

    # ------------------------------------------------------------------------------------------------------------------------------ queries
    @property
    def capacity(self) -> int:
        return self._cap

    def __len__(self) -> int:
        return len(self._prob) + len(self._prot)

    def slot_of(self, layer: int, expert: int) -> int | None:
        key = layer * self.n_experts + expert
        slot = self._prot.get(key)
        return slot if slot is not None else self._prob.get(key)

    def __contains__(self, item: tuple[int, int]) -> bool:
        return self.slot_of(*item) is not None

    def segments(self) -> tuple[list[int], list[int]]:
        """(probation, protected) keys, least recently used first."""
        return list(self._prob), list(self._prot)

    def stats(self) -> dict[str, object]:
        return {
            "capacity": self._cap,
            "resident": len(self),
            "hits": self.hits,
            "misses": self.misses,
            "first_touch": self.first_touch,
            "evictions": self.evictions,
            "misses_by_layer": self.misses_by_layer.tolist(),
        }

    def reset_stats(self) -> None:
        self.hits = self.misses = self.first_touch = self.evictions = 0
        self.misses_by_layer[:] = 0

    # --------------------------------------------------------------------------------------------------------------------------- the hot path
    def resolve(self, layer: int, experts: Sequence[int] | np.ndarray) -> Resolved:
        if not 0 <= layer < self.n_layers:
            raise IndexError(f"layer {layer} out of range [0, {self.n_layers})")
        ids = experts.tolist() if isinstance(experts, np.ndarray) else list(experts)
        if ids and (
            min(ids) < 0 or max(ids) >= self.n_experts
        ):  # refuse before admitting anything: a bad call leaves the cache untouched
            raise IndexError(
                f"expert ids must be in [0, {self.n_experts}), got {min(ids)}..{max(ids)}"
            )
        distinct = len(set(ids))
        if distinct > self._cap:
            raise CapacityError(
                f"a layer pass needs {distinct} distinct experts at once but the cache holds {self._cap}"
            )
        base = layer * self.n_experts
        prob, prot = self._prob, self._prot
        touched: set[int] = set()
        slots = np.empty(len(ids), np.int32)
        misses: list[tuple[int, int]] = []
        evicted: list[int] = []
        hits = 0
        for i, e in enumerate(ids):
            key = base + e
            slot = prot.get(key)
            if slot is not None:
                prot.move_to_end(key)
                hits += 1
            else:
                slot = prob.pop(key, None)
                if slot is not None:  # second touch: promote
                    prot[key] = slot
                    if len(prot) > self._pcap:
                        old, old_slot = prot.popitem(last=False)
                        prob[old] = old_slot
                    hits += 1
                else:
                    slot = self._claim(touched, evicted)
                    prob[key] = slot
                    misses.append((e, slot))
                    if not self._seen[key]:
                        self._seen[key] = 1
                        self.first_touch += 1
            touched.add(key)
            slots[i] = slot
        self.hits += hits
        self.misses += len(misses)
        self.misses_by_layer[layer] += len(misses)
        return Resolved(slots, misses, evicted)

    def _claim(self, touched: set[int], evicted: list[int]) -> int:
        """A free slot, else the slot of the policy's victim (never an expert already resolved in this call)."""
        if self._free:
            return self._free.pop()
        for segment in (self._prob, self._prot):
            for key in segment:
                if key not in touched:
                    break
            else:
                continue
            evicted.append(key)
            self.evictions += 1
            return segment.pop(key)
        raise CapacityError(
            f"all {self._cap} resident experts belong to the current layer pass"
        )

    # ------------------------------------------------------------------------------------------------------------------------------ elastic
    def set_capacity(self, capacity: int) -> Resize:
        if not self.MIN_CAPACITY <= capacity <= self.max_slots:
            raise ValueError(
                f"capacity must be in [{self.MIN_CAPACITY}, max_slots={self.max_slots}], got {capacity}"
            )
        evicted: list[int] = []
        moves: list[tuple[int, int, int]] = []
        if capacity < self._cap:
            while (
                len(self) > capacity
            ):  # policy order: probation first, then protected, least recently used first
                segment = self._prob if self._prob else self._prot
                key, _ = segment.popitem(last=False)
                evicted.append(key)
                self.evictions += 1
            used = {
                slot
                for segment in (self._prob, self._prot)
                for slot in segment.values()
            }
            spare = [s for s in range(capacity - 1, -1, -1) if s not in used]
            for segment in (self._prob, self._prot):
                for key, slot in [(k, s) for k, s in segment.items() if s >= capacity]:
                    dst = spare.pop()
                    segment[key] = dst  # re-pointing an existing key keeps its recency
                    moves.append((key, slot, dst))
        self._cap = capacity
        self._pcap = int(self._share * capacity)
        while (
            len(self._prot) > self._pcap
        ):  # a smaller capacity shrinks the protected segment too
            old, old_slot = self._prot.popitem(last=False)
            self._prob[old] = old_slot
        used = {
            slot for segment in (self._prob, self._prot) for slot in segment.values()
        }
        self._free = [s for s in range(capacity - 1, -1, -1) if s not in used]
        return Resize(capacity, tuple(evicted), tuple(moves))

    # ------------------------------------------------------------------------------------------------------------------------------- checks
    def validate(self) -> None:
        """Raise AssertionError unless every structural invariant holds (used by the tests and by the engine's debug mode)."""
        keys = list(self._prob) + list(self._prot)
        assert len(set(keys)) == len(keys), "a key is in both segments"
        assert len(keys) <= self._cap, "more residents than capacity"
        assert len(self._prot) <= self._pcap, "protected segment over its share"
        slots = list(self._prob.values()) + list(self._prot.values())
        assert len(set(slots)) == len(slots), "two experts share a slot"
        assert all(0 <= s < self._cap for s in slots), (
            "a resident sits outside the pool"
        )
        free = set(self._free)
        assert len(free) == len(self._free), "duplicate free slot"
        assert free.isdisjoint(slots), "a free slot is also owned"
        assert len(free) + len(slots) == self._cap, "slots leaked"
        assert all(0 <= k < self.n_layers * self.n_experts for k in keys), (
            "key out of range"
        )
