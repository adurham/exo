"""Tests for exo.worker.engines.mlx.dsv41.expert_cache (slot allocator + segmented-LRU policy + elastic resize).

The policy is checked against independent LIST-based references written from the definition (not the OrderedDict implementation), the slot bookkeeping
against a model of the pool's bytes (``pool[slot]`` = the key staged there), so "the slot the cache names holds the expert it claims" is tested directly,
through random traffic and random resizes.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from exo.worker.engines.mlx.dsv41.expert_cache import CapacityError, ExpertCache

NL, NE = 3, 50


class RefLRU:
    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.order: list[int] = []  # least recently used first

    def access(self, key: int) -> bool:
        if key in self.order:
            self.order.remove(key)
            self.order.append(key)
            return True
        if len(self.order) >= self.cap:
            self.order.pop(0)
        self.order.append(key)
        return False


class RefSLRU:
    def __init__(self, cap: int, share: float) -> None:
        self.cap = cap
        self.pcap = int(share * cap)
        self.prob: list[int] = []
        self.prot: list[int] = []

    def access(self, key: int) -> bool:
        if key in self.prot:
            self.prot.remove(key)
            self.prot.append(key)
            return True
        if key in self.prob:
            self.prob.remove(key)
            self.prot.append(key)
            if len(self.prot) > self.pcap:
                self.prob.append(self.prot.pop(0))
            return True
        self.prob.append(key)
        while len(self.prob) + len(self.prot) > self.cap:
            (self.prob if self.prob else self.prot).pop(0)
        return False


def _traffic(
    rng: random.Random, n_batches: int, max_batch: int = 6
) -> list[tuple[int, list[int]]]:
    """Layer passes of 1..max_batch distinct experts in ascending order; a small hot set per layer makes reuse (and so promotion) common."""
    out = []
    for _ in range(n_batches):
        layer = rng.randrange(NL)
        hot = [(layer * 7 + j) % NE for j in range(10)]
        ids: set[int] = set()
        for _ in range(rng.randint(1, max_batch)):
            ids.add(rng.choice(hot) if rng.random() < 0.6 else rng.randrange(NE))
        out.append((layer, sorted(ids)))
    return out


def _check_pool(cache: ExpertCache, pool: list[int | None]) -> None:
    """Every resident expert's slot holds exactly that expert."""
    for key in [k for seg in cache.segments() for k in seg]:
        layer, expert = divmod(key, cache.n_experts)
        slot = cache.slot_of(layer, expert)
        assert slot is not None and pool[slot] == key


@pytest.mark.parametrize(
    ("cap", "share"), [(64, 0.9), (64, 0.7), (100, 0.3), (200, 0.7)]
)
def test_segmented_lru_matches_the_list_reference(cap: int, share: float) -> None:
    # equality is exact while a pass cannot fill probation with its own misses: cap - int(share * cap) > the largest batch (6)
    cache = ExpertCache(NL, NE, cap, protected_share=share)
    ref = RefSLRU(cap, share)
    for layer, ids in _traffic(random.Random(cap * 31 + int(share * 10)), 4000):
        res = cache.resolve(layer, ids)
        base = layer * NE
        want = [ref.access(base + e) for e in ids]
        missed = {e for e, _ in res.misses}
        assert [e not in missed for e in ids] == want
        assert cache.segments() == (ref.prob, ref.prot)
        cache.validate()


@pytest.mark.parametrize("cap", [64, 150])
def test_zero_protected_share_is_plain_lru(cap: int) -> None:
    cache = ExpertCache(NL, NE, cap, protected_share=0.0)
    ref = RefLRU(cap)
    for layer, ids in _traffic(random.Random(cap), 4000):
        res = cache.resolve(layer, ids)
        base = layer * NE
        want = [ref.access(base + e) for e in ids]
        missed = {e for e, _ in res.misses}
        assert [e not in missed for e in ids] == want
        assert cache.segments() == (ref.order, [])
    cache.validate()


def test_segmented_lru_keeps_reused_experts_through_a_scan_that_flushes_lru() -> None:
    def run(share: float) -> int:
        cache = ExpertCache(1, 1000, 100, protected_share=share)
        hot = list(range(30))
        for _ in range(2):  # the second touch promotes
            for e in hot:
                cache.resolve(0, [e])
        for e in range(100, 300):  # 200 one-shot experts: twice the capacity
            cache.resolve(0, [e])
        return sum(len(cache.resolve(0, [e]).misses) for e in hot)

    assert run(0.7) == 0
    assert run(0.0) == 30


def test_slots_always_hold_the_expert_they_serve_through_random_traffic_and_resizes() -> (
    None
):
    rng = random.Random(11)
    cache = ExpertCache(NL, NE, 80, max_slots=130)
    pool: list[int | None] = [None] * 130
    for step in range(3000):
        if rng.random() < 0.03:
            target = rng.randint(ExpertCache.MIN_CAPACITY, 130)
            plan = cache.set_capacity(target)
            for _key, src, dst in plan.moves:
                assert src >= target > dst
                pool[dst] = pool[src]
            for key in plan.evicted:
                assert (key // NE, key % NE) not in cache
            for slot in range(target, 130):
                pool[slot] = None  # the engine slices the pool down
            assert cache.capacity == target
        else:
            layer, ids = _traffic(rng, 1)[0]
            res = cache.resolve(layer, ids)
            for expert, slot in res.misses:
                pool[slot] = layer * NE + expert
            for i, e in enumerate(ids):
                assert pool[int(res.slots[i])] == layer * NE + e, (
                    f"step {step}: slot {res.slots[i]} does not hold expert {e}"
                )
        cache.validate()
        _check_pool(cache, pool)


def test_shrink_evicts_probation_first_in_lru_order_and_moves_the_tail_residents_down() -> (
    None
):
    cache = ExpertCache(1, 200, 100, protected_share=0.7)
    pool: list[int | None] = [None] * 100
    for e in range(100):
        for expert, slot in cache.resolve(0, [e]).misses:
            pool[slot] = expert
    for e in range(10):  # promote 0..9
        cache.resolve(0, [e])
    plan = cache.set_capacity(64)
    assert plan.evicted == tuple(
        range(10, 46)
    )  # the 36 least recently used probation experts, oldest first
    assert len(plan.moves) == 36  # residents 64..99 sat in the discarded tail
    for key, src, dst in plan.moves:
        assert src >= 64 > dst and pool[src] == key
        pool[dst] = pool[src]
    cache.validate()
    _check_pool(cache, pool)
    assert len(cache) == 64
    prob, prot = cache.segments()
    assert prot == list(range(10)) and prob == list(
        range(46, 100)
    )  # recency and segments survive the move


def test_grow_adds_free_slots_without_evicting() -> None:
    cache = ExpertCache(1, 400, 64, max_slots=128)
    for e in range(64):
        cache.resolve(0, [e])
    plan = cache.set_capacity(128)
    assert plan.evicted == () and plan.moves == ()
    res = [cache.resolve(0, [e]) for e in range(100, 164)]
    assert all(r.evicted == [] for r in res)  # 64 new experts fit in the 64 new slots
    assert sorted(int(r.slots[0]) for r in res) == list(range(64, 128))
    cache.validate()


def test_an_expert_resolved_earlier_in_a_call_is_never_a_victim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ExpertCache, "MIN_CAPACITY", 4)
    cache = ExpertCache(1, 50, 4, protected_share=0.5)
    pool: list[int | None] = [None] * 4
    for batch in ([1, 2, 3, 4], [5], [2, 5, 6, 7]):
        res = cache.resolve(0, batch)
        for expert, slot in res.misses:
            pool[slot] = expert
        assert (
            [pool[int(s)] for s in res.slots] == batch
        )  # every slot holds its expert although the batch fills the whole cache
        assert len(set(res.slots.tolist())) == len(batch)
    with pytest.raises(CapacityError):
        cache.resolve(0, [10, 11, 12, 13, 14])
    assert len(cache) == 4  # refused before anything was admitted
    cache.validate()


def test_the_pin_matters_when_probation_holds_only_this_calls_own_misses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # probation = 1 slot of 4 and it already holds the call's first miss: without the pin the second miss would evict that expert, and both would share one slot
    monkeypatch.setattr(ExpertCache, "MIN_CAPACITY", 4)
    cache = ExpertCache(1, 50, 4, protected_share=0.9)
    pool: list[int | None] = [None] * 4
    for _ in range(
        2
    ):  # twice: the second touch promotes 1, 2, 3 into the protected segment
        for e in (1, 2, 3):
            for expert, slot in cache.resolve(0, [e]).misses:
                pool[slot] = expert
    assert cache.segments() == ([], [1, 2, 3])
    res = cache.resolve(0, [10, 11])
    for expert, slot in res.misses:
        pool[slot] = expert
    assert res.slots[0] != res.slots[1]
    assert [pool[int(s)] for s in res.slots] == [10, 11]
    assert res.evicted == [
        1
    ]  # the protected LRU, because probation's only entry was served in this very call
    cache.validate()


def test_a_later_resident_in_the_same_call_can_lose_its_slot_and_is_then_a_miss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ExpertCache, "MIN_CAPACITY", 4)
    cache = ExpertCache(1, 50, 4, protected_share=0.0)
    cache.resolve(0, [1])
    cache.resolve(0, [2])
    cache.resolve(0, [3])
    cache.resolve(0, [4])  # LRU order 1,2,3,4
    res = cache.resolve(
        0, [5, 1]
    )  # 5 evicts the coldest resident, which is 1: the simulator's rule
    assert [e for e, _ in res.misses] == [5, 1]
    assert (
        res.evicted == [1, 2]
    )  # keys of layer 0, experts 1 and 2: the second one makes room for expert 1's own re-admission
    assert res.slots[0] != res.slots[1]
    cache.validate()


def test_duplicates_and_array_input() -> None:
    cache = ExpertCache(NL, NE, 64)
    res = cache.resolve(1, np.array([3, 3, 9], dtype=np.uint32))
    assert res.slots.dtype == np.int32 and res.slots.shape == (3,)
    assert res.slots[0] == res.slots[1] != res.slots[2]
    assert [e for e, _ in res.misses] == [3, 9]
    assert (cache.hits, cache.misses) == (1, 2)


def test_stats_first_touch_by_layer_and_evictions() -> None:
    cache = ExpertCache(2, 100, 64)
    cache.resolve(0, [1, 2, 3])
    cache.resolve(0, [2, 3, 4])
    cache.resolve(1, [1])
    assert (cache.hits, cache.misses, cache.first_touch, cache.evictions) == (
        2,
        5,
        5,
        0,
    )
    assert cache.misses_by_layer.tolist() == [4, 1]
    for e in range(
        10, 70
    ):  # 60 more distinct experts: 65 residents wanted, capacity 64
        cache.resolve(0, [e])
    assert len(cache) == 64 and cache.evictions == 1
    before = (cache.first_touch, cache.misses)
    cache.resolve(0, [1])  # evicted earlier, so a miss but not a first touch
    assert cache.misses == before[1] + 1 and cache.first_touch == before[0]
    cache.reset_stats()
    assert cache.stats()["hits"] == 0 and cache.stats()["misses"] == 0
    assert cache.stats()["resident"] == 64


def test_input_validation() -> None:
    with pytest.raises(ValueError):
        ExpertCache(NL, NE, 63)  # below MIN_CAPACITY
    with pytest.raises(ValueError):
        ExpertCache(NL, NE, 100, max_slots=80)
    with pytest.raises(ValueError):
        ExpertCache(NL, NE, 100, protected_share=0.95)
    cache = ExpertCache(NL, NE, 100, max_slots=120)
    with pytest.raises(ValueError):
        cache.set_capacity(121)
    with pytest.raises(ValueError):
        cache.set_capacity(63)
    with pytest.raises(IndexError):
        cache.resolve(NL, [0])
    with pytest.raises(IndexError):
        cache.resolve(0, [NE])
    with pytest.raises(IndexError):
        cache.resolve(0, [-1])
    cache.validate()
