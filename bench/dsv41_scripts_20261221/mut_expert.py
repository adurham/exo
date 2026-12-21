#!/usr/bin/env python3
"""Mutation check for expert_source.py / expert_pool.py and their tests, run ON a Studio inside a checkout that has the mlx-lm sources:
  PYTHONPATH=<checkout>/src:<checkout>/mlx-lm  <exo venv>/bin/python mut_expert.py <checkout>
Two faults were dropped as EQUIVALENT (not bugs): astype(uint16) on int16 words wraps to the same bits as view(uint16), and skipping the explicit mx.eval after the pool
writes changes only when the lazy writes run (the next kernel consumes them), not what they write. Every deliberate fault must make `pytest -m "slow or not slow"` on the two test files fail; each file is restored byte for byte afterwards."""
import hashlib
import os
import subprocess
import sys

root = os.path.expanduser(sys.argv[1])
d = f"{root}/src/exo/worker/engines/mlx/dsv41"
FILES = {"pool": f"{d}/expert_pool.py", "source": f"{d}/expert_source.py", "repack": f"{d}/expert_repack.py", "stream": f"{d}/expert_stream.py"}
TESTS = [f"{d}/tests/test_expert_source.py", f"{d}/tests/test_expert_pool.py", f"{d}/tests/test_expert_stream.py", f"{d}/tests/test_expert_repack.py"]
MUT = [
    ("pool", "gate columns get the up experts bytes", "e.gate.view(np.uint16)", "e.up.view(np.uint16)"),
    ("pool", "up block offset moved by one column", "sw._gu_trellis[:, (n + slot) * hpt : (n + slot + 1) * hpt, :] = mx.array(", "sw._gu_trellis[:, (n + slot) * hpt + 1 : (n + slot + 1) * hpt + 1, :] = mx.array("),
    ("pool", "down written to the neighbouring slot", "sw._dn_trellis[:, slot * dnt : (slot + 1) * dnt, :] = mx.array(", "sw._dn_trellis[:, ((slot + 1) % n) * dnt : ((slot + 1) % n + 1) * dnt, :] = mx.array("),
    ("pool", "gate-up signs never written", "        sw._gu_suh[slot] = mx.array(e.gu_suh)\n", "        pass\n"),
    ("pool", "down svh never written", "        sw._dn_svh[slot] = mx.array(e.dn_svh)\n", "        pass\n"),
    ("pool", "int16 words routed through float16 (changes the bits)", "e.down.view(np.uint16)", "e.down.astype(np.float16).view(np.uint16)"),
    ("pool", "misses are not staged", "            self.stage(res.misses)\n", "            pass\n"),
    ("pool", "only the first miss is staged", "self.stage(res.misses)", "self.stage(res.misses[:1])"),
    ("pool", "slots not mapped back through the inverse", "return res.slots[inv].reshape(idx.shape), res.misses", "return np.resize(res.slots, idx.shape), res.misses"),
    ("pool", "scratch copy reads the up block with the scratch's own slot count", "ow._gu_trellis[:, other._columns(src, hpt, other.n), :]", "ow._gu_trellis[:, other._columns(src, hpt, self.n), :]"),
    ("pool", "scratch copy writes the up block over the gate block", "sw._gu_trellis[:, (self.n + start) * hpt : (self.n + start + k) * hpt, :] = (\n            ow._gu_trellis", "sw._gu_trellis[:, start * hpt : (start + k) * hpt, :] = (\n            ow._gu_trellis"),
    ("pool", "scratch copy forgets the gate-up signs", "        sw._gu_suh[start : start + k] = ow._gu_suh[s]\n", "        pass\n"),
    ("pool", "scratch copy of the down block lands at the wrong start", "sw._dn_trellis[:, start * dnt : (start + k) * dnt, :] = ow._dn_trellis[", "sw._dn_trellis[:, (start + 1) * dnt : (start + k + 1) * dnt, :] = ow._dn_trellis["),
    ("pool", "every expert is read from NVMe, residency ignored", "        pool_slot = [pool.cache.slot_of(0, int(e)) for e in experts]\n", "        pool_slot = [None for e in experts]\n"),
    ("pool", "the copied experts overlap the read ones in the scratch", "slots[copy_j] = len(read_j) + np.arange(len(copy_j))", "slots[copy_j] = np.arange(len(copy_j))"),
    ("pool", "the read experts are written one slot late", "self.write_run(tensors, 0)", "self.write_run(tensors, 1)"),
    ("pool", "the copied experts are written at the start", "self.copy_run(pool, np.array([pool_slot[j] for j in copy_j]), len(read_j))", "self.copy_run(pool, np.array([pool_slot[j] for j in copy_j]), 0)"),
    ("pool", "write_run puts the up block over the gate block", "sw._gu_trellis[:, (self.n + start) * hpt : (self.n + start + k) * hpt, :] = cat(\n            \"up\"\n        )", "sw._gu_trellis[:, start * hpt : (start + k) * hpt, :] = cat(\n            \"up\"\n        )"),
    ("pool", "the scratch kernels get expert ids instead of scratch slots", "scratch_idx = slots[inv.reshape(-1)].reshape(idx.shape)", "scratch_idx = idx"),
    ("pool", "misses are not counted per expert", "            self.stats.miss_by_expert[[e for e, _ in res.misses]] += 1\n", "            pass\n"),
    ("pool", "prefill rounds: pairs of other rounds are not masked out", "            mask = in_group[inv].reshape(idx.shape)\n", "            mask = np.ones(idx.shape, bool)\n"),
    ("pool", "prefill rounds: the held experts are not computed", "        groups = ([np.flatnonzero(held)] if held.any() else []) + [", "        groups = [] + ["),
    ("pool", "prefill rounds: groups larger than the cache", "            missing[i : i + cache.capacity]\n            for i in range(0, len(missing), cache.capacity)", "            missing[i : i + cache.capacity + 1]\n            for i in range(0, len(missing), cache.capacity + 1)"),
    ("pool", "prefill rounds: misses are not staged", "                self.stage(res.misses, prefill=True)\n", "                pass\n"),
    ("pool", "prefill rounds: the chunk is booked as decode traffic", "        cache.hits, cache.misses = pre[0], pre[1]\n", "        pass\n"),
    ("pool", "prefill rounds: reads not counted", "                st.prefill_read += len(res.misses)\n", "                pass\n"),
    ("pool", "prefill rounds: where picks the wrong side", "acc = y if acc is None else mx.where(mx.array(mask)[..., None], y, acc)", "acc = y if acc is None else mx.where(mx.array(mask)[..., None], acc, y)"),
    ("pool", "prefill rounds: big chunks take the decode path", "        if rows > DECODE_ROWS:\n            return (", "        if rows > 10**9:\n            return ("),
    ("pool", "prefill rounds: per-expert prefill misses not counted", "                st.prefill_miss_by_expert[[e for e, _ in res.misses]] += 1\n", "                pass\n"),
    ("pool", "prefill rounds: the busiest experts load first", 'missing = missing[np.argsort(counts[missing], kind="stable")]', 'missing = missing[np.argsort(-counts[missing], kind="stable")]'),
    ("pool", "prefill rounds: held experts not counted", "        st.prefill_copied += int(held.sum())\n", "        pass\n"),
    ("pool", "resident experts are not copied into the scratch", "        if copy_j:\n", "        if False:\n"),
    ("pool", "batched write puts the up block into the gate columns", 'sw._gu_trellis[:, self._columns(slots, g.hpt, self.n), :] = cat("up")', 'sw._gu_trellis[:, self._columns(slots, g.hpt), :] = cat("up")'),
    ("pool", "one scratch for every bit width", "            geom.packed,\n            geom.world,", "            geom.world,"),
    ("source", "every rank gets rank 0 gate/up cut", "t0, t1 = self.rank * g.hpt, (self.rank + 1) * g.hpt", "t0, t1 = 0, g.hpt"),
    ("source", "down cut ignores the rank", "k0, k1 = self.rank * g.kpt, (self.rank + 1) * g.kpt", "k0, k1 = 0, g.kpt"),
    ("source", "gate-up svh cut not rank-sliced", 'gu_svh=np.concatenate([tensors["w1.svh"][r16], tensors["w3.svh"][r16]]),', 'gu_svh=np.concatenate([tensors["w1.svh"][: g.rank_inter], tensors["w3.svh"][: g.rank_inter]]),'),
    ("source", "gate and up signs swapped", 'gu_suh=np.stack([tensors["w1.suh"], tensors["w3.suh"]]),', 'gu_suh=np.stack([tensors["w3.suh"], tensors["w1.suh"]]),'),
    ("source", "short reads accepted", "        if len(buf) < sh.base + hi - a0:", "        if False:"),
    ("source", "unaligned uncached reads", "            a0 -= a0 % _ALIGN\n", "            pass\n"),
    # ---- the per-rank repack (expert_repack.py), its hook in the source and the stream settings
    ("repack", "the record stride is not rounded up to 16 KiB", "-(-off // ALIGN) * ALIGN, off)", "off, off)"),
    ("repack", "a read returns the next record", "        off = expert * lf.stride\n", "        off = (expert + 1) * lf.stride\n"),
    ("repack", "reads of the repack are not counted", "        with self._lock:\n            self.reads += 1\n            self.bytes_read += len(buf)\n        if self._count is not None:", "        if self._count is not None:"),
    ("repack", "the source's counters never hear of a repack read", "            self._count(len(buf))\n", "            pass\n"),
    ("repack", "a repack of another rank is accepted", 'if (m.get("world"), m.get("rank")) != (src.world, src.rank):', "if False:"),
    ("repack", "a repack cut from another checkpoint is accepted", "        if have != want:\n", "        if False:\n"),
    ("repack", "a layer with another geometry is accepted", 'if ent["geometry"] != _geometry_dict(g) or ent[', "if False and ent["),
    ("repack", "a layer with another stride is accepted", 'if ent["stride"] != lay.stride:', "if False:"),
    ("repack", "a cut layer file is accepted", 'if size != ent["n_experts"] * lay.stride:', "if False:"),
    ("repack", "the build does not compare its records with the checkpoint", "compare=verify_after,", "compare=False,"),
    ("repack", "the free-space floor ignores the layer it is about to write", "if free - size < min_free_gib * 2**30:", "if free + size < min_free_gib * 2**30:"),
    ("repack", "a build into another rank's directory does not need --force", "                if not force:\n", "                if False:\n"),
    ("repack", "force leaves the other rank's files in place", '                    (out / ent["file"]).unlink(missing_ok=True)\n', "                    pass\n"),
    ("repack", "a finished layer is rebuilt on every run", "                    and not force\n", "                    and False\n"),
    ("repack", "the finished layer file is never moved into place", "                os.replace(tmp, path)\n", "                pass\n"),
    ("repack", "fields overlap in the record", "        off += nbytes\n    return Layout(", "        off += 0\n    return Layout("),
    ("repack", "the sha256 of a layer is not checked by verify", "            if sha != ent[\"sha256\"]:", "            if False:"),
    ("source", "the repack is never consulted", "        if self.repack is not None:\n            got = self.repack.read(layer, expert)", "        if False:\n            got = self.repack.read(layer, expert)"),
    ("source", "repack reads are not added to the source's counters", "        with self._lock:\n            self.reads += 1\n            self.bytes_read += nbytes\n", "        pass\n"),
    ("stream", "the repack directory is not handed to the source", "                repack_dir=cfg.repack_dir or None,\n", "                repack_dir=None,\n"),
    ("stream", "strict is not handed on", "                repack_strict=cfg.repack_strict,\n", "                repack_strict=False,\n"),
    ("stream", "the strict flag is read inverted", 'not in ("", "0")', 'in ("", "0")'),
    ("stream", "a missing repack directory is accepted", "    if repack and not os.path.isdir(repack):\n", "    if False:\n"),
    ("stream", "the repack summary is not in the stats", '        "repack": repack,\n', ""),
]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run():
    env = dict(os.environ)
    p = subprocess.run([sys.executable, "-m", "pytest", "-m", "slow or not slow", "-x", "-q", "-p", "no:cacheprovider", *TESTS], capture_output=True, text=True, timeout=600, cwd=root, env=env)
    tail = [ln for ln in p.stdout.splitlines() if " passed" in ln or " failed" in ln or " error" in ln]
    return p.returncode, (tail[-1] if tail else p.stdout[-200:])


orig = {k: open(v).read() for k, v in FILES.items()}
digest = {k: sha(v) for k, v in FILES.items()}
survivors = []
try:
    rc, line = run()
    print(f"baseline rc={rc}: {line}", flush=True)
    assert rc == 0, "the baseline must pass"
    for which, name, old, new in MUT:
        assert orig[which].count(old) == 1, f"anchor not found exactly once for: {name}"
        open(FILES[which], "w").write(orig[which].replace(old, new))
        rc, line = run()
        print(f"{'CAUGHT  ' if rc != 0 else 'SURVIVED'} {name}: rc={rc} {line[:110]}", flush=True)
        if rc == 0:
            survivors.append(name)
        open(FILES[which], "w").write(orig[which])
finally:
    for k, v in FILES.items():
        open(v, "w").write(orig[k])
assert all(sha(v) == digest[k] for k, v in FILES.items()), "originals not restored"
print(f"restored byte for byte; survivors: {survivors or 'none'}")
sys.exit(1 if survivors else 0)
