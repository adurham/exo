#!/usr/bin/env python3
"""Mutation check of tests_adurham/test_ple_pread.py against the pread path (run on a Studio with the lane's interpreter, tree prepared by hand):
  plewin_mut_ple.py TREE      TREE has tests_adurham/test_ple_pread.py and mlx_vlm/models/qwen4_exp/ple_storage.py
Every deliberate fault must make the suite exit non-zero; the original is restored byte for byte afterwards."""
import hashlib
import os
import subprocess
import sys

tree = os.path.expanduser(sys.argv[1])
mod = os.path.join(tree, "mlx_vlm", "models", "qwen4_exp", "ple_storage.py")
test = os.path.join(tree, "tests_adurham", "test_ple_pread.py")
MUT = [
    ("row offset off by one", '(plan["offsets"][shard, tensor_index] + local * row_bytes).tolist(),', '(plan["offsets"][shard, tensor_index] + local * row_bytes + 1).tolist(),'),
    ("tensor offsets shifted by two bytes", "shard_offsets.append(offset)", "shard_offsets.append(offset + 2)"),
    ("short reads accepted (the read still happens)", "[buffer[index]], offsets[index]) != row_bytes:", "[buffer[index]], offsets[index]) < 0:"),
    ("environment beats the manifest key", 'manifest.get("read_threads", os.environ.get("PLE_READ_THREADS", 0))', 'os.environ.get("PLE_READ_THREADS", manifest.get("read_threads", 0))'),
    ("switch on by default", 'manifest.get("read_threads", os.environ.get("PLE_READ_THREADS", 0))', 'manifest.get("read_threads", os.environ.get("PLE_READ_THREADS", 8))'),
    ("bytes_read not counted", "self._bytes += sum(out.nbytes for out in outputs)", "pass"),
    ("a descriptor per tensor instead of per file", "if path not in opened:", "if True:"),
]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run():
    p = subprocess.run([sys.executable, test], capture_output=True, text=True, timeout=600, cwd=tree)
    return p.returncode, [ln for ln in p.stdout.splitlines() if ln.startswith(("PASS", "FAIL", "ALL", "1 FAIL", "2 FAIL", "3 FAIL"))]


original = open(mod).read()
digest = sha(mod)
survivors = []
try:
    rc, lines = run()
    print(f"baseline rc={rc} {lines[-1] if lines else ''}", flush=True)
    assert rc == 0
    for name, old, new in MUT:
        assert original.count(old) == 1, f"anchor not found exactly once for: {name}"
        open(mod, "w").write(original.replace(old, new))
        rc, lines = run()
        failed = [ln.split(":")[0].replace("FAIL ", "") for ln in lines if ln.startswith("FAIL")]
        print(f"{'CAUGHT  ' if rc != 0 else 'SURVIVED'} {name}: rc={rc} failing tests: {failed if failed else '(crash)' if rc else '-'}", flush=True)
        if rc == 0:
            survivors.append(name)
finally:
    open(mod, "w").write(original)
assert sha(mod) == digest, "original not restored"
print(f"restored sha256 {digest[:12]} identical; survivors: {survivors or 'none'}")
sys.exit(1 if survivors else 0)
