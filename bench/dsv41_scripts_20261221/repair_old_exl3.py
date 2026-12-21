#!/usr/bin/env python3
"""repair_old_exl3: block-level repair of the vault copy of the old EXL3 lane from Studio 1, which holds the originals (sha256-equal to Hugging Face).

Why: the read-back verification found shards whose vault copy differs from Hugging Face (one had 2 wrong bytes in 5 GB; the bad bytes are stored on the
disk, two different read paths return the same wrong hash). For every shard that verify_archive_fast.py reported FAIL: hash 64 MiB blocks on both sides,
fetch each differing block from Studio 1, record exactly which bytes differ, rewrite the block with O_DIRECT and read it back.
It never declares anything verified: verify_old_lane_fast.sh afterwards is the gate.

usage: repair_old_exl3.py LOG        LOG = a verify log whose FAIL lines name the shards to repair
"""
import hashlib
import mmap
import os
import shlex
import subprocess
import sys
import time

VAULT = "/mnt/vault/dsv41-old-lane/dealignai--DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw"
S1 = "macstudio-m4-1"
S1DIR = "/Users/adam.durham/.exo/models/dealignai--DeepSeek-V4.1-Flash-UNCENSORED-EXL3-2.9bpw"
MB = 1 << 20
BLK = 64 * MB
SSH = ["ssh", "-o", "BatchMode=yes", "-c", "aes128-gcm@openssh.com", S1]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def vault_blocks(path):
    """sha256 (first 16 hex) of every 64 MiB block, read with O_DIRECT"""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        size = os.fstat(fd).st_size
        buf = mmap.mmap(-1, 4 * MB)
        out, off = [], 0
        while off < size:
            h, got = hashlib.sha256(), 0
            while got < BLK and off + got < size:
                n = os.preadv(fd, [buf], off + got)
                if n <= 0:
                    break
                take = min(n, BLK - got)
                h.update(memoryview(buf)[:take])
                got += take
            out.append(h.hexdigest()[:16])
            off += got
        return out
    finally:
        os.close(fd)


def s1_blocks(name):
    r = subprocess.run(SSH + ["python3 /tmp/blockhash.py %s 64" % shlex.quote(S1DIR + "/" + name)], capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise SystemExit("Studio 1 block hashing failed for %s: %s" % (name, r.stderr[:200]))
    return [ln.split()[1] for ln in r.stdout.splitlines() if ln.strip()]


def s1_block(name, idx):
    r = subprocess.run(SSH + ["dd if=%s bs=1048576 skip=%d count=64 2>/dev/null" % (shlex.quote(S1DIR + "/" + name), idx * 64)], capture_output=True, timeout=900)
    return r.stdout


def vault_read(path, off, n):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        buf = mmap.mmap(-1, 4 * MB)
        out = bytearray()
        while len(out) < n:
            got = os.preadv(fd, [buf], off + len(out))
            if got <= 0:
                break
            out += buf[:min(got, n - len(out))]
        return bytes(out)
    finally:
        os.close(fd)


def vault_write(path, off, data):
    """O_DIRECT for the 4096-aligned part, a normal fsynced write for a short tail"""
    al = len(data) - len(data) % 4096
    fd = os.open(path, os.O_WRONLY | os.O_DIRECT)
    try:
        buf = mmap.mmap(-1, 8 * MB)
        pos = 0
        while pos < al:
            n = min(len(buf), al - pos)
            buf[:n] = data[pos:pos + n]
            w = os.pwritev(fd, [memoryview(buf)[:n]], off + pos)
            if w != n:
                raise IOError("short O_DIRECT write: %d of %d" % (w, n))
            pos += n
        os.fsync(fd)
    finally:
        os.close(fd)
    if al < len(data):
        fd = os.open(path, os.O_WRONLY)
        try:
            os.pwrite(fd, data[al:], off + al)
            os.fsync(fd)
        finally:
            os.close(fd)


def diff_summary(good, cur):
    """(count of differing bytes, first few (offset, correct byte, vault byte))"""
    n, first = 0, []
    for base in range(0, min(len(good), len(cur)), MB):
        x, y = good[base:base + MB], cur[base:base + MB]
        if x != y:
            for i, (p, q) in enumerate(zip(x, y)):
                if p != q:
                    n += 1
                    if len(first) < 6:
                        first.append((base + i, p, q))
    return n + abs(len(good) - len(cur)), first


def main():
    lines = open(sys.argv[1]).read().splitlines()
    shards = sorted({l.split()[2] for l in lines if l.startswith("FAIL") and len(l.split()) > 2 and l.split()[2].endswith(".safetensors")})
    if not shards:
        log("no FAIL shards in", sys.argv[1])
        return 0
    subprocess.run(["scp", "-q", os.path.expanduser("~/.hermes/scripts/dsv41/blockhash.py"), "%s:/tmp/blockhash.py" % S1], check=True)
    log("repairing %d shards: %s" % (len(shards), ", ".join(s[6:11] for s in shards)))
    fixed = wrong_total = problems = 0
    for name in shards:
        p = VAULT + "/" + name
        t0 = time.time()
        a = s1_blocks(name)
        b = vault_blocks(p)
        if len(a) != len(b):
            log("%s: block counts differ (%d on Studio 1, %d in the vault): size mismatch, cannot block-repair" % (name, len(a), len(b)))
            problems += 1
            continue
        bad = [i for i in range(len(a)) if a[i] != b[i]]
        log("%s: %d of %d blocks differ %s (hashing took %.0f s)" % (name, len(bad), len(a), bad[:12], time.time() - t0))
        for idx in bad:
            ok = False
            for attempt in range(1, 4):
                good = s1_block(name, idx)
                if hashlib.sha256(good).hexdigest()[:16] != a[idx]:
                    log("   block %d: the copy fetched from Studio 1 does not match its own hash (transfer problem), retry %d" % (idx, attempt))
                    continue
                cur = vault_read(p, idx * BLK, len(good))
                n, first = diff_summary(good, cur)
                log("   block %d: %d wrong bytes in the vault copy; first: %s" % (idx, n, ", ".join("@%d vault %02x correct %02x" % (o, q, x) for o, x, q in first)))
                vault_write(p, idx * BLK, good)
                after = vault_read(p, idx * BLK, len(good))
                if hashlib.sha256(after).hexdigest()[:16] == a[idx]:
                    ok = True
                    fixed += 1
                    wrong_total += n
                    break
                log("   block %d: read-back after the rewrite is still wrong (attempt %d)" % (idx, attempt))
            if not ok:
                problems += 1
                log("   block %d: NOT repaired" % idx)
    log("done: %d blocks rewritten (%d wrong bytes in total), %d problems" % (fixed, wrong_total, problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
