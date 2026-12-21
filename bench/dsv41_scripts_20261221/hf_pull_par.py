#!/usr/bin/env python3
"""hf_pull_par: finish big Hugging Face files with many parallel range connections (stdlib only), resuming hf_pull.py's partial files.

One HF connection from here gives 12-18 MB/s; the line does ~117 MB/s. This keeps hf_pull.py's conventions so the rest of the tooling is unchanged:
DEST/manifest.json (pinned rev + per-file size and LFS sha256), DEST/<file>.part while downloading, DEST/<file> + DEST/<file>.ok once the sha256 matched.

  hf_pull_par.py DEST FILE [FILE ...] [--jobs 8] [--chunk-mib 256]

Resume: hf_pull.py appended 256 MiB chunks sequentially, so a .part of length L holds L // 256 MiB complete chunks; chunk markers in DEST/.parchunks/
record what this tool finished. The .part is pre-sized to the full length; the sha256 check at the end is the only integrity gate.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import threading
import time
import urllib.parse
import urllib.request

MB = 1 << 20
UA = {"User-Agent": "hermes-dsv41-pull-par/1"}


def log(dest, msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    print(line, flush=True)
    try:
        with open(os.path.join(dest, "pull.log"), "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(16 * MB), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dest")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--chunk-mib", type=int, default=256)
    ap.add_argument("--no-finalize", action="store_true",
                    help="fetch the missing chunks and stop: no sha256, no rename. For a .part whose other chunks are being copied in from elsewhere "
                         "(pre-create .parchunks/<name>.started and <name>.<i>.done for those chunks; finalize with a second run without this flag)")
    a = ap.parse_args()
    dest, chunk = a.dest, a.chunk_mib * MB
    man = json.load(open(os.path.join(dest, "manifest.json")))
    meta = {f["name"]: f for f in man["files"]}
    mdir = os.path.join(dest, ".parchunks")
    os.makedirs(mdir, exist_ok=True)
    plan, fds, total, done_bytes = [], {}, 0, 0
    for name in a.files:
        f = meta[name]
        size = f["size"]
        final, part = os.path.join(dest, name), os.path.join(dest, name + ".part")
        if os.path.exists(final + ".ok"):
            log(dest, f"{name}: already complete")
            continue
        have = os.path.getsize(part) if os.path.exists(part) else 0
        fd = os.open(part, os.O_RDWR | os.O_CREAT)
        if os.fstat(fd).st_size < size:
            os.ftruncate(fd, size)
        fds[name] = fd
        n = -(-size // chunk)
        # the length-based resume only applies to a .part that hf_pull.py appended to; once this tool has pre-sized it, only the markers count
        started = os.path.join(mdir, f"{name}.started")
        pre = 0 if os.path.exists(started) else min(have // chunk, n)
        open(started, "w").close()
        for i in range(n):
            off, ln = i * chunk, min(chunk, size - i * chunk)
            if i < pre or os.path.exists(os.path.join(mdir, f"{name}.{i}.done")):
                done_bytes += ln
            else:
                plan.append((name, i, off, ln))
        total += size
    log(dest, f"par start: {len(a.files)} files, {total / 1e9:.1f} GB, {done_bytes / 1e9:.1f} GB already there, {len(plan)} chunks, {a.jobs} connections")
    lock = threading.Lock()
    st = {"bytes": 0, "chunks": 0}
    t0 = time.time()
    left_per_file = {n: 0 for n in fds}
    for name, *_ in plan:
        left_per_file[name] += 1

    def fetch(item):
        name, i, off, ln = item
        url = f"https://huggingface.co/{man['repo']}/resolve/{man['rev']}/{urllib.parse.quote(name)}"
        got = 0
        for attempt in range(1, 9):
            try:
                req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={off + got}-{off + ln - 1}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status not in (200, 206) or (r.status == 200 and off + got > 0):
                        raise IOError(f"unexpected HTTP {r.status}")
                    while got < ln:
                        blk = r.read(MB)
                        if not blk:
                            break
                        os.pwrite(fds[name], blk[: ln - got], off + got)
                        got += len(blk)
                if got >= ln:
                    open(os.path.join(mdir, f"{name}.{i}.done"), "w").close()
                    with lock:
                        st["bytes"] += ln
                        st["chunks"] += 1
                    return True
            except Exception as e:  # noqa: BLE001 - keep retrying network errors, resuming inside the chunk
                time.sleep(min(30, 3 * attempt))
        log(dest, f"{name} chunk {i} FAILED after retries")
        return False

    stop = threading.Event()

    def reporter():
        while not stop.wait(30):
            with lock:
                b, c = st["bytes"], st["chunks"]
            el = max(time.time() - t0, 1)
            remain = sum(p[3] for p in plan) - b
            log(dest, f"par: {c}/{len(plan)} chunks, {b / 1e9:.1f} GB, {b / el / 1e6:.0f} MB/s avg, ~{remain / max(b / el, 1) / 60:.0f} min left")

    threading.Thread(target=reporter, daemon=True).start()
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        ok = list(ex.map(fetch, plan))
    stop.set()
    rc = 0
    for name in fds:
        os.close(fds[name])
    if not all(ok):
        log(dest, "some chunks failed: not verifying; rerun to continue")
        return 1
    if a.no_finalize:
        log(dest, "--no-finalize: all requested chunks fetched; not verifying (run again without the flag once the other chunks are in place)")
        return 0
    for name in fds:
        final, part = os.path.join(dest, name), os.path.join(dest, name + ".part")
        want = meta[name].get("sha256")
        t1 = time.time()
        got = sha256_file(part) if want else None
        if want and got != want:
            log(dest, f"{name} SHA256 MISMATCH after the parallel pass: keeping the .part, rerun to refetch chunks (delete .parchunks/{name}.* to force)")
            rc = 1
            continue
        os.replace(part, final)
        open(final + ".ok", "w").close()
        log(dest, f"DONE {name} (sha256 ok in {time.time() - t1:.0f} s)")
    if not all(ok):
        rc = 1
    log(dest, "par finished" + ("" if rc == 0 else " WITH ERRORS"))
    return rc


if __name__ == "__main__":
    sys.exit(main())
