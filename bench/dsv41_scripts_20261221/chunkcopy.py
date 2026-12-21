#!/usr/bin/env python3
"""chunkcopy: parallel, resumable, chunked file copy between this box and a Mac Studio over ssh (or Studio -> Studio).

Why: one TCP stream between these machines tops out near 40 MB/s (measured with ssh dd from /dev/zero), openrsync on the Studios manages 3-4 MB/s per
stream, and the line does ~117 MB/s. Several parallel `dd | ssh dd` streams, one chunk each, reach the line rate.

Each chunk is `dd skip=K count=M | dd seek=K conv=notrunc` into a pre-sized destination file. A marker file per finished chunk makes a rerun resume.
INTEGRITY IS NOT CHECKED HERE: verify the finished files by sha256 (verify_archive.py for the vault, shasum on the Studio for pushes).

  chunkcopy.py --src-dir DIR --dst-dir DIR [--src-ssh "ssh ... user@host"] [--dst-ssh "ssh ... user@host"] --files a,b,c|@listfile
               [--jobs 6] [--chunk-mib 1024] [--marker-dir DIR] [--trust-equal-size] [--trust-prefix] [--tag NAME]
A directory is local unless the matching --*-ssh prefix is given (then it lives on that host).
"""
import argparse
import concurrent.futures as cf
import os
import shlex
import subprocess
import sys
import threading
import time

MB = 1 << 20


def sh(cmd, timeout=None):
    return subprocess.run(["bash", "-o", "pipefail", "-c", cmd], capture_output=True, text=True, timeout=timeout)


class End:
    def __init__(self, directory, ssh):
        self.dir, self.ssh = directory.rstrip("/"), ssh

    def path(self, name):
        return f"{self.dir}/{name}"

    def run(self, cmd, timeout=120):
        full = f"{self.ssh} {shlex.quote(cmd)}" if self.ssh else cmd
        return sh(full, timeout)

    def size(self, name):
        p = shlex.quote(self.path(name))
        r = self.run(f"stat -c %s {p} 2>/dev/null || stat -f %z {p} 2>/dev/null")
        out = r.stdout.strip().split("\n")[-1] if r.stdout.strip() else ""
        return int(out) if out.isdigit() else None

    def presize(self, name, size):
        p = shlex.quote(self.path(name))
        r = self.run(f"mkdir -p {shlex.quote(self.dir)} && truncate -s {size} {p}")
        if r.returncode != 0:
            raise SystemExit(f"cannot pre-size {self.path(name)}: {r.stderr.strip()[:200]}")

    def remove(self, name):
        self.run(f"rm -f {shlex.quote(self.path(name))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--dst-dir", required=True)
    ap.add_argument("--src-ssh", default="")
    ap.add_argument("--dst-ssh", default="")
    ap.add_argument("--files", required=True, help="comma list, or @file with one name per line")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--chunk-mib", type=int, default=1024)
    ap.add_argument("--marker-dir", default="")
    ap.add_argument("--trust-equal-size", action="store_true", help="ignored (kept so old command lines work): local destinations are judged by holes, remote ones by markers")
    ap.add_argument("--trust-prefix", action="store_true", help="ignored, see --trust-equal-size")
    ap.add_argument("--direct", action="store_true", help="local destination: write with O_DIRECT 8 MiB blocks (bypass the page cache); chunk size must be a multiple of 8 MiB")
    ap.add_argument("--tag", default="chunkcopy")
    a = ap.parse_args()
    names = [l.strip() for l in open(a.files[1:])] if a.files.startswith("@") else [x for x in a.files.split(",") if x]
    names = [n for n in names if n]
    src, dst = End(a.src_dir, a.src_ssh), End(a.dst_dir, a.dst_ssh)
    chunk = a.chunk_mib * MB
    mdir = a.marker_dir or os.path.expanduser(f"~/.hermes/state/chunkcopy/{a.tag}")
    os.makedirs(mdir, exist_ok=True)

    def local_written_chunks(path, S, nchunks):
        """Chunks of a LOCAL destination that hold data everywhere (no hole inside). Pre-sizing with truncate leaves holes, so unwritten and
        half-written chunks show up as holes; fully written ones (this tool's, or an earlier rsync's) do not. Needs a filesystem with SEEK_HOLE (ext4)."""
        done = set()
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            return done
        try:
            for i in range(nchunks):
                off, end = i * chunk, min(S, (i + 1) * chunk)
                try:
                    hole = os.lseek(fd, off, os.SEEK_HOLE)
                except OSError:          # offset at or beyond the end of the data
                    continue
                if hole >= end:
                    done.add(i)
        finally:
            os.close(fd)
        return done

    plan = []   # (name, size, index, offset, length)
    total_bytes = pre_done = 0
    for n in names:
        S = src.size(n)
        if S is None:
            raise SystemExit(f"source file missing: {src.path(n)}")
        L = dst.size(n)
        nchunks = max(1, -(-S // chunk))
        if L is not None and L > S:
            dst.remove(n)
            L = None
        done = set()
        if L is not None and not dst.ssh:
            done = local_written_chunks(dst.path(n), S, nchunks)          # local destination: the file itself says what is written
        elif L is not None and L == S:
            done = {i for i in range(nchunks) if os.path.exists(os.path.join(mdir, f"{n}.{i}.done"))}   # remote destination: markers only
        for i in range(nchunks):
            off, ln = i * chunk, min(chunk, S - i * chunk)
            if i in done:
                pre_done += ln
            else:
                plan.append((n, S, i, off, ln))
        total_bytes += S
        if L != S:
            dst.presize(n, S)     # extends the file (sparse); the chunks above say which ranges are real
    print(f"[{a.tag}] {len(names)} files, {total_bytes / 1e9:.1f} GB total, {pre_done / 1e9:.1f} GB already done, {len(plan)} chunks to copy with {a.jobs} streams", flush=True)
    if not plan:
        return 0

    lock = threading.Lock()
    state = {"bytes": 0, "chunks": 0, "fail": 0}
    t0 = time.time()

    def one(item):
        n, S, i, off, ln = item
        skip, cnt = off // MB, -(-ln // MB)
        rd = f"dd if={shlex.quote(src.path(n))} bs={MB} skip={skip} count={cnt} 2>/dev/null"
        if a.direct and not dst.ssh:
            # 8 MiB O_DIRECT writes straight to the disk: the vault is one ext4 HDD where buffered writes from many big sparse files stall in the
            # journal (writers in D state, I/O pressure 60%+, 30-40 MB/s) while direct writes run at disk speed. fullblock: a pipe read is short.
            wr = f"dd of={shlex.quote(dst.path(n))} bs=8M iflag=fullblock oflag=direct seek={off // (8 * MB)} conv=notrunc 2>/dev/null"
        else:
            wr = f"dd of={shlex.quote(dst.path(n))} bs={MB} seek={skip} conv=notrunc 2>/dev/null"
        rcmd = f"{src.ssh} {shlex.quote(rd)}" if src.ssh else rd
        wcmd = f"{dst.ssh} {shlex.quote(wr)}" if dst.ssh else wr
        for attempt in range(1, 5):
            r = sh(f"{rcmd} | {wcmd}", timeout=3600)
            if r.returncode == 0:
                open(os.path.join(mdir, f"{n}.{i}.done"), "w").close()
                with lock:
                    state["bytes"] += ln
                    state["chunks"] += 1
                return True
            time.sleep(5 * attempt)
        with lock:
            state["fail"] += 1
        print(f"[{a.tag}] FAILED chunk {n} #{i}: {r.stderr.strip()[:160]}", flush=True)
        return False

    stop = threading.Event()

    def reporter():
        while not stop.wait(30):
            with lock:
                b, c = state["bytes"], state["chunks"]
            el = max(time.time() - t0, 1)
            left = sum(p[4] for p in plan) - b
            print(f"[{a.tag}] {c}/{len(plan)} chunks, {b / 1e9:.1f} GB, {b / el / 1e6:.0f} MB/s avg, ~{left / max(b / el, 1) / 60:.0f} min left", flush=True)

    threading.Thread(target=reporter, daemon=True).start()
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        results = list(ex.map(one, plan))
    stop.set()
    bad = [n for n in names if dst.size(n) != src.size(n)]
    print(f"[{a.tag}] finished in {(time.time() - t0) / 60:.1f} min: {sum(results)}/{len(plan)} chunks ok, {state['fail']} failed, "
          f"{len(bad)} files with the wrong size{': ' + ','.join(bad[:5]) if bad else ''}", flush=True)
    return 0 if not bad and state["fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
