#!/usr/bin/env python3
"""push2: copy big files at line rate, one raw TCP stream per file, one file at a time.

Why: one ssh stream between these machines carries ~40 MB/s, a raw TCP stream does ~115 MB/s (gigabit LAN) or ~400 MB/s (Thunderbolt), and the vault
(one spinning USB disk) must be read by ONE sequential reader using large O_DIRECT blocks (160+ MB/s that way, 25-40 MB/s with buffered reads).
The receiver is `nc -l PORT` started through ssh (a live ssh session, which macOS requires for LAN/Thunderbolt connections); a file only gets its final
name after the size matches. INTEGRITY IS NOT CHECKED HERE: verify afterwards with dir_sha.py + check_manifest.py on the destination.

  push2.py --src-dir D --dst-dir D --dst-host H --dst-ip IP --files a,b|@list
      [--src-host H]       source on a macOS host: sender = python sendfile over ssh; without it the source is local and read with O_DIRECT blocks
      [--skip-same-size]   skip files whose destination copy (final name) already has the source size
      [--skip-missing]     a source file that does not exist (yet) is not an error: report it and go on (lets a pass be repeated until it converges)
      [--bs-mib 4]         O_DIRECT block size for local sources
      [--limit-bytes N --no-trunc --keep-name]
                           send only the first N bytes and write them INTO the existing destination file without truncating it (dd conv=notrunc),
                           under the same name: places a prefix into a sparse .part that another process fills at higher offsets
      [--port 5200]        ports base..base+39 are used round-robin
Exit code 0 = every requested file is in place (or skipped as allowed), 1 = something failed after retries, 2 = usage / missing source.
"""
import argparse
import mmap
import os
import queue
import shlex
import socket
import subprocess
import sys
import threading
import time

q = shlex.quote


def ssh(host, cmd, timeout=90):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, cmd], capture_output=True, text=True, timeout=timeout)


def size_at(host, path):
    if host is None:
        return os.path.getsize(path) if os.path.exists(path) else None
    r = ssh(host, f"stat -f %z {q(path)} 2>/dev/null || stat -c %s {q(path)} 2>/dev/null")
    out = r.stdout.strip().splitlines()
    return int(out[-1]) if out and out[-1].isdigit() else None


def send_local_direct(path, ip, port, end, bs):
    """Read `path` (first `end` bytes) with O_DIRECT blocks of `bs` in one thread while another thread sends them. Returns bytes sent."""
    s = socket.create_connection((ip, port), timeout=30)
    s.settimeout(None)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    bufs = [mmap.mmap(-1, bs) for _ in range(4)]
    free, full, err = queue.Queue(), queue.Queue(), []
    for i in range(4):
        free.put(i)

    def reader():
        off = 0
        try:
            while off < end:
                i = free.get()
                n = os.preadv(fd, [bufs[i]], off)
                if n <= 0:
                    break
                n = min(n, end - off)
                full.put((i, n))
                off += n
        except Exception as e:  # noqa: BLE001
            err.append(e)
        full.put(None)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    sent = 0
    try:
        while True:
            item = full.get()
            if item is None:
                break
            i, n = item
            s.sendall(memoryview(bufs[i])[:n])
            sent += n
            free.put(i)
        s.shutdown(socket.SHUT_WR)
    finally:
        s.close()
        os.close(fd)
    if err:
        raise err[0]
    return sent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--dst-dir", required=True)
    ap.add_argument("--dst-host", required=True)
    ap.add_argument("--dst-ip", required=True)
    ap.add_argument("--src-host", default=None)
    ap.add_argument("--files", required=True)
    ap.add_argument("--skip-same-size", action="store_true")
    ap.add_argument("--skip-missing", action="store_true")
    ap.add_argument("--bs-mib", type=int, default=4)
    ap.add_argument("--limit-bytes", type=int, default=0)
    ap.add_argument("--no-trunc", action="store_true")
    ap.add_argument("--keep-name", action="store_true")
    ap.add_argument("--port", type=int, default=5200)
    a = ap.parse_args()
    names = [l.strip() for l in open(a.files[1:])] if a.files.startswith("@") else [x for x in a.files.split(",") if x]
    names = [n for n in names if n]
    total = ok = skipped = 0
    t_all = time.time()
    for i, name in enumerate(names):
        tag = f"[{i + 1}/{len(names)}]"
        src = f"{a.src_dir.rstrip('/')}/{name}"
        final = f"{a.dst_dir.rstrip('/')}/{name}"
        part = final if a.keep_name else final + ".part"
        S = size_at(a.src_host, src)
        if S is None:
            if a.skip_missing:
                print(f"{tag} {name}: not at the source yet, skipped", flush=True)
                skipped += 1
                continue
            print(f"{tag} MISSING at the source: {src}", flush=True)
            return 2
        N = min(S, a.limit_bytes) if a.limit_bytes else S
        if a.skip_same_size and not a.keep_name and size_at(a.dst_host, final) == S:
            print(f"{tag} {name}: already there ({S / 1e9:.2f} GB), skipped", flush=True)
            ok += 1
            continue
        for attempt in range(1, 4):
            port = a.port + (i + attempt) % 40
            if a.no_trunc:
                rx_cmd = f"mkdir -p {q(a.dst_dir)} && nc -l {port} | dd of={q(part)} bs=8m conv=notrunc 2>/dev/null"
            else:
                rx_cmd = f"mkdir -p {q(a.dst_dir)} && nc -l {port} > {q(part)}"
            rx = subprocess.Popen(["ssh", "-o", "BatchMode=yes", a.dst_host, rx_cmd])
            time.sleep(1.5)
            t0 = time.time()
            try:
                if a.src_host:
                    py = ("import socket; s=socket.create_connection((%r,%d),timeout=30); s.settimeout(None); f=open(%r,'rb'); s.sendfile(f%s); "
                          "s.shutdown(socket.SHUT_WR); s.close()") % (a.dst_ip, port, src, f", count={N}" if a.limit_bytes else "")
                    tx = subprocess.run(["ssh", "-o", "BatchMode=yes", a.src_host, f"python3 -c {q(py)}"], capture_output=True, text=True)
                    tx_ok, tx_msg = tx.returncode == 0, tx.stderr.strip()[:120]
                else:
                    sent = send_local_direct(src, a.dst_ip, port, N, a.bs_mib << 20)
                    tx_ok, tx_msg = sent == N, f"sent {sent} of {N}"
            except Exception as e:  # noqa: BLE001
                tx_ok, tx_msg = False, repr(e)[:120]
            try:
                rx.wait(timeout=180)
            except subprocess.TimeoutExpired:
                rx.kill()
            dt = time.time() - t0
            got = size_at(a.dst_host, part)
            if tx_ok and rx.returncode == 0 and (got == N or a.no_trunc):
                if not a.keep_name:
                    r = ssh(a.dst_host, f"mv -f {q(part)} {q(final)}")
                    if r.returncode != 0:
                        print(f"  rename failed: {r.stderr.strip()[:120]}", flush=True)
                        continue
                print(f"{tag} {name}: {N / 1e9:.2f} GB in {dt:.0f} s = {N / max(dt, 0.01) / 1e6:.0f} MB/s", flush=True)
                ok += 1
                total += N
                break
            print(f"  attempt {attempt} failed ({tx_msg}; rx rc={rx.returncode}; dst size {got} vs {N})", flush=True)
            ssh(a.dst_host, f"pkill -f 'nc -l {port}' 2>/dev/null; true")
            if not a.no_trunc:
                ssh(a.dst_host, f"rm -f {q(part)}")
            time.sleep(3)
        else:
            print(f"{tag} {name}: GAVE UP", flush=True)
            return 1
    el = time.time() - t_all
    print(f"done: {ok}/{len(names)} in place ({skipped} not at the source yet), {total / 1e9:.1f} GB moved in {el / 60:.1f} min = {total / max(el, 0.01) / 1e6:.0f} MB/s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
