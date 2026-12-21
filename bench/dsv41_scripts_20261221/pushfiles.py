#!/usr/bin/env python3
"""pushfiles: copy big files at line rate, one raw TCP stream per file, one file at a time.

Why: one ssh stream between these machines carries ~40 MB/s (measured with dd from /dev/zero) while a raw TCP stream does ~115 MB/s (the gigabit
line), and a spinning-disk source (the vault) must be read by ONE sequential reader, with large O_DIRECT reads, or it collapses to seeks.
The receiver is `nc -l PORT` started over ssh (a live ssh session, which macOS requires for Thunderbolt/LAN connections); the final name only appears
after the size matches (rename from .part). Integrity is NOT checked here: verify with dir_sha.py on the destination afterwards (sha256 of 400 GB takes
about a minute on a Studio).

  pushfiles.py --src-dir D --dst-dir D --dst-host H --dst-ip IP --files a,b|@list
      [--src-host H]       the source is on another (macOS) host: the sender is a python sendfile run over ssh
      [--skip-same-size]   skip files whose destination copy (final name) already has the source size
      [--direct --bs 32M]  local source: dd with O_DIRECT reads of that size (spinning disk)
      [--limit-bytes N --no-trunc --keep-name]
                           send only the first N bytes and write them INTO an existing file without truncating it (dd conv=notrunc), keeping its name:
                           how a .part prefix is placed into a sparse file that another process is filling at higher offsets
      [--port 5200]        ports base..base+39 are used round-robin
"""
import argparse
import os
import shlex
import subprocess
import sys
import time

q = shlex.quote


def ssh(host, cmd, timeout=60):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, cmd], capture_output=True, text=True, timeout=timeout)


def size_at(host, path):
    if host is None:
        return os.path.getsize(path) if os.path.exists(path) else None
    r = ssh(host, f"stat -f %z {q(path)} 2>/dev/null || stat -c %s {q(path)} 2>/dev/null")
    out = r.stdout.strip().splitlines()
    return int(out[-1]) if out and out[-1].isdigit() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--dst-dir", required=True)
    ap.add_argument("--dst-host", required=True)
    ap.add_argument("--dst-ip", required=True)
    ap.add_argument("--src-host", default=None)
    ap.add_argument("--files", required=True)
    ap.add_argument("--skip-same-size", action="store_true")
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--bs", default="32M")
    ap.add_argument("--limit-bytes", type=int, default=0)
    ap.add_argument("--no-trunc", action="store_true")
    ap.add_argument("--keep-name", action="store_true")
    ap.add_argument("--port", type=int, default=5200)
    a = ap.parse_args()
    names = [l.strip() for l in open(a.files[1:])] if a.files.startswith("@") else [x for x in a.files.split(",") if x]
    names = [n for n in names if n]
    total = ok = 0
    t_all = time.time()
    for i, name in enumerate(names):
        src = f"{a.src_dir.rstrip('/')}/{name}"
        final = f"{a.dst_dir.rstrip('/')}/{name}"
        part = final if a.keep_name else final + ".part"
        S = size_at(a.src_host, src)
        if S is None:
            print(f"[{i + 1}/{len(names)}] MISSING at the source: {src}", flush=True)
            return 2
        N = min(S, a.limit_bytes) if a.limit_bytes else S
        if a.skip_same_size and not a.keep_name and size_at(a.dst_host, final) == S:
            print(f"[{i + 1}/{len(names)}] {name}: already there ({S / 1e9:.2f} GB), skipped", flush=True)
            ok += 1
            total += S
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
            if a.src_host:
                py = ("import socket,sys; s=socket.create_connection((%r,%d),timeout=30); s.settimeout(None); f=open(%r,'rb'); s.sendfile(f%s); "
                      "s.shutdown(socket.SHUT_WR); s.close()") % (a.dst_ip, port, src, f", count={N}" if a.limit_bytes else "")
                tx = subprocess.run(["ssh", "-o", "BatchMode=yes", a.src_host, f"python3 -c {q(py)}"], capture_output=True, text=True)
            else:
                bs_bytes = int(a.bs.rstrip("M")) << 20
                limit = f" count={-(-N // bs_bytes)}" if a.limit_bytes else ""
                if a.limit_bytes and N % bs_bytes:
                    print(f"  --limit-bytes {N} is not a multiple of --bs {a.bs}: the last block would overrun", flush=True)
                    return 2
                tx = subprocess.run(["bash", "-o", "pipefail", "-c",
                                     f"dd if={q(src)} bs={a.bs}{limit} {'iflag=direct ' if a.direct else ''}status=none | nc -N {a.dst_ip} {port}"],
                                    capture_output=True, text=True)
            try:
                rx.wait(timeout=120)
            except subprocess.TimeoutExpired:
                rx.kill()
            dt = time.time() - t0
            got = size_at(a.dst_host, part)
            if tx.returncode == 0 and rx.returncode == 0 and (got == N or a.no_trunc):
                if not a.keep_name:
                    r = ssh(a.dst_host, f"mv -f {q(part)} {q(final)}")
                    if r.returncode != 0:
                        print(f"  rename failed: {r.stderr.strip()[:120]}", flush=True)
                        continue
                print(f"[{i + 1}/{len(names)}] {name}: {N / 1e9:.2f} GB in {dt:.0f} s = {N / dt / 1e6:.0f} MB/s", flush=True)
                ok += 1
                total += N
                break
            print(f"  attempt {attempt} failed (tx rc={tx.returncode} {tx.stderr.strip()[:100]}, rx rc={rx.returncode}, size {got} vs {N})", flush=True)
            ssh(a.dst_host, f"pkill -f 'nc -l {port}' 2>/dev/null; true")
            if not a.no_trunc:
                ssh(a.dst_host, f"rm -f {q(part)}")
            time.sleep(3)
        else:
            print(f"[{i + 1}/{len(names)}] {name}: GAVE UP", flush=True)
            return 1
    el = time.time() - t_all
    print(f"done: {ok}/{len(names)} files, {total / 1e9:.1f} GB in {el / 60:.1f} min = {total / el / 1e6:.0f} MB/s", flush=True)
    return 0 if ok == len(names) else 1


if __name__ == "__main__":
    sys.exit(main())
