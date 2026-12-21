#!/usr/bin/env python3
"""Resumable, rate-scheduled Hugging Face snapshot puller with sha256 verification (stdlib only).

usage: hf_pull.py REPO REV DEST [--day-mbps 3] [--night-mbps 7] [--night-hours 23-7]

Pins REV to a commit sha, writes DEST/manifest.json, downloads every file in 256 MiB range requests
(so the rate can change between chunks), verifies sha256 of LFS files against the HF API, and leaves
DEST/<file>.ok markers so a restart skips finished files.

Override the schedule at any time (no restart needed):
    echo 12  > DEST/.rate     # fixed MB/s
    echo off > DEST/.rate     # unlimited
    echo auto > DEST/.rate    # back to the day/night schedule
"""
import argparse, datetime, hashlib, json, os, sys, time, urllib.parse, urllib.request

UA = {"User-Agent": "hermes-dsv41-pull/1"}


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def log(dest, msg):
    line = f"{now()} {msg}"
    print(line, flush=True)
    try:
        with open(os.path.join(dest, "pull.log"), "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


def api(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def rate_mbps(dest, a):
    try:
        v = open(os.path.join(dest, ".rate")).read().strip().lower()
    except OSError:
        v = "auto"
    if v in ("off", "0", "unlimited"):
        return 0.0
    if v not in ("", "auto"):
        try:
            return float(v)
        except ValueError:
            pass
    s, e, h = a.night_start, a.night_end, datetime.datetime.now().hour
    night = (h >= s or h < e) if s > e else (s <= h < e)
    return a.night_mbps if night else a.day_mbps


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fetch(url, start, end, fh, dest, a):
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206 and not (r.status == 200 and start == 0):
            raise IOError(f"unexpected HTTP {r.status}")
        got, t0 = 0, time.time()
        while True:
            blk = r.read(1 << 20)
            if not blk:
                break
            fh.write(blk)
            got += len(blk)
            mb = rate_mbps(dest, a)
            if mb > 0:
                ahead = got / (mb * 1e6) - (time.time() - t0)
                if ahead > 0:
                    time.sleep(min(ahead, 5))
        return got, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("rev")
    ap.add_argument("dest")
    ap.add_argument("--day-mbps", type=float, default=3.0)
    ap.add_argument("--night-mbps", type=float, default=7.0)
    ap.add_argument("--night-hours", default="23-7")
    ap.add_argument("--include", default=None, help="regex; only file names that match are fetched")
    a = ap.parse_args()
    a.night_start, a.night_end = (int(x) for x in a.night_hours.split("-"))
    dest = a.dest
    os.makedirs(dest, exist_ok=True)
    meta = api(f"https://huggingface.co/api/models/{a.repo}/revision/{a.rev}?blobs=true")
    sha_rev = meta["sha"]
    files = [{"name": s["rfilename"], "size": s.get("size") or 0, "sha256": (s.get("lfs") or {}).get("sha256")}
             for s in meta["siblings"]]
    if a.include:
        import re
        files = [f for f in files if re.search(a.include, f["name"])]
    json.dump({"repo": a.repo, "rev": sha_rev, "include": a.include, "files": files}, open(os.path.join(dest, "manifest.json"), "w"), indent=1)
    total = sum(f["size"] for f in files)
    log(dest, f"start {a.repo}@{sha_rev[:8]} files={len(files)} total={total/1e9:.1f} GB")
    files.sort(key=lambda f: (f["size"] > (2 << 30), f["name"]))
    done = 0
    for f in files:
        name, size, sha = f["name"], f["size"], f["sha256"]
        final = os.path.join(dest, name)
        os.makedirs(os.path.dirname(final), exist_ok=True)
        if os.path.exists(final + ".ok"):
            done += size
            continue
        part = final + ".part"
        url = f"https://huggingface.co/{a.repo}/resolve/{sha_rev}/{urllib.parse.quote(name)}"
        for attempt in range(1, 6):
            offset = os.path.getsize(part) if os.path.exists(part) else 0
            with open(part, "ab") as fh:
                while offset < size:
                    end = min(offset + (256 << 20), size) - 1
                    try:
                        got, secs = fetch(url, offset, end, fh, dest, a)
                        fh.flush()
                        offset += got
                        log(dest, f"{name} {offset/1e9:.2f}/{size/1e9:.2f} GB  {got/1e6/max(secs,1e-6):.1f} MB/s (cap {rate_mbps(dest,a):g})")
                    except Exception as e:  # noqa: BLE001 - keep retrying network errors
                        fh.flush()
                        offset = os.path.getsize(part)
                        log(dest, f"{name} error {e!r}; retry in 30 s")
                        time.sleep(30)
            if size == 0 and not os.path.exists(part):
                open(part, "wb").close()
            os.replace(part, final)
            if sha:
                t0 = time.time()
                got_sha = sha256_file(final)
                if got_sha != sha:
                    log(dest, f"{name} SHA256 MISMATCH (attempt {attempt}); deleting and retrying")
                    os.remove(final)
                    continue
                log(dest, f"{name} sha256 ok ({time.time()-t0:.0f} s)")
            open(final + ".ok", "w").close()
            done += size
            log(dest, f"DONE {name}; total {done/1e9:.1f}/{total/1e9:.1f} GB")
            break
        else:
            log(dest, f"GAVE UP on {name}")
            sys.exit(2)
    log(dest, "ALL FILES COMPLETE AND VERIFIED")


if __name__ == "__main__":
    main()
