#!/usr/bin/env python3
"""Stream a hidden-state tap dump into per-layer files, in ONE sequential pass (the vault is a spinning disk: the analyzer must never seek through a 50 GB dump
once per layer). Reads the TAP1 stream from stdin (or --src FILE), optionally tees the raw bytes to --raw-out (the archive copy), and writes into --out:

  meta.json        layers, dim, topk, hc, dtype code, x layers, n_rows (per layer, identical for every layer), n_passes, source_bytes (the end of the last complete pass)
  L<ll>.h          [n_rows, dim]   the collapsed FFN input h of layer ll (raw bf16/fp16 bits as u16, or f32)
  L<ll>.hx         [n_rows, dim]   x layers only: sum_k ffn_pre[k] * x[k] (the 4-stream state collapsed with the layer's ffn_pre weights), same dtype as h
  L<ll>.idx        [n_rows, topk]  routed expert ids (u16)
  pass.i64 kind.u8 rows.u32        per row: the pass it belongs to, 1 decode / 2 prefill, its position inside the pass
  passes.bin       per pass: (pass_id i8, raw byte offset of its layer-0 record i8, nrows u4, kind u1): the offsets map passes to requests

Only COMPLETE passes (layers 0..L-1 in order) are written, so every layer file holds the same rows in the same order; an incomplete pass (stream cut, writer
restart) is dropped. Row i of every file is the same token of the same pass.

APPEND: a dump that is still growing can be ingested in several runs. Run 1 reads bytes [0, N); it records source_bytes = the end of its last complete pass.
Run 2 (--append) must be fed the stream starting at byte source_bytes (ssh host 'tail -c +$((source_bytes+1)) FILE'); it truncates the raw archive to
source_bytes, appends to every file and keeps the byte offsets of the original dump.

  ssh studio2 'cat ~/exo-r1-traces/tap_rank0.bin' | m0_tap_transpose.py --out DIR --raw-out FILE
  m0_tap_transpose.py --src tap_rank0.bin --out DIR [--layers 40] [--append]
  m0_tap_transpose.py --selftest
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PASS_DT = np.dtype([("pass_id", "<i8"), ("off", "<i8"), ("nrows", "<u4"), ("kind", "u1")])


def _an():
    spec = importlib.util.spec_from_file_location("m0_tap_analyze", os.path.join(HERE, "m0_tap_analyze.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Tee:
    """read(n) returns exactly n bytes (fewer only at EOF) and copies them into the raw archive file; pos is the offset in the ORIGINAL dump."""

    def __init__(self, src, raw_path=None, mode="wb", pos=0):
        self.src, self.pos = src, pos
        self.raw = open(raw_path, mode, buffering=1 << 24) if raw_path else None

    def read(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.src.read(n - len(buf))
            if not chunk:
                break
            buf += chunk
        if self.raw is not None and buf:
            self.raw.write(buf)
        self.pos += len(buf)
        return bytes(buf)

    def close(self):
        if self.raw is not None:
            self.raw.close()


def transpose(src, out_dir, layers=40, raw_path=None, log=print, an=None, append=False):
    an = an or _an()
    r1 = an.load_r1()
    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, "meta.json")
    prev = json.load(open(meta_path)) if append and os.path.exists(meta_path) else {}
    if prev:
        if int(prev["layers"]) != layers:
            raise SystemExit(f"--append: the existing dataset has {prev['layers']} layers, not {layers}")
        if raw_path and os.path.exists(raw_path):
            os.truncate(raw_path, int(prev["source_bytes"]))   # drop the incomplete pass the previous run read past its last complete one
    mode = "ab" if prev else "wb"
    hs = r1.TAP_HEADER.size
    t = Tee(src, raw_path, mode, pos=int(prev.get("source_bytes", 0)))
    fh, fi, fx = {}, {}, {}
    g = {name: open(os.path.join(out_dir, name), mode) for name in ("pass.i64", "kind.u8", "rows.u32", "passes.bin")}
    n_rows, n_passes = int(prev.get("n_rows", 0)), int(prev.get("n_passes", 0))
    info = {k: prev[k] for k in ("dim", "topk", "hc", "dtype_code") if k in prev}
    x_seen = set(prev.get("x_layers", []))
    pending, pend_off, last_end, dropped, t0 = [], 0, t.pos, 0, time.time()
    first_new = n_passes

    def fobj(d, name, layer):
        if layer not in d:
            d[layer] = open(os.path.join(out_dir, f"L{layer:02d}.{name}"), mode, buffering=1 << 22)
        return d[layer]

    def flush(recs, pass_off):
        nonlocal n_rows, n_passes
        for layer, kind, rows, ids, h_bits, hx_bits, pass_id in recs:
            fobj(fh, "h", layer).write(h_bits.tobytes())
            fobj(fi, "idx", layer).write(ids.astype("<u2", copy=False).tobytes())
            if hx_bits is not None:
                fobj(fx, "hx", layer).write(hx_bits.tobytes())
                x_seen.add(layer)
        _l, kind, rows, _ids, _h, _hx, pass_id = recs[0]
        g["pass.i64"].write(np.full(len(rows), pass_id, "<i8").tobytes())
        g["kind.u8"].write(np.full(len(rows), kind, "u1").tobytes())
        g["rows.u32"].write(rows.astype("<u4", copy=False).tobytes())
        g["passes.bin"].write(np.array([(pass_id, pass_off, len(rows), kind)], dtype=PASS_DT).tobytes())
        n_rows += len(rows)
        n_passes += 1

    while True:
        off = t.pos
        head = t.read(hs)
        if len(head) < hs:
            break
        magic, kind, layer, flags, code, nrows, dim, hc, topk, pass_id, _seq = r1.TAP_HEADER.unpack(head)
        if magic != r1.TAP_MAGIC:
            raise SystemExit(f"bad magic at stream byte {off}: the stream is not a tap dump (or lost sync; with --append it must start at source_bytes)")
        esz = 2 if code in (1, 2) else 4
        body_len = nrows * 4 + nrows * topk * 2 + 2 * nrows * hc * 4 + nrows * dim * esz + (nrows * hc * dim * esz if flags & 1 else 0)
        body = t.read(body_len)
        if len(body) < body_len:
            break  # the stream ended inside a record
        dt = "<u2" if esz == 2 else "<f4"
        p = 0
        rows = np.frombuffer(body, "<u4", nrows, p); p += nrows * 4
        ids = np.frombuffer(body, "<u2", nrows * topk, p).reshape(nrows, topk); p += nrows * topk * 2
        p += nrows * hc * 4  # attn_pre (the weights that collapse x into h; not needed offline)
        ffn_pre = np.frombuffer(body, "<f4", nrows * hc, p).reshape(nrows, hc); p += nrows * hc * 4
        h_bits = np.frombuffer(body, dt, nrows * dim, p).reshape(nrows, dim); p += nrows * dim * esz
        hx_bits = None
        if flags & 1:
            xa = np.frombuffer(body, dt, nrows * hc * dim, p).reshape(nrows, hc, dim)
            x32 = r1.bf16_to_f32(xa) if code in (1, 2) else xa.astype(np.float32)
            hx = np.einsum("rk,rkd->rd", ffn_pre, x32).astype(np.float32)
            hx_bits = (an.bf16_round(hx).view(np.uint32) >> 16).astype("<u2") if code in (1, 2) else hx.astype("<f4")
        if not info:
            info.update(dim=int(dim), topk=int(topk), hc=int(hc), dtype_code=int(code))
        if layer == 0:
            if pending:
                dropped += 1
            pending, pend_off = [], off
        elif not pending or layer != pending[-1][0] + 1:
            if pending:
                dropped += 1
            pending = []
            continue
        pending.append((int(layer), int(kind), rows.copy(), ids.copy(), h_bits.copy(), None if hx_bits is None else hx_bits.copy(), int(pass_id)))
        if layer == layers - 1:
            flush(pending, pend_off)
            pending, last_end = [], t.pos
            if (n_passes - first_new) % 500 == 0:
                log(f"  {n_passes} passes, {n_rows} rows, {t.pos / 1e9:.2f} GB read, {time.time() - t0:.0f} s")
    if pending:
        dropped += 1
    for d in (fh, fi, fx, g):
        for f in d.values():
            f.close()
    t.close()
    meta = {"format": "TAP1-transposed", "layers": layers, "n_rows": n_rows, "n_passes": n_passes, "source_bytes": last_end, "stream_end_bytes": t.pos,
            "dropped_incomplete_passes": dropped + int(prev.get("dropped_incomplete_passes", 0)), "x_layers": sorted(x_seen), **info}
    json.dump(meta, open(meta_path, "w"), indent=1)
    log(f"done: {n_passes} complete passes ({n_passes - first_new} new), {n_rows} rows, complete up to byte {last_end} ({last_end / 1e9:.2f} GB), "
        f"{t.pos / 1e9:.2f} GB read in {time.time() - t0:.0f} s; {dropped} incomplete pass(es) dropped")
    return meta


def selftest():
    import tempfile

    an = _an()
    r1 = an.load_r1()
    rng = np.random.default_rng(5)
    D, L, HC, TOPK = 32, 6, 4, 3
    tmp = tempfile.mkdtemp(prefix="tapT.", dir=os.path.expanduser("~/.hermes/cache/scratch") if os.path.isdir(os.path.expanduser("~/.hermes/cache/scratch")) else None)
    path = os.path.join(tmp, "tap_rank0.bin")
    truth, pass_starts_at = {}, {}
    with open(path, "wb") as f:
        pid = 0
        for n_pass, (kind, nrows) in enumerate([(2, 9), (1, 3), (1, 2), (1, 4), (2, 5), (1, 2)]):
            pass_starts_at[n_pass] = f.tell()
            for layer in range(L):
                if n_pass == 3 and layer == 4:
                    continue                      # a pass with a missing layer: must be dropped, the stream must resync at the next layer 0
                h = an.bf16_round(rng.standard_normal((nrows, D)).astype(np.float32))
                hasx = layer in (1, 3)
                ids = rng.integers(0, 16, (nrows, TOPK)).astype("<u2")
                fpre = rng.random((nrows, HC)).astype("<f4")
                x = an.bf16_round(rng.standard_normal((nrows, HC, D)).astype(np.float32))
                f.write(r1.TAP_HEADER.pack(r1.TAP_MAGIC, kind, layer, 1 if hasx else 0, 1, nrows, D, HC, TOPK, pid, 0))
                f.write(np.arange(nrows, dtype="<u4").tobytes() + ids.tobytes() + np.zeros((nrows, HC), "<f4").tobytes() + fpre.tobytes())
                f.write((h.view(np.uint32) >> 16).astype("<u2").tobytes())
                if hasx:
                    f.write((x.view(np.uint32) >> 16).astype("<u2").tobytes())
                truth[(pid, layer)] = (h, ids, an.bf16_round(np.einsum("rk,rkd->rd", fpre, x)) if hasx else None, kind, nrows)
            pid += 1
        f.write(r1.TAP_HEADER.pack(r1.TAP_MAGIC, 1, 0, 0, 1, 2, D, HC, TOPK, pid, 0) + b"\x00" * 10)  # a stream cut in the middle of a record
    out = os.path.join(tmp, "t")
    with open(path, "rb") as src:
        meta = transpose(src, out, layers=L, raw_path=os.path.join(tmp, "raw.bin"), log=lambda *_: None, an=an)
    good = [p for p in range(6) if p != 3]
    exp_rows = sum(truth[(p, 0)][4] for p in good)
    checks = {
        "complete passes only (5 of 6 + the cut one dropped)": meta["n_passes"] == 5 and meta["n_rows"] == exp_rows and meta["dropped_incomplete_passes"] >= 1,
        "raw tee is a byte-identical copy": open(os.path.join(tmp, "raw.bin"), "rb").read() == open(path, "rb").read(),
        "x layers detected": meta["x_layers"] == [1, 3],
    }
    pr = np.fromfile(os.path.join(out, "pass.i64"), "<i8")
    ok_all = True
    for layer in range(L):
        h = np.fromfile(os.path.join(out, f"L{layer:02d}.h"), "<u2").reshape(-1, D)
        ids = np.fromfile(os.path.join(out, f"L{layer:02d}.idx"), "<u2").reshape(-1, TOPK)
        pos = 0
        for p in good:
            th, tids, thx, _k, n = truth[(p, layer)]
            ok_all &= bool(np.array_equal(r1.bf16_to_f32(h[pos:pos + n]), th) and np.array_equal(ids[pos:pos + n], tids))
            if thx is not None:
                hx = np.fromfile(os.path.join(out, f"L{layer:02d}.hx"), "<u2").reshape(-1, D)
                ok_all &= bool(np.array_equal(r1.bf16_to_f32(hx[pos:pos + n]), thx))
            pos += n
    checks["every layer file holds the right rows in the right order (h, ids, hx bit-exact)"] = ok_all
    pa = np.fromfile(os.path.join(out, "passes.bin"), PASS_DT)
    checks["pass table: ids and ascending raw offsets"] = list(pa["pass_id"]) == good and bool(np.all(np.diff(pa["off"]) > 0)) and int(pa["off"][0]) == 0
    checks["per-row pass ids align"] = list(np.unique(pr)) == good and len(pr) == exp_rows
    # APPEND: ingest the same dump in two runs, the first cut in the MIDDLE of pass 4 (a pass boundary the writer had not reached yet)
    out2, raw2 = os.path.join(tmp, "t2"), os.path.join(tmp, "raw2.bin")
    cut = pass_starts_at[4] + 77
    data = open(path, "rb").read()
    import io

    m1 = transpose(io.BytesIO(data[:cut]), out2, layers=L, raw_path=raw2, log=lambda *_: None, an=an)
    # pass 3 is the deliberately incomplete one, so run 1's last COMPLETE pass is pass 2 and the stream it must be resumed from starts at pass 3
    checks["run 1 stops at the end of its last complete pass"] = m1["source_bytes"] == pass_starts_at[3] and m1["stream_end_bytes"] == cut
    m2 = transpose(io.BytesIO(data[m1["source_bytes"]:]), out2, layers=L, raw_path=raw2, log=lambda *_: None, an=an, append=True)
    same = all(open(os.path.join(out, fn), "rb").read() == open(os.path.join(out2, fn), "rb").read() for fn in sorted(os.listdir(out)) if fn != "meta.json")
    checks["two runs (append) give files byte-identical to one run, offsets included"] = same and m2["n_passes"] == meta["n_passes"] and m2["n_rows"] == meta["n_rows"]
    checks["the raw archive built by two runs equals the dump"] = open(raw2, "rb").read() == data
    for k, v in checks.items():
        print(("ok   " if v else "FAIL ") + k)
    print("TAP TRANSPOSE SELFTEST", "PASS" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--src", help="read this file instead of stdin")
    ap.add_argument("--out")
    ap.add_argument("--raw-out", help="also write the raw stream here (archive copy)")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--append", action="store_true", help="continue an existing --out dataset; the input must start at its meta.json source_bytes")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.out:
        ap.error("--out is required")
    src = open(a.src, "rb", buffering=1 << 24) if a.src else sys.stdin.buffer
    transpose(src, a.out, a.layers, a.raw_out, append=a.append)
    return 0


if __name__ == "__main__":
    sys.exit(main())
