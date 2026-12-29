"""Park evicted prefix-cache leaves on the node's SSD, and bring one back.

The prefix cache keeps a few sessions in RAM (``maxPrefixSessions``). The least
recently used one beyond that used to be dropped, and the next turn of that chat
re-prefilled its whole history (100K tokens = ~1.5 min). Here an evicted leaf is
written to one ``.safetensors`` file (its prompt tokens + the state of every
non-sliceable layer at the leaf's depth, and its snapshots) plus a small
``.tokens.npy``; an index line per file. When a prompt arrives that shares more
tokens with a parked leaf than with anything in the trie, the deepest snapshot
at or below the common prefix is loaded back into the trie as a leaf of its own
(``get_kv_cache`` in cache.py), and the normal restore path continues from
there: only the rest of the prompt is prefilled.

Matching is by common token prefix, not by exact prompt hash: a chat whose next
turn is a token-prefix extension matches at its full length, and a chat whose
prompt changed early (dynamic system text, compaction) still matches everything
before the change and restores its deepest snapshot at or below it.

Only leaves whose every layer is a non-sliceable state object can be parked
(``leaf_layer_caches`` has no None): a sliceable model keeps part of its history
in trie edges, which are not saved here.

Environment: ``EXO_KV_PARK`` (default 1), ``EXO_KV_PARK_DIR``
(default ``~/.exo/kv_park``), ``EXO_KV_PARK_MAX_GB`` (default 72: three 24.3 GiB 1M sessions),
``EXO_KV_PARK_MIN_TOKENS`` (default 4096: a smaller chat is dropped, not parked —
re-prefilling 4K tokens is ~2.5 s, and parking a small chat writes ~200 MB because
of the 16,384-row initial chunk: 55 tiny parks wrote 9.8 GB in 15 min before this
floor).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import threading
import time
from typing import Any

import mlx.core as mx
import numpy as np

from exo.worker.runner.bootstrap import logger


PARK_FORMAT = "4"  # bump when the on-disk layout or semantics change


def _env_on() -> bool:
    return os.environ.get("EXO_KV_PARK", "1").strip().lower() not in ("0", "off", "false", "no")


def store_for(tag: str | None) -> "KVParkStore | None":
    """The store for a model tag (None: no tag, no parking)."""
    if not tag or not _env_on():
        return None
    root = os.environ.get("EXO_KV_PARK_DIR", os.path.expanduser("~/.exo/kv_park"))
    try:
        max_bytes = int(float(os.environ.get("EXO_KV_PARK_MAX_GB", "72")) * 2**30)
        min_tokens = int(os.environ.get("EXO_KV_PARK_MIN_TOKENS", "4096"))
    except ValueError:
        max_bytes, min_tokens = 72 * 2**30, 4096
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in tag)
    return KVParkStore(os.path.join(root, safe), max_bytes, min_tokens)


def fingerprint_for_dir(model_dir: str, extra: str = "") -> str:
    """A short hash of a model directory's checkpoint files (name, size, mtime) plus
    ``extra`` (e.g. the KV cache bits): a re-quantized or replaced checkpoint under the
    same model id must never restore KV computed from other weights (Fable consult)."""
    h = hashlib.sha256()
    h.update(extra.encode())
    try:
        names = sorted(os.listdir(model_dir))
    except OSError:
        names = []
    for n in names:
        if not (n.endswith(".safetensors") or n.endswith(".json")):
            continue
        try:
            st = os.stat(os.path.join(model_dir, n))
        except OSError:
            continue
        h.update(f"{n}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:12]


def _sha(tokens: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(tokens, dtype=np.int32).tobytes()
    ).hexdigest()[:32]


def common_prefix_len(a: np.ndarray, b: np.ndarray) -> int:
    """How many leading tokens two int arrays have in common."""
    n = min(int(a.shape[0]), int(b.shape[0]))
    if n == 0:
        return 0
    diff = a[:n] != b[:n]
    if not bool(diff.any()):
        return n
    return int(np.argmax(diff))


# ── state <-> (arrays, JSON spec) ────────────────────────────────────────────
#
# A cache's ``state`` is nested tuples/lists of mx.arrays, Nones and small
# scalars (QSAKVCache: keys, values, index keys, positions, block keys, block
# ratio; ArraysCache/Qwen4LinearCache: [cache arrays], left_padding, lengths).
# Flatten it: arrays into one dict (name = path), everything else into a JSON
# spec that says what each slot is.


def _enc(value: Any, prefix: str, arrays: dict[str, mx.array]) -> Any:
    if value is None:
        return {"t": "n"}
    if isinstance(value, mx.array):
        arrays[prefix] = value
        return {"t": "a"}
    if isinstance(value, (list, tuple)):
        return {
            "t": "l" if isinstance(value, list) else "t",
            "v": [_enc(x, f"{prefix}_{i}", arrays) for i, x in enumerate(value)],
        }
    if isinstance(value, bool):
        return {"t": "b", "v": value}
    if isinstance(value, int):
        return {"t": "i", "v": value}
    if isinstance(value, float):
        return {"t": "f", "v": value}
    raise TypeError(f"cannot park a cache state holding {type(value).__name__}")


def _dec(spec: Any, prefix: str, arrays: dict[str, mx.array]) -> Any:
    t = spec["t"]
    if t == "n":
        return None
    if t == "a":
        return arrays[prefix]
    if t == "l":
        return [_dec(s, f"{prefix}_{i}", arrays) for i, s in enumerate(spec["v"])]
    if t == "t":
        return tuple(_dec(s, f"{prefix}_{i}", arrays) for i, s in enumerate(spec["v"]))
    return spec["v"]


def _class_of(obj: Any) -> list[str]:
    return [type(obj).__module__, type(obj).__name__]


def _preserves_aux(obj: Any) -> bool:
    return bool(getattr(obj, "preserve_auxiliary_kv_state", False))


def encode_states(states: list[Any]) -> tuple[dict[str, mx.array], dict[str, str]]:
    """Leaf layer states at its depth → arrays + metadata spec."""
    arrays: dict[str, mx.array] = {}
    classes: list[list[str]] = []
    specs: list[Any] = []
    for i, c in enumerate(states):
        if c is None:
            raise ValueError("a None layer cannot be parked")
        classes.append(_class_of(c))
        spec: dict[str, Any] = {"main": _enc(c.state, f"L{i}", arrays)}
        draft = getattr(c, "draft", None)
        if draft is not None:
            # Qwen4's LastCache (last sparse layer) also carries the draft head's rows
            spec["draft"] = {
                "cls": _class_of(draft),
                "state": _enc(draft.state, f"D{i}_s", arrays),
                "ends": _enc(draft.ends, f"D{i}_e", arrays),
            }
        specs.append(spec)
    meta = {
        "kv_park": PARK_FORMAT,
        "classes": json.dumps(classes),
        "states": json.dumps(specs),
    }
    return arrays, meta


def encode_snapshots(
    snapshots: list[tuple[int, list[Any]]],
    arrays: dict[str, mx.array],
    base_depth: int,
) -> str:
    """Snapshots [(depth, states)]. A QSA state is a trimmed view of the leaf's
    own history (rows are append-only), so it is stored as a reference and
    rebuilt from the leaf state at decode; the recurrent (ArraysCache) states are
    copies and are stored. The snapshot at the base depth IS the leaf state: it is
    a reference too (no second copy of the arrays)."""
    out: list[dict[str, Any]] = []
    for j, (depth, states) in enumerate(snapshots):
        specs: list[Any] = []
        for i, st in enumerate(states):
            if st is None:
                specs.append(None)
            elif int(depth) == base_depth:
                specs.append({"t": "base"})
            elif _preserves_aux(st):
                specs.append({"t": "q"})
            else:
                specs.append(
                    {"c": _class_of(st), "s": _enc(st.state, f"S{j}_L{i}", arrays)}
                )
        out.append({"depth": int(depth), "specs": specs})
    return json.dumps(out)


def decode_states(arrays: dict[str, mx.array], meta: dict[str, str]) -> list[Any]:
    classes: list[list[str]] = json.loads(meta["classes"])
    specs: list[Any] = json.loads(meta["states"])
    out: list[Any] = []
    for i, (module_name, class_name) in enumerate(classes):
        cls = getattr(importlib.import_module(module_name), class_name)
        sp = specs[i]
        if isinstance(sp, dict) and "main" in sp:
            obj = cls.from_state(_dec(sp["main"], f"L{i}", arrays))
            dj = sp.get("draft")
            if dj is not None:
                dcls = getattr(importlib.import_module(dj["cls"][0]), dj["cls"][1])
                d = dcls.from_state(_dec(dj["state"], f"D{i}_s", arrays))
                d.ends = _dec(dj["ends"], f"D{i}_e", arrays)
                obj.draft = d
        else:  # older format: the state spec directly
            obj = cls.from_state(_dec(sp, f"L{i}", arrays))
        out.append(obj)
    return out


def decode_snapshots(
    arrays: dict[str, mx.array], meta: dict[str, str], base: list[Any]
) -> list[tuple[int, list[Any]]]:
    """Snapshots back: [(depth, states)]. QSA states are shares of ``base[i]``
    trimmed to the snapshot depth; recurrent states are rebuilt from arrays."""
    out: list[tuple[int, list[Any]]] = []
    for j, sm in enumerate(json.loads(meta.get("snapshots", "[]"))):
        depth = int(sm["depth"])
        states: list[Any] = []
        for i, spec in enumerate(sm["specs"]):
            if spec is None:
                states.append(None)
            elif spec.get("t") == "base":
                states.append(base[i])
            elif spec.get("t") == "q":
                part = base[i].share()
                part.trim(int(part.offset) - depth)
                states.append(part)
            else:
                module_name, class_name = spec["c"]
                cls = getattr(importlib.import_module(module_name), class_name)
                states.append(cls.from_state(_dec(spec["s"], f"S{j}_L{i}", arrays)))
        out.append((depth, states))
    return out


class KVParkStore:
    """Files + index of parked leaves for one model tag, under one directory."""

    def __init__(self, directory: str, max_bytes: int, min_tokens: int) -> None:
        self.dir = directory
        self.max_bytes = max_bytes
        self.min_tokens = min_tokens
        self._entries: list[dict[str, Any]] | None = None
        self._tokens_cache: dict[str, np.ndarray] = {}
        # park writes run in a background thread (EXO_KV_PARK_ASYNC); put/consume/
        # entries are shared with the request thread
        self._lock = threading.RLock()

    # ── index ────────────────────────────────────────────────────────────
    def _index_path(self) -> str:
        return os.path.join(self.dir, "index.json")

    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._entries_locked()

    def _entries_locked(self) -> list[dict[str, Any]]:
        if self._entries is not None:
            return self._entries
        try:
            with open(self._index_path()) as f:
                raw = json.load(f)
            self._entries = [e for e in raw.get("entries", []) if isinstance(e, dict)]
        except Exception:
            self._entries = []
        self._entries = [
            e
            for e in self._entries
            if e.get("tokfile") and os.path.exists(os.path.join(self.dir, e.get("file", "")))
        ]
        return self._entries

    def _save_index(self) -> None:
        assert self._entries is not None
        os.makedirs(self.dir, exist_ok=True)
        tmp = self._index_path() + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"entries": self._entries}, f)
        os.replace(tmp, self._index_path())

    # ── write ────────────────────────────────────────────────────────────
    def put(
        self,
        tokens_np: np.ndarray,
        states: list[Any],
        snapshots: list[tuple[int, list[Any]]] | None = None,
    ) -> dict[str, Any] | None:
        prep = self.prepare(tokens_np, states, snapshots)
        if prep is None:
            return None
        return self.write_prepared(prep)

    def prepare(
        self,
        tokens_np: np.ndarray,
        states: list[Any],
        snapshots: list[tuple[int, list[Any]]] | None = None,
    ) -> tuple[Any, ...] | None:
        """Everything that touches the live mlx objects, on the caller's thread:
        flatten the states into arrays + metadata. Returns (ntok, sha, tokens_np,
        arrays, meta, snapshots) or None when the token count is below min_tokens.
        The caller evaluates the arrays before handing them to write_prepared (a
        worker thread has no mlx stream of its own)."""
        ntok = int(tokens_np.shape[0])
        if ntok < self.min_tokens:
            return None
        sha = _sha(tokens_np)
        arrays, meta = encode_states(states)
        meta["snapshots"] = encode_snapshots(snapshots or [], arrays, ntok)
        arrays["tokens"] = mx.array(np.ascontiguousarray(tokens_np, dtype=np.int32))
        meta["ntok"] = str(ntok)
        meta["sha"] = sha
        return (ntok, sha, tokens_np, arrays, meta, snapshots)

    def write_prepared(self, prep: tuple[Any, ...]) -> dict[str, Any] | None:
        """Write already-prepared (and evaluated) arrays: file I/O only, safe in a
        worker thread; serialised by the store lock so two writers of the same leaf
        (prepark + eviction) do not duplicate an entry."""
        ntok, sha, tokens_np, arrays, meta, snapshots = prep
        with self._lock:
            entries = self.entries()
            for e in entries:
                if e.get("sha") == sha and e.get("ntok") == ntok:
                    return e  # already parked
            name = f"{ntok}-{sha[:16]}.safetensors"
            path = os.path.join(self.dir, name)
            tokfile = f"{ntok}-{sha[:16]}.tokens.npy"
            tokpath = os.path.join(self.dir, tokfile)
            os.makedirs(self.dir, exist_ok=True)
            # mlx appends .safetensors when the name lacks it; per-thread name: two
            # park writes of the same leaf must not share a temp file
            tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp.safetensors"
            mx.save_safetensors(tmp, arrays, meta)
            os.replace(tmp, path)
            np.save(tokpath, np.ascontiguousarray(tokens_np, dtype=np.int32))
            depths = sorted({int(d) for d, _ in (snapshots or [])} | {ntok})
            entry = {
                "file": name,
                "tokfile": tokfile,
                "ntok": ntok,
                "depths": depths,
                "sha": sha,
                "bytes": os.path.getsize(path) + os.path.getsize(tokpath),
                "created": time.time(),
            }
            entries.append(entry)
            self._trim(entries)
            self._save_index()
            return entry if entry in entries else None

    def _trim(self, entries: list[dict[str, Any]]) -> None:
        # Drop the least re-prefill value per disk byte first: tokens saved (the
        # prefix length) over the file size; oldest among equals.
        total = sum(int(e.get("bytes", 0)) for e in entries)
        entries.sort(
            key=lambda e: (
                int(e.get("ntok", 0)) / max(int(e.get("bytes", 1)), 1),
                float(e.get("created", 0.0)),
            )
        )
        while entries and total > self.max_bytes:
            e = entries.pop(0)
            total -= int(e.get("bytes", 0))
            self._unlink(e)

    def _unlink(self, entry: dict[str, Any]) -> None:
        for f in (entry.get("file"), entry.get("tokfile")):
            if not f:
                continue
            try:
                os.remove(os.path.join(self.dir, f))
            except OSError:
                pass
        self._tokens_cache.pop(str(entry.get("tokfile")), None)

    def _drop(self, entry: dict[str, Any]) -> None:
        with self._lock:
            entries = self.entries()
            if entry in entries:
                entries.remove(entry)
                self._save_index()
            self._unlink(entry)

    # ── read ─────────────────────────────────────────────────────────────
    def _tokens(self, entry: dict[str, Any]) -> np.ndarray | None:
        key = str(entry.get("tokfile"))
        if key in self._tokens_cache:
            return self._tokens_cache[key]
        try:
            toks = np.load(os.path.join(self.dir, key))
        except Exception:
            return None
        self._tokens_cache[key] = toks
        return toks

    def find(self, prompt_np: np.ndarray, longer_than: int) -> tuple[dict[str, Any] | None, int]:
        """The parked leaf sharing the most leading tokens with the prompt, if that
        is more than ``longer_than``. Returns (entry or None, longest common prefix)."""
        best: dict[str, Any] | None = None
        best_len = 0
        for e in self.entries():
            toks = self._tokens(e)
            if toks is None:
                continue
            lcp = common_prefix_len(toks, prompt_np)
            if lcp > best_len:
                best_len = lcp
                best = e if lcp > longer_than else None
        return (best, best_len) if best is not None else (None, best_len)

    def load(self, entry: dict[str, Any]) -> tuple[list[Any], list[tuple[int, list[Any]]]] | None:
        """Read a parked leaf back: (leaf states, snapshots). Does not consume it."""
        path = os.path.join(self.dir, entry["file"])
        try:
            arrays, meta = mx.load(path, return_metadata=True)
            if meta.get("kv_park") != PARK_FORMAT:
                logger.warning(
                    f"KV park: {path} format {meta.get('kv_park')!r} != {PARK_FORMAT}; dropping it"
                )
                self._drop(entry)
                return None
            # mx.load is lazy: force the reads now so a truncated file fails here.
            mx.eval(list(arrays.values()))
            states = decode_states(arrays, meta)
            snaps = decode_snapshots(arrays, meta, states)
        except Exception as ex:
            logger.warning(f"KV park: cannot read {path}: {ex}")
            self._drop(entry)
            return None
        if int(meta.get("ntok", entry["ntok"])) != int(entry["ntok"]):
            logger.warning(f"KV park: {path} ntok mismatch; dropping it")
            self._drop(entry)
            return None
        return states, snaps

    def consume(self, entry: dict[str, Any]) -> None:
        """The leaf is back in RAM: forget the file."""
        with self._lock:
            self._drop(entry)
