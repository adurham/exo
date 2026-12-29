"""Park evicted prefix-cache leaves on the node's SSD, and bring one back.

The prefix cache keeps a few sessions in RAM (``maxPrefixSessions``). The least
recently used one beyond that used to be dropped, and the next turn of that chat
re-prefilled its whole history (100K tokens = ~1.5 min). Here an evicted leaf is
written to one ``.safetensors`` file (its prompt tokens + the state of every
non-sliceable layer: Qwen4's 10 QSAKVCache + 30 Qwen4LinearCache hold the whole
KV of the session there), an index line per file, and when a prompt arrives that
starts with a parked leaf's tokens the file is loaded back into the trie as a
leaf of its own before the normal lookup — so only the new suffix is prefilled.

Only leaves whose every layer is a non-sliceable state object can be parked
(``leaf_layer_caches`` has no None): a sliceable model keeps part of its history
in trie edges, which are not saved here.

Environment: ``EXO_KV_PARK`` (default 1), ``EXO_KV_PARK_DIR``
(default ``~/.exo/kv_park``), ``EXO_KV_PARK_MAX_GB`` (default 48),
``EXO_KV_PARK_MIN_TOKENS`` (default 256).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import time
from typing import Any

import mlx.core as mx
import numpy as np

from exo.worker.runner.bootstrap import logger


def _env_on() -> bool:
    return os.environ.get("EXO_KV_PARK", "1").strip().lower() not in ("0", "off", "false", "no")


def store_for(tag: str | None) -> "KVParkStore | None":
    """The store for a model tag (None: no tag, no parking)."""
    if not tag or not _env_on():
        return None
    root = os.environ.get("EXO_KV_PARK_DIR", os.path.expanduser("~/.exo/kv_park"))
    try:
        max_bytes = int(float(os.environ.get("EXO_KV_PARK_MAX_GB", "48")) * 2**30)
        min_tokens = int(os.environ.get("EXO_KV_PARK_MIN_TOKENS", "256"))
    except ValueError:
        max_bytes, min_tokens = 48 * 2**30, 256
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in tag)
    return KVParkStore(os.path.join(root, safe), max_bytes, min_tokens)


def _sha(tokens: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(tokens, dtype=np.int32).tobytes()
    ).hexdigest()[:32]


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


def encode_states(states: list[Any]) -> tuple[dict[str, mx.array], dict[str, str]]:
    arrays: dict[str, mx.array] = {}
    classes: list[list[str]] = []
    specs: list[Any] = []
    for i, c in enumerate(states):
        if c is None:
            raise ValueError("a None layer cannot be parked")
        classes.append([type(c).__module__, type(c).__name__])
        specs.append(_enc(c.state, f"L{i}", arrays))
    meta = {
        "kv_park": "1",
        "classes": json.dumps(classes),
        "states": json.dumps(specs),
    }
    return arrays, meta


def decode_states(arrays: dict[str, mx.array], meta: dict[str, str]) -> list[Any]:
    classes: list[list[str]] = json.loads(meta["classes"])
    specs: list[Any] = json.loads(meta["states"])
    out: list[Any] = []
    for i, (module_name, class_name) in enumerate(classes):
        cls = getattr(importlib.import_module(module_name), class_name)
        out.append(cls.from_state(_dec(specs[i], f"L{i}", arrays)))
    return out


class KVParkStore:
    """Files + index of parked leaves for one model tag, under one directory."""

    def __init__(self, directory: str, max_bytes: int, min_tokens: int) -> None:
        self.dir = directory
        self.max_bytes = max_bytes
        self.min_tokens = min_tokens
        self._entries: list[dict[str, Any]] | None = None

    # ── index ────────────────────────────────────────────────────────────
    def _index_path(self) -> str:
        return os.path.join(self.dir, "index.json")

    def entries(self) -> list[dict[str, Any]]:
        if self._entries is not None:
            return self._entries
        try:
            with open(self._index_path()) as f:
                raw = json.load(f)
            self._entries = [e for e in raw.get("entries", []) if isinstance(e, dict)]
        except Exception:
            self._entries = []
        self._entries = [
            e for e in self._entries if os.path.exists(os.path.join(self.dir, e.get("file", "")))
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
    def put(self, tokens_np: np.ndarray, states: list[Any]) -> dict[str, Any] | None:
        ntok = int(tokens_np.shape[0])
        if ntok < self.min_tokens:
            return None
        sha = _sha(tokens_np)
        entries = self.entries()
        for e in entries:
            if e.get("sha") == sha and e.get("ntok") == ntok:
                return e  # already parked
        name = f"{ntok}-{sha[:16]}.safetensors"
        path = os.path.join(self.dir, name)
        os.makedirs(self.dir, exist_ok=True)
        arrays, meta = encode_states(states)
        arrays["tokens"] = mx.array(np.ascontiguousarray(tokens_np, dtype=np.int32))
        meta["ntok"] = str(ntok)
        meta["sha"] = sha
        tmp = path + ".tmp.safetensors"  # mlx appends .safetensors when the name lacks it
        mx.save_safetensors(tmp, arrays, meta)
        os.replace(tmp, path)
        entry = {
            "file": name,
            "ntok": ntok,
            "sha": sha,
            "bytes": os.path.getsize(path),
            "created": time.time(),
        }
        entries.append(entry)
        self._trim(entries)
        self._save_index()
        return entry if entry in entries else None

    def _trim(self, entries: list[dict[str, Any]]) -> None:
        total = sum(int(e.get("bytes", 0)) for e in entries)
        entries.sort(key=lambda e: float(e.get("created", 0.0)))
        while entries and total > self.max_bytes:
            e = entries.pop(0)
            total -= int(e.get("bytes", 0))
            self._unlink(e)

    def _unlink(self, entry: dict[str, Any]) -> None:
        try:
            os.remove(os.path.join(self.dir, entry["file"]))
        except OSError:
            pass

    def _drop(self, entry: dict[str, Any]) -> None:
        entries = self.entries()
        if entry in entries:
            entries.remove(entry)
            self._save_index()
        self._unlink(entry)

    # ── read ─────────────────────────────────────────────────────────────
    def find(self, prompt_np: np.ndarray, longer_than: int) -> dict[str, Any] | None:
        """The longest parked prompt that is a strict prefix of this one and
        longer than what the trie already gives (``longer_than`` tokens)."""
        best: dict[str, Any] | None = None
        n = int(prompt_np.shape[0])
        for e in self.entries():
            ntok = int(e.get("ntok", 0))
            if ntok <= longer_than or ntok > n:
                continue
            if best is not None and ntok <= int(best["ntok"]):
                continue
            if _sha(prompt_np[:ntok]) != e.get("sha"):
                continue
            best = e
        return best

    def take(self, entry: dict[str, Any]) -> list[Any] | None:
        """Load a parked leaf's layer states back into RAM and unpark it."""
        path = os.path.join(self.dir, entry["file"])
        try:
            arrays, meta = mx.load(path, return_metadata=True)
            states = decode_states(arrays, meta)
        except Exception as ex:
            logger.warning(f"KV park: cannot read {path}: {ex}")
            self._drop(entry)
            return None
        if int(meta.get("ntok", entry["ntok"])) != int(entry["ntok"]):
            logger.warning(f"KV park: {path} ntok mismatch; dropping it")
            self._drop(entry)
            return None
        self._drop(entry)
        return states
