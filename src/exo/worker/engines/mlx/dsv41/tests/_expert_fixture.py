"""A tiny synthetic EXL3-shaped checkpoint for the expert streaming tests (numpy only).

Same naming and layout as ``libertai-exl3-2.9bpw``: ``layers.{L}.ffn.experts.{E}.w{1,2,3}.{trellis,suh,svh,mul1}``, tensors sorted by NAME inside each shard (so the
twelve tensors of an expert are one contiguous range and experts sit in string order 0, 1, 10, 11, ...), a ``model.safetensors.index.json`` and a
``config.json``. ``scatter=True`` writes the same tensors grouped by tensor type instead (an expert's tensors are then far apart) to exercise the per-tensor
fallback of the reader.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

_DT = {
    np.dtype(np.float16): "F16",
    np.dtype(np.int16): "I16",
    np.dtype(np.int32): "I32",
}

KIND_ORDER = (
    "w1.trellis",
    "w1.suh",
    "w1.svh",
    "w1.mul1",
    "w2.trellis",
    "w2.suh",
    "w2.svh",
    "w2.mul1",
    "w3.trellis",
    "w3.suh",
    "w3.svh",
    "w3.mul1",
)


def make_expert(
    rng: np.random.Generator, in_tiles: int, gu_tiles: int, packed: int
) -> dict[str, np.ndarray]:
    """One expert's twelve raw tensors (hidden = 16 * in_tiles, intermediate = 16 * gu_tiles)."""
    d, h = in_tiles * 16, gu_tiles * 16

    def trellis(rows: int, cols: int) -> np.ndarray:
        return rng.integers(-32768, 32768, size=(rows, cols, packed), dtype=np.int16)

    def signs(n: int) -> np.ndarray:
        return rng.choice(np.array([-1.0, 1.0], np.float16), size=n)

    one = np.array(1, np.int32)
    return {
        "w1.trellis": trellis(in_tiles, gu_tiles),
        "w1.suh": signs(d),
        "w1.svh": signs(h),
        "w1.mul1": one,
        "w2.trellis": trellis(gu_tiles, in_tiles),
        "w2.suh": signs(h),
        "w2.svh": signs(d),
        "w2.mul1": one,
        "w3.trellis": trellis(in_tiles, gu_tiles),
        "w3.suh": signs(d),
        "w3.svh": signs(h),
        "w3.mul1": one,
    }


def write_shard(path: Path, tensors: dict[str, np.ndarray], order: list[str]) -> None:
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    off = 0
    for name in order:
        a = tensors[name]
        header[name] = {
            "dtype": _DT[a.dtype],
            "shape": list(a.shape),
            "data_offsets": [off, off + a.nbytes],
        }
        off += a.nbytes
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for name in order:
            f.write(np.ascontiguousarray(tensors[name]).tobytes())


def write_checkpoint(
    path: Path,
    *,
    layers: list[int],
    n_experts: int,
    in_tiles: int,
    gu_tiles: int,
    packed: int = 48,
    seed: int = 0,
    scatter: bool = False,
    layers_per_shard: int = 1,
) -> dict[tuple[int, int], dict[str, np.ndarray]]:
    """Write the checkpoint; returns the raw tensors by (layer, expert)."""
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    raw: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    weight_map: dict[str, str] = {}
    for first in range(0, len(layers), layers_per_shard):
        group = layers[first : first + layers_per_shard]
        fn = f"model-{first // layers_per_shard + 1:05d}-of-{-(-len(layers) // layers_per_shard):05d}.safetensors"
        tensors: dict[str, np.ndarray] = {
            "layers.%d.attn.dummy" % group[0]: np.zeros(8, np.float16)
        }
        for layer in group:
            for e in range(n_experts):
                t = make_expert(rng, in_tiles, gu_tiles, packed)
                raw[(layer, e)] = t
                for kind, a in t.items():
                    tensors[f"layers.{layer}.ffn.experts.{e}.{kind}"] = a
        if scatter:  # by tensor type first, then expert number: an expert's twelve tensors are far apart

            def key(n: str) -> tuple:
                head, _, rest = n.partition(".ffn.experts.")
                if not rest:
                    return (0, n)
                e, _, kind = rest.partition(".")
                return (1, KIND_ORDER.index(kind), head, int(e))

            order = sorted(tensors, key=key)
        else:
            order = sorted(tensors)  # string order, like the real shards
        write_shard(path / fn, tensors, order)
        for n in order:
            weight_map[n] = fn
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    (path / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": in_tiles * 16,
                "moe_intermediate_size": gu_tiles * 16,
                "n_routed_experts": n_experts,
            }
        )
    )
    return raw
