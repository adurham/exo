"""Qwen4's n-gram (PLE) table read from the checkpoint files.

The table is 160 M rows x 128 (8-bit affine, 23.04 GB of the 62.05 GB checkpoint).
Loaded as quantized embedding shards (ShardedEmbedding) it takes ~21.5 GiB of
GPU-wired memory beside ~35 GiB of other weights. The same checkpoint layout is read
row by row through memory maps by exo's qwen4_exp model (NGramTable,
models/qwen3/qwen4_exp.py); this attaches that reader to the qwen4_moe model after
load and frees the loaded shards.

EXO_QWEN4_NGRAM_SSD=0 turns it off (the shards stay in memory).
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from exo.worker.engines.mlx.models.qwen3.qwen4_exp import NGramTable

logger = logging.getLogger(__name__)

ENV = "EXO_QWEN4_NGRAM_SSD"


def enabled() -> bool:
    return os.environ.get(ENV, "1") == "1"


def attach_ngram_table(model: nn.Module, model_path: Path, prewarm: bool = True) -> None:
    """Swap every loaded n-gram table shard set for a reader on the checkpoint files."""
    if not enabled():
        return
    layers = model.language_model.model.layers
    attached: list[str] = []
    for layer in layers:
        ple = getattr(layer, "ple", None)
        if ple is None:
            continue
        embedding = ple.ple_embedding
        shard = embedding.ngram_embedding
        if getattr(shard, "_ssd_table", None) is not None:
            continue
        prefix = (
            f"language_model.model.layers.{embedding.layer_idx}"
            ".ple.ple_embedding.ngram_embedding"
        )
        dtype = shard._dtype()
        table = NGramTable(model_path, prefix, shard.dims)
        shard.attach_table(table, dtype)
        attached.append(
            f"layer {embedding.layer_idx}: {table.rows} rows, {table.width} wide, "
            f"{table.bits}-bit"
        )
        if prewarm:
            threading.Thread(target=table.prewarm, daemon=True).start()
    if attached:
        mx.clear_cache()
        logger.info(f"Qwen4 n-gram table read from the checkpoint files: {'; '.join(attached)}")
