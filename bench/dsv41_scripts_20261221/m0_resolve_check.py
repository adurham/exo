#!/usr/bin/env python3
"""Read-only: does exo itself treat the 1214 checkpoint as already downloaded, and does the DSv4.1 loader find the Engram tables?
Uses exo's own functions, so the answer is what the launcher will see: if resolve_existing_model returns the directory, the DownloadCoordinator marks the
model complete and never starts a download (a 211 GB pull would not fit on Studio 1 with 48 GiB free).
Run on a Studio:  cd ~/repos/exo && .venv/bin/python /tmp/m0_resolve_check.py [--no-card]"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "repos/exo/src"))
from exo.download.download_utils import build_model_path, resolve_existing_model  # noqa: E402
from exo.shared.types.common import ModelId  # noqa: E402

mid = ModelId("LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw")
card = None
if "--no-card" not in sys.argv:
    from exo.shared.models.model_cards import ModelCard  # noqa: E402
    card = asyncio.run(ModelCard.load(mid))
    print("card: id=%s storage=%.1f GB layers=%s hidden=%s engine=%s" % (card.model_id, card.storage_size.in_gb, card.n_layers, card.hidden_size, getattr(card, "engine", "?")))
found = resolve_existing_model(mid, card)
print("resolve_existing_model:", found)
path = build_model_path(mid)
print("build_model_path:", path)
ok = found is not None and Path(str(found)) == Path(str(path))
from exo.worker.engines.mlx.dsv41.load import _resolve_engram_dir, read_args  # noqa: E402
args = read_args(path)
eng = _resolve_engram_dir(path, args, None)
shards = sorted(p.name for p in Path(str(eng)).glob("model-*.safetensors"))
print("engram dir:", eng, shards)
ok = ok and len(shards) == 2
print("RESOLVECHECK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
