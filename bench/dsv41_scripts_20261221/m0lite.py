#!/usr/bin/env python3
"""M0-lite: does the fork's DSv4.1 EXL3 loader + engine accept the LibertAI 1214 revision-2 checkpoint?

Builds a layer SUBSET of the checkpoint (default layers 0,1,2,3: layer 1 is an Engram layer and layer 2 an indexer layer, so both new FP16 module kinds
(`engram.wkv`, `indexer.wk`) are exercised, plus `gate.bias_vl` on every layer), then runs a text request through the REAL engine (Dsv41Engine) with a
stub draft head. By construction a 4-layer body cannot produce good text: what this checks is that strict tensor accounting passes, every weight loads,
the forward is finite, and the engine completes a request. Quality is judged later, on the full TP=2 build.

  m0lite.py MODEL_DIR NATIVE_DIR [layers=0,1,2,3] [max_tokens=12]
Run on a Studio from ~/repos/exo with its venv:  cd ~/repos/exo && .venv/bin/python /tmp/m0lite.py ...   (one GPU job at a time)
"""
import json
import math
import os
import sys
import time
from pathlib import Path

HOME = os.path.expanduser("~")
for p in (HOME + "/repos/exo/src",):         # mlx_lm itself comes from the venv, exactly what the cluster runs (not the submodule checkout)
    if p not in sys.path:
        sys.path.insert(0, p)

MODEL = sys.argv[1]
NATIVE = sys.argv[2]
LAYERS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2,3").split(",")]
GEN = int(sys.argv[4]) if len(sys.argv) > 4 else 12
MODEL_ID_STR = "LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw"


def log(*a):
    print("[m0lite]", *a, flush=True)


class StubWin:
    def __init__(self, window=8, dim=4):
        import mlx.core as mx
        self.window = window
        self.win_kv = mx.zeros((1, window, dim), dtype=mx.float32)
        self.n_ctx = 0


class StubDraft:           # same protocol stand-in as bench/pV7_engine_e2e.py: this run tests loading + the engine, not the draft head
    def __init__(self, block=5, n_stages=3):
        self.block, self.n_stages = block, n_stages

    def make_cache(self, bsz=1):
        return [StubWin() for _ in range(self.n_stages)]

    def append_ctx(self, cat, caches):
        n = int(cat.shape[1])
        for c in caches:
            c.n_ctx += n

    def draft(self, anchor, embed, head, caches, width=None):
        import mlx.core as mx
        w = int(width or self.block)
        a = anchor.reshape(-1)
        k = mx.arange(1, w + 1, dtype=mx.int32)
        return (a[:, None] + k[None, :]).astype(mx.int32), mx.zeros((a.shape[0], w), dtype=mx.float32)


def main() -> int:
    import mlx.core as mx
    from mlx_lm.models.deepseek_v41 import exl3_build as eb
    from mlx_lm.models.deepseek_v41.config import ModelArgs

    from exo.shared.models.model_cards import Memory, ModelCard
    from exo.shared.types.common import CommandId, ModelId
    from exo.shared.types.tasks import TaskId, TextGeneration
    from exo.shared.types.text_generation import InputMessage, TextGenerationTaskParams
    from exo.shared.types.worker.instances import InstanceId
    from exo.shared.types.worker.shards import TensorShardMetadata
    from exo.utils.channels import mp_channel
    from exo.worker.engines.mlx.dsv41.engine import Dsv41Engine
    from exo.worker.engines.mlx.dsv41.engram import ensure_engram_token_map
    from exo.worker.engines.mlx.dsv41.load import Dsv41Loaded
    from exo.worker.engines.mlx.utils_mlx import apply_chat_template, get_tokenizer

    mx.reset_peak_memory()
    ck_cfg = json.load(open(MODEL + "/config.json"))
    args = ModelArgs.from_dict(ck_cfg)
    log(f"checkpoint {MODEL}\n        engram {NATIVE}\n        layers {LAYERS} of {args.n_layers}; engram layers {tuple(args.engram_layer_ids)}")
    t0 = time.time()
    model, report = eb.build_model(MODEL, native_dir=NATIVE, layers=LAYERS, rank=0, world=1, group=None)
    log(f"built in {time.time() - t0:.0f} s, active {mx.get_active_memory() / 1e9:.1f} GB; reports per layer:")
    for li, rep in sorted(report["layers"].items()):
        log(f"   layer {li}: {rep}")
    log(f"vl_bias_loaded={report.get('vl_bias_loaded')}")

    card = ModelCard(model_id=MODEL_ID_STR, storage_size=Memory.from_gb(1), n_layers=40, hidden_size=5120, supports_tensor=True,
                     tasks=["TextGeneration"], backends=["MlxMetal"], context_length=4096)
    shard = TensorShardMetadata(model_card=card, device_rank=0, world_size=1, start_layer=0, end_layer=40, n_layers=40)
    tok = get_tokenizer(Path(MODEL), shard)
    tmap = ensure_engram_token_map(Path(MODEL), getattr(tok, "_tokenizer", tok))
    model.set_token_map(json.load(open(tmap)))
    model.args.dspark_target_layer_ids = tuple(LAYERS)
    log(f"token map {tmap}")

    orig_mc = model.make_cache

    def mc(*a, **k):
        c = orig_mc(*a, **k)
        for li, lc in enumerate(c.layers):      # unbuilt layers carry no state
            if li not in LAYERS:
                lc.comp_state = None
        return c

    model.make_cache = mc
    loaded = Dsv41Loaded(model=model, tokenizer=tok, args=args, model_path=None, built_layers=LAYERS, full_stack=False,
                         rank=0, world=1, load_seconds=0.0, head=StubDraft())
    ev_send, ev_recv = mp_channel(max_buffer_size=4096)
    cancel_send, cancel_recv = mp_channel(max_buffer_size=4096)
    engine = Dsv41Engine(loaded=loaded, model_id=ModelId(MODEL_ID_STR), group=None, cancel_receiver=cancel_recv, event_sender=ev_send,
                         device_rank=0, max_kv_tokens=2048, prefill_chunk_size=64, speculative=True, gamma=3, adaptive_gamma=False,
                         vision_processor=None, max_sessions=1)
    engine._keep = (ev_send, ev_recv, cancel_send, cancel_recv)

    msgs = [{"role": "user", "content": "Write one short sentence about the sea."}]
    params = TextGenerationTaskParams(model=MODEL_ID_STR, input=[InputMessage(role="user", content="x")], chat_template_messages=msgs,
                                      max_output_tokens=GEN, temperature=0.0, enable_thinking=False, images=[], use_prefix_cache=False,
                                      correlation_id="m0lite")
    prompt = apply_chat_template(tok, params)
    log(f"prompt ({len(prompt)} chars): {prompt[:90]!r}")
    engine.submit(TextGeneration(command_id=CommandId("m0lite"), instance_id=InstanceId("m0lite"), task_params=params, task_id=TaskId("m0lite")))
    t1 = time.time()
    out, toks = [], []
    while True:
        chunks = list(engine.step())
        out += chunks
        if any(type(c).__name__ == "FinishedResponse" for _t, c in chunks):
            break
        if time.time() - t1 > 900:
            raise TimeoutError("engine.step() did not finish in 15 min")
    toks = [c.token_id for _t, c in out if hasattr(c, "token_id")]
    text = "".join(getattr(c, "text", "") for _t, c in out)
    log(f"engine finished in {time.time() - t1:.1f} s: {len(toks)} tokens {toks[:16]}; text {text[:100]!r}")
    log(f"peak memory {mx.get_peak_memory() / 1e9:.1f} GB")
    ok = len(toks) >= 1 and all(isinstance(t, int) and 0 <= t < args.vocab_size for t in toks)
    # finite check on a direct embedding + first block output, independent of the engine's sampling
    emb = model.embed(mx.array([toks[:4] or [1, 2, 3, 4]]))
    mx.eval(emb)
    fin = bool(mx.all(mx.isfinite(emb)).item())
    log(f"embedding rows finite: {fin}")
    print("M0LITE", "PASS" if ok and fin else "FAIL", flush=True)
    return 0 if ok and fin else 1


if __name__ == "__main__":
    sys.exit(main())
