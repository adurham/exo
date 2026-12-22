#!/usr/bin/env bash
# Single-node Qwen4-MoE launch recipe with native MTP speculative decoding
# (EXO_SPECULATIVE=1 + EXO_QWEN4_DRAFT_MODEL) for Studio 1.
#
# What it does:
#   - launches one offline exo node from the dev checkout ($EXO_DIR) with the
#     Qwen4-MoE card built into resources/inference_model_cards/
#   - asks exo for a 1-node placement and creates the instance
#   - waits for the single runner to report Ready
#
# Note on topology: exo forces single-node placements to Pipeline + MlxRing
# (src/exo/master/placement.py: "single-node: force Pipeline/Ring").  The worker
# runs on one node, so initialize_mlx() is skipped (group=None) and the model is
# loaded on a single device — no Model.shard() call is involved.  Passing
# sharding=Pipeline below matches what placement will return.
#
# Model id setup: the checkpoint directory already exists at
#   ~/.exo/models/mlx-community--Qwen4-35B-A3B-oQ8e-mtp.REAL
# which is exactly ModelId("mlx-community/Qwen4-35B-A3B-oQ8e-mtp.REAL").normalize().
# The matching card is committed at
#   resources/inference_model_cards/mlx-community--Qwen4-35B-A3B-oQ8e-mtp.REAL.toml
# so no custom card or symlink is needed when running from this checkout.
#
# Do NOT run while the live exo cluster is still bound to 52415/52414/52413 on
# Studio 1. Stop the live cluster first (or override API_PORT/ZENOH_PORT/
# DISCOVERY_PORT and EXO_NAMESPACE), then run:
#   tools_qwen4/run_single_node_mtp.sh
#
# Speculative decoding:
#   EXO_SPECULATIVE=1 is set below. The Qwen4 MTP drafter directory defaults to
#   ~/.exo/models/qwen4-35b-a3b-oQ8e-mtp-drafter and can be overridden with
#   QWEN4_DRAFT_MODEL (exported as EXO_QWEN4_DRAFT_MODEL). Defaults: gamma=3
#   draft tokens per verify round, temp=0.0 (greedy), alpha=1.0. Use the plain
#   tools_qwen4/run_single_node.sh for the EXO_SPECULATIVE=0 baseline.
#
# Overridable env:
#   EXO_DIR (default: repo containing this script), LIVE_EXO_DIR, QWEN4_MODEL_ID,
#   QWEN4_DRAFT_MODEL, QWEN4_SPECULATIVE_GAMMA, EXO_SPECULATIVE_TEMP,
#   EXO_SPECULATIVE_ALPHA, API_PORT, ZENOH_PORT, DISCOVERY_PORT, EXO_NAMESPACE,
#   EXO_LOG, EXO_PID_FILE, READY_TIMEOUT, DRY_RUN=1 (preflight + print, no launch).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXO_DIR="${EXO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
LIVE_EXO_DIR="${LIVE_EXO_DIR:-$HOME/repos/exo}"
MODEL_ID="${QWEN4_MODEL_ID:-mlx-community/Qwen4-35B-A3B-oQ8e-mtp.REAL}"
MODEL_NORM="$(printf '%s' "$MODEL_ID" | sed 's#/#--#g')"
MODEL_DIR="${EXO_MODEL_DIR:-$HOME/.exo/models/$MODEL_NORM}"
CARD_PATH="$EXO_DIR/resources/inference_model_cards/$MODEL_NORM.toml"
DRAFT_DIR="${QWEN4_DRAFT_MODEL:-$HOME/.exo/models/qwen4-35b-a3b-oQ8e-mtp-drafter}"
GAMMA="${QWEN4_SPECULATIVE_GAMMA:-3}"
SPEC_TEMP="${EXO_SPECULATIVE_TEMP:-0.0}"
SPEC_ALPHA="${EXO_SPECULATIVE_ALPHA:-1.0}"
API_PORT="${API_PORT:-52415}"
ZENOH_PORT="${ZENOH_PORT:-52414}"
DISCOVERY_PORT="${DISCOVERY_PORT:-52413}"
NAMESPACE="${EXO_NAMESPACE:-QWEN4_MOE_SINGLE_MTP}"
LOG="${EXO_LOG:-$HOME/exo-qwen4-single-mtp.log}"
PID_FILE="${EXO_PID_FILE:-$HOME/exo-qwen4-single-mtp.pid}"
READY_TIMEOUT="${READY_TIMEOUT:-900}"
SHARDING="${QWEN4_SHARDING:-Pipeline}"
INSTANCE_META="${QWEN4_INSTANCE_META:-MlxRing}"
API="http://127.0.0.1:${API_PORT}"

say() { printf '%s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# ── preflight ───────────────────────────────────────────────────────────────
[ -d "$EXO_DIR/src/exo" ] || die "EXO_DIR does not look like an exo checkout: $EXO_DIR"
[ -d "$MODEL_DIR" ] || die "model directory missing: $MODEL_DIR (expected $MODEL_ID normalized to $MODEL_NORM)"
[ -f "$MODEL_DIR/model.safetensors.index.json" ] || die "model directory has no model.safetensors.index.json: $MODEL_DIR"
[ -f "$CARD_PATH" ] || die "Qwen4 model card missing: $CARD_PATH"
[ -d "$DRAFT_DIR" ] || die "MTP drafter directory missing: $DRAFT_DIR (set QWEN4_DRAFT_MODEL)"
[ -f "$DRAFT_DIR/config.json" ] || die "MTP drafter config missing: $DRAFT_DIR/config.json"
[ -f "$DRAFT_DIR/model.safetensors" ] || die "MTP drafter weights missing: $DRAFT_DIR/model.safetensors"
[ -d "$EXO_DIR/mlx-lm/mlx_lm" ] || die "mlx-lm submodule source missing: $EXO_DIR/mlx-lm (run: git -C '$EXO_DIR' submodule update --init mlx-lm)"
[ -f "$EXO_DIR/mlx-lm/mlx_lm/models/qwen4_exp_mtp.py" ] || die "mlx-lm Qwen4 MTP module missing: update the mlx-lm submodule (requires 9a8f286 or newer)"
# mlx_lm/_version.py is generated/gitignored; fresh checkouts need it before import.
if [ ! -f "$EXO_DIR/mlx-lm/mlx_lm/_version.py" ]; then
  mkdir -p "$EXO_DIR/mlx-lm/mlx_lm"
  printf "__version__ = '20261017.dev115+g9a8f28632'\n" > "$EXO_DIR/mlx-lm/mlx_lm/_version.py"
fi

# Prefer the checkout's own venv; otherwise reuse the live venv's compiled
# mlx/exo_rs while putting THIS checkout's Python sources first on PYTHONPATH.
if [ -x "$EXO_DIR/.venv/bin/python" ]; then
  PY="$EXO_DIR/.venv/bin/python"
else
  [ -x "$LIVE_EXO_DIR/.venv/bin/python" ] || die "no venv at $EXO_DIR/.venv or $LIVE_EXO_DIR/.venv"
  PY="$LIVE_EXO_DIR/.venv/bin/python"
  export PYTHONPATH="$EXO_DIR/src:$EXO_DIR/mlx-lm${PYTHONPATH:+:$PYTHONPATH}"
fi
if [ ! -f "$EXO_DIR/dashboard/build/index.html" ]; then
  if [ -f "$LIVE_EXO_DIR/dashboard/build/index.html" ]; then
    REL_DASH="$(python3 - "$LIVE_EXO_DIR/dashboard/build" <<'PY'
import os, sys
print(os.path.relpath(os.path.expanduser(sys.argv[1]), os.path.expanduser("~")))
PY
)"
    export EXO_DASHBOARD_DIR="${EXO_DASHBOARD_DIR:-$REL_DASH}"
  else
    die "dashboard build missing at $EXO_DIR/dashboard/build (and no fallback at $LIVE_EXO_DIR/dashboard/build)"
  fi
fi

# Verify imports resolve to this checkout (guards against a live-checkout .pth winning).
"$PY" - "$EXO_DIR" "$DRAFT_DIR" <<'PY'
import json
import pathlib
import sys

exo_dir, draft_dir = sys.argv[1], sys.argv[2]
import exo, mlx_lm  # noqa: F401
import mlx_lm.models.qwen4_moe as q
import mlx_lm.models.qwen4_exp_mtp as mtp
from exo.worker.engines.mlx.speculative.qwen4_mtp import (  # noqa: F401
    build_qwen4_mtp_generator,
)
if not exo.__file__.startswith(exo_dir):
    raise SystemExit(f"exo resolved to {exo.__file__}, expected under {exo_dir}")
if not mlx_lm.__file__.startswith(exo_dir):
    raise SystemExit(f"mlx_lm resolved to {mlx_lm.__file__}, expected under {exo_dir}")
if not hasattr(q.Model, "shard"):
    raise SystemExit("mlx_lm.models.qwen4_moe.Model.shard missing (mlx-lm not at ce493bc?)")
if not hasattr(mtp, "Model") or not hasattr(mtp, "Qwen4VerifyTransaction"):
    raise SystemExit("mlx_lm.models.qwen4_exp_mtp incomplete (mlx-lm not at f639a92?)")
cfg = json.loads((pathlib.Path(draft_dir) / "config.json").read_text())
if cfg.get("model_type") != "qwen4_exp_mtp":
    raise SystemExit(
        f"unexpected drafter model_type={cfg.get('model_type')!r} in {draft_dir}"
    )
PY

if curl -sf --max-time 2 "$API/state" >/dev/null 2>&1; then
  die "something already answers at $API/state (live exo cluster?). Stop it first, or override API_PORT/ZENOH_PORT/DISCOVERY_PORT and EXO_NAMESPACE."
fi
if command -v lsof >/dev/null 2>&1 && lsof -nP -iTCP:"$API_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  die "TCP port $API_PORT is already listening on this machine. Stop the live cluster or override API_PORT."
fi

say "EXO_DIR=$EXO_DIR"
say "MODEL_ID=$MODEL_ID  (dir: $MODEL_DIR)"
say "MTP drafter dir=$DRAFT_DIR (gamma=$GAMMA temp=$SPEC_TEMP alpha=$SPEC_ALPHA)"
say "python=$PY"
say "dashboard_dir=${EXO_DASHBOARD_DIR:-$EXO_DIR/dashboard/build}"
say "api=http://127.0.0.1:$API_PORT namespace=$NAMESPACE sharding=$SHARDING instance_meta=$INSTANCE_META min_nodes=1"
if [ "${DRY_RUN:-0}" = "1" ]; then
  say "DRY_RUN=1: preflight passed; not launching exo or creating an instance."
  exit 0
fi

# ── launch exo (single node, master, offline) ───────────────────────────────
cd "$EXO_DIR"
export EXO_OFFLINE=true
export EXO_SPECULATIVE=1
export EXO_QWEN4_DRAFT_MODEL="$DRAFT_DIR"
export EXO_QWEN4_SPECULATIVE_GAMMA="$GAMMA"
export EXO_SPECULATIVE_TEMP="$SPEC_TEMP"
export EXO_SPECULATIVE_ALPHA="$SPEC_ALPHA"
export EXO_ZENOH_NAMESPACE="$NAMESPACE"
export EXO_DISCOVERY_UNICAST_PEERS=""
export EXO_DISCOVERY_PEERS=""
: >> "$LOG"
nohup "$PY" -m exo -v --force-master --offline \
  --api-port "$API_PORT" --zenoh-port "$ZENOH_PORT" --discovery-port "$DISCOVERY_PORT" \
  --namespace "$NAMESPACE" >> "$LOG" 2>&1 &
echo $! > "$PID_FILE"
say "launched exo pid $(cat "$PID_FILE"); log: $LOG"

# ── wait for the node to join ───────────────────────────────────────────────
CLUSTER_READY=0
TRIES=$(( READY_TIMEOUT / 2 ))
for _ in $(seq 1 "$TRIES"); do
  STATE="$(curl -s --max-time 2 "$API/state" 2>/dev/null || true)"
  if [ -n "$STATE" ]; then
    NODE_COUNT="$(printf '%s' "$STATE" | jq -r '.topology.nodes | length' 2>/dev/null || echo 0)"
    IDENT_COUNT="$(printf '%s' "$STATE" | jq -r '.nodeIdentities | length' 2>/dev/null || echo 0)"
    if [ "${NODE_COUNT:-0}" -ge 1 ] && [ "${IDENT_COUNT:-0}" -ge 1 ]; then
      CLUSTER_READY=1
      break
    fi
  fi
  sleep 2
done
[ "$CLUSTER_READY" = 1 ] || { tail -n 40 "$LOG" >&2 || true; die "cluster did not stabilize within ${READY_TIMEOUT}s"; }
say "cluster healthy: nodes=$(curl -s "$API/state" | jq -r '.topology.nodes | length') identities=$(curl -s "$API/state" | jq -r '.nodeIdentities | length')"

# ── create the instance (two-step: placement -> POST /instance) ─────────────
PLACEMENT_RAW="$(curl -sS -w '\n%{http_code}' -G "$API/instance/placement" \
  --data-urlencode "model_id=$MODEL_ID" \
  --data-urlencode "sharding=$SHARDING" \
  --data-urlencode "instance_meta=$INSTANCE_META" \
  --data-urlencode "min_nodes=1")"
PLACEMENT_CODE="$(printf '%s\n' "$PLACEMENT_RAW" | tail -n1)"
PLACEMENT_BODY="$(printf '%s\n' "$PLACEMENT_RAW" | sed '$d')"
if [ "$PLACEMENT_CODE" -lt 200 ] || [ "$PLACEMENT_CODE" -ge 300 ]; then
  die "placement failed (HTTP $PLACEMENT_CODE): $(printf '%s' "$PLACEMENT_BODY" | jq -r '.detail // .error.message // .' 2>/dev/null || printf '%s' "$PLACEMENT_BODY")"
fi
PAYLOAD="$(printf '%s' "$PLACEMENT_BODY" | jq -c '{instance: .}')"
CREATE_RAW="$(curl -sS -w '\n%{http_code}' -X POST "$API/instance" -H 'Content-Type: application/json' -d "$PAYLOAD")"
CREATE_CODE="$(printf '%s\n' "$CREATE_RAW" | tail -n1)"
CREATE_BODY="$(printf '%s\n' "$CREATE_RAW" | sed '$d')"
if [ "$CREATE_CODE" -lt 200 ] || [ "$CREATE_CODE" -ge 300 ]; then
  die "POST /instance failed (HTTP $CREATE_CODE): $(printf '%s' "$CREATE_BODY" | jq -r '.detail // .error.message // .' 2>/dev/null || printf '%s' "$CREATE_BODY")"
fi
say "instance created: $(printf '%s' "$CREATE_BODY" | jq -r '.message // "ok"' 2>/dev/null || echo ok)"

# ── wait for runner Ready ───────────────────────────────────────────────────
RUNNER_READY=0
for _ in $(seq 1 "$TRIES"); do
  READY_COUNT="$(curl -s --max-time 2 "$API/state" 2>/dev/null | jq -r --arg m "$MODEL_ID" '
    . as $root
    | [ $root.instances | to_entries[]
        | select((.value.MlxRingInstance.shardAssignments.modelId // .value.MlxJacclInstance.shardAssignments.modelId) == $m)
        | ((.value.MlxRingInstance.shardAssignments.runnerToShard // .value.MlxJacclInstance.shardAssignments.runnerToShard) | keys[]) as $rid
        | $root.runners[$rid] | select(.RunnerReady? != null) ] | length' 2>/dev/null || echo 0)"
  if [ "${READY_COUNT:-0}" -ge 1 ]; then
    RUNNER_READY=1
    break
  fi
  sleep 2
done
[ "$RUNNER_READY" = 1 ] || { tail -n 60 "$LOG" >&2 || true; die "runner did not become Ready within ${READY_TIMEOUT}s"; }
say "runner READY (1/1). Qwen4-MoE with MTP speculation is served at $API (watch for [QWEN4 MTP ACCEPT] in $LOG)"

cat <<EOF

Test chat completion (no thinking; Qwen4 defaults to thinking otherwise):
  curl -s $API/v1/chat/completions -H 'Content-Type: application/json' -d '{
    "model": "$MODEL_ID",
    "messages": [{"role": "user", "content": "Say hello in one word."}],
    "max_tokens": 32,
    "enable_thinking": false,
    "temperature": 0
  }'

Stop this single-node exo:
  kill \$(cat "$PID_FILE")
EOF
