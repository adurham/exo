#!/usr/bin/env bash
# Two-node Qwen4-MoE TP=2 launch recipe: Studio 1 (local, API/master) + Studio 2
# (remote over ssh), Tensor sharding over MlxJaccl (RDMA).
#
# What it does:
#   1. rsyncs the dev checkout $EXO_DIR to the remote node (unless it is the live
#      ~/repos/exo checkout or SYNC_CODE=0); never touches ~/repos/exo itself.
#   2. launches offline exo on both Studios from THIS checkout's Python sources,
#      using each node's existing live venv for compiled mlx/exo_rs/deps
#      (PYTHONPATH puts the dev checkout first; the live repo itself is untouched).
#   3. waits for both nodes, asks for a 2-node Tensor/MlxJaccl placement, creates
#      the instance, waits for both runners Ready, and prints a chat curl.
#
# Topology: 2 nodes => sharding=Tensor, instance_meta=MlxJaccl, min_nodes=2.
# exo then calls Qwen4MoeShardingStrategy -> mlx_lm qwen4_moe.Model.shard(group).
#
# Model id setup: both Studios already have
#   ~/.exo/models/mlx-community--Qwen4-35B-A3B-oQ8e-mtp.REAL
# and the card is committed in this checkout at
#   resources/inference_model_cards/mlx-community--Qwen4-35B-A3B-oQ8e-mtp.REAL.toml
# so no symlink/custom card is needed.
#
# Do NOT run while the live exo cluster is still using 52415/52414/52413 on
# either Studio. Stop the live cluster first (or override ports + namespace),
# then run on Studio 1:
#   tools_qwen4/run_tp2.sh
#
# Overridable env:
#   EXO_DIR, LIVE_EXO_DIR, REMOTE_NODE (default macstudio-m4-2), REMOTE_EXO_DIR,
#   QWEN4_MODEL_ID, API_PORT, ZENOH_PORT, DISCOVERY_PORT, EXO_NAMESPACE,
#   EXO_LOG_LOCAL, EXO_LOG_REMOTE, EXO_PID_LOCAL, EXO_PID_REMOTE,
#   SYNC_CODE=auto|0|1, READY_TIMEOUT, DRY_RUN=1.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXO_DIR="${EXO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
LIVE_EXO_DIR="${LIVE_EXO_DIR:-$HOME/repos/exo}"
REMOTE="${REMOTE_NODE:-macstudio-m4-2}"
REMOTE_EXO_DIR="${REMOTE_EXO_DIR:-$EXO_DIR}"
MODEL_ID="${QWEN4_MODEL_ID:-mlx-community/Qwen4-35B-A3B-oQ8e-mtp.REAL}"
MODEL_NORM="$(printf '%s' "$MODEL_ID" | sed 's#/#--#g')"
LOCAL_MODEL_DIR="${EXO_MODEL_DIR:-$HOME/.exo/models/$MODEL_NORM}"
CARD_PATH="$EXO_DIR/resources/inference_model_cards/$MODEL_NORM.toml"
API_PORT="${API_PORT:-52415}"
ZENOH_PORT="${ZENOH_PORT:-52414}"
DISCOVERY_PORT="${DISCOVERY_PORT:-52413}"
NAMESPACE="${EXO_NAMESPACE:-QWEN4_MOE_DEV}"
LOG_LOCAL="${EXO_LOG_LOCAL:-$HOME/exo-qwen4-tp2-node1.log}"
LOG_REMOTE="${EXO_LOG_REMOTE:-$HOME/exo-qwen4-tp2-node2.log}"
PID_LOCAL="${EXO_PID_LOCAL:-$HOME/exo-qwen4-tp2-node1.pid}"
PID_REMOTE="${EXO_PID_REMOTE:-$HOME/exo-qwen4-tp2-node2.pid}"
READY_TIMEOUT="${READY_TIMEOUT:-1200}"
API="http://127.0.0.1:${API_PORT}"

say() { printf '%s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# ── local preflight ─────────────────────────────────────────────────────────
[ -d "$EXO_DIR/src/exo" ] || die "EXO_DIR does not look like an exo checkout: $EXO_DIR"
[ -d "$LOCAL_MODEL_DIR" ] || die "local model dir missing: $LOCAL_MODEL_DIR"
[ -f "$LOCAL_MODEL_DIR/model.safetensors.index.json" ] || die "local model dir has no model.safetensors.index.json: $LOCAL_MODEL_DIR"
[ -f "$CARD_PATH" ] || die "Qwen4 model card missing: $CARD_PATH"
[ -d "$EXO_DIR/mlx-lm/mlx_lm" ] || die "mlx-lm submodule source missing: $EXO_DIR/mlx-lm"
if [ ! -f "$EXO_DIR/mlx-lm/mlx_lm/_version.py" ]; then
  mkdir -p "$EXO_DIR/mlx-lm/mlx_lm"
  printf "__version__ = '20261017.dev111+gce493bceb'\n" > "$EXO_DIR/mlx-lm/mlx_lm/_version.py"
fi

[ -x "$LIVE_EXO_DIR/.venv/bin/python" ] || die "no python at $LIVE_EXO_DIR/.venv/bin/python"
PY="$LIVE_EXO_DIR/.venv/bin/python"
[ -f "$LIVE_EXO_DIR/dashboard/build/index.html" ] || die "dashboard build missing: $LIVE_EXO_DIR/dashboard/build/index.html"
REL_DASH="$(python3 - "$LIVE_EXO_DIR/dashboard/build" <<'PY'
import os, sys
print(os.path.relpath(os.path.expanduser(sys.argv[1]), os.path.expanduser("~")))
PY
)"

export PYTHONPATH="$EXO_DIR/src:$EXO_DIR/mlx-lm${PYTHONPATH:+:$PYTHONPATH}"
export EXO_DASHBOARD_DIR="${EXO_DASHBOARD_DIR:-$REL_DASH}"
"$PY" - "$EXO_DIR" <<'PY'
import sys
exo_dir = sys.argv[1]
import exo, mlx_lm  # noqa: F401
import mlx_lm.models.qwen4_moe as q
if not exo.__file__.startswith(exo_dir):
    raise SystemExit(f"exo resolved to {exo.__file__}, expected under {exo_dir}")
if not mlx_lm.__file__.startswith(exo_dir):
    raise SystemExit(f"mlx_lm resolved to {mlx_lm.__file__}, expected under {exo_dir}")
if not hasattr(q.Model, "shard"):
    raise SystemExit("mlx_lm.models.qwen4_moe.Model.shard missing (mlx-lm not at ce493bc?)")
PY

if curl -sf --max-time 2 "$API/state" >/dev/null 2>&1; then
  die "something already answers at $API/state on this node (live exo cluster?). Stop it first, or override ports/namespace."
fi

# ── ssh / remote preflight ──────────────────────────────────────────────────
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10)
ssh_remote() { ssh "${SSH_OPTS[@]}" "$REMOTE" "$@"; }
ssh_remote "test -x '$LIVE_EXO_DIR/.venv/bin/python'" || die "remote $REMOTE has no python at $LIVE_EXO_DIR/.venv/bin/python"
ssh_remote "test -d \"\$HOME/.exo/models/$MODEL_NORM\" && test -f \"\$HOME/.exo/models/$MODEL_NORM/model.safetensors.index.json\"" \
  || die "remote $REMOTE is missing model dir ~/.exo/models/$MODEL_NORM"
ssh_remote "test -f '$LIVE_EXO_DIR/dashboard/build/index.html'" || die "remote $REMOTE missing dashboard build at $LIVE_EXO_DIR/dashboard/build"
if ssh_remote "curl -sf --max-time 2 http://127.0.0.1:$API_PORT/state >/dev/null 2>&1"; then
  die "something already answers on $REMOTE port $API_PORT (live exo cluster?). Stop it first, or override ports/namespace."
fi

resolve_ts_ip_local() {
  local ip=""
  if [ -x /opt/homebrew/opt/tailscale/bin/tailscale ]; then
    ip="$(/opt/homebrew/opt/tailscale/bin/tailscale ip -4 2>/dev/null | head -1 || true)"
  fi
  [ -n "$ip" ] || ip="$(ipconfig getifaddr en0 2>/dev/null || true)"
  printf '%s' "$ip"
}
resolve_ts_ip_remote() {
  local ip=""
  ip="$(ssh_remote "/opt/homebrew/opt/tailscale/bin/tailscale ip -4 2>/dev/null | head -1" 2>/dev/null | tr -d '\r\n' || true)"
  [ -n "$ip" ] || ip="$(ssh_remote "ipconfig getifaddr en0" 2>/dev/null | tr -d '\r\n' || true)"
  printf '%s' "$ip"
}
IP_LOCAL="$(resolve_ts_ip_local)"
IP_REMOTE="$(resolve_ts_ip_remote)"
[ -n "$IP_LOCAL" ] || die "could not resolve local discovery IP"
[ -n "$IP_REMOTE" ] || die "could not resolve $REMOTE discovery IP"
[ "$IP_LOCAL" != "$IP_REMOTE" ] || die "local and remote discovery IP are identical ($IP_LOCAL) — is REMOTE_NODE right?"

say "local:  $EXO_DIR  (api $API, discovery ip $IP_LOCAL)"
say "remote: $REMOTE:$REMOTE_EXO_DIR  (discovery ip $IP_REMOTE)"
say "MODEL_ID=$MODEL_ID  (dir: $HOME/.exo/models/$MODEL_NORM)"
say "namespace=$NAMESPACE sharding=Tensor instance_meta=MlxJaccl min_nodes=2"

if [ "${DRY_RUN:-0}" = "1" ]; then
  say "DRY_RUN=1: local + remote preflight passed; not syncing, launching, or creating an instance."
  exit 0
fi

# ── sync checkout to Studio 2 (unless using the live checkout) ──────────────
if [ "${SYNC_CODE:-auto}" = "auto" ]; then
  if [ "$(cd "$EXO_DIR" && pwd -P)" = "$(cd "$LIVE_EXO_DIR" 2>/dev/null && pwd -P || true)" ]; then
    SYNC_CODE=0
  else
    SYNC_CODE=1
  fi
fi
if [ "$SYNC_CODE" = "1" ]; then
  say "rsyncing $EXO_DIR -> $REMOTE:$REMOTE_EXO_DIR"
  ssh_remote "mkdir -p '$REMOTE_EXO_DIR'"
  rsync -az --delete \
    --exclude '/.git' --exclude '/.venv' --exclude '/mlx' --exclude '/dashboard/build' \
    --exclude '/rust/exo_rs/target' --exclude '/tmp' --exclude '/node_modules' \
    --exclude '__pycache__' --exclude '.pytest_cache' --exclude '*.pyc' \
    "$EXO_DIR/" "$REMOTE:$REMOTE_EXO_DIR/"
  if ! ssh_remote "test -f '$REMOTE_EXO_DIR/mlx-lm/mlx_lm/_version.py'"; then
    ssh_remote "mkdir -p '$REMOTE_EXO_DIR/mlx-lm/mlx_lm' && printf \"__version__ = '20261017.dev111+gce493bceb'\\\\n\" > '$REMOTE_EXO_DIR/mlx-lm/mlx_lm/_version.py'"
  fi
else
  say "SYNC_CODE=0: using existing checkout on $REMOTE:$REMOTE_EXO_DIR"
fi
# Verify the remote checkout imports the intended exo/mlx_lm and has Qwen4 shard().
ssh_remote "env PYTHONPATH='$REMOTE_EXO_DIR/src:$REMOTE_EXO_DIR/mlx-lm' EXO_DASHBOARD_DIR='$REL_DASH' '$PY' - '$REMOTE_EXO_DIR'" <<'PY' || die "remote import preflight failed"
import sys
exo_dir = sys.argv[1]
import exo, mlx_lm
import mlx_lm.models.qwen4_moe as q
if not exo.__file__.startswith(exo_dir):
    raise SystemExit(f"remote exo resolved to {exo.__file__}, expected under {exo_dir}")
if not mlx_lm.__file__.startswith(exo_dir):
    raise SystemExit(f"remote mlx_lm resolved to {mlx_lm.__file__}, expected under {exo_dir}")
if not hasattr(q.Model, "shard"):
    raise SystemExit("remote mlx_lm.models.qwen4_moe.Model.shard missing")
PY

# ── launch exo on both nodes ────────────────────────────────────────────────
cd "$EXO_DIR"
export EXO_OFFLINE=true
export EXO_SPECULATIVE=0
export EXO_ZENOH_NAMESPACE="$NAMESPACE"
export EXO_DISCOVERY_UNICAST_PEERS="$IP_REMOTE:$DISCOVERY_PORT"
export EXO_DISCOVERY_PEERS=""
: >> "$LOG_LOCAL"
nohup "$PY" -m exo -v --force-master --offline \
  --api-port "$API_PORT" --zenoh-port "$ZENOH_PORT" --discovery-port "$DISCOVERY_PORT" \
  --namespace "$NAMESPACE" >> "$LOG_LOCAL" 2>&1 &
echo $! > "$PID_LOCAL"
say "launched local exo (Studio 1) pid $(cat "$PID_LOCAL"); log: $LOG_LOCAL"

ssh_remote "bash -s" <<EOF
set -euo pipefail
cd '$REMOTE_EXO_DIR'
export PYTHONPATH='$REMOTE_EXO_DIR/src:$REMOTE_EXO_DIR/mlx-lm'
export EXO_DASHBOARD_DIR='$REL_DASH'
export EXO_OFFLINE=true
export EXO_SPECULATIVE=0
export EXO_ZENOH_NAMESPACE='$NAMESPACE'
export EXO_DISCOVERY_UNICAST_PEERS='$IP_LOCAL:$DISCOVERY_PORT'
export EXO_DISCOVERY_PEERS=''
: >> '$LOG_REMOTE'
nohup '$PY' -m exo -v --offline \\
  --api-port '$API_PORT' --zenoh-port '$ZENOH_PORT' --discovery-port '$DISCOVERY_PORT' \\
  --namespace '$NAMESPACE' >> '$LOG_REMOTE' 2>&1 &
echo \$! > '$PID_REMOTE'
EOF
say "launched remote exo (Studio 2) pid file: $REMOTE:$PID_REMOTE; log: $LOG_REMOTE"

# ── wait for both nodes to join ─────────────────────────────────────────────
TRIES=$(( READY_TIMEOUT / 2 ))
CLUSTER_READY=0
for _ in $(seq 1 "$TRIES"); do
  STATE="$(curl -s --max-time 2 "$API/state" 2>/dev/null || true)"
  if [ -n "$STATE" ]; then
    NODE_COUNT="$(printf '%s' "$STATE" | jq -r '.topology.nodes | length' 2>/dev/null || echo 0)"
    IDENT_COUNT="$(printf '%s' "$STATE" | jq -r '.nodeIdentities | length' 2>/dev/null || echo 0)"
    if [ "${NODE_COUNT:-0}" -ge 2 ] && [ "${IDENT_COUNT:-0}" -ge 2 ]; then
      CLUSTER_READY=1
      break
    fi
  fi
  sleep 2
done
[ "$CLUSTER_READY" = 1 ] || { tail -n 40 "$LOG_LOCAL" >&2 || true; ssh_remote "tail -n 40 '$LOG_REMOTE'" >&2 || true; die "cluster did not reach 2 nodes within ${READY_TIMEOUT}s"; }
say "cluster healthy: nodes=$(curl -s "$API/state" | jq -r '.topology.nodes | length') identities=$(curl -s "$API/state" | jq -r '.nodeIdentities | length')"

# ── create the instance (Tensor / MlxJaccl / 2 nodes) ───────────────────────
EXISTING="$(curl -s "$API/state" | jq -r --arg m "$MODEL_ID" '[.. | objects | select(has("shardAssignments")) | select(.shardAssignments.modelId == $m)] | length' 2>/dev/null || echo 0)"
if [ "${EXISTING:-0}" -ge 1 ]; then
  say "instance for $MODEL_ID already exists; waiting for Ready"
else
  PLACEMENT_RAW="$(curl -sS -w '\n%{http_code}' -G "$API/instance/placement" \
    --data-urlencode "model_id=$MODEL_ID" \
    --data-urlencode "sharding=Tensor" \
    --data-urlencode "instance_meta=MlxJaccl" \
    --data-urlencode "min_nodes=2")"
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
fi

# ── wait for both runners Ready ─────────────────────────────────────────────
RUNNER_READY=0
for _ in $(seq 1 "$TRIES"); do
  READY_COUNT="$(curl -s --max-time 2 "$API/state" 2>/dev/null | jq -r --arg m "$MODEL_ID" '
    . as $root
    | [ $root.instances | to_entries[]
        | select((.value.MlxRingInstance.shardAssignments.modelId // .value.MlxJacclInstance.shardAssignments.modelId) == $m)
        | ((.value.MlxRingInstance.shardAssignments.runnerToShard // .value.MlxJacclInstance.shardAssignments.runnerToShard) | keys[]) as $rid
        | $root.runners[$rid] | select(.RunnerReady? != null) ] | length' 2>/dev/null || echo 0)"
  if [ "${READY_COUNT:-0}" -ge 2 ]; then
    RUNNER_READY=1
    break
  fi
  sleep 2
done
[ "$RUNNER_READY" = 1 ] || { tail -n 60 "$LOG_LOCAL" >&2 || true; ssh_remote "tail -n 60 '$LOG_REMOTE'" >&2 || true; die "runners did not become Ready (2/2) within ${READY_TIMEOUT}s"; }
say "runners READY (2/2). Qwen4-MoE TP=2 is served at $API"

cat <<EOF

Test chat completion (no thinking; Qwen4 defaults to thinking otherwise):
  curl -s $API/v1/chat/completions -H 'Content-Type: application/json' -d '{
    "model": "$MODEL_ID",
    "messages": [{"role": "user", "content": "Say hello in one word."}],
    "max_tokens": 32,
    "enable_thinking": false,
    "temperature": 0
  }'

Stop both nodes:
  kill \$(cat "$PID_LOCAL") ; ssh $REMOTE 'kill \$(cat "$PID_REMOTE")'
EOF
