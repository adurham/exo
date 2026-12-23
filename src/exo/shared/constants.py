import os
import sys
from pathlib import Path

from exo.utils.dashboard_path import find_dashboard, find_resources

_EXO_HOME_ENV = os.environ.get("EXO_HOME", None)


def _get_xdg_dir(env_var: str, fallback: str) -> Path:
    """Get XDG directory, prioritising EXO_HOME environment variable if its set. On non-Linux platforms, default to ~/.exo."""

    if _EXO_HOME_ENV is not None:
        return Path.home() / _EXO_HOME_ENV

    if sys.platform != "linux":
        return Path.home() / ".exo"

    xdg_value = os.environ.get(env_var, None)
    if xdg_value is not None:
        return Path(xdg_value) / "exo"
    return Path.home() / fallback / "exo"


EXO_CONFIG_HOME = _get_xdg_dir("XDG_CONFIG_HOME", ".config")
EXO_DATA_HOME = _get_xdg_dir("XDG_DATA_HOME", ".local/share")
EXO_CACHE_HOME = _get_xdg_dir("XDG_CACHE_HOME", ".cache")

# Default models directory (always included as first entry in writable dirs)
_EXO_DEFAULT_MODELS_DIR_ENV = os.environ.get("EXO_DEFAULT_MODELS_DIR", None)
EXO_DEFAULT_MODELS_DIR = (
    Path(_EXO_DEFAULT_MODELS_DIR_ENV).expanduser()
    if _EXO_DEFAULT_MODELS_DIR_ENV is not None
    else EXO_DATA_HOME / "models"
)


def _parse_colon_dirs(env_var: str) -> tuple[Path, ...]:
    raw = os.environ.get(env_var, None)
    if raw is None:
        return ()
    return tuple(Path(p).expanduser() for p in raw.split(":") if p)


# Read-only model directories (colon-separated). Never written to or deleted from.
_EXO_MODELS_READ_ONLY_DIRS_ENV = _parse_colon_dirs("EXO_MODELS_READ_ONLY_DIRS")
# Writable model directories (colon-separated). Default dir is always prepended.
_EXO_MODELS_DIRS_ENV = _parse_colon_dirs("EXO_MODELS_DIRS")

# If a directory appears in both lists, treat it as read-only.
_read_only_set = frozenset(_EXO_MODELS_READ_ONLY_DIRS_ENV)
EXO_MODELS_DIRS: tuple[Path, ...] = tuple(
    d
    for d in (EXO_DEFAULT_MODELS_DIR, *_EXO_MODELS_DIRS_ENV)
    if d not in _read_only_set
)
EXO_MODELS_READ_ONLY_DIRS: tuple[Path, ...] = _EXO_MODELS_READ_ONLY_DIRS_ENV

_RESOURCES_DIR_ENV = os.environ.get("EXO_RESOURCES_DIR", None)
RESOURCES_DIR = (
    find_resources() if _RESOURCES_DIR_ENV is None else Path.home() / _RESOURCES_DIR_ENV
)
_DASHBOARD_DIR_ENV = os.environ.get("EXO_DASHBOARD_DIR", None)


def dashboard_dir() -> Path:
    """The built dashboard. Looked up only when it's served, so exo --help and --version work
    before the dashboard is built."""
    if _DASHBOARD_DIR_ENV is not None:
        return Path.home() / _DASHBOARD_DIR_ENV
    return find_dashboard()


# Log files (data/logs or cache)
EXO_LOG_DIR = EXO_CACHE_HOME / "exo_log"
EXO_LOG = EXO_LOG_DIR / "exo.log"
EXO_RUNNER_LOG_DIR = EXO_LOG_DIR / "runner_log"
EXO_RUNNER_STDOUT_LOG = EXO_RUNNER_LOG_DIR / "stdout.log"
EXO_RUNNER_STDERR_LOG = EXO_RUNNER_LOG_DIR / "stderr.log"

EXO_TEST_LOG = EXO_CACHE_HOME / "exo_test.log"
EXO_PID_FILE = EXO_CACHE_HOME / "exo.pid"

# Identity (config)
EXO_NODE_ZID = EXO_CACHE_HOME / "node_zid"
EXO_CONFIG_FILE = EXO_CONFIG_HOME / "config.toml"
# The models users launched and stopped, as this node knows them (exo.shared.deployment_store)
EXO_DEPLOYMENTS_FILE = EXO_DATA_HOME / "deployments.json"

# libp2p topics for event forwarding
LIBP2P_LOCAL_EVENTS_TOPIC = "worker_events"
LIBP2P_GLOBAL_EVENTS_TOPIC = "global_events"
LIBP2P_ELECTION_MESSAGES_TOPIC = "election_message"
LIBP2P_COMMANDS_TOPIC = "commands"

EXO_FILE_SERVER_PORT = 52416

EXO_MAX_CHUNK_SIZE = 512 * 1024

EXO_CUSTOM_MODEL_CARDS_DIR = EXO_DATA_HOME / "custom_model_cards"

EXO_EVENT_LOG_DIR = EXO_DATA_HOME / "event_log"
EXO_IMAGE_CACHE_DIR = EXO_CACHE_HOME / "images"
EXO_TRACING_CACHE_DIR = EXO_CACHE_HOME / "traces"

EXO_ENABLE_IMAGE_MODELS = (
    os.getenv("EXO_ENABLE_IMAGE_MODELS", "false").lower() == "true"
)

EXO_OFFLINE = os.getenv("EXO_OFFLINE", "false").lower() == "true"

EXO_TRACING_ENABLED = os.getenv("EXO_TRACING_ENABLED", "false").lower() == "true"

ENABLE_DISAGGREGATION = os.getenv("ENABLE_DISAGGREGATION", "false").lower() == "true"

EXO_MAX_CONCURRENT_REQUESTS = int(os.getenv("EXO_MAX_CONCURRENT_REQUESTS", "8"))

# Batch the prefill phase across all queued tasks at submit-time. The legacy
# path runs prefill SYNCHRONOUSLY per task in ExoBatchGenerator.submit() —
# at c=2 long context that serialized stream 1 behind stream 0's full prefill
# (~6 min at 100K), collapsing per-stream throughput to ~7.7 tok/s. Off by
# default; flip to 1 in start_cluster.sh after Phase 5+6 validation.
EXO_DSV4_BATCHED_PREFILL = os.getenv("EXO_DSV4_BATCHED_PREFILL", "1") == "1"

# Rendezvous window (ms) for batched prefill: when ``EXO_DSV4_BATCHED_PREFILL``
# is on, after the runner pulls its first GenerationTask from the work queue
# we briefly drain the queue for additional concurrent tasks BEFORE entering
# the engine's step() loop. Without this window, the first arriving task
# immediately blocks the runner inside its prefill, so subsequent c=2
# requests can never land in the engine's queue at the same step() iteration
# as the first one — the batched-prefill gate at
# ``BatchGenerator.step()`` would never see ``len(queue) >= 2``.
# 200ms is the empirically-validated default. Each rank has its OWN
# rendezvous deadline starting when it pulls its first task from the work
# queue. For batched prefill to fire, BOTH ranks must catch BOTH tasks
# within their own windows — otherwise agree_on_tasks gates to the
# intersection (1 task), and the batched gate at BatchGenerator.step()
# (len(queue) >= 2) fails on both ranks collectively.
# Empirical results 2026-05-09 c=2 small (concurrent_bench, no HTTP barrier):
#   50ms:  m4-1 rendezvous never fired → per_req=23.4 (legacy serial)
#   100ms: m4-1 + m4-2 rendezvoused on DIFFERENT iterations → no batch
#   200ms: both ranks consistently catch both tasks → per_req=26.3 (+12%)
# c=1 first-token tax is 200ms — under typical interactive HTTP RTT
# variability. Set to 0 to disable rendezvous (per-task path even with
# batched prefill enabled).
EXO_BATCHED_PREFILL_RENDEZVOUS_MS = int(
    os.getenv("EXO_BATCHED_PREFILL_RENDEZVOUS_MS", "200")
)

EXO_MAX_INSTANCE_RETRIES = 5
