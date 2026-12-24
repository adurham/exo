import base64
import contextlib
import functools
import json
import random
import shutil
import socket
import time
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping, Set
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from http import HTTPStatus
from pathlib import Path
from typing import Annotated, Any, Final, Literal, cast, final
from uuid import uuid4

import anyio
import httpx
from anyio import to_thread
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from loguru import logger

from exo.api.adapters.chat_completions import (
    chat_request_to_text_generation,
    collect_chat_response,
    generate_chat_stream,
    request_class_from_headers,
)
from exo.api.adapters.claude import (
    claude_request_to_text_generation,
    collect_claude_response,
    generate_claude_stream,
)
from exo.api.adapters.ollama import (
    collect_ollama_chat_response,
    collect_ollama_generate_response,
    generate_ollama_chat_stream,
    generate_ollama_generate_stream,
    ollama_generate_request_to_text_generation,
    ollama_request_to_text_generation,
)
from exo.api.adapters.responses import (
    collect_responses_response,
    generate_responses_stream,
    responses_request_to_text_generation,
)
from exo.api.closes_streams import ClosesStreams, close_with_exchange
from exo.api.cluster_routes import ClusterRoutes
from exo.api.collected_response import CollectedResponse
from exo.api.command_acceptance import (
    ClusterCommand,
    changed_by,
    command_already_applied,
    command_applied,
    command_in_effect,
    undoing_command,
)
from exo.api.keepalive import with_sse_keepalive
from exo.api.listening_socket import serve_on_socket
from exo.api.phase_marks import new_recorder
from exo.api.phase_marks import register as register_phase_marks
from exo.api.recent_events import RecentEvents
from exo.api.request_logger import RequestLogger
from exo.api.residency.cluster import ApiCluster
from exo.api.residency.controller import ResidencyController
from exo.api.residency.journal import Journal
from exo.api.residency.requests import (
    RETRY_AFTER_SECONDS,
    Lease,
    Refusal,
    RefusedError,
    conversation_of,
)
from exo.api.serving_client import (
    ServeStream,
    ServingClient,
    UnroutableError,
)
from exo.api.swap import SwapInstanceParams, swap_instances
from exo.api.types import (
    AddCustomModelParams,
    AdvancedImageParams,
    AwaitInstanceReadyMessage,
    AwaitInstanceTimeoutMessage,
    BenchChatCompletionRequest,
    BenchChatCompletionResponse,
    BenchImageGenerationResponse,
    BenchImageGenerationTaskParams,
    CancelCommandResponse,
    CancelDownloadParams,
    CancelDownloadResponse,
    ChatCompletionChoice,
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CreateInstanceParams,
    CreateInstanceResponse,
    DeleteDownloadResponse,
    DeleteInstanceResponse,
    DeleteTracesRequest,
    DeleteTracesResponse,
    DeploymentConstraints,
    DevicesOnOtherVersionsResponse,
    ErrorInfo,
    ErrorResponse,
    FinishReason,
    GenerationStats,
    HuggingFaceSearchResult,
    ImageData,
    ImageEditsTaskParams,
    ImageGenerationResponse,
    ImageGenerationStats,
    ImageGenerationTaskParams,
    ImageListItem,
    ImageListResponse,
    ImageSize,
    InstanceLinkBody,
    InstanceLinkResponse,
    ModelList,
    ModelListModel,
    PauseDownloadParams,
    PauseDownloadResponse,
    PlaceInstanceParams,
    PlacementPreview,
    PlacementPreviewResponse,
    ResumeDeploymentResponse,
    StartDownloadParams,
    StartDownloadResponse,
    ToolCall,
    TraceCategoryStats,
    TraceEventResponse,
    TraceListItem,
    TraceListResponse,
    TraceRankStats,
    TraceResponse,
    TraceStatsResponse,
    normalize_image_size,
)
from exo.api.types.claude_api import (
    ClaudeMessagesRequest,
    ClaudeMessagesResponse,
)
from exo.api.types.ollama_api import (
    OllamaCapability,
    OllamaChatRequest,
    OllamaChatResponse,
    OllamaGenerateRequest,
    OllamaGenerateResponse,
    OllamaModelDetails,
    OllamaModelTag,
    OllamaPsModel,
    OllamaPsResponse,
    OllamaShowRequest,
    OllamaShowResponse,
    OllamaTagsResponse,
)
from exo.api.types.openai_responses import (
    ResponsesRequest,
    ResponsesResponse,
)
from exo.master.deployments import spec_of
from exo.master.image_store import ImageStore
from exo.master.placement import (
    instance_beyond_memory,
    shard_bytes,
)
from exo.master.placement import place_instance as get_instance_placements
from exo.master.placement_utils import (
    InsufficientMemoryError,
    jit_enabled,
    jit_load_timeout_seconds,
    jit_placement_wait_seconds,
)
from exo.metrics import (
    CONTENT_TYPE_LATEST as _METRICS_CONTENT_TYPE,
)
from exo.metrics import (
    record_chunk_generated,
    record_generation_complete,
    record_node_gathered_info,
    record_tool_call_parse_failure,
    refresh_cluster_gauges,
    set_is_master,
    set_links,
    set_requests_in_flight,
    set_residency,
)
from exo.metrics import (
    render_latest as _render_metrics,
)
from exo.metrics.metrics import set_up as _metrics_set_up
from exo.routing.event_router import NodeEventReceiver
from exo.routing.links import NO_LINKS, Links
from exo.routing.membership import (
    MembershipReader,
    MembershipView,
    Reachability,
    instance_is_reachable,
    reachable_topology,
)
from exo.routing.wire import WIRE_VERSION, DeviceOnOtherVersion, build_id
from exo.shared.apply import apply
from exo.shared.command_trace import enabled as command_trace_enabled
from exo.shared.command_trace import meta as command_meta
from exo.shared.constants import (
    ENABLE_DISAGGREGATION,
    EXO_CACHE_HOME,
    EXO_EVENT_LOG_DIR,
    EXO_IMAGE_CACHE_DIR,
    EXO_LOG_DIR,
    EXO_TRACING_CACHE_DIR,
    EXO_TRACING_ENABLED,
    dashboard_dir,
)
from exo.shared.election import (
    DEFAULT_ELECTION_TIMEOUT,
    HEARTBEAT_INTERVAL,
    MASTER_SILENCE_TIMEOUT,
    ElectionMessage,
)
from exo.shared.model_readiness import (
    MODEL_READY_WAIT_SECONDS,
    NotReady,
    instance_is_ready,
    is_launched,
    model_readiness,
)
from exo.shared.models import model_cards
from exo.shared.models.model_cards import (
    ModelCard,
    ModelId,
    ModelTask,
)
from exo.shared.request_errors import (
    DEVICE_UNREACHABLE,
    INTERRUPTED,
    MODEL_NOT_READY,
    GenerationErrorCode,
    generation_error_code,
)
from exo.shared.residency_config import ResidencyConfig, Role, residency_config
from exo.shared.serving import (
    NoInstanceForModelError,
    candidate_instances,
    prefill_endpoint_for,
)
from exo.shared.topology import Topology
from exo.shared.tracing import TraceEvent, compute_stats, export_trace, load_trace_file
from exo.shared.types.chunks import (
    Chunk,
    ErrorChunk,
    ImageChunk,
    PrefillProgressChunk,
    TokenChunk,
    ToolCallChunk,
)
from exo.shared.types.commands import (
    AddCustomModelCard,
    CancelDownload,
    Command,
    CreateDeployment,
    DeleteCustomModelCard,
    DeleteDeployment,
    DeleteDownload,
    DeleteInstanceLink,
    DownloadCommand,
    ForwarderCommand,
    ForwarderDownloadCommand,
    ResumeDeployment,
    SetInstanceLink,
    StartDownload,
)
from exo.shared.types.common import (
    CommandId,
    DeploymentId,
    Id,
    NodeId,
    SessionId,
    SystemId,
)
from exo.shared.types.deployments import DeploymentSpec
from exo.shared.types.events import (
    DeploymentRemoved,
    Event,
    InstanceCreated,
    InstanceDeleted,
    NodeGatheredInfo,
    NodeLeft,
    NodeTimedOut,
    RunnerStatusUpdated,
    StateSnapshot,
    TraceEventData,
    TracesCollected,
)
from exo.shared.types.instance_link import InstanceLink, InstanceLinkId
from exo.shared.types.placement import PlacementRequest
from exo.shared.types.state import State
from exo.shared.types.tasks import GenerationTask, TaskId
from exo.shared.types.tasks import (
    ImageEdits as ImageEditsTask,
)
from exo.shared.types.tasks import (
    ImageGeneration as ImageGenerationTask,
)
from exo.shared.types.tasks import (
    TextGeneration as TextGenerationTask,
)
from exo.shared.types.text_generation import (
    TextGenerationTaskParams,
)
from exo.shared.types.worker.downloads import DownloadCompleted
from exo.shared.types.worker.instances import Instance, InstanceId, InstanceMeta
from exo.shared.types.worker.runners import RunnerFailed
from exo.shared.types.worker.shards import Sharding, whole_model_shard
from exo.utils.banner import print_startup_banner
from exo.utils.channels import Receiver, Sender
from exo.utils.power_sampler import PowerSampler
from exo.utils.task_group import TaskGroup
from exo.worker.plan import find_peer_repo_url
from exo.worker.serving import RefusalError, ServingHost

# Where that log used to be written; removed when the API starts
_OLD_API_EVENT_LOG_DIR = EXO_EVENT_LOG_DIR / "api"
ONBOARDING_COMPLETE_FILE = EXO_CACHE_HOME / "onboarding_complete"
# How often a request waiting for its model to be ready checks on it
_MODEL_READY_POLL_SECONDS = 0.2

# Poll cadence for the EXO_JIT_PLACEMENT_WAIT_SECONDS retry loop. Node memory
# reports arrive on the info-gatherer cadence (seconds), so polling faster
# than this only re-reads the same stale state.
_JIT_PLACEMENT_POLL_SECONDS = 2.0

# How long cancel_command() waits for this node's runner to have dropped the request before it
# answers 504: a cancel is only reported as done when the runner really stopped. The runner takes
# the cancellation up between steps: up to check_for_cancel_every decode tokens (calibrated
# <= 100: 5-14 s at the slowest per-request rates we serve), plus round-trips. 15 s covers
# >= 7 t/s per request; a hung runner is the only other case. See also
# bench/section98_prefill_cancel_definition_of_done.py.
CANCEL_ACK_TIMEOUT_SECONDS = 15.0


# A request that changes the cluster (launching or stopping a model, say) is answered once this
# node's state shows the change. Until then its command is sent again this often: it can be
# dropped under load, and the master can die before applying it.
CLUSTER_COMMAND_RESEND_INTERVAL = 5.0
# ...and the request fails after this long. It covers losing the master: followers notice a
# silent master within MASTER_SILENCE_TIMEOUT plus one heartbeat check, elect a new one (a
# round, and maybe a second if the first is interrupted) and catch up from its state, where
# the command is sent again.
CLUSTER_COMMAND_TIMEOUT = (
    MASTER_SILENCE_TIMEOUT + HEARTBEAT_INTERVAL + 2 * DEFAULT_ELECTION_TIMEOUT + 5.0
)
# A model that would fit only with a device this node can't reach now
PLACEMENT_UNREACHABLE_MESSAGE = (
    "A device that could hold this model can't be reached right now. Try again in a "
    "moment."
)
# A launch onto a device this node can't reach now: its model couldn't load there
LAUNCH_UNREACHABLE_MESSAGE = (
    "A device this launch needs can't be reached right now. Try again in a moment."
)
_NOT_APPLIED_MESSAGE = (
    "The cluster didn't confirm this change in time; the device coordinating it may have "
    "been lost. Check the cluster's state and try again."
)
# ...for a launch or a new link, which this node then calls off (see WithdrawnClusterCommand)
_WITHDRAWN_MESSAGE = (
    "The cluster didn't confirm this change in time; the device coordinating it may have "
    "been lost. The change was called off, so trying again won't make it twice."
)
# ...for a launch. The master also refuses, in its own log only, a launch its devices don't
# have the memory for: another launch sent at the same time can take the memory after this
# node checked. Nothing tells this node, so it learns of it only as the launch not showing.
_LAUNCH_WITHDRAWN_MESSAGE = (
    "The cluster didn't confirm this launch in time: the model may not have fitted in its "
    "devices' memory (another launch got there first), or the device coordinating the "
    "cluster may have been lost. The launch was called off, so trying again won't start "
    "it twice."
)


class JitPlacementUnavailableError(Exception):
    """No admissible JIT placement config right now.

    ``memory_blocked`` is True when at least one candidate config failed ONLY
    on currently-reported node memory (``InsufficientMemoryError``) — i.e.
    waiting for the OS to finish reclaiming a killed run's wired pages could
    make the placement admissible without any operator action. Every other
    blocker (topology, backends, RDMA, model constraints) is permanent for
    the lifetime of the request and fails immediately.
    """

    def __init__(self, detail: str, *, memory_blocked: bool) -> None:
        super().__init__(detail)
        self.detail = detail
        self.memory_blocked = memory_blocked


def _format_to_content_type(image_format: Literal["png", "jpeg", "webp"] | None) -> str:
    return f"image/{image_format or 'png'}"


def _image_stream_error_event(message: str) -> str:
    error_response = ErrorResponse(
        error=ErrorInfo(message=message, type="InternalServerError", code=500)
    )
    return f"data: {error_response.model_dump_json()}\n\n"


def _ensure_seed(params: AdvancedImageParams | None) -> AdvancedImageParams:
    """Ensure advanced params has a seed set for distributed consistency."""
    if params is None:
        return AdvancedImageParams(seed=random.randint(0, 2**32 - 1))
    if params.seed is None:
        return params.model_copy(update={"seed": random.randint(0, 2**32 - 1)})
    return params


def _require_disaggregation_enabled() -> None:
    if not ENABLE_DISAGGREGATION:
        raise HTTPException(
            status_code=HTTPStatus.NOT_FOUND,
            detail=(
                "Prefill/decode disaggregation is disabled. "
                "Set ENABLE_DISAGGREGATION=true to enable."
            ),
        )


@final
class ModelUnreachableError(HTTPException):
    """A 503 for a request whose model's instances all have a device this node can't reach
    now: sent, it would wait for output that can't arrive. Also for a launch onto such a
    device, whose model couldn't load there."""

    code: GenerationErrorCode = "device_unreachable"

    def __init__(self, message: str = DEVICE_UNREACHABLE) -> None:
        super().__init__(status_code=HTTPStatus.SERVICE_UNAVAILABLE, detail=message)


@final
class ModelNotReadyError(HTTPException):
    """A 503 for a request whose model isn't ready to serve"""

    code: GenerationErrorCode = "model_not_ready"

    def __init__(self, not_ready: NotReady):
        super().__init__(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            detail=not_ready.message,
            headers={"Retry-After": str(not_ready.retry_after_seconds)},
        )


# What a request is told when its instance, or a device of it, went away
_INSTANCE_WENT: Final[frozenset[GenerationErrorCode | None]] = frozenset(
    {
        "device_left",
        "device_unreachable",
        "model_stopped",
        "model_failed",
        "model_stalled",
        "interrupted",
    }
)


def _instance_went_away(stream: ServeStream, chunk: object) -> bool:
    """Whether a request ends here because its instance did. Only of one over several devices:
    a model that crashes on its only device may do so over the request, and would again."""
    return (
        isinstance(chunk, ErrorChunk)
        and len(stream.nodes) > 1
        and generation_error_code(chunk.error_message) in _INSTANCE_WENT
    )


def _refused_by_one_gone(error: Exception) -> bool:
    """Whether a request was turned away because its instance, or a device of it, had gone the
    moment before. It ran nowhere."""
    return (
        isinstance(error, HTTPException)
        and generation_error_code(str(error.detail)) in _INSTANCE_WENT
    )


@final
class ModelAwayError(HTTPException):
    """A 503 for a request the residency controller doesn't serve (adurham fork). It says
    whether that is the rules at work or a fault, so that monitoring can tell them apart."""

    def __init__(self, refusal: Refusal) -> None:
        self.refusal = refusal
        super().__init__(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            detail=refusal.message,
            headers={
                "Retry-After": str(RETRY_AFTER_SECONDS),
                "X-Exo-Residency": "moved-by-policy"
                if refusal.by_policy
                else "failure",
            },
        )

    def body(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.detail,
                "type": "model_away",
                "param": None,
                # A number: clients that look at it take a 503 for "try elsewhere"
                "code": int(HTTPStatus.SERVICE_UNAVAILABLE),
                "reason": self.refusal.reason,
                "moved_by_policy": self.refusal.by_policy,
                "retry_after": RETRY_AFTER_SECONDS,
            }
        }


@dataclass
class PendingClusterCommand:
    """A command that changes the cluster, waiting to be seen applied."""

    command: ClusterCommand
    applied: bool = False
    # Set when the command is seen applied, or should be sent again at once
    wake: anyio.Event = field(default_factory=anyio.Event)


@dataclass(frozen=True)
class AppliedClusterCommand:
    """A change this node saw applied, kept in case the master that applied it is replaced by
    one that never saw it: a master on the other side of a split that heals, or one lost
    before its last events reached the next master."""

    command: ClusterCommand
    applied_at: float
    # The master that applied it: None for the master this node started with
    session: SessionId | None


@dataclass
class WithdrawnClusterCommand:
    """A launch or new link whose request was answered 503. A copy can still apply later
    (delivered late, or seen once a split heals); it is then undone, so a client that tried
    again doesn't end up with two."""

    command: ClusterCommand
    undo: ClusterCommand
    # Created when a copy applies and the undo starts; set once the undo has ended
    undo_finished: anyio.Event | None = None
    # When the request was answered 503 (time.monotonic())
    withdrawn_at: float = field(default_factory=time.monotonic)


class API:
    # The master whose state this node last caught up from: None for the one it started with
    _master_session: SessionId | None = None
    # This node's side of serving requests; None without a worker
    _serving_host: ServingHost | None = None
    # adurham fork: loads and unloads the cluster's models as requests ask for them; None
    # without a residency file
    _residency: ResidencyController | None = None
    # ... and without the link layer
    _links: Links = NO_LINKS

    def __init__(
        self,
        node_id: NodeId,
        *,
        port: int,
        # Already bound to port and listening, see listen_on_api_port
        listening_socket: socket.socket,
        event_receiver: NodeEventReceiver,
        command_sender: Sender[ForwarderCommand],
        download_command_sender: Sender[ForwarderDownloadCommand],
        # This lets us pause the API if an election is running
        election_receiver: Receiver[ElectionMessage],
        # This node's own view of which nodes it reaches: requests that need a node it can't
        # reach end at once
        membership: MembershipReader,
        # What discovery hears of devices that can't join: they run another version
        devices_on_other_versions: Callable[[], list[DeviceOnOtherVersion]],
        # This node's side of serving requests from other API nodes; None without a worker
        serving_host: ServingHost | None = None,
        # Which nodes serving treats as reachable; the membership's view if not given
        serving_reachability: Reachability | None = None,
        # Which models take turns here, and by what rules; this process's file if not given
        residency: ResidencyConfig | None = None,
        # This node's links to the others, if they run over the link layer (adurham fork)
        links: Links = NO_LINKS,
    ) -> None:
        self.state = State()
        self._links = links
        self._recent_events = RecentEvents()
        self._system_id = SystemId()
        self.command_sender = command_sender
        self.download_command_sender = download_command_sender
        self.event_receiver = event_receiver
        self.election_receiver = election_receiver
        self.membership = membership
        self._devices_on_other_versions = devices_on_other_versions
        self.node_id: NodeId = node_id
        self.last_completed_election: int = 0
        self.port = port
        self._master_node_id: NodeId | None = None
        self._listening_socket = listening_socket

        self.paused: bool = False
        self.paused_ev: anyio.Event = anyio.Event()

        # Requests go straight to the nodes serving them (exo.api.serving_client), never
        # through the master
        self._serving_host = serving_host
        self._serving = ServingClient(
            node_id,
            api_port=port,
            host=serving_host,
            state=lambda: self.state,
            reachability=serving_reachability or membership,
            links=links,
        )
        # Traces of image requests from this node (EXO_TRACING_ENABLED): each rank's, until all
        # of the request's ranks have sent theirs
        self._trace_ranks: dict[TaskId, int] = {}
        self._pending_traces: dict[TaskId, dict[int, list[TraceEventData]]] = {}

        residency = residency or residency_config()
        if residency is not None:
            self._residency = ResidencyController(
                residency,
                ApiCluster(self, links),
                Journal(EXO_LOG_DIR / "residency.jsonl"),
                in_flight=self._serving.in_flight,
            )

        _metrics_set_up(self.node_id)
        set_is_master(self.node_id, False)

        self.app = FastAPI()

        self.app.add_middleware(RequestLogger)
        self.app.add_middleware(ClosesStreams)

        self._setup_exception_handlers()
        self._setup_cors()
        self._setup_routes()

        self.app.mount(
            "/",
            StaticFiles(
                directory=dashboard_dir(),
                html=True,
            ),
            name="dashboard",
        )

        self._image_store = ImageStore(EXO_IMAGE_CACHE_DIR)
        self._tg: TaskGroup = TaskGroup()

        # --- JIT model lifecycle (only active when EXO_JIT_ENABLED) ---
        # Single-flight: concurrent first-requests for the same model trigger
        # ONE placement; all callers await the same event. Keyed by model_id.
        # (The idle unload lives in the master, which owns instance teardown.)
        self._jit_inflight_loads: dict[ModelId, anyio.Event] = {}
        # M2 dynamic swap: one swap at a time (POST /instance/swap).
        self._swap_lock = anyio.Lock()

    def reset(self, result_clock: int, event_receiver: NodeEventReceiver):
        logger.info("Resetting API State")
        self._recent_events = RecentEvents()
        self.state = State()
        self._system_id = SystemId()
        self.unpause(result_clock)
        self.event_receiver.close()
        self.event_receiver = event_receiver
        self._tg.start_soon(self._apply_state)
        # A JIT load coalesces on the API server that received the request; after an election
        # its launch may be lost, so wake the waiters (they re-check the state and answer).
        for loading in self._jit_inflight_loads.values():
            loading.set()
        self._jit_inflight_loads = {}

    def follow_new_master(self, result_clock: int) -> None:
        """Carry on under a new master that took over the cluster's state: keep ours until
        its snapshot replaces it, so the running models stay usable. Requests in flight carry
        on: the master isn't on their way."""
        logger.info("Following a new master")
        self._system_id = SystemId()
        self.unpause(result_clock)
        # A JIT load coalesces on the API server that received the request; after an election
        # its launch may be lost, so wake the waiters (they re-check the state and answer).
        for loading in self._jit_inflight_loads.values():
            loading.set()
        self._jit_inflight_loads = {}

    def unpause(self, result_clock: int):
        logger.info("Unpausing API")
        self.last_completed_election = result_clock
        self.paused = False
        self.paused_ev.set()
        self.paused_ev = anyio.Event()

    def set_master(self, master_node_id: NodeId) -> None:
        """Called by the Node after each election, for `/metrics`: the cluster's gauges are
        refreshed by the master's node alone."""
        self._master_node_id = master_node_id
        set_is_master(self.node_id, self.is_master)

    @property
    def is_master(self) -> bool:
        return self._master_node_id == self.node_id

    def _setup_exception_handlers(self) -> None:
        self.app.exception_handler(HTTPException)(self.http_exception_handler)

    async def http_exception_handler(
        self, _: Request, exc: HTTPException
    ) -> JSONResponse:
        if isinstance(exc, ModelAwayError):
            return JSONResponse(
                exc.body(), status_code=exc.status_code, headers=exc.headers
            )
        err = ErrorResponse(
            error=ErrorInfo(
                message=exc.detail,
                type=HTTPStatus(exc.status_code).phrase,
                code=exc.code
                if isinstance(exc, (ModelNotReadyError, ModelUnreachableError))
                else exc.status_code,
            )
        )
        return JSONResponse(
            err.model_dump(), status_code=exc.status_code, headers=exc.headers
        )

    def _setup_cors(self) -> None:
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    def _setup_routes(self) -> None:
        self.app.get("/node_id")(lambda: self.node_id)
        # Between nodes only (members of the cluster): serving requests without the master
        ClusterRoutes(
            state=lambda: self.state,
            host=self._serving_host,
            streaming=self._serving.streams,
            correlation_ids=self._serving.correlation_ids,
        ).add_to(self.app)
        # adurham fork: what is launched by hand would be in the residency controller's way
        by_hand = [Depends(self._refuse_unless_paused)]
        self.app.post("/instance", dependencies=by_hand)(self.create_instance)
        self.app.post("/instance/swap")(self.swap_instance)
        self.app.post("/place_instance", dependencies=by_hand)(self.place_instance)
        self.app.get("/residency")(self.get_residency)
        self.app.post("/residency/pause")(self.pause_residency)
        self.app.post("/residency/resume")(self.resume_residency)
        self.app.post("/residency/load/{role}")(self.load_by_hand)
        self.app.post("/residency/form/{form}")(self.use_form_by_hand)
        self.app.get("/instance/placement")(self.get_placement)
        self.app.get("/instance/previews")(self.get_placement_previews)
        self.app.get("/instance/await", response_model=None)(self.await_instance)
        self.app.get("/instance/{instance_id}")(self.get_instance)
        self.app.delete("/instance/{instance_id}")(self.delete_instance_by_hand)
        self.app.post("/deployments/{deployment_id}/resume", dependencies=by_hand)(
            self.resume_deployment
        )
        self.app.get("/v1/instance-links")(self.list_instance_links)
        self.app.post("/v1/instance-links")(self.create_instance_link)
        self.app.put("/v1/instance-links/{link_id}")(self.update_instance_link)
        self.app.delete("/v1/instance-links/{link_id}")(self.delete_instance_link)
        self.app.get("/v1/feature-flags")(self.get_feature_flags)
        self.app.get("/v1/devices-on-other-versions")(
            self.get_devices_on_other_versions
        )
        self.app.get("/models")(self.get_models)
        self.app.get("/v1/models")(self.get_models_and_aliases)
        self.app.post("/models/add")(self.add_custom_model)
        self.app.delete("/models/custom/{model_id:path}")(self.delete_custom_model)
        self.app.get("/models/search")(self.search_models)
        self.app.post("/v1/chat/completions", response_model=None)(
            self.chat_completions
        )
        self.app.post("/bench/chat/completions", response_model=None)(
            self.bench_chat_completions
        )
        self.app.post("/v1/images/generations", response_model=None)(
            self.image_generations
        )
        self.app.post("/bench/images/generations")(self.bench_image_generations)
        self.app.post("/v1/images/edits", response_model=None)(self.image_edits)
        self.app.post("/bench/images/edits")(self.bench_image_edits)
        self.app.get("/images")(self.list_images)
        self.app.get("/images/{image_id}")(self.get_image)
        self.app.post("/v1/messages", response_model=None)(self.claude_messages)
        self.app.post("/v1/responses", response_model=None)(self.openai_responses)
        self.app.post("/v1/cancel/{command_id}")(self.cancel_command)

        # Ollama API
        self.app.head("/ollama/")(self.ollama_version)
        self.app.head("/ollama/api/version")(self.ollama_version)
        self.app.post("/ollama/v1/chat/completions", response_model=None)(
            self.chat_completions
        )
        self.app.post("/ollama/api/chat", response_model=None)(self.ollama_chat)
        self.app.post("/ollama/api/api/chat", response_model=None)(self.ollama_chat)
        self.app.post("/ollama/api/v1/chat", response_model=None)(self.ollama_chat)
        self.app.post("/ollama/api/generate", response_model=None)(self.ollama_generate)
        self.app.get("/ollama/api/tags")(self.ollama_tags)
        self.app.get("/ollama/api/api/tags")(self.ollama_tags)
        self.app.get("/ollama/api/v1/tags")(self.ollama_tags)
        self.app.post("/ollama/api/show")(self.ollama_show)
        self.app.get("/ollama/api/ps")(self.ollama_ps)
        self.app.get("/ollama/api/version")(self.ollama_version)

        self.app.get("/metrics")(self.get_metrics)
        self.app.get("/state")(self.get_state)
        self.app.get("/membership")(self.get_membership)
        self.app.get("/state/{path:path}")(self.get_state)
        self.app.get("/events")(self.get_events)
        self.app.post("/download/start")(self.start_download)
        self.app.post("/download/pause")(self.pause_download)
        self.app.delete("/download/{node_id}/{model_id:path}")(self.delete_download)
        self.app.post("/download/cancel")(self.cancel_download)
        self.app.get("/v1/traces")(self.list_traces)
        self.app.post("/v1/traces/delete")(self.delete_traces)
        self.app.get("/v1/traces/{task_id}")(self.get_trace)
        self.app.get("/v1/traces/{task_id}/stats")(self.get_trace_stats)
        self.app.get("/v1/traces/{task_id}/raw")(self.get_trace_raw)
        self.app.get("/onboarding")(self.get_onboarding)
        self.app.post("/onboarding")(self.complete_onboarding)

    # On the event loop, not in a thread: it reads what the loop changes
    async def get_metrics(self) -> Response:
        if self.is_master:
            refresh_cluster_gauges(self.state.instances, self.state.runners)
        set_requests_in_flight(self.node_id, len(self._serving.streams()))
        if self._residency is not None:
            set_residency(self._residency.numbers())
        set_links({self._name_of(link.node): link for link in self._links.all()})
        return Response(content=_render_metrics(), media_type=_METRICS_CONTENT_TYPE)

    def _name_of(self, node_id: str) -> str:
        """What the user calls a node; its id if two go by the same name"""
        names = {
            str(node): identity.friendly_name
            for node, identity in self.state.node_identities.items()
        }
        name = names.get(node_id, node_id)
        return name if list(names.values()).count(name) < 2 else node_id

    def get_membership(self) -> MembershipView:
        """This node's own view of which nodes it can reach now (not the cluster's state: two
        nodes may disagree for a moment)"""
        return self.membership.view()

    def get_state(self, path: str = ""):
        if path == "":
            return self.state
        try:
            x = self.state.model_dump(by_alias=True)
            for attr in path.split("/"):
                if attr != "":
                    if isinstance(x, dict):
                        x = x[attr]  # pyright: ignore[reportUnknownVariableType]
                    elif isinstance(x, list):
                        x = x[int(attr)]  # pyright: ignore[reportUnknownVariableType]
            return cast(Any, x)  # pyright: ignore[reportAny]
        except Exception as e:
            raise HTTPException(
                status_code=404,
                detail=f"unable to find path '{path.replace('/', '.')}' in state json",
            ) from e

    async def place_instance(self, payload: PlaceInstanceParams):
        # Refuse, with the reason, a placement the cluster can't hold. The master would
        # reject the command too, but only in its own log, so the caller never found out.
        placement = await self.get_placement(
            payload.model_id,
            payload.sharding,
            payload.instance_meta,
            payload.min_nodes,
        )
        model_card = await ModelCard.load(payload.model_id)
        deployment_id = DeploymentId()
        # The placement made here is launched as it is, rather than asking the master to
        # place the model again: a launch with a known id can be sent again until it shows
        # up (to a new master, say) without ever starting two.
        command = CreateDeployment(
            deployment_id=deployment_id,
            spec=DeploymentSpec(
                model_id=payload.model_id,
                sharding=payload.sharding,
                instance_meta=payload.instance_meta,
                min_nodes=payload.min_nodes,
            ),
            model_card=model_card,
            instance=placement.model_copy(update={"deployment_id": deployment_id}),
        )
        await self._apply_cluster_command(command)

        return CreateInstanceResponse(
            message="Command received.",
            command_id=command.command_id,
            model_card=model_card,
            deployment_id=deployment_id,
        )

    async def create_instance(
        self, payload: CreateInstanceParams
    ) -> CreateInstanceResponse:
        instance = payload.instance
        model_card = await ModelCard.load(instance.shard_assignments.model_id)
        # The same placement posted again (a double click, a client's retry) needs no check:
        # it is answered once it runs, for the deployment it runs for
        if instance.instance_id not in self.state.instances:
            # Sent, it would be refused (the master doesn't launch onto a node it can't
            # reach), and the API would wait for it to show until CLUSTER_COMMAND_TIMEOUT
            if not instance_is_reachable(self.membership, instance):
                raise ModelUnreachableError(LAUNCH_UNREACHABLE_MESSAGE)
            # Each node has to hold its own shard: memory free elsewhere is no use to it
            if (shortfall := instance_beyond_memory(instance, self.state)) is not None:
                raise HTTPException(status_code=400, detail=shortfall)

        # adurham fork: a launch without constraints stays on the nodes it names, as an
        # instance always did. Upstream lets such a model be placed again on any node that has
        # its files, which could put both of our one-per-Studio lanes on one Studio. (The
        # dashboard always sends its constraints, so its launches follow upstream's rule.)
        constraints = payload.constraints or DeploymentConstraints(
            min_nodes=len(instance.shard_assignments.node_to_runner),
            pinned_nodes=list(instance.shard_assignments.node_to_runner),
        )
        # A retry of a placement whose launch was called off after a 503 launches it under
        # the same deployment, so that a late copy of the first launch is the same launch,
        # and a stop of it covers both. Unless that late copy already applied and is being
        # undone: the retry then waits for the undo, and is a new launch. Decided with nothing
        # awaited before the command is sent, which takes the called-off launch over.
        withdrawn = self._withdrawn_cluster_commands.get(instance.instance_id)
        deployment_id = (
            withdrawn.command.deployment_id
            if withdrawn is not None
            and withdrawn.undo_finished is None
            and isinstance(withdrawn.command, CreateDeployment)
            else DeploymentId()
        )
        command = CreateDeployment(
            deployment_id=deployment_id,
            spec=spec_of(instance, constraints.min_nodes, constraints.pinned_nodes),
            model_card=model_card,
            instance=instance.model_copy(update={"deployment_id": deployment_id}),
        )
        await self._apply_cluster_command(command)
        # The same placement may have been posted twice at once: it runs for whichever
        # launch the master took first
        running = self.state.instances.get(instance.instance_id)
        return CreateInstanceResponse(
            message="Command received.",
            command_id=command.command_id,
            model_card=model_card,
            deployment_id=deployment_id if running is None else running.deployment_id,
        )

    async def get_placement(
        self,
        model_id: ModelId,
        sharding: Sharding = Sharding.Pipeline,
        instance_meta: InstanceMeta = InstanceMeta.MlxRing,
        min_nodes: int = 1,
    ) -> Instance:
        model_card = await ModelCard.load(model_id)
        return self._placement_of(
            PlacementRequest(
                model_card=model_card,
                sharding=sharding,
                instance_meta=instance_meta,
                min_nodes=min_nodes,
            )
        )

    def _placement_of(self, request: PlacementRequest) -> Instance:
        """The instance this node's state places for the request now. Raises an HTTP error that
        says why if there is none."""

        def place(topology: Topology) -> Mapping[InstanceId, Instance]:
            return get_instance_placements(
                request,
                node_memory=self.state.node_memory,
                node_network=self.state.node_network,
                node_backends=self.state.node_backends,
                topology=topology,
                current_instances=self.state.instances,
                download_status=self.state.downloads,
                node_rdma_ctl=self.state.node_rdma_ctl,
                runners=self.state.runners,
                node_identities=self.state.node_identities,
            )

        # Not on a node this node can't reach now: the model couldn't load there
        reachable = reachable_topology(self.membership, self.state.topology)
        try:
            placements = place(reachable)
        except ValueError as exc:
            # It would fit with the nodes it can't reach: say that, not why it doesn't fit
            if reachable is not self.state.topology:
                with contextlib.suppress(ValueError):
                    place(self.state.topology)
                    raise ModelUnreachableError(PLACEMENT_UNREACHABLE_MESSAGE) from exc
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        current_ids = set(self.state.instances.keys())
        new_ids = [
            instance_id for instance_id in placements if instance_id not in current_ids
        ]
        if len(new_ids) != 1:
            raise HTTPException(
                status_code=500,
                detail="Expected exactly one new instance from placement",
            )

        return placements[new_ids[0]]

    async def get_placement_previews(
        self,
        model_id: ModelId,
        node_ids: Annotated[list[NodeId] | None, Query()] = None,
    ) -> PlacementPreviewResponse:
        seen: set[tuple[ModelId, Sharding, InstanceMeta, int]] = set()
        previews: list[PlacementPreview] = []
        required_nodes = set(node_ids) if node_ids else None
        # Not on a node this node can't reach now: the model couldn't load there
        topology = reachable_topology(self.membership, self.state.topology)

        if len(list(topology.list_nodes())) == 0:
            return PlacementPreviewResponse(previews=[])

        try:
            model_card = await ModelCard.load(model_id)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Failed to load model card: {exc}"
            ) from exc
        instance_combinations: list[tuple[Sharding, InstanceMeta, int]] = []
        for sharding in (Sharding.Pipeline, Sharding.Tensor):
            for instance_meta in (InstanceMeta.MlxRing, InstanceMeta.MlxJaccl):
                instance_combinations.extend(
                    [
                        (sharding, instance_meta, i)
                        for i in range(1, len(list(topology.list_nodes())) + 1)
                    ]
                )
        # TODO: PDD
        # instance_combinations.append((Sharding.PrefillDecodeDisaggregation, InstanceMeta.MlxRing, 1))

        for sharding, instance_meta, min_nodes in instance_combinations:
            try:
                placements = get_instance_placements(
                    PlacementRequest(
                        model_card=model_card,
                        sharding=sharding,
                        instance_meta=instance_meta,
                        min_nodes=min_nodes,
                    ),
                    node_memory=self.state.node_memory,
                    node_network=self.state.node_network,
                    node_backends=self.state.node_backends,
                    topology=topology,
                    current_instances=self.state.instances,
                    required_nodes=required_nodes,
                    download_status=self.state.downloads,
                    node_rdma_ctl=self.state.node_rdma_ctl,
                    runners=self.state.runners,
                    node_identities=self.state.node_identities,
                )
            except ValueError as exc:
                if (model_card.model_id, sharding, instance_meta, 0) not in seen:
                    previews.append(
                        PlacementPreview(
                            model_id=model_card.model_id,
                            sharding=sharding,
                            instance_meta=instance_meta,
                            instance=None,
                            error=str(exc),
                        )
                    )
                seen.add((model_card.model_id, sharding, instance_meta, 0))
                continue

            current_ids = set(self.state.instances.keys())
            new_instances = [
                instance
                for instance_id, instance in placements.items()
                if instance_id not in current_ids
            ]

            if len(new_instances) != 1:
                if (model_card.model_id, sharding, instance_meta, 0) not in seen:
                    previews.append(
                        PlacementPreview(
                            model_id=model_card.model_id,
                            sharding=sharding,
                            instance_meta=instance_meta,
                            instance=None,
                            error="Expected exactly one new instance from placement",
                        )
                    )
                seen.add((model_card.model_id, sharding, instance_meta, 0))
                continue

            instance = new_instances[0]
            shard_assignments = instance.shard_assignments
            placement_node_ids = list(shard_assignments.node_to_runner.keys())

            # Each node's share: pipeline gives a node layers in proportion to its memory
            memory_delta_by_node = {
                str(node_id): shard_bytes(shard_assignments.runner_to_shard[runner_id])
                for node_id, runner_id in shard_assignments.node_to_runner.items()
            }

            if (
                model_card.model_id,
                sharding,
                instance_meta,
                len(placement_node_ids),
            ) not in seen:
                previews.append(
                    PlacementPreview(
                        model_id=model_card.model_id,
                        sharding=sharding,
                        instance_meta=instance_meta,
                        instance=instance,
                        memory_delta_by_node=memory_delta_by_node or None,
                        error=None,
                    )
                )
            seen.add(
                (
                    model_card.model_id,
                    sharding,
                    instance_meta,
                    len(placement_node_ids),
                )
            )

        return PlacementPreviewResponse(previews=previews)

    def get_instance(self, instance_id: InstanceId) -> Instance:
        if instance_id not in self.state.instances:
            raise HTTPException(status_code=404, detail="Instance not found")
        return self.state.instances[instance_id]

    async def await_instance(
        self,
        model_id: ModelId,
        timeout_seconds: float = Query(default=0.0, ge=0.0, le=300.0),
    ) -> StreamingResponse:
        _sleep = 0.1

        async def _stream() -> AsyncGenerator[str, None]:
            deadline = (
                None if timeout_seconds == 0 else anyio.current_time() + timeout_seconds
            )

            while True:
                for instance in self.state.instances.values():
                    if instance.shard_assignments.model_id == model_id:
                        payload = AwaitInstanceReadyMessage(instance=instance)
                        yield f"data: {payload.model_dump_json()}\n\n"
                        return

                if deadline is None:
                    await anyio.sleep(_sleep)
                else:
                    remaining = deadline - anyio.current_time()
                    if remaining <= 0:
                        payload = AwaitInstanceTimeoutMessage(
                            message=f"No instance found for model {model_id}"
                        )
                        yield f"data: {payload.model_dump_json()}\n\n"
                        return

                    await anyio.sleep(min(_sleep, remaining))

        return StreamingResponse(
            with_sse_keepalive(_stream()),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "close",
                "X-Accel-Buffering": "no",
            },
        )

    async def delete_instance(self, instance_id: InstanceId) -> DeleteInstanceResponse:
        """Stop a model: by the id of its instance, or of its deployment (which also stops
        one that waits to be placed again)."""
        if (instance := self.state.instances.get(instance_id)) is not None:
            deployment_id = instance.deployment_id
        elif DeploymentId(instance_id) in self.state.deployments:
            deployment_id = DeploymentId(instance_id)
        else:
            raise HTTPException(status_code=404, detail="Instance not found")

        command = DeleteDeployment(deployment_id=deployment_id)
        await self._apply_cluster_command(command)
        return DeleteInstanceResponse(
            message="Command received.",
            command_id=command.command_id,
            instance_id=instance_id,
        )

    # --- models loaded and unloaded on demand (exo.api.residency, adurham fork) ----------------

    def _managed(self) -> ResidencyController:
        if self._residency is None:
            raise HTTPException(
                status_code=404,
                detail="This cluster's models aren't loaded on demand "
                "(EXO_RESIDENCY_CONFIG isn't set)",
            )
        return self._residency

    async def _refuse_unless_paused(self) -> None:
        if self._residency is not None and not self._residency.paused:
            raise HTTPException(
                status_code=409,
                detail="This cluster loads and unloads its models itself. To load one now: "
                "POST /residency/load/home or /residency/load/guest. To work on it by "
                "hand: POST /residency/pause first, /residency/resume afterwards.",
            )

    async def delete_instance_by_hand(
        self, instance_id: InstanceId
    ) -> DeleteInstanceResponse:
        """Stopping the guest brings the home model back, through the controller. The home model
        is what is there when nothing else is: it can only be stopped while that is paused."""
        residency = self._residency
        if residency is None or residency.paused:
            return await self.delete_instance(instance_id)
        launch = self.state.instances.get(instance_id)
        guest = residency.config.guest.model_id
        if launch is None:
            raise HTTPException(status_code=404, detail="Instance not found")
        if launch.shard_assignments.model_id != guest:
            await self._refuse_unless_paused()
        await self._go(residency, "home")
        return DeleteInstanceResponse(
            message="The home model is loaded again.",
            command_id=CommandId(),
            instance_id=instance_id,
        )

    async def _go(self, residency: ResidencyController, role: Role) -> dict[str, Any]:
        try:
            moved = await residency.go(role)
        except RefusedError as error:
            raise ModelAwayError(error.refusal) from error
        ok = residency.resident() == role
        result = {
            "ok": ok,
            "resident": residency.resident(),
            "outcome": "loaded already"
            if moved is None and ok
            else moved and moved.outcome,
        }
        if not ok:
            raise HTTPException(status_code=502, detail=json.dumps(result))
        return result

    async def get_residency(self) -> dict[str, Any]:
        """What is loaded, what is happening, and why (the last entries of the log)"""
        return self._managed().status()

    async def pause_residency(self) -> dict[str, Any]:
        await self._managed().pause()
        return self._managed().status()

    async def resume_residency(self) -> dict[str, Any]:
        self._managed().resume()
        return self._managed().status()

    async def load_by_hand(self, role: Role) -> dict[str, Any]:
        """Load this model now, once the requests in flight have ended. Answers when it serves."""
        return await self._go(self._managed(), role)

    async def use_form_by_hand(
        self, form: Literal["split", "whole", "auto"]
    ) -> dict[str, Any]:
        """Run the home model split over the nodes, or whole on one, until exo restarts or this
        is set to "auto" (by the rules) again. Answers once it is so; if it can't be now, says
        why, and does it when it can."""
        residency = self._managed()
        if residency.config.home_split is None:
            raise HTTPException(
                status_code=409,
                detail="The residency file has no form of the home model over several nodes.",
            )
        moved = await residency.use_form(None if form == "auto" else form)
        status = residency.status()
        return {
            "outcome": moved and moved.outcome,
            "resident": status["resident"],
            "homeForm": status["homeForm"],
        }

    def stop_loading_models(self) -> None:
        """This node is about to leave the cluster, which removes its instances: the residency
        controller must not answer that by loading a model"""
        if self._residency is not None:
            self._residency.leave()

    def _lease_for(
        self,
        model: str,
        params: TextGenerationTaskParams | None = None,
        header: str | None = None,
        *,
        can_wait: bool = True,
    ) -> tuple[Lease, ModelId] | None:
        """A request's place in the controller's books, and the model it is really for; None for
        a model that isn't the controller's. It is given back when the HTTP exchange ends,
        however it ends."""
        residency = self._residency
        if residency is None or (asked := residency.config.role_of(model)) is None:
            return None
        role, only_if_loaded = asked
        lease = residency.enter(
            role,
            # Flex, OpenAI's word for work that may be turned away
            primary=not only_if_loaded
            and not (params is not None and params.low_priority),
            conversation=header
            or (conversation_of(params) if params is not None else None),
            can_wait=can_wait,
        )
        close_with_exchange(lease)
        return lease, residency.config.model(role).model_id

    async def _text_chunks(
        self,
        task_params: TextGenerationTaskParams,
        request: Request | None = None,
    ) -> tuple[
        CommandId,
        AsyncGenerator[
            TokenChunk | ErrorChunk | ToolCallChunk | PrefillProgressChunk, None
        ],
    ]:
        """Start a text request, and return its id and its output.

        A model the residency controller loads on demand may have to be loaded first: its
        request's output then starts with that wait, so that a streaming client hears the
        keep-alives meanwhile, and the wait ends when the client goes. A request that goes
        nowhere is a 503 at once."""
        header = (
            request.headers.get(self._residency.config.affinity_header)
            if self._residency is not None and request is not None
            else None
        )
        found = self._lease_for(str(task_params.model), task_params, header)
        if found is None:
            model = await self._validate_model_has_instance(ModelId(task_params.model))
            stream = await self._start_text(
                task_params.model_copy(update={"model": model})
            )
            return stream.command_id, self._token_chunk_stream(stream)
        lease, model = found
        assert self._residency is not None
        task_params = task_params.model_copy(update={"model": model})
        command_id = CommandId()
        stream: ServeStream | None = None
        lost = False
        try:
            if await self._residency.ask(lease):
                stream = await self._start_text(task_params, command_id, lease)
        except RefusedError as error:
            lease.close()
            raise ModelAwayError(error.refusal) from error
        except Exception as error:
            lost = _refused_by_one_gone(error)
            if not lost:
                lease.close()
                raise
        except BaseException:
            lease.close()
            raise
        return command_id, self._managed_chunks(
            task_params, command_id, lease, stream, lost=lost
        )

    async def _managed_chunks(
        self,
        task_params: TextGenerationTaskParams,
        command_id: CommandId,
        lease: Lease,
        stream: ServeStream | None,
        *,
        lost: bool = False,
    ) -> AsyncGenerator[
        TokenChunk | ErrorChunk | ToolCallChunk | PrefillProgressChunk, None
    ]:
        """The output of a request to a model the residency controller loads on demand. One
        without a stream waits for its model first.

        A request whose instance goes away under it, to a game that takes one of its devices,
        say, starts again, once, if its client has nothing of the answer yet: its prompt was
        still being read, or its client gets the answer in one piece, or it came just after
        and was refused (`lost`, if that has happened already)."""
        residency = self._residency
        assert residency is not None

        async def start_again() -> None:
            logger.warning(
                f"Request {command_id} lost its instance before its client had "
                "anything of the answer: it starts again"
            )
            await residency.again(lease)

        try:
            if lost:
                await start_again()
            for first in (False,) if lost else (True, False):
                try:
                    if stream is None:
                        await residency.wait(lease)
                        stream = await self._start_text(task_params, command_id, lease)
                except (RefusedError, HTTPException) as error:
                    if first and _refused_by_one_gone(error):
                        await start_again()
                        continue
                    message = (
                        error.refusal.message
                        if isinstance(error, RefusedError)
                        else str(error.detail)
                    )
                    yield ErrorChunk(model=task_params.model, error_message=message)
                    return
                kept: list[
                    TokenChunk | ErrorChunk | ToolCallChunk | PrefillProgressChunk
                ] = []
                said_something = False
                async with contextlib.aclosing(
                    self._token_chunk_stream(stream)
                ) as chunks:
                    async for chunk in chunks:
                        if (
                            first
                            and not said_something
                            and _instance_went_away(stream, chunk)
                        ):
                            break
                        if not isinstance(chunk, (PrefillProgressChunk, ErrorChunk)):
                            residency.hears(lease)
                        if not task_params.stream:
                            kept.append(chunk)
                            continue
                        if not isinstance(chunk, PrefillProgressChunk):
                            said_something = True
                        yield chunk
                    else:
                        for chunk in kept:
                            yield chunk
                        return
                stream = None
                await start_again()
        finally:
            lease.close()

    async def swap_instance(self, payload: SwapInstanceParams) -> dict[str, Any]:
        """M2: unload the resident instance (park), wait for the reclaim gate, place the next model.

        Synchronous: returns when the new model's runners are RunnerReady (or with the
        failure + rollback result). See ``exo.api.swap`` for the sequence.
        """
        if self._residency is not None and not self._residency.paused:
            asked = self._residency.config.role_of(str(payload.to_model_id))
            if asked is None:
                await self._refuse_unless_paused()
            else:
                return await self._go(self._residency, asked[0])
        return await swap_instances(self, payload)

    async def get_devices_on_other_versions(self) -> DevicesOnOtherVersionsResponse:
        """Devices on the network under this cluster's name that can't join it, because they
        run another version of exo. This node's view: what its discovery heard."""
        return DevicesOnOtherVersionsResponse(
            wire_version=WIRE_VERSION,
            build_id=build_id(),
            devices=self._devices_on_other_versions(),
        )

    async def resume_deployment(
        self, deployment_id: DeploymentId
    ) -> ResumeDeploymentResponse:
        """Place a held or waiting model now."""
        if deployment_id not in self.state.deployments:
            raise HTTPException(status_code=404, detail="Deployment not found")
        command = ResumeDeployment(
            deployment_id=deployment_id,
            revision=self.state.deployments[deployment_id].revision,
        )
        await self._apply_cluster_command(command)
        return ResumeDeploymentResponse(
            message="Command received.",
            command_id=command.command_id,
            deployment_id=deployment_id,
        )

    async def get_feature_flags(self) -> dict[str, bool]:
        return {"disaggregation": ENABLE_DISAGGREGATION}

    async def list_instance_links(self) -> list[InstanceLink]:
        if not ENABLE_DISAGGREGATION:
            return []
        return list(self.state.instance_links.values())

    async def create_instance_link(
        self, body: InstanceLinkBody
    ) -> InstanceLinkResponse:
        _require_disaggregation_enabled()
        return await self._set_instance_link(InstanceLinkId(), body)

    async def update_instance_link(
        self, link_id: InstanceLinkId, body: InstanceLinkBody
    ) -> InstanceLinkResponse:
        _require_disaggregation_enabled()
        return await self._set_instance_link(link_id, body)

    async def _set_instance_link(
        self, link_id: InstanceLinkId, body: InstanceLinkBody
    ) -> InstanceLinkResponse:
        command = SetInstanceLink(
            link_id=link_id,
            prefill_instances=list(body.prefill_instances),
            decode_instances=list(body.decode_instances),
        )
        await self._apply_cluster_command(command)
        return InstanceLinkResponse(
            message="Command received.", command_id=command.command_id
        )

    async def delete_instance_link(
        self, link_id: InstanceLinkId
    ) -> InstanceLinkResponse:
        _require_disaggregation_enabled()
        command = DeleteInstanceLink(link_id=link_id)
        await self._apply_cluster_command(command)
        return InstanceLinkResponse(
            message="Command received.", command_id=command.command_id
        )

    async def cancel_command(self, command_id: CommandId) -> CancelCommandResponse:
        """Cancel a request of this node's: closing its stream cancels it on every rank.

        adurham fork: answer only once every runner that has the request has dropped it, on
        this node and on others, and 504 if one hasn't within CANCEL_ACK_TIMEOUT_SECONDS, or
        its node doesn't say: a runner that keeps computing must never be reported as
        cancelled."""
        stream = self._serving.stream(command_id)
        if stream is None:
            raise HTTPException(
                status_code=404,
                detail="Command not found or already completed",
            )
        stream.cancel()
        with anyio.move_on_after(CANCEL_ACK_TIMEOUT_SECONDS) as waiting:
            while await self._may_still_run(stream):
                await anyio.sleep(0.05)
        if waiting.cancelled_caught:
            logger.error(
                f"cancel_command({command_id}): no word that the runners dropped the request "
                f"after {CANCEL_ACK_TIMEOUT_SECONDS:.0f}s; it may still be generating"
            )
            raise HTTPException(
                status_code=504,
                detail=(
                    f"Command {command_id} was not confirmed cancelled by "
                    f"the runner within {CANCEL_ACK_TIMEOUT_SECONDS}s; the "
                    f"stream was closed but the "
                    f"runner may still be running the task."
                ),
            )
        return CancelCommandResponse(
            message="Command cancelled.",
            command_id=command_id,
        )

    async def runners_on(self, node_id: NodeId) -> set[str] | None:
        """The runners whose process exists on a node now (one being stopped stays until it
        has exited), or None if the node doesn't answer"""
        return await self._serving.runners_on(node_id)

    async def _may_still_run(self, stream: ServeStream) -> bool:
        """Whether a runner of the request's instance still holds it, or its node doesn't say"""
        for node_id in stream.nodes:
            held = await self._serving.requests_held_on(node_id)
            if held is None or any(
                stream.task.task_id in tasks for tasks in held.values()
            ):
                return True
        return False

    def instances_in_use(self) -> Set[InstanceId]:
        """The instances with a request from this node's API, from when it is sent to one"""
        return self._serving.in_flight().keys()

    # --- requests ---------------------------------------------------------------------------

    async def _start(
        self,
        task_params: TextGenerationTaskParams
        | ImageGenerationTaskParams
        | ImageEditsTaskParams,
        command_id: CommandId | None = None,
        lease: Lease | None = None,
    ) -> ServeStream:
        """Send a request to the best instance of its model that takes it, and return its
        stream once every rank of that instance holds it. 503 if none takes it.

        An instance its output node says isn't ready (this node's view lags: a runner just
        failed and is being started again) is waited for as a model that isn't ready is
        (MODEL_READY_WAIT_SECONDS): a refused request ran nowhere, so it is sent again."""
        deadline = anyio.current_time() + MODEL_READY_WAIT_SECONDS
        command_id = command_id or CommandId()
        while True:
            refusal = await self._try_instances(task_params, command_id, lease)
            if isinstance(refusal, ServeStream):
                close_with_exchange(refusal)
                return refusal
            if refusal.message == DEVICE_UNREACHABLE:
                raise ModelUnreachableError()
            if (
                not refusal.message.startswith(MODEL_NOT_READY)
                or anyio.current_time() >= deadline
            ):
                raise HTTPException(
                    status_code=503,
                    detail=refusal.message,
                    headers={"Retry-After": str(refusal.retry_after_seconds)}
                    if refusal.retry_after_seconds is not None
                    else None,
                )
            await anyio.sleep(_MODEL_READY_POLL_SECONDS)

    async def _try_instances(
        self,
        task_params: TextGenerationTaskParams
        | ImageGenerationTaskParams
        | ImageEditsTaskParams,
        command_id: CommandId,
        lease: Lease | None = None,
    ) -> ServeStream | NoInstanceForModelError:
        """The stream of the first instance that takes the request, or why none did"""
        images = not isinstance(task_params, TextGenerationTaskParams)
        try:
            candidates = candidate_instances(
                self.state,
                ModelId(task_params.model),
                self._serving.in_flight_for(task_params),
                lambda instance: self._can_serve(instance, images=images),
            )
        except NoInstanceForModelError as error:
            return error
        if lease is not None and self._residency is not None:
            candidates = self._residency.order(
                lease, candidates, self._serving.in_flight()
            )
        refusal = NoInstanceForModelError(DEVICE_UNREACHABLE)
        for instance_id in candidates:
            instance = self.state.instances.get(instance_id)
            if instance is None:
                continue
            task = self._task_for(task_params, command_id, instance_id)
            if lease is not None and self._residency is not None:
                # Counted there before anything is awaited
                self._residency.sent_to(lease, instance_id)
            try:
                stream = await self._serving.open(task, instance)
            except UnroutableError:
                continue
            except RefusalError as error:
                refusal = NoInstanceForModelError(error.message)
                continue
            if images and EXO_TRACING_ENABLED:
                self._trace_ranks[task.task_id] = len(
                    instance.shard_assignments.runner_to_shard
                )
            return stream
        return refusal

    def _can_serve(self, instance: Instance, *, images: bool) -> bool:
        """Whether a request can go to this instance: this node reaches every node of it, in
        its membership view (as _reachable_model_readiness has it, which checks the model as a
        whole), and has an address of its output node. An instance on a node it can't reach is
        never tried: that node may accept the connection and never answer."""
        return self._reaches(instance) and self._serving.routable(
            instance, images=images
        )

    def _reaches(self, instance: Instance) -> bool:
        """Whether this node reaches every node of the instance, and nothing shows that they
        can't work together (adurham fork: a cable between them that is out)"""
        return (
            instance_is_reachable(self.membership, instance)
            and self._links.cable_out(instance) is None
        )

    def _task_for(
        self,
        task_params: TextGenerationTaskParams
        | ImageGenerationTaskParams
        | ImageEditsTaskParams,
        command_id: CommandId,
        instance_id: InstanceId,
    ) -> GenerationTask:
        match task_params:
            case TextGenerationTaskParams():
                return TextGenerationTask(
                    command_id=command_id,
                    instance_id=instance_id,
                    task_params=task_params.model_copy(
                        update={
                            "prefill_endpoint": prefill_endpoint_for(
                                self.state, instance_id, self._serving.in_flight()
                            )
                        }
                    ),
                )
            case ImageEditsTaskParams():
                return ImageEditsTask(
                    command_id=command_id,
                    instance_id=instance_id,
                    task_params=task_params,
                )
            case ImageGenerationTaskParams():
                return ImageGenerationTask(
                    command_id=command_id,
                    instance_id=instance_id,
                    task_params=task_params,
                )

    async def _start_text(
        self,
        task_params: TextGenerationTaskParams,
        command_id: CommandId | None = None,
        lease: Lease | None = None,
    ) -> ServeStream:
        task_params = task_params.with_card_sampling_defaults()
        # Resolve the sampling seed at ADMISSION, exactly like _ensure_seed
        # does for image generation ("for distributed consistency"). The
        # engine's per-task fallback (batch_generate.py / generate.py) seeds
        # the global MLX PRNG with a FIXED 42 whenever seed is None — which
        # made every seedless request fully deterministic: byte-identical
        # completions for byte-identical requests (verified live 2026-07-27,
        # two identical seedless /v1/chat/completions calls at temp 0.8
        # returned identical tokens). That silently broke every client-side
        # retry-for-diversity strategy: a retry of a degenerate draw replayed
        # the SAME degenerate draw with probability 1 (the hard_eval
        # empty-content failure loop), and it diverges from OpenAI/Ollama
        # semantics where determinism is opt-IN via an explicit `seed`.
        # Resolving a random seed HERE keeps pipeline-parallel ranks in
        # lockstep (the seed rides inside task_params, identical on every
        # rank — rank-local entropy would desync sampling, which must be
        # byte-identical across ranks), preserves explicit-seed determinism
        # for clients that ask for it, and leaves engine-internal/bench
        # constructions (which bypass this API path) on their reproducible
        # fixed seed.
        if task_params.seed is None:
            task_params = task_params.model_copy(
                update={"seed": random.randint(0, 2**32 - 1)}
            )
        return await self._start(task_params, command_id, lease)

    async def _chunks(self, stream: ServeStream) -> AsyncGenerator[Chunk, None]:
        """A request's output, counted in this node's `/metrics` as it goes by. A request's
        chunks pass only through the node whose API it came to, so each node counts its own
        requests and nothing is counted twice."""
        async with contextlib.aclosing(stream.chunks()) as chunks:
            async for chunk in chunks:
                self._record_chunk_metrics(stream.task.instance_id, chunk)
                yield chunk

    def _record_chunk_metrics(self, instance_id: InstanceId, chunk: Chunk) -> None:
        record_chunk_generated(chunk)
        # Tool-call parse failures arrive as ErrorChunks (no GenerationStats),
        # so they never reach record_generation_complete below. Count them here
        # by kind — this is the only place the parse-failure rate is observable.
        if (
            isinstance(chunk, ErrorChunk)
            and chunk.tool_call_parse_failure_kind is not None
        ):
            record_tool_call_parse_failure(
                instance_id=instance_id,
                model_id=str(chunk.model),
                failure_kind=chunk.tool_call_parse_failure_kind,
            )
        elif (
            isinstance(chunk, (TokenChunk, ToolCallChunk))
            and chunk.stats is not None
            and chunk.finish_reason is not None
        ):
            record_generation_complete(
                instance_id=instance_id,
                model_id=str(chunk.model),
                stats=chunk.stats,
                finish_reason=chunk.finish_reason,
            )

    async def _token_chunk_stream(
        self, stream: ServeStream
    ) -> AsyncGenerator[
        TokenChunk | ErrorChunk | ToolCallChunk | PrefillProgressChunk, None
    ]:
        """Yield a request's chunks until it completes.

        This is the internal low-level stream used by all API adapters.
        """
        async with contextlib.aclosing(self._chunks(stream)) as chunks:
            async for chunk in chunks:
                if isinstance(chunk, ImageChunk):
                    continue
                yield chunk
                if isinstance(chunk, PrefillProgressChunk):
                    continue
                if chunk.finish_reason is not None:
                    break
            else:
                # The stream was closed before the generation finished
                if not stream.cancelled:
                    yield ErrorChunk(
                        model=ModelId(stream.task.task_params.model),
                        error_message=INTERRUPTED,
                    )

    async def _collect_text_generation_with_stats(
        self, stream: ServeStream
    ) -> BenchChatCompletionResponse:
        sampler = PowerSampler(get_node_system=lambda: self.state.node_system)
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        model: ModelId | None = None
        finish_reason: FinishReason | None = None

        stats: GenerationStats | None = None

        async with anyio.create_task_group() as tg:
            tg.start_soon(sampler.run)

            async for chunk in self._token_chunk_stream(stream):
                if isinstance(chunk, PrefillProgressChunk):
                    continue

                sampler.mark_prefill_done()

                if chunk.finish_reason == "error":
                    raise HTTPException(
                        status_code=500,
                        detail=chunk.error_message or "Internal server error",
                    )

                if model is None:
                    model = chunk.model

                if isinstance(chunk, TokenChunk):
                    text_parts.append(chunk.text)

                if isinstance(chunk, ToolCallChunk):
                    tool_calls.extend(
                        ToolCall(
                            id=str(uuid4()),
                            index=i,
                            function=tool,
                        )
                        for i, tool in enumerate(chunk.tool_calls)
                    )

                stats = chunk.stats or stats

                if chunk.finish_reason is not None:
                    finish_reason = chunk.finish_reason

            tg.cancel_scope.cancel()

        combined_text = "".join(text_parts)
        assert model is not None

        return BenchChatCompletionResponse(
            id=stream.command_id,
            created=int(time.time()),
            model=model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatCompletionMessage(
                        role="assistant",
                        content=combined_text,
                        tool_calls=tool_calls if tool_calls else None,
                    ),
                    finish_reason=finish_reason,
                )
            ],
            generation_stats=stats,
            power_usage=sampler.result(),
        )

    async def _trigger_notify_user_to_download_model(self, model_id: ModelId) -> None:
        logger.warning(
            "TODO: we should send a notification to the user to download the model"
        )

    async def chat_completions(
        self,
        payload: ChatCompletionRequest,
        request: Request = None,  # pyright: ignore[reportArgumentType]
    ) -> ChatCompletionResponse | StreamingResponse | Response:
        """OpenAI Chat Completions API - adapter."""
        # Round-11 a1 (handler_entered): first statement, AFTER pydantic
        # validation (FastAPI validates `payload: ChatCompletionRequest`
        # before this handler is ever called). Labelled honestly as
        # post-validation: recv_headers/body_read_done would need
        # hypercorn-level ASGI middleware hooks (see
        # tmp/perf-campaign-2/round11/PHASE-MARKS-NOTES.md).
        _phase_recorder = new_recorder()
        # X-MLX-Class header -> request class (interactive | normal | background)
        # so the worker can schedule a human's turn ahead of background jobs.
        # `request` is injected by FastAPI on the HTTP route; direct Python
        # callers (tests) omit it and get the unlabelled stream-flag rule.
        request_class = request_class_from_headers(
            request.headers if request is not None else None
        )
        task_params = await chat_request_to_text_generation(
            payload, request_class=request_class
        )
        if _phase_recorder is not None:
            # Round-11 a2 (messages_serialized): covers the full
            # chat_request_to_text_generation call -- the message walk
            # + model_dump.
            _phase_recorder.mark("messages_serialized_ms")
        command_id, chunks = await self._text_chunks(task_params, request)
        if _phase_recorder is not None:
            # Round-11 a3 (command_published): every rank holds the request's task (it was
            # the gossip publish while requests still went through the master).
            _phase_recorder.mark("command_published_ms")
            register_phase_marks(command_id, _phase_recorder)

        if payload.stream:
            return StreamingResponse(
                with_sse_keepalive(
                    generate_chat_stream(
                        command_id,
                        chunks,
                    ),
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "close",
                    "X-Accel-Buffering": "no",
                },
            )
        else:
            return CollectedResponse(
                collect_chat_response(
                    command_id,
                    chunks,
                ),
                media_type="application/json",
            )

    async def bench_chat_completions(
        self,
        payload: BenchChatCompletionRequest,
        request: Request = None,  # pyright: ignore[reportArgumentType]
    ) -> BenchChatCompletionResponse | StreamingResponse:
        request_class = request_class_from_headers(
            request.headers if request is not None else None
        )
        task_params = await chat_request_to_text_generation(
            payload, request_class=request_class
        )
        if not task_params.request_class:
            # /bench is a throughput benchmark, not user/background traffic:
            # default it to the interactive lane so the priority reserves
            # (EXO_INTERACTIVE_RESERVE / EXO_SHORT_RESERVE) never throttle a
            # benchmark's unlabelled concurrent streams below
            # EXO_MAX_CONCURRENT_REQUESTS.
            task_params = task_params.model_copy(
                update={"request_class": "interactive"}
            )
        validated_model = await self._validate_model_has_instance(
            ModelId(task_params.model)
        )
        task_params = task_params.model_copy(update={"model": validated_model})

        task_params = task_params.model_copy(
            update={
                "stream": False,
                "bench": True,
                "use_prefix_cache": payload.use_prefix_cache,
            }
        )

        stream = await self._start_text(task_params)

        if payload.stream:
            return StreamingResponse(
                with_sse_keepalive(
                    generate_chat_stream(
                        stream.command_id,
                        self._token_chunk_stream(stream),
                    ),
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "close",
                    "X-Accel-Buffering": "no",
                },
            )

        return await self._collect_text_generation_with_stats(stream)

    async def _validate_model_has_instance(self, model_id: ModelId) -> ModelId:
        """Validate a model has an instance that is ready to serve.
        If the model isn't even downloaded, triggers notification to user to download model.

        A model that isn't ready is waited for, up to MODEL_READY_WAIT_SECONDS
        (EXO_MODEL_READY_WAIT_SECONDS).

        Raises HTTPException 404 if no instance is found for the model, and 503 (with
        Retry-After, and what the model is doing) if it isn't ready after the wait, or failed
        to start.

        adurham fork: if JIT is enabled (EXO_JIT_ENABLED), a model that is downloaded but not
        launched is placed here, and waited for until its runners are ready (single-flight,
        bounded by EXO_JIT_LOAD_TIMEOUT_SECONDS); 503 if that is refused or times out.
        With a residency file, its models are asked of the controller, and nothing else is
        placed. This is for the routes that can't hold a request until its model is loaded:
        it is served if the model is, and a 503 otherwise.
        """
        found = self._lease_for(str(model_id), can_wait=False)
        if found is not None and self._residency is not None:
            lease, model = found
            try:
                await self._residency.ask(lease)
            except RefusedError as error:
                raise ModelAwayError(error.refusal) from error
            return model
        if (
            self._residency is None
            and jit_enabled()
            and not is_launched(self.state, model_id)
            and self._model_is_downloaded(model_id)
        ):
            await self._jit_ensure_instance(model_id)
            return model_id
        await self._validate_model_has_any_instance(model_id)
        deadline = anyio.current_time() + MODEL_READY_WAIT_SECONDS
        while (not_ready := self._reachable_model_readiness(model_id)) is not None:
            if not_ready.failed or anyio.current_time() >= deadline:
                raise ModelNotReadyError(not_ready)
            await anyio.sleep(_MODEL_READY_POLL_SECONDS)
            # It may have been deleted meanwhile
            await self._validate_model_has_any_instance(model_id)
        return model_id

    def _reachable_model_readiness(self, model_id: ModelId) -> NotReady | None:
        """Whether an instance of the model that this node reaches is ready (see
        model_readiness). One with a device this node can't reach now (Suspect or Gone in its
        membership view) can't serve the request, and its deployment isn't placed again while
        the master keeps it for that device. So if the model has nothing else (an instance it
        reaches, or a deployment being placed again), the request ends at once, with
        ModelUnreachableError, rather than be sent and wait. It is per model: the instance a
        request goes to is chosen among the reachable ones (_can_serve), on the same view."""
        cut_off = {
            instance_id: instance
            for instance_id, instance in self.state.instances.items()
            if instance.shard_assignments.model_id == model_id
            and not self._reaches(instance)
        }
        if not cut_off:
            return model_readiness(self.state, model_id)
        cut_off_deployments = {instance.deployment_id for instance in cut_off.values()}
        rest = self.state.model_copy(
            update={
                "instances": {
                    instance_id: instance
                    for instance_id, instance in self.state.instances.items()
                    if instance_id not in cut_off
                },
                "deployments": {
                    deployment_id: deployment
                    for deployment_id, deployment in self.state.deployments.items()
                    if deployment_id not in cut_off_deployments
                },
            }
        )
        if not is_launched(rest, model_id):
            raise ModelUnreachableError()
        return model_readiness(rest, model_id)

    async def _validate_model_has_any_instance(self, model_id: ModelId) -> None:
        # A model whose instance is being placed again, or waits, gets a 503 with
        # Retry-After (model_readiness), not a 404: clients retry a 503
        if not is_launched(self.state, model_id):
            if not self._model_is_downloaded(model_id):
                await self._trigger_notify_user_to_download_model(model_id)

            raise HTTPException(
                status_code=404, detail=f"No instance found for model {model_id}"
            )

    def _model_is_downloaded(self, model_id: ModelId) -> bool:
        return any(
            isinstance(download, DownloadCompleted)
            and download.shard_metadata.model_card.model_id == model_id
            for node_downloads in self.state.downloads.values()
            for download in node_downloads
        )

    def _model_instance_ready(self, model_id: ModelId) -> bool:
        """True iff a resident instance for ``model_id`` has ALL runners ready."""
        return any(
            instance.shard_assignments.model_id == model_id
            and instance_is_ready(instance, self.state.runners)
            for instance in self.state.instances.values()
        )

    def _model_instance_failed(self, model_id: ModelId) -> str | None:
        """Return a failure message if any runner of the model's instance failed."""
        for instance in self.state.instances.values():
            if instance.shard_assignments.model_id != model_id:
                continue
            for rid in instance.shard_assignments.runner_to_shard:
                status = self.state.runners.get(rid)
                if isinstance(status, RunnerFailed):
                    return status.error_message or "runner failed during load"
        return None

    async def _jit_ensure_instance(self, model_id: ModelId) -> None:
        """Single-flight: place ``model_id`` (jit) and await RunnerReady.

        Concurrent first-requests for the same model coalesce onto one placement
        via a per-model_id ``anyio.Event``: the first caller drives the load and
        the rest await the same event, then re-check residency.
        """
        existing = self._jit_inflight_loads.get(model_id)
        if existing is not None:
            await existing.wait()
            if self._model_instance_ready(model_id):
                return
            # The leader's load failed/refused — surface a clean 503.
            raise HTTPException(
                status_code=503,
                detail=f"JIT auto-load for model {model_id} did not become ready",
            )

        done = anyio.Event()
        self._jit_inflight_loads[model_id] = done
        try:
            await self._jit_place_and_wait(model_id)
        finally:
            done.set()
            self._jit_inflight_loads.pop(model_id, None)

    async def _jit_place_and_wait(self, model_id: ModelId) -> None:
        """Choose a placement config, launch it tagged ``jit``, await readiness."""
        try:
            model_card = await ModelCard.load(model_id)
        except Exception as exc:
            raise HTTPException(
                status_code=503, detail=f"Failed to load model card: {exc}"
            ) from exc

        sharding, instance_meta, min_nodes = await self._choose_jit_placement_with_wait(
            model_card
        )

        logger.info(
            f"JIT auto-placing {model_id} "
            f"(sharding={sharding.value}, meta={instance_meta.value}, "
            f"min_nodes={min_nodes})"
        )
        request = PlacementRequest(
            model_card=model_card,
            sharding=sharding,
            instance_meta=instance_meta,
            min_nodes=min_nodes,
            jit=True,
        )
        deployment_id = DeploymentId()
        instance = self._placement_of(request).model_copy(
            update={"deployment_id": deployment_id}
        )
        await self._apply_cluster_command(
            CreateDeployment(
                deployment_id=deployment_id,
                spec=spec_of(instance, min_nodes),
                model_card=model_card,
                instance=instance,
            )
        )

        timeout = jit_load_timeout_seconds()
        deadline = anyio.current_time() + timeout
        while True:
            if self._model_instance_ready(model_id):
                return
            failure = self._model_instance_failed(model_id)
            if failure is not None:
                raise HTTPException(
                    status_code=503,
                    detail=f"JIT auto-load for model {model_id} failed: {failure}",
                )
            if anyio.current_time() >= deadline:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        f"JIT auto-load for model {model_id} timed out after "
                        f"{timeout:.0f}s"
                    ),
                )
            await anyio.sleep(0.25)

    async def _choose_jit_placement_with_wait(
        self, model_card: ModelCard
    ) -> tuple[Sharding, InstanceMeta, int]:
        """Choose a JIT placement, polling through transient placement blockers.

        After an exo (re)launch, EVERYTHING the placement dry-run consumes —
        node memory reports, topology cycles, RDMA/rdma_ctl status,
        node_network info — streams in asynchronously via gossip, and macOS
        additionally takes ~a minute to reclaim a killed run's wired Metal
        pages. A JIT request landing in that convergence window used to 503
        instantly. When EXO_JIT_PLACEMENT_WAIT_SECONDS > 0, re-evaluate
        placement against the refreshing state every
        ``_JIT_PLACEMENT_POLL_SECONDS`` until the window closes; the
        wait-window default of 0 preserves the immediate hard 503.

        The poll deliberately continues through ALL
        ``JitPlacementUnavailableError`` reasons, not just memory-blocked
        ones (2026-08-28 incident): the blocker CLASS oscillates during
        convergence — one tick reports "no cycles with sufficient memory"
        (memory_blocked=True), the next reports a topology/RDMA gap
        (memory_blocked=False), and a second later placement is fully viable.
        Aborting on the first non-memory tick turned that oscillation into a
        503 + launch-automation revert even though the cluster was healthy.
        A genuinely-impossible placement on a wait-enabled cluster now burns
        the window before its 503 — an accepted, bounded cost (model-too-big
        already burned the window via InsufficientMemoryError anyway; only
        exotic misconfigurations lose their fast-fail). Any exception OTHER
        than JitPlacementUnavailableError still surfaces immediately. On
        expiry the 503 carries the first AND last blocker seen so the
        oscillation is visible to operators.
        """
        wait_seconds = jit_placement_wait_seconds()
        deadline = anyio.current_time() + wait_seconds
        first_blocker: str | None = None
        while True:
            try:
                return self._choose_jit_placement(model_card)
            except JitPlacementUnavailableError as exc:
                remaining = deadline - anyio.current_time()
                if remaining <= 0:
                    first = first_blocker if first_blocker is not None else exc.detail
                    detail = (
                        f"Cannot JIT-load model {model_card.model_id}: {exc.detail}"
                    )
                    if wait_seconds > 0:
                        detail += (
                            f" (still blocked after waiting {wait_seconds:.0f}s "
                            "for cluster state to converge; first blocker seen: "
                            f"{first!r}. If this follows an exo kill, node "
                            "memory may be stuck — see the memory reclaim "
                            "runbook)"
                        )
                    raise HTTPException(status_code=503, detail=detail) from exc
                if first_blocker is None:
                    first_blocker = exc.detail
                    logger.info(
                        f"JIT placement for {model_card.model_id} not yet "
                        f"admissible ({exc.detail}); polling for up to "
                        f"{wait_seconds:.0f}s (EXO_JIT_PLACEMENT_WAIT_SECONDS) "
                        "while cluster state converges."
                    )
                elif exc.detail != first_blocker:
                    # Blocker class changed mid-wait (the oscillation this
                    # loop exists to survive) — log at debug for forensics.
                    logger.debug(
                        f"JIT placement blocker for {model_card.model_id} "
                        f"changed during wait: now {exc.detail!r} "
                        f"(first was {first_blocker!r})"
                    )
                await anyio.sleep(min(_JIT_PLACEMENT_POLL_SECONDS, remaining))

    def _choose_jit_placement(
        self, model_card: ModelCard
    ) -> tuple[Sharding, InstanceMeta, int]:
        """Pick the best admissible placement config for a JIT auto-load.

        Mirrors the dashboard's pickOptimalPlacement priority, but validates each
        candidate via a dry-run ``place_instance(jit=True)`` so the growth-reserve
        admission check participates. Priority: multi-node Jaccl+Tensor (fastest)
        → single-node Ring+Pipeline → any admissible config (fewest nodes). Raises
        ``JitPlacementUnavailableError`` when nothing is admissible; the caller
        surfaces it as a clean 503 (after the optional memory-reclaim wait).
        """
        node_count = len(list(self.state.topology.list_nodes()))
        candidates: list[tuple[Sharding, InstanceMeta, int]] = []
        # Prefer the largest multi-node RDMA tensor-parallel placement.
        for n in range(node_count, 1, -1):
            candidates.append((Sharding.Tensor, InstanceMeta.MlxJaccl, n))
        # Then single-node pipeline/ring.
        candidates.append((Sharding.Pipeline, InstanceMeta.MlxRing, 1))
        # Finally any remaining combination, fewest nodes first.
        for n in range(1, node_count + 1):
            for sharding in (Sharding.Pipeline, Sharding.Tensor):
                for meta in (InstanceMeta.MlxRing, InstanceMeta.MlxJaccl):
                    combo = (sharding, meta, n)
                    if combo not in candidates:
                        candidates.append(combo)

        last_error: str | None = None
        memory_blocked = False
        for sharding, instance_meta, min_nodes in candidates:
            try:
                placements = get_instance_placements(
                    PlacementRequest(
                        model_card=model_card,
                        sharding=sharding,
                        instance_meta=instance_meta,
                        min_nodes=min_nodes,
                        jit=True,
                    ),
                    node_memory=self.state.node_memory,
                    node_network=self.state.node_network,
                    node_backends=self.state.node_backends,
                    topology=self.state.topology,
                    current_instances=self.state.instances,
                    download_status=self.state.downloads,
                    node_rdma_ctl=self.state.node_rdma_ctl,
                    node_identities=self.state.node_identities,
                )
            except InsufficientMemoryError as exc:
                # This candidate is viable except for currently-reported node
                # memory — the one blocker that can clear by itself (post-kill
                # reclaim lag). Remember it so the caller can poll.
                memory_blocked = True
                last_error = str(exc)
                continue
            except ValueError as exc:
                last_error = str(exc)
                continue
            new_ids = [iid for iid in placements if iid not in self.state.instances]
            if len(new_ids) == 1:
                return (sharding, instance_meta, min_nodes)

        raise JitPlacementUnavailableError(
            f"no admissible placement ({last_error or 'unknown reason'})",
            memory_blocked=memory_blocked,
        )

    async def get_events(self) -> Response:
        # A copy: events keep arriving while it is serialized
        events = list(self._recent_events)
        # Built in one go off the event loop: streaming each event as its own chunk took
        # over 5 s for 10,000 events on a busy node
        body = await to_thread.run_sync(
            lambda: "[" + ",".join(event.model_dump_json() for event in events) + "]"
        )
        return Response(content=body, media_type="application/json")

    async def get_image(self, image_id: str) -> FileResponse:
        stored = self._image_store.get(Id(image_id))
        if stored is None:
            raise HTTPException(status_code=404, detail="Image not found or expired")
        return FileResponse(path=stored.file_path, media_type=stored.content_type)

    async def list_images(self, request: Request) -> ImageListResponse:
        """List all stored images."""
        stored_images = self._image_store.list_images()
        return ImageListResponse(
            data=[
                ImageListItem(
                    image_id=img.image_id,
                    url=self._build_image_url(request, img.image_id),
                    content_type=img.content_type,
                    expires_at=img.expires_at,
                )
                for img in stored_images
            ]
        )

    def _build_image_url(self, request: Request, image_id: Id) -> str:
        host = request.headers.get("host", f"localhost:{self.port}")
        scheme = "https" if request.url.scheme == "https" else "http"
        return f"{scheme}://{host}/v1/images/{image_id}"

    async def image_generations(
        self, request: Request, payload: ImageGenerationTaskParams
    ) -> ImageGenerationResponse | StreamingResponse:
        """Handle image generation requests.

        When stream=True and partial_images > 0, returns a StreamingResponse
        with SSE-formatted events for partial and final images.
        """
        payload = payload.model_copy(
            update={
                "model": await self._validate_model_has_instance(
                    ModelId(payload.model)
                ),
                "advanced_params": _ensure_seed(payload.advanced_params),
            }
        )

        stream = await self._start(payload)

        # Check if streaming is requested
        if payload.stream and payload.partial_images and payload.partial_images > 0:
            return StreamingResponse(
                self._generate_image_stream(
                    request=request,
                    stream=stream,
                    num_images=payload.n or 1,
                    response_format=payload.response_format or "b64_json",
                ),
                media_type="text/event-stream",
            )

        # Non-streaming: collect all image chunks
        return await self._collect_image_generation(
            request=request,
            stream=stream,
            num_images=payload.n or 1,
            response_format=payload.response_format or "b64_json",
        )

    async def _generate_image_stream(
        self,
        request: Request,
        stream: ServeStream,
        num_images: int,
        response_format: str,
    ) -> AsyncGenerator[str, None]:
        """Generate SSE stream of partial and final images."""
        # Track chunks: {(image_index, is_partial): {chunk_index: data}}
        image_chunks: dict[tuple[int, bool], dict[int, str]] = {}
        image_total_chunks: dict[tuple[int, bool], int] = {}
        image_metadata: dict[tuple[int, bool], tuple[int | None, int | None]] = {}
        images_complete = 0

        async with contextlib.aclosing(self._chunks(stream)) as chunks:
            async for chunk in chunks:
                if not isinstance(chunk, (ImageChunk, ErrorChunk)):
                    continue
                if chunk.finish_reason == "error":
                    yield _image_stream_error_event(
                        chunk.error_message or "Internal server error"
                    )
                    yield "data: [DONE]\n\n"
                    return

                key = (chunk.image_index, chunk.is_partial)

                if key not in image_chunks:
                    image_chunks[key] = {}
                    image_total_chunks[key] = chunk.total_chunks
                    image_metadata[key] = (
                        chunk.partial_index,
                        chunk.total_partials,
                    )

                image_chunks[key][chunk.chunk_index] = chunk.data

                # Check if this image is complete
                if len(image_chunks[key]) != image_total_chunks[key]:
                    continue
                full_data = "".join(
                    image_chunks[key][i] for i in range(len(image_chunks[key]))
                )

                partial_idx, total_partials = image_metadata[key]

                if chunk.is_partial:
                    # Yield partial image event (always use b64_json for partials)
                    event_data = {
                        "type": "partial",
                        "image_index": chunk.image_index,
                        "partial_index": partial_idx,
                        "total_partials": total_partials,
                        "format": str(chunk.format),
                        "data": {
                            "b64_json": full_data
                            if response_format == "b64_json"
                            else None,
                        },
                    }
                    yield f"data: {json.dumps(event_data)}\n\n"
                else:
                    # Final image
                    if response_format == "url":
                        image_bytes = base64.b64decode(full_data)
                        content_type = _format_to_content_type(chunk.format)
                        stored = self._image_store.store(image_bytes, content_type)
                        url = self._build_image_url(request, stored.image_id)
                        event_data = {
                            "type": "final",
                            "image_index": chunk.image_index,
                            "format": str(chunk.format),
                            "data": {"url": url},
                        }
                    else:
                        event_data = {
                            "type": "final",
                            "image_index": chunk.image_index,
                            "format": str(chunk.format),
                            "data": {"b64_json": full_data},
                        }
                    yield f"data: {json.dumps(event_data)}\n\n"
                    images_complete += 1

                    if images_complete >= num_images:
                        yield "data: [DONE]\n\n"
                        break

                # Clean up completed image chunks
                del image_chunks[key]
                del image_total_chunks[key]
                del image_metadata[key]
            else:
                # The stream was closed before every image was generated
                if not stream.cancelled:
                    yield _image_stream_error_event(INTERRUPTED)
                    yield "data: [DONE]\n\n"

    async def _collect_image_chunks(
        self,
        request: Request | None,
        stream: ServeStream,
        num_images: int,
        response_format: str,
        capture_stats: bool = False,
    ) -> tuple[list[ImageData], ImageGenerationStats | None]:
        """Collect image chunks and optionally capture stats."""
        # Track chunks per image: {image_index: {chunk_index: data}}
        # Only track non-partial (final) images
        image_chunks: dict[int, dict[int, str]] = {}
        image_total_chunks: dict[int, int] = {}
        image_formats: dict[int, Literal["png", "jpeg", "webp"] | None] = {}
        images_complete = 0
        stats: ImageGenerationStats | None = None

        async with contextlib.aclosing(self._chunks(stream)) as chunks:
            async for chunk in chunks:
                if not isinstance(chunk, (ImageChunk, ErrorChunk)):
                    continue
                if chunk.finish_reason == "error":
                    raise HTTPException(
                        status_code=500,
                        detail=chunk.error_message or "Internal server error",
                    )
                if chunk.is_partial:
                    continue

                if chunk.image_index not in image_chunks:
                    image_chunks[chunk.image_index] = {}
                    image_total_chunks[chunk.image_index] = chunk.total_chunks
                    image_formats[chunk.image_index] = chunk.format

                image_chunks[chunk.image_index][chunk.chunk_index] = chunk.data

                if capture_stats and chunk.stats is not None:
                    stats = chunk.stats

                if (
                    len(image_chunks[chunk.image_index])
                    == image_total_chunks[chunk.image_index]
                ):
                    images_complete += 1

                if images_complete >= num_images:
                    break
            else:
                # The stream was closed before every image was generated
                raise HTTPException(
                    status_code=500,
                    detail="Command cancelled." if stream.cancelled else INTERRUPTED,
                )

        images: list[ImageData] = []
        for image_idx in range(num_images):
            chunks_dict = image_chunks[image_idx]
            full_data = "".join(chunks_dict[i] for i in range(len(chunks_dict)))
            if response_format == "url" and request is not None:
                image_bytes = base64.b64decode(full_data)
                content_type = _format_to_content_type(image_formats.get(image_idx))
                stored = self._image_store.store(image_bytes, content_type)
                url = self._build_image_url(request, stored.image_id)
                images.append(ImageData(b64_json=None, url=url))
            else:
                images.append(
                    ImageData(
                        b64_json=full_data if response_format == "b64_json" else None,
                        url=None,
                    )
                )

        return (images, stats if capture_stats else None)

    async def _collect_image_generation(
        self,
        request: Request,
        stream: ServeStream,
        num_images: int,
        response_format: str,
    ) -> ImageGenerationResponse:
        """Collect all image chunks (non-streaming) and return a single response."""
        images, _ = await self._collect_image_chunks(
            request, stream, num_images, response_format, capture_stats=False
        )
        return ImageGenerationResponse(data=images)

    async def _collect_image_generation_with_stats(
        self,
        request: Request | None,
        stream: ServeStream,
        num_images: int,
        response_format: str,
    ) -> BenchImageGenerationResponse:
        sampler = PowerSampler(get_node_system=lambda: self.state.node_system)
        images: list[ImageData] = []
        stats: ImageGenerationStats | None = None
        async with anyio.create_task_group() as tg:
            tg.start_soon(sampler.run)
            images, stats = await self._collect_image_chunks(
                request, stream, num_images, response_format, capture_stats=True
            )
            tg.cancel_scope.cancel()
        return BenchImageGenerationResponse(
            data=images, generation_stats=stats, power_usage=sampler.result()
        )

    async def bench_image_generations(
        self, request: Request, payload: BenchImageGenerationTaskParams
    ) -> BenchImageGenerationResponse:
        payload = payload.model_copy(
            update={
                "model": await self._validate_model_has_instance(
                    ModelId(payload.model)
                ),
                "stream": False,
                "partial_images": 0,
                "advanced_params": _ensure_seed(payload.advanced_params),
            }
        )

        stream = await self._start(payload)

        return await self._collect_image_generation_with_stats(
            request=request,
            stream=stream,
            num_images=payload.n or 1,
            response_format=payload.response_format or "b64_json",
        )

    async def _start_image_edits(
        self,
        image: UploadFile,
        prompt: str,
        model: ModelId,
        n: int,
        size: ImageSize,
        response_format: Literal["url", "b64_json"],
        input_fidelity: Literal["low", "high"],
        stream: bool,
        partial_images: int,
        bench: bool,
        quality: Literal["high", "medium", "low"],
        output_format: Literal["png", "jpeg", "webp"],
        advanced_params: AdvancedImageParams | None,
    ) -> ServeStream:
        """Send an image edit, its image inline, to the instance that will run it"""
        validated_model = await self._validate_model_has_instance(model)
        advanced_params = _ensure_seed(advanced_params)

        image_content = await image.read()
        image_data = base64.b64encode(image_content).decode("utf-8")

        image_strength = 0.7 if input_fidelity == "high" else 0.3

        logger.info(f"Sending input image: {len(image_data)} bytes")
        return await self._start(
            ImageEditsTaskParams(
                image_data=image_data,
                prompt=prompt,
                model=validated_model,
                n=n,
                size=size,
                response_format=response_format,
                image_strength=image_strength,
                stream=stream,
                partial_images=partial_images,
                bench=bench,
                quality=quality,
                output_format=output_format,
                advanced_params=advanced_params,
            )
        )

    async def image_edits(
        self,
        request: Request,
        image: UploadFile = File(...),  # noqa: B008
        prompt: str = Form(...),
        model: str = Form(...),
        n: int = Form(1),
        size: str | None = Form(None),
        response_format: Literal["url", "b64_json"] = Form("b64_json"),
        input_fidelity: Literal["low", "high"] = Form("low"),
        stream: str = Form("false"),
        partial_images: str = Form("0"),
        quality: Literal["high", "medium", "low"] = Form("medium"),
        output_format: Literal["png", "jpeg", "webp"] = Form("png"),
        advanced_params: str | None = Form(None),
    ) -> ImageGenerationResponse | StreamingResponse:
        """Handle image editing requests (img2img)."""
        # Parse string form values to proper types
        stream_bool = stream.lower() in ("true", "1", "yes")
        partial_images_int = int(partial_images) if partial_images.isdigit() else 0

        parsed_advanced_params: AdvancedImageParams | None = None
        if advanced_params:
            with contextlib.suppress(Exception):
                parsed_advanced_params = AdvancedImageParams.model_validate_json(
                    advanced_params
                )

        serve_stream = await self._start_image_edits(
            image=image,
            prompt=prompt,
            model=ModelId(model),
            n=n,
            size=normalize_image_size(size),
            response_format=response_format,
            input_fidelity=input_fidelity,
            stream=stream_bool,
            partial_images=partial_images_int,
            bench=False,
            quality=quality,
            output_format=output_format,
            advanced_params=parsed_advanced_params,
        )

        if stream_bool and partial_images_int > 0:
            return StreamingResponse(
                self._generate_image_stream(
                    request=request,
                    stream=serve_stream,
                    num_images=n,
                    response_format=response_format,
                ),
                media_type="text/event-stream",
            )

        return await self._collect_image_generation(
            request=request,
            stream=serve_stream,
            num_images=n,
            response_format=response_format,
        )

    async def bench_image_edits(
        self,
        request: Request,
        image: UploadFile = File(...),  # noqa: B008
        prompt: str = Form(...),
        model: str = Form(...),
        n: int = Form(1),
        size: str | None = Form(None),
        response_format: Literal["url", "b64_json"] = Form("b64_json"),
        input_fidelity: Literal["low", "high"] = Form("low"),
        quality: Literal["high", "medium", "low"] = Form("medium"),
        output_format: Literal["png", "jpeg", "webp"] = Form("png"),
        advanced_params: str | None = Form(None),
    ) -> BenchImageGenerationResponse:
        """Handle benchmark image editing requests with generation stats."""
        parsed_advanced_params: AdvancedImageParams | None = None
        if advanced_params:
            with contextlib.suppress(Exception):
                parsed_advanced_params = AdvancedImageParams.model_validate_json(
                    advanced_params
                )

        serve_stream = await self._start_image_edits(
            image=image,
            prompt=prompt,
            model=ModelId(model),
            n=n,
            size=normalize_image_size(size),
            response_format=response_format,
            input_fidelity=input_fidelity,
            stream=False,
            partial_images=0,
            bench=True,
            quality=quality,
            output_format=output_format,
            advanced_params=parsed_advanced_params,
        )

        return await self._collect_image_generation_with_stats(
            request=request,
            stream=serve_stream,
            num_images=n,
            response_format=response_format,
        )

    async def claude_messages(
        self,
        payload: ClaudeMessagesRequest,
        request: Request = None,  # pyright: ignore[reportArgumentType]
    ) -> ClaudeMessagesResponse | StreamingResponse:
        """Claude Messages API - adapter."""
        task_params = await claude_request_to_text_generation(payload)
        command_id, chunks = await self._text_chunks(task_params, request)

        if payload.stream:
            return StreamingResponse(
                with_sse_keepalive(
                    generate_claude_stream(
                        command_id,
                        payload.model,
                        chunks,
                    ),
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "close",
                    "X-Accel-Buffering": "no",
                },
            )
        else:
            return CollectedResponse(
                collect_claude_response(
                    command_id,
                    payload.model,
                    chunks,
                ),
                media_type="application/json",
            )

    async def openai_responses(
        self,
        payload: ResponsesRequest,
        request: Request = None,  # pyright: ignore[reportArgumentType]
    ) -> ResponsesResponse | StreamingResponse:
        """OpenAI Responses API."""
        task_params = await responses_request_to_text_generation(payload)
        command_id, chunks = await self._text_chunks(task_params, request)

        if payload.stream:
            return StreamingResponse(
                with_sse_keepalive(
                    generate_responses_stream(
                        command_id,
                        payload.model,
                        chunks,
                    ),
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "close",
                    "X-Accel-Buffering": "no",
                },
            )

        else:
            return CollectedResponse(
                collect_responses_response(
                    command_id,
                    payload.model,
                    chunks,
                ),
                media_type="application/json",
            )

    async def _ollama_root(self) -> JSONResponse:
        """Respond to HEAD / from Ollama CLI connectivity checks."""
        return JSONResponse(content="Ollama is running")

    async def ollama_chat(
        self, request: Request
    ) -> OllamaChatResponse | StreamingResponse:
        """Ollama Chat API — accepts JSON regardless of Content-Type."""
        body = await request.body()
        payload = OllamaChatRequest.model_validate_json(body)
        task_params = ollama_request_to_text_generation(payload)
        command_id, chunks = await self._text_chunks(task_params, request)

        if payload.stream:
            return StreamingResponse(
                generate_ollama_chat_stream(
                    command_id,
                    chunks,
                ),
                media_type="application/x-ndjson",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "close",
                    "X-Accel-Buffering": "no",
                },
            )
        else:
            return CollectedResponse(
                collect_ollama_chat_response(
                    command_id,
                    chunks,
                ),
                media_type="application/json",
            )

    async def ollama_generate(
        self, request: Request
    ) -> OllamaGenerateResponse | StreamingResponse:
        """Ollama Generate API — accepts JSON regardless of Content-Type."""
        body = await request.body()
        payload = OllamaGenerateRequest.model_validate_json(body)
        task_params = ollama_generate_request_to_text_generation(payload)
        command_id, chunks = await self._text_chunks(task_params, request)

        if payload.stream:
            return StreamingResponse(
                generate_ollama_generate_stream(
                    command_id,
                    chunks,
                ),
                media_type="application/x-ndjson",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "close",
                    "X-Accel-Buffering": "no",
                },
            )
        else:
            return CollectedResponse(
                collect_ollama_generate_response(
                    command_id,
                    chunks,
                ),
                media_type="application/json",
            )

    async def ollama_tags(self) -> OllamaTagsResponse:
        """Returns list of models in Ollama tags format. We return the downloaded ones only."""

        downloaded_model_ids: set[ModelId] = set()
        for node_downloads in self.state.downloads.values():
            for dl in node_downloads:
                if isinstance(dl, DownloadCompleted):
                    downloaded_model_ids.add(dl.shard_metadata.model_card.model_id)

        cards = [
            c
            for c in await model_cards.card_cache.list_all()
            if c.model_id in downloaded_model_ids
        ]

        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return OllamaTagsResponse(
            models=[
                OllamaModelTag(
                    name=str(card.model_id),
                    model=str(card.model_id),
                    modified_at=now,
                    size=card.storage_size.in_bytes,
                    digest="sha256:000000000000",
                    details=OllamaModelDetails(
                        family=card.family or None,
                        quantization_level=card.quantization or None,
                    ),
                )
                for card in cards
            ]
        )

    async def ollama_show(self, request: Request) -> OllamaShowResponse:
        """Returns model information in Ollama show format."""
        body = await request.body()
        payload = OllamaShowRequest.model_validate_json(body)
        model_name = payload.name or payload.model
        if not model_name:
            raise HTTPException(status_code=400, detail="name or model is required")
        try:
            card = await ModelCard.load(ModelId(model_name))
        except Exception as exc:
            raise HTTPException(
                status_code=404, detail=f"Model not found: {model_name}"
            ) from exc

        capabilities: list[OllamaCapability] = []
        if ModelTask.TextGeneration in card.tasks:
            capabilities.extend(("completion", "tools"))
        if card.vision is not None:
            capabilities.append("vision")

        architecture = card.family or "unknown"
        model_info: dict[str, Any] = {
            "general.architecture": architecture,
            "general.basename": card.base_model or str(card.model_id),
        }
        if card.context_length > 0:
            model_info[f"{architecture}.context_length"] = card.context_length

        return OllamaShowResponse(
            modelfile=f"FROM {card.model_id}",
            template="{{ .Prompt }}",
            details=OllamaModelDetails(
                family=card.family or None,
                quantization_level=card.quantization or None,
            ),
            model_info=model_info,
            capabilities=capabilities,
        )

    async def ollama_ps(self) -> OllamaPsResponse:
        """Returns list of running models (active instances)."""
        models: list[OllamaPsModel] = []
        seen: set[str] = set()
        for instance in self.state.instances.values():
            model_id = str(instance.shard_assignments.model_id)
            if model_id in seen:
                continue
            seen.add(model_id)
            models.append(
                OllamaPsModel(
                    name=model_id,
                    model=model_id,
                    size=0,
                )
            )
        return OllamaPsResponse(models=models)

    async def ollama_version(self) -> dict[str, str]:
        """Returns version information for Ollama API compatibility."""
        return {"version": "1.0.0"}

    async def get_models(self, status: str | None = Query(default=None)) -> ModelList:
        """Returns list of available models, optionally filtered by being downloaded."""
        cards = await model_cards.card_cache.list_all()

        if status == "downloaded":
            downloaded_model_ids: set[str] = set()
            for node_downloads in self.state.downloads.values():
                for dl in node_downloads:
                    if isinstance(dl, DownloadCompleted):
                        downloaded_model_ids.add(dl.shard_metadata.model_card.model_id)
            cards = [c for c in cards if c.model_id in downloaded_model_ids]

        return ModelList(
            data=[
                ModelListModel(
                    id=card.model_id,
                    hugging_face_id=card.model_id,
                    name=card.model_id.short(),
                    description="",
                    tags=[],
                    storage_size_megabytes=card.storage_size.in_mb,
                    supports_tensor=card.supports_tensor,
                    tasks=[task.value for task in card.tasks],
                    is_custom=card.is_custom,
                    family=card.family,
                    quantization=card.quantization,
                    base_model=card.base_model,
                    capabilities=card.capabilities,
                    reasoning_dialect=card.reasoning_dialect,
                    context_length=card.context_length,
                )
                for card in cards
            ]
        )

    async def get_models_and_aliases(
        self, status: str | None = Query(default=None)
    ) -> ModelList:
        """For clients, which look up a model's context length here: the residency file's other
        names for a model as well (adurham fork)"""
        models = await self.get_models(status)
        if self._residency is not None:
            names = self._residency.config.aliases()
            models.data += [
                model.model_copy(update={"id": alias, "name": alias})
                for model in models.data
                for alias in names.get(model.id, ())
            ]
        return models

    async def add_custom_model(self, payload: AddCustomModelParams) -> ModelListModel:
        """Fetch a model from HuggingFace and save as a custom model card, then sync across the cluster."""
        try:
            card = await ModelCard.fetch_from_hf(payload.model_id)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Failed to fetch model: {exc}"
            ) from exc

        await self._apply_cluster_command(AddCustomModelCard(model_card=card))

        # Immediately update the local cache so the subsequent GET /models
        # returns the new model without waiting for the event round-trip.
        model_cards.card_cache.cc[card.model_id] = card

        return ModelListModel(
            id=card.model_id,
            hugging_face_id=card.model_id,
            name=card.model_id.short(),
            description="",
            tags=[],
            storage_size_megabytes=int(card.storage_size.in_mb),
            supports_tensor=card.supports_tensor,
            tasks=[task.value for task in card.tasks],
            is_custom=True,
        )

    async def delete_custom_model(self, model_id: ModelId) -> JSONResponse:
        """Delete a user-added custom model card and sync deletion across the cluster."""
        card = model_cards.card_cache.get(model_id)
        if card is None or not card.is_custom:
            raise HTTPException(status_code=404, detail="Custom model card not found")

        await self._apply_cluster_command(DeleteCustomModelCard(model_id=model_id))

        return JSONResponse(
            {"message": "Model card deleted", "model_id": str(model_id)}
        )

    async def search_models(
        self, query: str = "", limit: int = 20
    ) -> list[HuggingFaceSearchResult]:
        """Search HuggingFace Hub — tries mlx-community first, falls back to all of HuggingFace."""
        from huggingface_hub import ModelInfo, list_models

        def _to_results(models: Iterable[ModelInfo]) -> list[HuggingFaceSearchResult]:
            return [
                HuggingFaceSearchResult(
                    id=m.id,
                    author=m.author or "",
                    downloads=m.downloads or 0,
                    likes=m.likes or 0,
                    last_modified=str(m.last_modified or ""),
                    tags=list(m.tags or []),
                )
                for m in models
            ]

        # Search mlx-community first
        mlx_results = _to_results(
            list_models(
                search=query or None,
                author="mlx-community",
                sort="downloads",
                limit=limit,
            )
        )
        if mlx_results:
            return mlx_results

        # Fall back to searching all of HuggingFace
        return _to_results(
            list_models(
                search=query or None,
                sort="downloads",
                limit=limit,
            )
        )

    async def run(self):
        shutdown_ev = anyio.Event()

        try:
            async with self._tg as tg:
                logger.info("Starting API")
                await to_thread.run_sync(
                    partial(shutil.rmtree, _OLD_API_EVENT_LOG_DIR, ignore_errors=True)
                )
                tg.start_soon(self._apply_state)
                tg.start_soon(self._pause_on_new_election)
                tg.start_soon(self._cleanup_expired_images)
                tg.start_soon(self._serving.run)
                if self._residency is not None:
                    tg.start_soon(self._residency.run)
                tg.start_soon(self.run_api, shutdown_ev)
                tg.start_soon(self._print_banner_once_serving)
                try:
                    await anyio.sleep_forever()
                finally:
                    shutdown_ev.set()
        finally:
            self.command_sender.close()
            self.event_receiver.close()

    async def run_api(self, ev: anyio.Event):
        await serve_on_socket(self.app, self._listening_socket, ev)

    async def _print_banner_once_serving(self) -> None:
        """Print the startup banner once the API answers requests, so its URL works when shown."""
        async with httpx.AsyncClient(trust_env=False) as client:
            while True:
                try:
                    await client.get(f"http://127.0.0.1:{self.port}/node_id", timeout=1)
                    break
                except httpx.TransportError:
                    await anyio.sleep(0.05)
        print_startup_banner(self.port)

    async def _apply_state(self):
        with self.event_receiver as events:
            async for i_event in events:
                if isinstance(i_event, StateSnapshot):
                    self._apply_snapshot(i_event)
                    continue
                self._recent_events.append(i_event.event)
                self.state = apply(self.state, i_event)
                self._note_applied_cluster_commands()
                self._tell_residency(i_event.event)
                if isinstance(i_event.event, TracesCollected):
                    self._collect_traces(i_event.event)
                if (
                    isinstance(i_event.event, NodeGatheredInfo)
                    and i_event.event.node_id == self.node_id
                ):
                    record_node_gathered_info(self.node_id, i_event.event.info)

    def _apply_snapshot(self, snapshot: StateSnapshot) -> None:
        # Requests in flight carry on: their output doesn't come through here
        lost_changes = self._changes_lost_with_old_master(snapshot)
        self.state = snapshot.state
        self._master_session = snapshot.session
        self._note_applied_cluster_commands()
        if self._residency is not None:
            self._residency.changed()
        # A snapshot comes from a master that is up and answering: usually a new one, which
        # never saw the commands sent to the old one. Send them again now rather than at the
        # next resend.
        for pending in self._pending_cluster_commands.values():
            pending.wake.set()
        for command in lost_changes:
            logger.warning(
                f"{type(command).__name__} {command.command_id} applied under the previous "
                "master is missing from the new master's state; sending it again"
            )
            self._tg.start_soon(self._send_lost_change_again, command)

    def _tell_residency(self, event: Event) -> None:
        residency = self._residency
        if residency is None:
            return
        if isinstance(event, RunnerStatusUpdated):
            residency.heard_from(str(event.runner_id))
        if isinstance(
            event,
            (
                RunnerStatusUpdated,
                InstanceCreated,
                InstanceDeleted,
                DeploymentRemoved,
                NodeTimedOut,
                NodeLeft,
            ),
        ):
            residency.changed()

    def _collect_traces(self, event: TracesCollected) -> None:
        """Keep each rank's traces of an image request from this node, and save them merged
        once every rank has sent its own"""
        ranks = self._trace_ranks.get(event.task_id)
        if ranks is None:
            return  # another node's request
        collected = self._pending_traces.setdefault(event.task_id, {})
        collected[event.rank] = event.traces
        if len(collected) < ranks:
            return
        del self._pending_traces[event.task_id]
        del self._trace_ranks[event.task_id]
        traces = [
            TraceEvent(
                name=trace.name,
                start_us=trace.start_us,
                duration_us=trace.duration_us,
                rank=trace.rank,
                category=trace.category,
            )
            for rank_traces in collected.values()
            for trace in rank_traces
        ]
        output_path = EXO_TRACING_CACHE_DIR / f"trace_{event.task_id}.json"
        export_trace(traces, output_path)
        logger.debug(f"Saved merged trace to {output_path}")

    async def _pause_on_new_election(self):
        with self.election_receiver as ems:
            async for message in ems:
                # A heartbeat can carry a newer clock without an election result following it
                if message.heartbeat:
                    continue
                if message.clock > self.last_completed_election:
                    self.paused = True

    async def _cleanup_expired_images(self):
        """Periodically clean up expired images from the store."""
        cleanup_interval_seconds = 300  # 5 minutes
        while True:
            await anyio.sleep(cleanup_interval_seconds)
            removed = self._image_store.cleanup_expired()
            if removed > 0:
                logger.debug(f"Cleaned up {removed} expired images")

    @functools.cached_property
    def _pending_cluster_commands(self) -> dict[CommandId, PendingClusterCommand]:
        """Commands that change the cluster, sent but not yet seen applied."""
        return {}

    @functools.cached_property
    def _applied_cluster_commands(
        self,
    ) -> dict[
        DeploymentId | InstanceId | InstanceLinkId | ModelId, AppliedClusterCommand
    ]:
        """The changes this node's requests made recently, by what they change: the latest
        request about each deployment, instance, link or card. See
        _changes_lost_with_old_master."""
        return {}

    @functools.cached_property
    def _withdrawn_cluster_commands(
        self,
    ) -> dict[
        DeploymentId | InstanceId | InstanceLinkId | ModelId, WithdrawnClusterCommand
    ]:
        """Launches and new links answered 503, by what they change, to undo should they still
        apply. Kept until then, or until a request about the same deployment or link."""
        return {}

    async def _send(self, command: Command):
        while self.paused:
            await self.paused_ev.wait()
        tracing = command_trace_enabled()
        if tracing:
            logger.info(f"[CMDX] publish begin {command_meta(command)}")
        await self.command_sender.send(
            ForwarderCommand(origin=self._system_id, command=command)
        )
        if tracing:
            logger.info(f"[CMDX] publish done {command_meta(command)}")

    async def _apply_cluster_command(self, command: ClusterCommand) -> None:
        """Send a command that changes the cluster, and return once this node's state shows
        it applied. Raises a 503 if the change isn't seen within CLUSTER_COMMAND_TIMEOUT.

        Before, a launch sent as the master died was answered as accepted and never happened.
        After a 503 a launch or a new link is called off: should a copy still apply, this
        node undoes it, so the failure the client was told of holds.
        """
        target = changed_by(command)
        # A request about what a failed one called off takes over from it: its outcome is
        # the one the client acts on. If a late copy of the failed one is being undone, it
        # starts from the state after that.
        withdrawn = self._withdrawn_cluster_commands.pop(target, None)
        if withdrawn is not None and withdrawn.undo_finished is not None:
            await withdrawn.undo_finished.wait()
        undo = undoing_command(command, self.state)
        if await self._send_until_applied(command):
            return
        logger.warning(
            f"Giving up on {type(command).__name__} {command.command_id}: not applied "
            f"after {CLUSTER_COMMAND_TIMEOUT:.0f}s"
        )
        if undo is None:
            raise HTTPException(status_code=503, detail=_NOT_APPLIED_MESSAGE)
        self._withdrawn_cluster_commands[target] = WithdrawnClusterCommand(
            command=command, undo=undo
        )
        raise HTTPException(
            status_code=503,
            detail=_LAUNCH_WITHDRAWN_MESSAGE
            if isinstance(command, CreateDeployment)
            else _WITHDRAWN_MESSAGE,
        )

    async def _send_until_applied(self, command: ClusterCommand) -> bool:
        """Send a command that changes the cluster until this node's state shows it applied,
        and say whether it did within CLUSTER_COMMAND_TIMEOUT.

        The master publishes only the events a command leads to, so the effect in the state is
        the only sign it arrived. The command is sent again whenever this node catches up from
        a new master's state, and every CLUSTER_COMMAND_RESEND_INTERVAL otherwise. Applying one
        of these commands twice changes nothing, and one that would change nothing now (a
        repeat) isn't sent at all.
        """
        if command_already_applied(command, self.state):
            self._keep_applied(command)
            return True
        command_id = command.command_id
        pending = PendingClusterCommand(command=command)
        self._pending_cluster_commands[command_id] = pending
        try:
            with anyio.move_on_after(CLUSTER_COMMAND_TIMEOUT):
                while not pending.applied:
                    await self._send(command)
                    with anyio.move_on_after(CLUSTER_COMMAND_RESEND_INTERVAL):
                        await pending.wake.wait()
                    pending.wake = anyio.Event()
                    if not pending.applied:
                        logger.warning(
                            f"{type(command).__name__} {command_id} not applied yet; "
                            "sending it again"
                        )
            # One last look: the state may have caught up just as time ran out
            return pending.applied or command_applied(command, self.state)
        finally:
            self._pending_cluster_commands.pop(command_id, None)

    def _note_applied_cluster_commands(self) -> None:
        """Mark the pending cluster commands the state now shows applied, and undo the
        withdrawn ones that applied after all. Called after every change to the state, so a
        change undone soon after (an instance created, then deleted as its node is lost)
        still counts as applied."""
        for pending in self._pending_cluster_commands.values():
            if not pending.applied and command_applied(pending.command, self.state):
                pending.applied = True
                pending.wake.set()
                self._keep_applied(pending.command)
        now = time.monotonic()
        # A kept change the state no longer shows was changed again since (by another
        # request, or by the master): it is no longer this node's to restore
        for target, applied in list(self._applied_cluster_commands.items()):
            if (
                now - applied.applied_at > CLUSTER_COMMAND_TIMEOUT
                or not command_in_effect(applied.command, self.state)
            ):
                del self._applied_cluster_commands[target]
        # A called-off change is watched for a copy that still applies for
        # CLUSTER_COMMAND_TIMEOUT after its request was answered: as long as a copy sent before
        # the answer can take to reach a master that applies it, through a change of master. A
        # copy applied later (at the heal of a longer split) isn't undone. Without a limit, a
        # launch the master refused would be checked on every event for the life of the node.
        for target, withdrawn in list(self._withdrawn_cluster_commands.items()):
            if withdrawn.undo_finished is not None:
                continue
            if command_applied(withdrawn.command, self.state):
                withdrawn.undo_finished = anyio.Event()
                self._tg.start_soon(self._undo_withdrawn_command, withdrawn)
            elif now - withdrawn.withdrawn_at > CLUSTER_COMMAND_TIMEOUT:
                del self._withdrawn_cluster_commands[target]

    def _keep_applied(self, command: ClusterCommand) -> None:
        self._applied_cluster_commands[changed_by(command)] = AppliedClusterCommand(
            command=command,
            applied_at=time.monotonic(),
            session=self._master_session,
        )

    def _changes_lost_with_old_master(
        self, snapshot: StateSnapshot
    ) -> list[ClusterCommand]:
        """The changes this node's requests made, still in its state, that a new master's
        snapshot lacks: the master that applied them was replaced by one that never saw
        them (the other side of a split that healed, or a master lost before its last events
        reached the next one), so they are sent again, under a new command id. The request
        was already answered.

        A change is kept for CLUSTER_COMMAND_TIMEOUT after it applied, the longest a lost
        master takes to be replaced. A change this node saw undone since isn't restored, and
        neither is one missing from a snapshot of the same master (this node fell behind,
        and the master changed it in the events skipped)."""
        lost: list[ClusterCommand] = []
        now = time.monotonic()
        for target, applied in list(self._applied_cluster_commands.items()):
            if now - applied.applied_at > CLUSTER_COMMAND_TIMEOUT:
                del self._applied_cluster_commands[target]
            elif not command_applied(applied.command, snapshot.state):
                del self._applied_cluster_commands[target]
                if applied.session != snapshot.session:
                    lost.append(applied.command)
        return lost

    async def _send_lost_change_again(self, command: ClusterCommand) -> None:
        # Under a new id: the new master may have seen the old one (as the link came back,
        # say) and not applied it, and it ignores a command id it has processed. The instance,
        # link or card the change names keeps it from being applied twice.
        command = command.model_copy(update={"command_id": CommandId()})
        if not await self._send_until_applied(command):
            logger.error(
                f"{type(command).__name__} {command.command_id}, lost with the previous "
                f"master, was not applied again within {CLUSTER_COMMAND_TIMEOUT:.0f}s"
            )

    async def _undo_withdrawn_command(self, withdrawn: WithdrawnClusterCommand) -> None:
        command, undo = withdrawn.command, withdrawn.undo
        logger.warning(
            f"{type(command).__name__} {command.command_id} applied after its request "
            f"was answered as failed; undoing it with {type(undo).__name__}"
        )
        finished = withdrawn.undo_finished
        assert finished is not None
        try:
            undone = await self._send_until_applied(undo)
        finally:
            finished.set()
        target = changed_by(command)
        if undone:
            if self._withdrawn_cluster_commands.get(target) is withdrawn:
                del self._withdrawn_cluster_commands[target]
            return
        logger.error(
            f"Couldn't undo {type(command).__name__} {command.command_id}: "
            f"{type(undo).__name__} not applied after {CLUSTER_COMMAND_TIMEOUT:.0f}s; "
            "trying again at the next change to the state"
        )
        withdrawn.undo_finished = None

    async def _send_download(self, command: DownloadCommand):
        await self.download_command_sender.send(
            ForwarderDownloadCommand(origin=self._system_id, command=command)
        )

    async def start_download(
        self, payload: StartDownloadParams
    ) -> StartDownloadResponse:
        if payload.shard_metadata is not None:
            shard = payload.shard_metadata
        else:
            # Only the catalogue: no lookup on Hugging Face, which would add a card for an
            # unknown id on this node alone
            card = next(
                (
                    card
                    for card in await model_cards.card_cache.list_all()
                    if card.model_id == payload.model_id
                ),
                None,
            )
            if card is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"{payload.model_id} isn't in the model catalogue. Add it as "
                    "a custom model first.",
                )
            shard = whole_model_shard(card)
        command = StartDownload(
            target_node_id=payload.target_node_id,
            shard_metadata=shard,
            # Copied from a node that has it, where there is one (adurham fork)
            repo_url=find_peer_repo_url(
                node_id=payload.target_node_id,
                model_id=str(shard.model_card.model_id),
                global_download_status=self.state.downloads,
                node_network=self.state.node_network,
            ),
        )
        await self._send_download(command)
        return StartDownloadResponse(command_id=command.command_id)

    async def pause_download(
        self, payload: PauseDownloadParams
    ) -> PauseDownloadResponse:
        command = CancelDownload(
            target_node_id=payload.target_node_id,
            model_id=ModelId(payload.model_id),
        )
        await self._send_download(command)
        return PauseDownloadResponse(command_id=command.command_id)

    async def delete_download(
        self, node_id: NodeId, model_id: ModelId
    ) -> DeleteDownloadResponse:
        try:
            ModelId(model_id).normalize()
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        command = DeleteDownload(
            target_node_id=node_id,
            model_id=ModelId(model_id),
        )
        await self._send_download(command)
        return DeleteDownloadResponse(command_id=command.command_id)

    async def cancel_download(
        self,
        payload: CancelDownloadParams,
    ) -> CancelDownloadResponse:
        command = CancelDownload(
            target_node_id=payload.target_node_id,
            model_id=payload.model_id,
        )
        await self._send_download(command)
        return CancelDownloadResponse(command_id=command.command_id)

    @staticmethod
    def _get_trace_path(task_id: str) -> Path:
        trace_path = EXO_TRACING_CACHE_DIR / f"trace_{task_id}.json"
        if not trace_path.resolve().is_relative_to(EXO_TRACING_CACHE_DIR.resolve()):
            raise HTTPException(status_code=400, detail=f"Invalid task ID: {task_id}")
        return trace_path

    async def list_traces(self) -> TraceListResponse:
        traces: list[TraceListItem] = []

        for trace_file in sorted(
            EXO_TRACING_CACHE_DIR.glob("trace_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            # Extract task_id from filename (trace_{task_id}.json)
            task_id = trace_file.stem.removeprefix("trace_")
            stat = trace_file.stat()
            created_at = datetime.fromtimestamp(
                stat.st_mtime, tz=timezone.utc
            ).isoformat()
            traces.append(
                TraceListItem(
                    task_id=task_id,
                    created_at=created_at,
                    file_size=stat.st_size,
                )
            )

        return TraceListResponse(traces=traces)

    async def get_trace(self, task_id: str) -> TraceResponse:
        trace_path = self._get_trace_path(task_id)

        if not trace_path.exists():
            raise HTTPException(status_code=404, detail=f"Trace not found: {task_id}")

        trace_events = load_trace_file(trace_path)

        return TraceResponse(
            task_id=task_id,
            traces=[
                TraceEventResponse(
                    name=event.name,
                    start_us=event.start_us,
                    duration_us=event.duration_us,
                    rank=event.rank,
                    category=event.category,
                )
                for event in trace_events
            ],
        )

    async def get_trace_stats(self, task_id: str) -> TraceStatsResponse:
        trace_path = self._get_trace_path(task_id)

        if not trace_path.exists():
            raise HTTPException(status_code=404, detail=f"Trace not found: {task_id}")

        trace_events = load_trace_file(trace_path)
        stats = compute_stats(trace_events)

        return TraceStatsResponse(
            task_id=task_id,
            total_wall_time_us=stats.total_wall_time_us,
            by_category={
                category: TraceCategoryStats(
                    total_us=cat_stats.total_us,
                    count=cat_stats.count,
                    min_us=cat_stats.min_us,
                    max_us=cat_stats.max_us,
                    avg_us=cat_stats.avg_us,
                )
                for category, cat_stats in stats.by_category.items()
            },
            by_rank={
                rank: TraceRankStats(
                    by_category={
                        category: TraceCategoryStats(
                            total_us=cat_stats.total_us,
                            count=cat_stats.count,
                            min_us=cat_stats.min_us,
                            max_us=cat_stats.max_us,
                            avg_us=cat_stats.avg_us,
                        )
                        for category, cat_stats in rank_stats.items()
                    }
                )
                for rank, rank_stats in stats.by_rank.items()
            },
        )

    async def get_trace_raw(self, task_id: str) -> FileResponse:
        trace_path = self._get_trace_path(task_id)

        if not trace_path.exists():
            raise HTTPException(status_code=404, detail=f"Trace not found: {task_id}")

        return FileResponse(
            path=trace_path,
            media_type="application/json",
            filename=f"trace_{task_id}.json",
        )

    async def delete_traces(self, request: DeleteTracesRequest) -> DeleteTracesResponse:
        deleted: list[str] = []
        not_found: list[str] = []
        for task_id in request.task_ids:
            trace_path = self._get_trace_path(task_id)
            if trace_path.exists():
                trace_path.unlink()
                deleted.append(task_id)
            else:
                not_found.append(task_id)
        return DeleteTracesResponse(deleted=deleted, not_found=not_found)

    async def get_onboarding(self) -> JSONResponse:
        return JSONResponse({"completed": ONBOARDING_COMPLETE_FILE.exists()})

    async def complete_onboarding(self) -> JSONResponse:
        ONBOARDING_COMPLETE_FILE.parent.mkdir(parents=True, exist_ok=True)
        ONBOARDING_COMPLETE_FILE.write_text("true")
        return JSONResponse({"completed": True})
