import time
from collections.abc import Generator
from typing import Annotated, Any, Literal, get_args
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

from exo.routing.wire import DeviceOnOtherVersion
from exo.shared.models.model_cards import ModelCard, ModelId
from exo.shared.types.common import CommandId, DeploymentId, NodeId
from exo.shared.types.memory import Memory
from exo.shared.types.text_generation import (
    ReasoningDialect,
    ReasoningEffort,
    clamp_reasoning_effort,
)
from exo.shared.types.worker.instances import Instance, InstanceId, InstanceMeta
from exo.shared.types.worker.shards import Sharding, ShardMetadata
from exo.utils.pydantic_ext import FrozenModel

FinishReason = Literal[
    "stop", "length", "tool_calls", "content_filter", "function_call", "error"
]

# Classifies WHY a tool-call generation failed to parse, so the failure is
# observable in metrics (exo_tool_call_parse_failures_total) instead of being
# silently folded into a generic "error" finish. Set at the parser error sites
# in model_output_parsers.py and carried through GenerationResponse -> ErrorChunk
# to the master, which records it. ``None`` on a non-tool-call error (a runner
# crash / generation error that isn't a parse failure).
#   * malformed     — wrapper present + sentinel confirmed, but invoke body
#                     could not be parsed even after garble repair.
#   * unterminated  — a confirmed-real block opened but the stream ended before
#                     its closing marker arrived.
#   * sentinelless  — right tool-call STRUCTURE in the wrong dialect (no ｜DSML｜
#                     sentinel on the tags).
ToolCallParseFailureKind = Literal["malformed", "unterminated", "sentinelless"]


class ErrorInfo(BaseModel):
    message: str
    type: str
    param: str | None = None
    # The HTTP status, or for a generation that failed, a stable code saying why (as
    # OpenAI's "context_length_exceeded"): see GenerationErrorCode
    code: int | str


class ErrorResponse(BaseModel):
    error: ErrorInfo


class ModelListModel(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "exo"
    # openwebui fields
    hugging_face_id: str = Field(default="")
    name: str = Field(default="")
    description: str = Field(default="")
    context_length: int = Field(default=0)
    tags: list[str] = Field(default=[])
    storage_size_megabytes: int = Field(default=0)
    supports_tensor: bool = Field(default=False)
    tasks: list[str] = Field(default=[])
    is_custom: bool = Field(default=False)
    family: str = Field(default="")
    quantization: str = Field(default="")
    base_model: str = Field(default="")
    capabilities: list[str] = Field(default_factory=list)
    reasoning_dialect: ReasoningDialect = "none"


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelListModel]


class ChatCompletionMessageText(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ChatCompletionMessageImageUrl(BaseModel):
    type: Literal["image_url"] = "image_url"
    image_url: dict[str, str]  # {"url": "data:image/png;base64,..."}


ChatCompletionContentPart = ChatCompletionMessageText | ChatCompletionMessageImageUrl


class ToolCallItem(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str
    index: int | None = None
    type: Literal["function"] = "function"
    function: ToolCallItem


class ChatCompletionMessage(BaseModel):
    role: Literal["system", "user", "assistant", "developer", "tool", "function"]
    content: (
        str | ChatCompletionContentPart | list[ChatCompletionContentPart] | None
    ) = None
    reasoning_content: str | None = None
    name: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    function_call: dict[str, Any] | None = None


class BenchChatCompletionMessage(ChatCompletionMessage):
    pass


class TopLogprobItem(BaseModel):
    token: str
    logprob: float
    bytes: list[int] | None = None


class LogprobsContentItem(BaseModel):
    token: str
    logprob: float
    bytes: list[int] | None = None
    top_logprobs: list[TopLogprobItem]


class Logprobs(BaseModel):
    content: list[LogprobsContentItem] | None = None


class PromptTokensDetails(BaseModel):
    cached_tokens: int = 0
    audio_tokens: int = 0


class CompletionTokensDetails(BaseModel):
    reasoning_tokens: int = 0
    audio_tokens: int = 0
    accepted_prediction_tokens: int = 0
    rejected_prediction_tokens: int = 0


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_tokens_details: PromptTokensDetails
    completion_tokens_details: CompletionTokensDetails


class ChoiceLoopCause(BaseModel):
    """Vendor extension on a choice: why the engine cut the turn short."""

    finish_cause: Literal["repetition_loop"] = "repetition_loop"
    cycle_period: int | None = None
    dropped_tokens: int = 0
    retryable: bool = False


class StreamingChoiceResponse(BaseModel):
    index: int
    delta: ChatCompletionMessage
    logprobs: Logprobs | None = None
    finish_reason: FinishReason | None = None
    usage: Usage | None = None
    dsv41: ChoiceLoopCause | None = None


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatCompletionMessage
    logprobs: Logprobs | None = None
    finish_reason: FinishReason | None = None
    dsv41: ChoiceLoopCause | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice | StreamingChoiceResponse]
    usage: Usage | None = None
    service_tier: str | None = None


class GenerationStats(BaseModel):
    prompt_tps: float
    generation_tps: float
    prompt_tokens: int
    generation_tokens: int
    peak_memory_usage: Memory
    prefix_cache_hit: Literal["none", "partial", "exact"] = "none"
    # MTP self-spec cumulative counters since the worker process started.
    # Master computes deltas across successive completion stats from the
    # same instance to drive Prometheus counters; receivers that don't
    # care about MTP can ignore these.
    mtp_cycles_cumulative: int = 0
    mtp_accepted_drafts_cumulative: int = 0
    # Round-11 phase-boundary instrumentation (EXO_PHASE_MARKS-gated). Maps
    # mark name -> milliseconds since the previous mark, ALL same-process
    # perf_counter deltas (see exo.worker.engines.mlx.phase_marks). None
    # when the env var is unset or the runner never called begin() for this
    # request (e.g. bench mode). NEVER a cross-node clock value -- do not
    # add API-side wall-clock fields into this same dict; the API's own
    # marks live in a separate, API-process-only structure and are joined
    # against this one only via same-clock interval subtraction in the
    # analysis script, never by direct comparison.
    phase_marks_ms: dict[str, float] | None = None
    # API-process phase marks (a1-a7, exo.api.phase_marks), attached by
    # generate_chat_stream() right before the terminal SSE frame -- these
    # are ALSO same-process perf_counter deltas, just a different process
    # than phase_marks_ms above. Never compare the two dicts' values
    # directly; each is only valid relative to its own process's clock.
    api_phase_marks_ms: dict[str, float] | None = None


class ImageGenerationStats(BaseModel):
    seconds_per_step: float
    total_generation_time: float

    num_inference_steps: int
    num_images: int

    image_width: int
    image_height: int

    peak_memory_usage: Memory


class NodePowerStats(BaseModel, frozen=True):
    node_id: NodeId
    samples: int
    avg_sys_power: float
    # Per-phase breakdown. Populated only when the caller marks a phase
    # boundary (e.g. prefill -> generation); None otherwise.
    prefill_avg_sys_power: float | None = None
    generation_avg_sys_power: float | None = None
    prefill_energy_joules: float | None = None
    generation_energy_joules: float | None = None


class PowerUsage(BaseModel, frozen=True):
    elapsed_seconds: float
    nodes: list[NodePowerStats]
    total_avg_sys_power_watts: float
    total_energy_joules: float
    # Split between the prefill (prompt-processing) phase and the
    # generation/decode phase. Populated only when the caller marks a phase
    # boundary; None otherwise. The two phase energies should sum to
    # approximately `total_energy_joules` (modulo interpolation rounding).
    prefill_seconds: float | None = None
    generation_seconds: float | None = None
    prefill_energy_joules: float | None = None
    generation_energy_joules: float | None = None
    prefill_avg_sys_power_watts: float | None = None
    generation_avg_sys_power_watts: float | None = None


class BenchChatCompletionResponse(ChatCompletionResponse):
    generation_stats: GenerationStats | None = None
    power_usage: PowerUsage | None = None


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model: ModelId
    frequency_penalty: float | None = None
    messages: list[ChatCompletionMessage]
    logit_bias: dict[str, int] | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = None
    max_tokens: int | None = None
    n: int | None = None
    presence_penalty: float | None = None
    response_format: dict[str, Any] | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    tools: list[dict[str, Any]] | None = None
    reasoning_effort: ReasoningEffort | None = None
    enable_thinking: bool | None = None
    # Optional client cap on the reasoning phase: how many tokens a still-open
    # reasoning block may run before the serve path forces a clean end-of-thinking
    # transition (the degeneration guard's reasoning-budget limiter). Omitted =>
    # the engine default applies. The wire field a client sets; carried through to
    # TextGenerationTaskParams unchanged.
    reasoning_budget_tokens: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    repetition_context_size: int | None = None
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    user: str | None = None
    # OpenAI-standard service-quality hint. We honor it as a prefix-cache
    # eviction-priority signal: a non-default tier ("flex"/"scale"/"batch")
    # marks the request as best-effort background work, so its KV-cache leaf is
    # evicted BEFORE interactive ("default"/"priority"/unset) sessions when the
    # prefix cache is over its session cap. Used by Hermes to tag background aux
    # calls (e.g. context compression) so they never evict a live conversation.
    service_tier: str | None = None
    # Opaque client-supplied correlation id. Listed with the request's
    # CommandId at GET /_exo/serving ("correlationIds") as soon as the request
    # is handed to its instance -- before prefill, and therefore before the
    # first streamed chunk carries the CommandId. Lets a client identify
    # its own in-flight request (and so cancel it) mid-prefill. Not
    # interpreted by exo and not required to be unique.
    correlation_id: str | None = None

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def clamp_over_ceiling_reasoning_effort(cls, v: object) -> object:
        """Clamp over-ceiling effort names down to the wire ceiling.

        Hermes / OpenAI-style clients may send ``max``/``ultra``; clamp those to
        ``xhigh`` instead of rejecting. Non-str values and unknown names pass
        through untouched so normal validation (and the 422 that names the
        valid set for a genuine typo) is unchanged.
        """
        if not isinstance(v, str):
            return v
        return clamp_reasoning_effort(v)


class BenchChatCompletionRequest(ChatCompletionRequest):
    use_prefix_cache: bool = False


class AddCustomModelParams(BaseModel):
    model_id: ModelId


class HuggingFaceSearchResult(BaseModel):
    id: str
    author: str = ""
    downloads: int = 0
    likes: int = 0
    last_modified: str = ""
    tags: list[str] = Field(default_factory=list)


class PlaceInstanceParams(BaseModel):
    model_id: ModelId
    sharding: Sharding = Sharding.Pipeline
    instance_meta: InstanceMeta = InstanceMeta.MlxRing
    min_nodes: int = 1


class DeploymentConstraints(BaseModel):
    """What the user fixed when launching: the model is only ever placed again with these.
    Without them, a model that loses a device may come back on fewer devices."""

    min_nodes: int = Field(default=1, ge=1)
    pinned_nodes: list[NodeId] = []


class CreateInstanceParams(BaseModel):
    instance: Instance
    constraints: DeploymentConstraints | None = None


class PlacementPreview(BaseModel):
    model_id: ModelId
    sharding: Sharding
    instance_meta: InstanceMeta
    instance: Instance | None = None
    # Keys are NodeId strings, values are additional bytes that would be used on that node
    memory_delta_by_node: dict[str, int] | None = None
    error: str | None = None


class PlacementPreviewResponse(BaseModel):
    previews: list[PlacementPreview]


class DeleteInstanceTaskParams(BaseModel):
    instance_id: str


class CreateInstanceResponse(BaseModel):
    message: str
    command_id: CommandId
    model_card: ModelCard
    # The launched model: DELETE /instance/{deployment_id} stops it, even while it waits to
    # be placed again
    deployment_id: DeploymentId


class ResumeDeploymentResponse(BaseModel):
    message: str
    command_id: CommandId
    deployment_id: DeploymentId


class DeleteInstanceResponse(BaseModel):
    message: str
    command_id: CommandId
    instance_id: InstanceId


class AwaitInstanceReadyMessage(BaseModel):
    type: Literal["ready"] = "ready"
    instance: Instance


class AwaitInstanceTimeoutMessage(BaseModel):
    type: Literal["timeout"] = "timeout"
    message: str


class CancelCommandResponse(BaseModel):
    message: str
    command_id: CommandId


class InstanceLinkBody(BaseModel):
    prefill_instances: list[InstanceId]
    decode_instances: list[InstanceId]


class InstanceLinkResponse(BaseModel):
    message: str
    command_id: CommandId


ImageSize = Literal[
    "auto",
    "512x512",
    "768x768",
    "1024x768",
    "768x1024",
    "1024x1024",
    "1024x1536",
    "1536x1024",
]


def normalize_image_size(v: object) -> ImageSize:
    """Shared validator for ImageSize fields: maps None → "auto" and rejects invalid values."""
    if v is None:
        return "auto"
    if v not in get_args(ImageSize):
        raise ValueError(f"Invalid size: {v!r}. Must be one of {get_args(ImageSize)}")
    return v  # pyright: ignore[reportReturnType]


class AdvancedImageParams(BaseModel):
    seed: Annotated[int, Field(ge=0)] | None = None
    num_inference_steps: Annotated[int, Field(ge=1, le=100)] | None = None
    guidance: Annotated[float, Field(ge=1.0, le=20.0)] | None = None
    negative_prompt: str | None = None
    num_sync_steps: Annotated[int, Field(ge=1, le=100)] | None = None


class ImageGenerationTaskParams(BaseModel):
    prompt: str
    background: str | None = None
    model: str
    moderation: str | None = None
    n: int | None = 1
    output_compression: int | None = None
    output_format: Literal["png", "jpeg", "webp"] = "png"
    partial_images: int | None = 0
    quality: Literal["high", "medium", "low"] | None = "medium"
    response_format: Literal["url", "b64_json"] | None = "b64_json"
    size: ImageSize = "auto"
    stream: bool | None = False
    style: str | None = "vivid"
    user: str | None = None
    advanced_params: AdvancedImageParams | None = None
    # Internal flag for benchmark mode - set by API, preserved through serialization
    bench: bool = False

    @field_validator("size", mode="before")
    @classmethod
    def normalize_size(cls, v: object) -> ImageSize:
        return normalize_image_size(v)


class BenchImageGenerationTaskParams(ImageGenerationTaskParams):
    bench: bool = True


class ImageEditsTaskParams(BaseModel):
    """Internal task params for image-editing requests."""

    image_data: str = ""  # Base64-encoded image, sent inline to the nodes that run it
    prompt: str
    model: str
    n: int | None = 1
    quality: Literal["high", "medium", "low"] | None = "medium"
    output_format: Literal["png", "jpeg", "webp"] = "png"
    response_format: Literal["url", "b64_json"] | None = "b64_json"
    size: ImageSize = "auto"
    image_strength: float | None = 0.7
    stream: bool = False
    partial_images: int | None = 0
    advanced_params: AdvancedImageParams | None = None
    bench: bool = False

    @field_validator("size", mode="before")
    @classmethod
    def normalize_size(cls, v: object) -> ImageSize:
        return normalize_image_size(v)

    def __repr_args__(self) -> Generator[tuple[str, Any], None, None]:
        for name, value in super().__repr_args__():  # pyright: ignore[reportAny]
            if name == "image_data":
                yield name, f"<{len(self.image_data)} chars>"
            elif name is not None:
                yield name, value


class ImageData(BaseModel):
    b64_json: str | None = None
    url: str | None = None
    revised_prompt: str | None = None

    def __repr_args__(self) -> Generator[tuple[str, Any], None, None]:
        for name, value in super().__repr_args__():  # pyright: ignore[reportAny]
            if name == "b64_json" and self.b64_json is not None:
                yield name, f"<{len(self.b64_json)} chars>"
            elif name is not None:
                yield name, value


class ImageGenerationResponse(BaseModel):
    created: int = Field(default_factory=lambda: int(time.time()))
    data: list[ImageData]


class BenchImageGenerationResponse(ImageGenerationResponse):
    generation_stats: ImageGenerationStats | None = None
    power_usage: PowerUsage | None = None


class ImageListItem(BaseModel, frozen=True):
    image_id: str
    url: str
    content_type: str
    expires_at: float


class ImageListResponse(BaseModel, frozen=True):
    data: list[ImageListItem]


class DevicesOnOtherVersionsResponse(FrozenModel):
    """Devices this node hears on the network, under its cluster name, that can't join the
    cluster because they run another version of exo"""

    # This node's
    wire_version: int
    build_id: str
    devices: list[DeviceOnOtherVersion]


class StartDownloadParams(FrozenModel):
    """What to download to a node: a shard, or a model from the catalogue in whole."""

    target_node_id: NodeId
    shard_metadata: ShardMetadata | None = None
    model_id: ModelId | None = None

    @model_validator(mode="after")
    def _one_of_shard_or_model(self) -> "StartDownloadParams":
        if (self.shard_metadata is None) == (self.model_id is None):
            raise ValueError("give exactly one of shard_metadata and model_id")
        return self


class StartDownloadResponse(FrozenModel):
    command_id: CommandId


class DeleteDownloadResponse(FrozenModel):
    command_id: CommandId


class CancelDownloadParams(FrozenModel):
    target_node_id: NodeId
    model_id: ModelId


class CancelDownloadResponse(FrozenModel):
    command_id: CommandId


class PauseDownloadParams(FrozenModel):
    target_node_id: NodeId
    model_id: ModelId


class PauseDownloadResponse(FrozenModel):
    command_id: CommandId


class TraceEventResponse(FrozenModel):
    name: str
    start_us: int
    duration_us: int
    rank: int
    category: str


class TraceResponse(FrozenModel):
    task_id: str
    traces: list[TraceEventResponse]


class TraceCategoryStats(FrozenModel):
    total_us: int
    count: int
    min_us: int
    max_us: int
    avg_us: float


class TraceRankStats(FrozenModel):
    by_category: dict[str, TraceCategoryStats]


class TraceStatsResponse(FrozenModel):
    task_id: str
    total_wall_time_us: int
    by_category: dict[str, TraceCategoryStats]
    by_rank: dict[int, TraceRankStats]


class TraceListItem(FrozenModel):
    task_id: str
    created_at: str
    file_size: int


class TraceListResponse(FrozenModel):
    traces: list[TraceListItem]


class DeleteTracesRequest(FrozenModel):
    task_ids: list[str]


class DeleteTracesResponse(FrozenModel):
    deleted: list[str]
    not_found: list[str]
