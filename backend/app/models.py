from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str = "") -> str:
    short = uuid4().hex[:12]
    return f"{prefix}_{short}" if prefix else short


class WorkerStatus(str, Enum):
    CONNECTED = "connected"
    LOADING_MODEL = "loading_model"
    READY = "ready"
    INFERRING = "inferring"
    STANDBY = "standby"
    DISCONNECTED = "disconnected"
    ERROR = "error"


class BackendKind(str, Enum):
    WEBGPU = "webgpu"
    WASM = "wasm"
    UNKNOWN = "unknown"


class ModelTask(str, Enum):
    TEXT_CLASSIFICATION = "text-classification"
    ZERO_SHOT_CLASSIFICATION = "zero-shot-classification"
    TEXT_GENERATION = "text-generation"


class ModelSpec(BaseModel):
    model_id: str = Field(..., min_length=1, description="Hugging Face ID or local LAN model slug")
    source: Literal["lan", "hf"] = "hf"
    task: ModelTask = ModelTask.TEXT_CLASSIFICATION
    dtype: str = "q8"
    labels: list[str] = Field(default_factory=list)
    prompt_template: str | None = None
    max_new_tokens: int = Field(default=16, ge=1, le=256)
    lan_path: str | None = None
    configured_at: datetime = Field(default_factory=utc_now)


class WorkItemInput(BaseModel):
    id: str | None = None
    text: str = Field(..., min_length=1)
    label: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class WorkItem(BaseModel):
    id: str
    text: str
    label: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ItemPrediction(BaseModel):
    item_id: str
    predicted_label: str
    raw_output: Any = None
    confidence: float | None = None
    latency_ms: float | None = None
    ground_truth: str | None = None
    is_correct: bool | None = None
    worker_id: str
    chunk_id: str
    attempt_id: str


class ChunkStatus(str, Enum):
    PENDING = "pending"
    IN_FLIGHT = "in_flight"
    COMPLETED = "completed"


class AttemptStatus(str, Enum):
    IN_FLIGHT = "in_flight"
    COMPLETED = "completed"
    TIMED_OUT = "timed_out"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Attempt(BaseModel):
    attempt_id: str
    chunk_id: str
    job_id: str
    worker_id: str
    status: AttemptStatus = AttemptStatus.IN_FLIGHT
    is_speculative: bool = False
    assigned_at: datetime = Field(default_factory=utc_now)
    last_heartbeat_at: datetime = Field(default_factory=utc_now)
    finished_at: datetime | None = None
    completed_in_chunk: int = 0
    error: str | None = None


class Chunk(BaseModel):
    chunk_id: str
    job_id: str
    item_ids: list[str]
    status: ChunkStatus = ChunkStatus.PENDING
    active_attempt_id: str | None = None
    in_flight_attempt_ids: list[str] = Field(default_factory=list)
    assigned_worker_ids: list[str] = Field(default_factory=list)
    retry_count: int = 0
    created_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None


class JobMode(str, Enum):
    BATCH = "batch"
    STREAM = "stream"


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    STREAMING = "streaming"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class CostAssumptions(BaseModel):
    """Explicit assumptions for estimated cloud API comparison (not a live billing quote)."""
    cloud_cost_per_1k_items_usd: float = 0.25
    note: str = "Estimated placeholder: assumes ~$0.25 per 1,000 short text classifications on a commercial LLM API; local browser compute has $0 API fee."


class Job(BaseModel):
    job_id: str
    name: str
    mode: JobMode = JobMode.BATCH
    status: JobStatus = JobStatus.PENDING
    stream_closed: bool = False
    created_at: datetime = Field(default_factory=utc_now)
    started_at: datetime | None = None
    completed_at: datetime | None = None
    total_items: int = 0
    completed_items: int = 0
    failed_attempts: int = 0
    timed_out_attempts: int = 0
    requeued_chunks: int = 0
    labelled_items: int = 0
    correct_items: int = 0
    min_chunk_size: int = 2
    max_chunk_size: int = 32
    cost_assumptions: CostAssumptions = Field(default_factory=CostAssumptions)

    @property
    def accuracy(self) -> float | None:
        if self.labelled_items == 0:
            return None
        return round(self.correct_items / self.labelled_items, 4)

    @property
    def elapsed_seconds(self) -> float:
        if not self.started_at:
            return 0.0
        end = self.completed_at or utc_now()
        return max(0.0, (end - self.started_at).total_seconds())

    @property
    def throughput_items_per_sec(self) -> float:
        elapsed = self.elapsed_seconds
        if elapsed <= 0 or self.completed_items == 0:
            return 0.0
        return round(self.completed_items / elapsed, 3)

    @property
    def estimated_cloud_cost_usd(self) -> float:
        return round((self.completed_items / 1000.0) * self.cost_assumptions.cloud_cost_per_1k_items_usd, 6)


class WorkerInfo(BaseModel):
    worker_id: str
    session_id: str | None = None
    display_name: str
    device_label: str = "Browser"
    backend: BackendKind = BackendKind.UNKNOWN
    cores: int | None = None
    memory_gb: float | None = None
    status: WorkerStatus = WorkerStatus.CONNECTED
    model_loaded_id: str | None = None
    model_progress: float = 0.0
    model_message: str = "Waiting for cluster model"
    active_chunk_id: str | None = None
    active_attempt_id: str | None = None
    active_chunk_completed: int = 0
    active_chunk_total: int = 0
    items_completed: int = 0
    chunks_completed: int = 0
    chunks_failed: int = 0
    avg_items_per_sec: float = 0.0
    recommended_chunk_size: int = 4
    reconnect_count: int = 0
    connected_at: datetime = Field(default_factory=utc_now)
    last_seen_at: datetime = Field(default_factory=utc_now)


class ClusterInfo(BaseModel):
    cluster_id: str
    name: str
    created_at: datetime = Field(default_factory=utc_now)
    join_url: str
    heartbeat_interval_ms: int = 2500
    heartbeat_timeout_s: float = 20.0
    target_chunk_duration_s: float = 5.0
    speculative_after_s: float = 3.0
    max_active_workers: int | None = None
    model: ModelSpec | None = None


class CreateClusterRequest(BaseModel):
    name: str = "Auzolan Swarm"
    heartbeat_interval_ms: int = Field(default=2500, ge=500, le=15000)
    heartbeat_timeout_s: float = Field(default=20.0, ge=3.0, le=120.0)
    target_chunk_duration_s: float = Field(default=5.0, ge=1.0, le=30.0)
    speculative_after_s: float = Field(default=3.0, ge=0.0, le=60.0)


class CreateJobRequest(BaseModel):
    name: str = "Batch Classification"
    mode: JobMode = JobMode.BATCH
    items: list[WorkItemInput] = Field(default_factory=list)
    min_chunk_size: int = Field(default=2, ge=1, le=64)
    max_chunk_size: int = Field(default=32, ge=1, le=256)
    cloud_cost_per_1k_items_usd: float = Field(default=0.25, ge=0.0)


class AppendItemsRequest(BaseModel):
    items: list[WorkItemInput] = Field(..., min_length=1)


class MirrorModelRequest(BaseModel):
    model_id: str = Field(..., min_length=1)
    slug: str | None = None
    revision: str = "main"
    dtype: str | None = "q8"


class BenchmarkRunRequest(BaseModel):
    name: str = "1-vs-N Swarm Benchmark"
    items: list[WorkItemInput] = Field(..., min_length=2)
    min_chunk_size: int = Field(default=2, ge=1, le=32)
    max_chunk_size: int = Field(default=16, ge=1, le=128)


class BenchmarkEntry(BaseModel):
    mode: Literal["single_worker", "multi_worker"]
    worker_limit: int | None
    workers_used: int
    job_id: str
    items_completed: int
    elapsed_seconds: float
    throughput_items_per_sec: float
    accuracy: float | None = None
    estimated_cloud_cost_usd: float


class BenchmarkReport(BaseModel):
    benchmark_id: str
    name: str
    created_at: datetime = Field(default_factory=utc_now)
    model_id: str | None = None
    single: BenchmarkEntry | None = None
    multi: BenchmarkEntry | None = None
    speedup_factor: float | None = None
    status: Literal["running", "completed", "failed"] = "running"
    error: str | None = None
