from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.models.agents import FileInfo, GenerateResponseData


class TaskStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELED = "canceled"


class TaskStage(str, Enum):
    QUEUED = "queued"
    CHECKING_CACHE = "checking_cache"
    WAITING = "waiting"
    PREPROCESS_REPO = "preprocess_repo"
    GENERATE_DOCUMENTATION = "generate_documentation"
    PUBLISHING = "publishing"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELED = "canceled"


class TaskSource(str, Enum):
    TASK_API = "task_api"
    LEGACY_GENERATE = "legacy_generate"
    LEGACY_GENERATE_STREAM = "legacy_generate_stream"


class TaskError(BaseModel):
    code: str = Field(..., description="Stable error code")
    message: str = Field(..., description="Human readable error message")
    details: Dict[str, Any] = Field(default_factory=dict)
    retryable: bool = Field(False)


class NormalizedGenerationRequest(BaseModel):
    platform: str
    owner: str
    repo: str
    doc_mode: str
    quality_mode: str
    analysis_scope: str
    update_strategy: str = "auto"
    need_update: bool = False
    agent_max_workers: int = 50
    log: bool = False


class GenerationRequestSnapshot(BaseModel):
    normalized_request: NormalizedGenerationRequest
    artifact_key: str
    request_key: str
    source: TaskSource
    operation_id: str
    retry_of_task_id: Optional[str] = None


class GenerationRuntimeSnapshot(BaseModel):
    status: TaskStatus = TaskStatus.QUEUED
    stage: TaskStage = TaskStage.QUEUED
    progress: int = 0
    message: str = ""
    logs: List[str] = Field(default_factory=list)
    error: Optional[TaskError] = None
    cancel_requested: bool = False
    seq: int = 0
    created_at: str
    queued_at: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    updated_at: str
    duration_ms: Optional[int] = None
    wiki_info: Optional[GenerateResponseData] = None
    queue_position: Optional[int] = None


class GenerationTaskEvent(BaseModel):
    seq: int
    event: str
    at: str
    data: Dict[str, Any] = Field(default_factory=dict)


class GenerationTaskRecord(BaseModel):
    task_id: str
    request_snapshot: GenerationRequestSnapshot
    runtime_snapshot: GenerationRuntimeSnapshot
    events: List[GenerationTaskEvent] = Field(default_factory=list)


class GenerationTaskSummary(BaseModel):
    task_id: str
    request_snapshot: GenerationRequestSnapshot
    runtime_snapshot: GenerationRuntimeSnapshot


class CreateGenerationTaskResponse(BaseModel):
    task_id: str
    task: GenerationTaskSummary
    cache_hit: bool = False
    existing_task_id: Optional[str] = None


class GenerationTaskDetail(BaseModel):
    task_id: str
    request_snapshot: GenerationRequestSnapshot
    runtime_snapshot: GenerationRuntimeSnapshot
    recent_logs: List[str] = Field(default_factory=list)
    logs_truncated: bool = False


class ListGenerationTasksResponse(BaseModel):
    tasks: List[GenerationTaskSummary]
    total_tasks: int
    limit: int
    has_more: bool = False


class RetryGenerationTaskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    need_update: Optional[bool] = None
    quality_mode: Optional[str] = None
    analysis_scope: Optional[str] = None
    update_strategy: Optional[str] = None
    agent_max_workers: Optional[int] = Field(None, ge=1, le=50)
    log: Optional[bool] = None


class PartialWikiResponse(BaseModel):
    task_id: str
    status: TaskStatus
    files: List[FileInfo]
    total_files: int = 0
    notice: str = "未发布部分产物"
