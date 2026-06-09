from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Tuple
from urllib.parse import quote

from app.config import settings
from app.models.agents import (
    AgentMode,
    BranchMode,
    FileInfo,
    GenerateRequest,
    GenerateRequestWrapper,
    GenerateResponseData,
)
from app.models.generation_tasks import (
    CreateGenerationTaskResponse,
    GenerationRequestSnapshot,
    GenerationRuntimeSnapshot,
    GenerationTaskDetail,
    GenerationTaskEvent,
    GenerationTaskRecord,
    GenerationTaskSummary,
    ListGenerationTasksResponse,
    NormalizedGenerationRequest,
    PartialWikiResponse,
    RetryGenerationTaskRequest,
    TaskError,
    TaskSource,
    TaskStage,
    TaskStatus,
)
from app.services.agent_service import AgentService


logger = logging.getLogger(__name__)


class TaskServiceError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        http_status: int = 500,
        details: Optional[Dict[str, Any]] = None,
        retryable: bool = False,
        headers: Optional[Dict[str, str]] = None,
    ):
        super().__init__(message)
        self.error = TaskError(
            code=code,
            message=redact_text(message),
            details=redact_value(details or {}),
            retryable=retryable,
        )
        self.http_status = http_status
        self.headers = headers or {}


class TaskCanceled(Exception):
    pass


_SENSITIVE_KEYS = {
    "token",
    "access_token",
    "authorization",
    "cookie",
    "api_key",
    "password",
    "secret",
    "private_key",
}
_CREDENTIAL_URL_RE = re.compile(r"(https?://)([^/@\s:]+):([^/@\s]+)@", re.I)
_SECRET_PAIR_RE = re.compile(
    r"(?i)\b(token|access_token|authorization|cookie|api_key|password|secret|private_key)\b"
    r"\s*[:=]\s*([^\s,;]+)"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_utc(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def duration_ms(started_at: Optional[str], finished_at: Optional[str]) -> Optional[int]:
    start = parse_utc(started_at)
    finish = parse_utc(finished_at)
    if not start or not finish:
        return None
    return max(0, int((finish - start).total_seconds() * 1000))


def elapsed_ms(started_at: float) -> int:
    return max(0, int((time.monotonic() - started_at) * 1000))


def enum_value(value: Any) -> str:
    return str(value.value if hasattr(value, "value") else value)


def short_sha(value: Any) -> Optional[str]:
    if isinstance(value, str) and value:
        return value[:12]
    return None


def short_log_text(value: Any, *, limit: int = 300) -> str:
    text = redact_text(str(value))
    if len(text) <= limit:
        return text
    return f"{text[:limit]}..."


def path_log_label(value: Any) -> str:
    text = str(value or "")
    if not text:
        return ""
    return os.path.basename(os.path.abspath(text)) or os.path.basename(text)


def redact_text(value: str) -> str:
    value = _CREDENTIAL_URL_RE.sub(r"\1***:***@", str(value))
    return _SECRET_PAIR_RE.sub(lambda m: f"{m.group(1)}=***", value)


def redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return [redact_value(item) for item in value]
    if isinstance(value, dict):
        redacted: Dict[str, Any] = {}
        for key, item in value.items():
            if str(key).lower() in _SENSITIVE_KEYS:
                redacted[key] = "***"
            else:
                redacted[key] = redact_value(item)
        return redacted
    return value


class GenerationTaskService:
    METADATA_FILENAME = AgentService.WIKI_METADATA_FILENAME
    SCHEMA_VERSION = 1
    _SAFE_FS_PART = re.compile(r"^[A-Za-z0-9_.-]+$")
    _ALLOWED_TRANSITIONS = {
        TaskStatus.QUEUED: {
            TaskStatus.RUNNING,
            TaskStatus.CANCELED,
            TaskStatus.FAILED,
        },
        TaskStatus.RUNNING: {
            TaskStatus.SUCCEEDED,
            TaskStatus.FAILED,
            TaskStatus.CANCELED,
        },
        TaskStatus.SUCCEEDED: set(),
        TaskStatus.FAILED: set(),
        TaskStatus.CANCELED: set(),
    }

    def __init__(
        self,
        agent_service: Optional[AgentService] = None,
        *,
        max_concurrent_tasks: Optional[int] = None,
        queue_size: Optional[int] = None,
        history_limit: Optional[int] = None,
        event_limit: Optional[int] = None,
        persistence_path: Optional[str] = None,
    ):
        self.agent_service = agent_service or AgentService()
        self.wiki_root = os.path.abspath(self.agent_service.wiki_root)
        self.repo_root = os.path.abspath(self.agent_service.repo_root)
        self.tasks_root = os.path.abspath(
            os.path.dirname(
                persistence_path or settings.GENERATION_TASK_PERSISTENCE_PATH
            )
        )
        self.persistence_path = os.path.abspath(
            persistence_path or settings.GENERATION_TASK_PERSISTENCE_PATH
        )
        self.max_concurrent_tasks = (
            max_concurrent_tasks
            if max_concurrent_tasks is not None
            else settings.GENERATION_TASK_MAX_CONCURRENT_TASKS
        )
        self.queue_size = (
            queue_size
            if queue_size is not None
            else settings.GENERATION_TASK_QUEUE_SIZE
        )
        self.history_limit = (
            history_limit
            if history_limit is not None
            else settings.GENERATION_TASK_HISTORY_LIMIT
        )
        self.event_limit = (
            event_limit
            if event_limit is not None
            else settings.GENERATION_TASK_EVENT_LIMIT
        )
        self._executor = ThreadPoolExecutor(max_workers=self.max_concurrent_tasks)
        self._lock = threading.RLock()
        self._pending_queue: Deque[str] = deque()
        self._futures: Dict[str, Future] = {}
        self._tasks: Dict[str, GenerationTaskRecord] = {}
        self._task_order: Deque[str] = deque()
        self._active_artifacts: Dict[str, str] = {}
        self._fs_locks: Dict[str, threading.RLock] = {}
        self._shutdown_started = False
        self._dirty_events = 0
        self._last_flush_at = 0.0

        os.makedirs(self.wiki_root, exist_ok=True)
        os.makedirs(os.path.dirname(self.persistence_path), exist_ok=True)
        self._load_persisted_tasks()
        logger.info(
            "生成任务服务初始化：wiki_root=%s tasks_root=%s max_concurrent_tasks=%s queue_size=%s history_limit=%s event_limit=%s",
            path_log_label(self.wiki_root),
            path_log_label(self.tasks_root),
            self.max_concurrent_tasks,
            self.queue_size,
            self.history_limit,
            self.event_limit,
        )

    def create_task(
        self,
        wrapper: GenerateRequestWrapper,
        *,
        source: TaskSource = TaskSource.TASK_API,
        retry_of_task_id: Optional[str] = None,
    ) -> CreateGenerationTaskResponse:
        with self._lock:
            if self._shutdown_started:
                raise TaskServiceError(
                    "SERVER_SHUTTING_DOWN",
                    "Server is shutting down.",
                    http_status=503,
                    retryable=True,
                )

        task_id = self._new_task_id()
        request_snapshot = self._build_request_snapshot(
            wrapper,
            source=source,
            operation_id=task_id,
            retry_of_task_id=retry_of_task_id,
        )
        normalized = request_snapshot.normalized_request
        logger.info(
            "收到生成任务创建请求：task_id=%s source=%s platform=%s owner=%s repo=%s doc_mode=%s quality_mode=%s analysis_scope=%s update_strategy=%s need_update=%s retry_of=%s",
            task_id,
            enum_value(source),
            normalized.platform,
            normalized.owner,
            normalized.repo,
            normalized.doc_mode,
            normalized.quality_mode,
            normalized.analysis_scope,
            normalized.update_strategy,
            normalized.need_update,
            retry_of_task_id,
        )

        with self._lock:
            existing = self._active_task_response_or_raise_locked(
                request_snapshot, source
            )
            if existing:
                logger.info(
                    "生成任务命中已有活动任务：task_id=%s existing_task_id=%s artifact_key=%s",
                    task_id,
                    existing.existing_task_id or existing.task_id,
                    request_snapshot.artifact_key,
                )
                return existing

        if self._should_check_final_cache(normalized):
            cache_hit = self._check_final_cache(request_snapshot)
            if cache_hit:
                logger.info(
                    "生成任务命中最终缓存：task_id=%s artifact_key=%s total_files=%s",
                    task_id,
                    request_snapshot.artifact_key,
                    cache_hit.total_files,
                )
                record = self._new_record(
                    task_id,
                    request_snapshot,
                    status=TaskStatus.SUCCEEDED,
                    stage=TaskStage.SUCCEEDED,
                    progress=100,
                    message="Existing documentation found.",
                    wiki_info=cache_hit,
                )
                with self._lock:
                    existing = self._active_task_response_or_raise_locked(
                        request_snapshot, source
                    )
                    if existing:
                        logger.info(
                            "缓存响应前发现已有活动任务：task_id=%s existing_task_id=%s artifact_key=%s",
                            task_id,
                            existing.existing_task_id or existing.task_id,
                            request_snapshot.artifact_key,
                        )
                        return existing
                    self._store_record_locked(record)
                    self._append_event_locked(
                        record,
                        "task_done",
                        {
                            "status": TaskStatus.SUCCEEDED.value,
                            "message": "Existing documentation found.",
                            "wiki_info": cache_hit.model_dump(),
                            "cache_hit": True,
                        },
                    )
                    self._flush_locked(force=True)
                return CreateGenerationTaskResponse(
                    task_id=task_id,
                    task=self._summary(record),
                    cache_hit=True,
                )

        with self._lock:
            existing = self._active_task_response_or_raise_locked(
                request_snapshot, source
            )
            if existing:
                return existing

            queued_count = self._count_status_locked(TaskStatus.QUEUED)
            running_count = self._count_status_locked(TaskStatus.RUNNING)
            if (
                running_count >= self.max_concurrent_tasks
                and queued_count >= self.queue_size
            ):
                logger.warning(
                    "生成任务队列已满：task_id=%s artifact_key=%s running_count=%s queued_count=%s max_concurrent_tasks=%s queue_size=%s",
                    task_id,
                    request_snapshot.artifact_key,
                    running_count,
                    queued_count,
                    self.max_concurrent_tasks,
                    self.queue_size,
                )
                raise TaskServiceError(
                    "TASK_QUEUE_FULL",
                    "Generation task queue is full.",
                    http_status=429,
                    details={"queue_size": self.queue_size},
                    retryable=True,
                    headers={
                        "Retry-After": str(settings.GENERATION_TASK_RETRY_AFTER_SECONDS)
                    },
                )
            if (
                running_count + queued_count
                >= self.max_concurrent_tasks + self.queue_size
            ):
                logger.warning(
                    "生成任务容量已达上限：task_id=%s artifact_key=%s running_count=%s queued_count=%s max_concurrent_tasks=%s queue_size=%s",
                    task_id,
                    request_snapshot.artifact_key,
                    running_count,
                    queued_count,
                    self.max_concurrent_tasks,
                    self.queue_size,
                )
                raise TaskServiceError(
                    "TASK_QUEUE_FULL",
                    "Generation task queue is full.",
                    http_status=429,
                    details={
                        "max_concurrent_tasks": self.max_concurrent_tasks,
                        "queue_size": self.queue_size,
                    },
                    retryable=True,
                    headers={
                        "Retry-After": str(settings.GENERATION_TASK_RETRY_AFTER_SECONDS)
                    },
                )

            record = self._new_record(
                task_id,
                request_snapshot,
                status=TaskStatus.QUEUED,
                stage=TaskStage.QUEUED,
                progress=0,
                message="Task queued.",
            )
            self._store_record_locked(record)
            self._active_artifacts[request_snapshot.artifact_key] = task_id
            positions_before = self._queue_positions_locked()
            self._pending_queue.append(task_id)
            self._append_event_locked(
                record,
                "task_queued",
                {
                    "status": TaskStatus.QUEUED.value,
                    "queue_position": self._queue_positions_locked().get(task_id),
                    "message": "Task queued.",
                },
            )
            self._emit_queue_position_updates_locked(
                positions_before,
                "Queue position updated.",
                exclude_task_ids={task_id},
            )
            self._flush_locked(force=True)
            self._schedule_next_locked()
            logger.info(
                "生成任务已入队：task_id=%s artifact_key=%s queue_position=%s running_count=%s queued_count=%s",
                task_id,
                request_snapshot.artifact_key,
                self._queue_positions_locked().get(task_id),
                self._count_status_locked(TaskStatus.RUNNING),
                self._count_status_locked(TaskStatus.QUEUED),
            )
            return CreateGenerationTaskResponse(
                task_id=task_id,
                task=self._summary(record),
                cache_hit=False,
            )

    def _active_task_response_or_raise_locked(
        self,
        request_snapshot: GenerationRequestSnapshot,
        source: TaskSource,
    ) -> Optional[CreateGenerationTaskResponse]:
        existing_owner = self._active_artifacts.get(request_snapshot.artifact_key)
        if not existing_owner:
            return None

        existing_record = self._tasks.get(existing_owner)
        if (
            source == TaskSource.LEGACY_GENERATE_STREAM
            and existing_record
            and existing_record.request_snapshot.request_key
            == request_snapshot.request_key
        ):
            return CreateGenerationTaskResponse(
                task_id=existing_owner,
                task=self._summary(existing_record),
                cache_hit=False,
                existing_task_id=existing_owner,
            )

        logger.warning(
            "生成任务冲突：artifact_key=%s existing_task_id=%s source=%s",
            request_snapshot.artifact_key,
            existing_owner,
            enum_value(source),
        )
        raise TaskServiceError(
            "TASK_CONFLICT",
            "A generation task for this repository and documentation mode is already active.",
            http_status=409,
            details={"existing_task_id": existing_owner},
            retryable=True,
        )

    def run_legacy_generate(
        self, wrapper: GenerateRequestWrapper
    ) -> GenerateResponseData:
        operation_id = f"legacy-{uuid.uuid4()}"
        request_snapshot = self._build_request_snapshot(
            wrapper,
            source=TaskSource.LEGACY_GENERATE,
            operation_id=operation_id,
        )
        normalized = request_snapshot.normalized_request
        started_at = time.monotonic()
        logger.info(
            "同步文档生成开始：operation_id=%s artifact_key=%s update_strategy=%s need_update=%s",
            operation_id,
            request_snapshot.artifact_key,
            normalized.update_strategy,
            normalized.need_update,
        )

        with self._lock:
            existing_owner = self._active_artifacts.get(request_snapshot.artifact_key)
            if existing_owner:
                raise TaskServiceError(
                    "TASK_CONFLICT",
                    "A generation task for this repository and documentation mode is already active.",
                    http_status=409,
                    details={"existing_task_id": existing_owner},
                    retryable=True,
                )
            self._active_artifacts[request_snapshot.artifact_key] = operation_id

        try:
            if self._should_check_final_cache(normalized):
                cache_hit = self._check_final_cache(request_snapshot)
                if cache_hit:
                    logger.info(
                        "同步文档生成命中缓存：operation_id=%s artifact_key=%s total_files=%s duration_ms=%s",
                        operation_id,
                        request_snapshot.artifact_key,
                        cache_hit.total_files,
                        elapsed_ms(started_at),
                    )
                    return cache_hit

            staging_path = self._staging_path(request_snapshot)
            if os.path.exists(staging_path):
                shutil.rmtree(staging_path)
            os.makedirs(staging_path, exist_ok=True)

            request = self._to_generate_request(normalized)
            mode = AgentMode(normalized.doc_mode)
            self.agent_service.preprocess_repo(request)
            request = self._prepare_generation_request(
                request_snapshot,
                staging_path,
            )
            if self._should_run_agent_generation(normalized):
                self.agent_service.generate_documentation(
                    mode,
                    request,
                    wiki_path_override=staging_path,
                )
            self._write_change_documents_if_needed(request_snapshot, staging_path)
            result = self._publish(request_snapshot, None)
            logger.info(
                "同步文档生成完成：operation_id=%s artifact_key=%s total_files=%s duration_ms=%s",
                operation_id,
                request_snapshot.artifact_key,
                result.total_files,
                elapsed_ms(started_at),
            )
            return result
        except TaskServiceError:
            logger.warning(
                "同步文档生成业务失败：operation_id=%s artifact_key=%s duration_ms=%s",
                operation_id,
                request_snapshot.artifact_key,
                elapsed_ms(started_at),
                exc_info=True,
            )
            raise
        except Exception as exc:
            logger.exception(
                "同步文档生成异常：operation_id=%s artifact_key=%s duration_ms=%s",
                operation_id,
                request_snapshot.artifact_key,
                elapsed_ms(started_at),
            )
            raise TaskServiceError(
                "TASK_EXECUTION_FAILED",
                f"Documentation generation failed: {type(exc).__name__}: {exc}",
                http_status=500,
                retryable=True,
            ) from exc
        finally:
            with self._lock:
                if (
                    self._active_artifacts.get(request_snapshot.artifact_key)
                    == operation_id
                ):
                    self._active_artifacts.pop(request_snapshot.artifact_key, None)

    def retry_task(
        self,
        task_id: str,
        overrides: Optional[RetryGenerationTaskRequest] = None,
    ) -> CreateGenerationTaskResponse:
        with self._lock:
            old = self._tasks.get(task_id)
            if not old:
                raise TaskServiceError(
                    "TASK_NOT_FOUND",
                    "Generation task was not found.",
                    http_status=404,
                    retryable=False,
                )
            if old.runtime_snapshot.status not in {
                TaskStatus.FAILED,
                TaskStatus.CANCELED,
            }:
                raise TaskServiceError(
                    "TASK_RETRY_NOT_ALLOWED",
                    "Only failed or canceled generation tasks can be retried.",
                    http_status=409,
                    retryable=False,
                )
            normalized = old.request_snapshot.normalized_request
            if normalized is None:
                raise TaskServiceError(
                    "TASK_RETRY_NOT_ALLOWED",
                    "Generation task cannot be retried.",
                    http_status=409,
                    retryable=False,
                )

        overrides = overrides or RetryGenerationTaskRequest()
        need_update = (
            normalized.need_update
            if overrides.need_update is None
            else bool(overrides.need_update)
        )
        quality_mode = (
            normalized.quality_mode
            if overrides.quality_mode is None
            else self._sanitize_enum(
                overrides.quality_mode, {"fast", "smart"}, "quality_mode"
            )
        )
        analysis_scope = (
            normalized.analysis_scope
            if overrides.analysis_scope is None
            else self._sanitize_enum(
                overrides.analysis_scope,
                {"all", "code", "repo", "check"},
                "analysis_scope",
            )
        )
        update_strategy = (
            normalized.update_strategy
            if overrides.update_strategy is None
            else self._sanitize_enum(
                overrides.update_strategy,
                {"auto", "full", "incremental", "analyze_changes"},
                "update_strategy",
            )
        )
        agent_max_workers = (
            normalized.agent_max_workers
            if overrides.agent_max_workers is None
            else int(overrides.agent_max_workers)
        )
        log = normalized.log if overrides.log is None else bool(overrides.log)

        wrapper = GenerateRequestWrapper(
            mode=AgentMode(normalized.doc_mode),
            request=GenerateRequest(
                owner=normalized.owner,
                repo=normalized.repo,
                platform=normalized.platform,
                need_update=need_update,
                branch_mode=BranchMode(analysis_scope),
                update_strategy=update_strategy,
                mode=quality_mode,
                max_workers=agent_max_workers,
                log=log,
            ),
        )
        return self.create_task(
            wrapper,
            source=TaskSource.TASK_API,
            retry_of_task_id=task_id,
        )

    def cancel_task(self, task_id: str) -> Tuple[GenerationTaskDetail, int]:
        with self._lock:
            record = self._tasks.get(task_id)
            if not record:
                logger.warning("取消生成任务失败，任务不存在：task_id=%s", task_id)
                raise TaskServiceError(
                    "TASK_NOT_FOUND",
                    "Generation task was not found.",
                    http_status=404,
                    retryable=False,
                )
            status = record.runtime_snapshot.status
            if status == TaskStatus.QUEUED:
                logger.info("取消排队中的生成任务：task_id=%s", task_id)
                positions_before = self._queue_positions_locked()
                self._pending_queue = deque(
                    queued_id
                    for queued_id in self._pending_queue
                    if queued_id != task_id
                )
                self._transition_locked(
                    record,
                    TaskStatus.CANCELED,
                    TaskStage.CANCELED,
                    "Task canceled before it started.",
                )
                self._release_active_locked(record)
                self._append_event_locked(
                    record,
                    "task_update",
                    {
                        "status": TaskStatus.CANCELED.value,
                        "queue_position": None,
                        "message": record.runtime_snapshot.message,
                    },
                )
                self._append_event_locked(
                    record,
                    "task_done",
                    {
                        "status": TaskStatus.CANCELED.value,
                        "message": record.runtime_snapshot.message,
                    },
                )
                self._emit_queue_position_updates_locked(
                    positions_before,
                    "Queue position updated.",
                    exclude_task_ids={task_id},
                )
                self._flush_locked(force=True)
                return self._detail(record), 200
            if status == TaskStatus.RUNNING:
                if record.runtime_snapshot.cancel_requested:
                    logger.info("生成任务已处于取消请求状态：task_id=%s", task_id)
                    return self._detail(record), 202
                logger.info("请求取消运行中的生成任务：task_id=%s", task_id)
                record.runtime_snapshot.cancel_requested = True
                self._touch_locked(record)
                self._append_event_locked(
                    record,
                    "task_update",
                    {
                        "status": TaskStatus.RUNNING.value,
                        "queue_position": None,
                        "cancel_requested": True,
                        "message": "Cancellation requested.",
                    },
                )
                self._flush_locked(force=True)
                return self._detail(record), 202
            if status == TaskStatus.CANCELED:
                logger.info("取消生成任务幂等返回：task_id=%s", task_id)
                return self._detail(record), 200
            logger.warning(
                "取消生成任务失败，任务已结束：task_id=%s status=%s",
                task_id,
                status.value,
            )
            raise TaskServiceError(
                "TASK_ALREADY_TERMINAL",
                "Generation task is already terminal.",
                http_status=409,
                retryable=False,
            )

    def list_tasks(self, limit: int = 50) -> ListGenerationTasksResponse:
        with self._lock:
            safe_limit = max(0, min(limit, 100))
            ids = sorted(
                [task_id for task_id in self._task_order if task_id in self._tasks],
                key=lambda item: self._tasks[item].runtime_snapshot.updated_at,
                reverse=True,
            )
            selected_ids = ids[:safe_limit]
            tasks = [
                self._summary(self._tasks[task_id])
                for task_id in selected_ids
                if task_id in self._tasks
            ]
            return ListGenerationTasksResponse(
                tasks=tasks,
                total_tasks=len(self._tasks),
                limit=safe_limit,
                has_more=len(ids) > safe_limit,
            )

    def get_task(self, task_id: str) -> GenerationTaskDetail:
        with self._lock:
            record = self._tasks.get(task_id)
            if not record:
                raise TaskServiceError(
                    "TASK_NOT_FOUND",
                    "Generation task was not found.",
                    http_status=404,
                    retryable=False,
                )
            return self._detail(record)

    def delete_task_history(self, task_id: str) -> GenerationTaskDetail:
        with self._lock:
            record = self._tasks.get(task_id)
            if not record:
                raise TaskServiceError(
                    "TASK_NOT_FOUND",
                    "Generation task was not found.",
                    http_status=404,
                    retryable=False,
                )
            if record.runtime_snapshot.status not in self._terminal_statuses():
                raise TaskServiceError(
                    "TASK_DELETE_NOT_ALLOWED",
                    "Only completed generation task history can be deleted.",
                    http_status=409,
                    retryable=False,
                )

            detail = self._detail(record)
            old_task_order = deque(self._task_order)
            old_pending_queue = deque(self._pending_queue)
            old_active_artifacts = dict(self._active_artifacts)
            repo_cleanup_paths = self._orphaned_repo_paths_for_record_locked(record)
            self._tasks.pop(task_id, None)
            self._task_order = deque(
                existing_id
                for existing_id in self._task_order
                if existing_id != task_id
            )
            self._pending_queue = deque(
                queued_id for queued_id in self._pending_queue if queued_id != task_id
            )
            self._release_active_locked(record)
            try:
                self._flush_locked(force=True, raise_on_error=True)
            except TaskServiceError:
                self._tasks[task_id] = record
                self._task_order = old_task_order
                self._pending_queue = old_pending_queue
                self._active_artifacts = old_active_artifacts
                raise
            try:
                self._delete_local_paths_or_raise(
                    repo_cleanup_paths,
                    "Failed to delete cloned repository for generation task history.",
                )
            except TaskServiceError:
                self._tasks[task_id] = record
                self._task_order = old_task_order
                self._pending_queue = old_pending_queue
                self._active_artifacts = old_active_artifacts
                try:
                    self._flush_locked(force=True, raise_on_error=True)
                except TaskServiceError:
                    pass
                raise
            return detail

    def delete_repository_task_history(
        self, owner: str, repo: str, platform: Optional[str] = None
    ) -> List[str]:
        owner = self._sanitize_fs_part(owner, "owner")
        repo = self._sanitize_fs_part(repo, "repo")
        platform = self._sanitize_enum(
            platform or AgentService.DEFAULT_PLATFORM,
            AgentService.SUPPORTED_PLATFORMS,
            "platform",
        )

        with self._lock:
            matching_ids: List[str] = []
            active_ids: List[str] = []
            for task_id in self._task_order:
                record = self._tasks.get(task_id)
                if not record:
                    continue
                req = record.request_snapshot.normalized_request
                if req.platform != platform or req.owner != owner or req.repo != repo:
                    continue
                if record.runtime_snapshot.status not in self._terminal_statuses():
                    active_ids.append(task_id)
                else:
                    matching_ids.append(task_id)

            if active_ids:
                raise TaskServiceError(
                    "TASK_DELETE_NOT_ALLOWED",
                    "Only completed generation task history can be deleted.",
                    http_status=409,
                    details={"active_task_ids": active_ids},
                    retryable=False,
                )
            if not matching_ids:
                return []

            old_tasks = dict(self._tasks)
            old_task_order = deque(self._task_order)
            old_pending_queue = deque(self._pending_queue)
            old_active_artifacts = dict(self._active_artifacts)

            for task_id in matching_ids:
                record = self._tasks.pop(task_id, None)
                if record:
                    self._release_active_locked(record)
            matching_id_set = set(matching_ids)
            self._task_order = deque(
                task_id
                for task_id in self._task_order
                if task_id not in matching_id_set
            )
            self._pending_queue = deque(
                task_id
                for task_id in self._pending_queue
                if task_id not in matching_id_set
            )

            try:
                self._flush_locked(force=True, raise_on_error=True)
            except TaskServiceError:
                self._tasks = old_tasks
                self._task_order = old_task_order
                self._pending_queue = old_pending_queue
                self._active_artifacts = old_active_artifacts
                raise

            return matching_ids

    def get_events_since(
        self, task_id: str, after_seq: int = 0
    ) -> Tuple[GenerationRuntimeSnapshot, List[GenerationTaskEvent], bool, int, int]:
        with self._lock:
            record = self._tasks.get(task_id)
            if not record:
                raise TaskServiceError(
                    "TASK_NOT_FOUND",
                    "Generation task was not found.",
                    http_status=404,
                    retryable=False,
                )
            events = list(record.events)
            min_retained_seq = events[0].seq if events else record.runtime_snapshot.seq
            latest_seq = record.runtime_snapshot.seq
            replay_gap = bool(events and after_seq and after_seq < min_retained_seq)
            if replay_gap:
                selected = events
            else:
                selected = [event for event in events if event.seq > after_seq]
            return (
                self._runtime_snapshot_for_response(record),
                selected,
                replay_gap,
                min_retained_seq,
                latest_seq,
            )

    def get_partial_wiki(self, task_id: str) -> PartialWikiResponse:
        with self._lock:
            record = self._tasks.get(task_id)
            if not record:
                raise TaskServiceError(
                    "TASK_NOT_FOUND",
                    "Generation task was not found.",
                    http_status=404,
                    retryable=False,
                )
            staging_path = self._staging_path(record.request_snapshot)
            status = record.runtime_snapshot.status

        files = self._list_files_for_url_base(
            staging_path, f"/api/v1/agents/tasks/{task_id}/partial-wiki/files"
        )
        return PartialWikiResponse(
            task_id=task_id,
            status=status,
            files=files,
            total_files=len(files),
        )

    def resolve_partial_file(self, task_id: str, rel_path: str) -> str:
        with self._lock:
            record = self._tasks.get(task_id)
            if not record:
                raise TaskServiceError(
                    "TASK_NOT_FOUND",
                    "Generation task was not found.",
                    http_status=404,
                    retryable=False,
                )
            staging_path = self._staging_path(record.request_snapshot)

        safe_path = self._safe_relative_path(rel_path)
        abs_path = os.path.abspath(os.path.join(staging_path, safe_path))
        staging_abs = os.path.abspath(staging_path)
        real_path = os.path.realpath(abs_path)
        staging_real = os.path.realpath(staging_abs)
        if (
            not self._is_path_inside(staging_abs, abs_path)
            or not self._is_path_inside(staging_real, real_path)
            or not os.path.isfile(abs_path)
            or os.path.basename(abs_path) == self.METADATA_FILENAME
        ):
            raise TaskServiceError(
                "TASK_NOT_FOUND",
                "Partial wiki file was not found.",
                http_status=404,
                retryable=False,
            )
        return abs_path

    def has_active_artifact(
        self, owner: str, repo: str, doc_mode: str, platform: Optional[str] = None
    ) -> bool:
        owner = self._sanitize_fs_part(owner, "owner")
        repo = self._sanitize_fs_part(repo, "repo")
        doc_mode = self._sanitize_enum(doc_mode, {"sub", "moe"}, "doc_mode")
        platform = (
            self._sanitize_enum(platform, AgentService.SUPPORTED_PLATFORMS, "platform")
            if platform is not None
            else None
        )
        with self._lock:
            if platform:
                return f"{platform}:{owner}/{repo}:{doc_mode}" in self._active_artifacts
            suffix = f":{owner}/{repo}:{doc_mode}"
            return any(key.endswith(suffix) for key in self._active_artifacts)

    def get_active_conflict(
        self,
        owner: str,
        repo: str,
        doc_mode: str,
        platform: Optional[str] = None,
    ) -> Optional[str]:
        owner = self._sanitize_fs_part(owner, "owner")
        repo = self._sanitize_fs_part(repo, "repo")
        doc_mode = self._sanitize_enum(doc_mode, {"sub", "moe"}, "doc_mode")
        platform = (
            self._sanitize_enum(platform, AgentService.SUPPORTED_PLATFORMS, "platform")
            if platform is not None
            else None
        )
        with self._lock:
            if platform:
                return self._active_artifacts.get(
                    f"{platform}:{owner}/{repo}:{doc_mode}"
                )
            suffix = f":{owner}/{repo}:{doc_mode}"
            for key, task_id in self._active_artifacts.items():
                if key.endswith(suffix):
                    return task_id
        return None

    def shutdown(self) -> None:
        with self._lock:
            self._shutdown_started = True
            queued_to_fail = 0
            running_to_cancel = 0
            for task_id in list(self._pending_queue):
                record = self._tasks.get(task_id)
                if not record or record.runtime_snapshot.status != TaskStatus.QUEUED:
                    continue
                queued_to_fail += 1
                record.runtime_snapshot.error = TaskError(
                    code="SERVER_SHUTTING_DOWN",
                    message="Server is shutting down.",
                    retryable=True,
                    details={},
                )
                self._transition_locked(
                    record,
                    TaskStatus.FAILED,
                    TaskStage.FAILED,
                    "Server is shutting down.",
                )
                self._release_active_locked(record)
                self._append_terminal_failure_events_locked(record)
            self._pending_queue.clear()
            for record in self._tasks.values():
                if record.runtime_snapshot.status == TaskStatus.RUNNING:
                    running_to_cancel += 1
                    record.runtime_snapshot.cancel_requested = True
                    self._touch_locked(record)
            self._flush_locked(force=True)
        logger.info(
            "生成任务服务关闭：queued_failed=%s running_cancel_requested=%s",
            queued_to_fail,
            running_to_cancel,
        )
        self._executor.shutdown(wait=False, cancel_futures=False)

    def _run_task(self, task_id: str) -> None:
        record: Optional[GenerationTaskRecord] = None
        task_started_at = time.monotonic()
        request_snapshot: Optional[GenerationRequestSnapshot] = None
        try:
            with self._lock:
                record = self._tasks[task_id]
            request_snapshot = record.request_snapshot
            normalized = request_snapshot.normalized_request
            logger.info(
                "生成任务开始执行：task_id=%s artifact_key=%s update_strategy=%s doc_mode=%s",
                task_id,
                request_snapshot.artifact_key,
                normalized.update_strategy,
                normalized.doc_mode,
            )
            self._ensure_not_canceled(record)
            stage_started_at = time.monotonic()
            self._update_progress(
                record,
                stage=TaskStage.CHECKING_CACHE,
                progress=3,
                message="Checking cache.",
            )
            self._ensure_not_canceled(record)

            staging_path = self._staging_path(request_snapshot)
            if os.path.exists(staging_path):
                shutil.rmtree(staging_path)
            os.makedirs(staging_path, exist_ok=True)
            logger.info(
                "生成任务缓存检查完成：task_id=%s duration_ms=%s staging_path=%s",
                task_id,
                elapsed_ms(stage_started_at),
                path_log_label(staging_path),
            )

            request = self._to_generate_request(normalized)
            mode = AgentMode(normalized.doc_mode)

            stage_started_at = time.monotonic()
            self._update_progress(
                record,
                stage=TaskStage.PREPROCESS_REPO,
                progress=8,
                message="Preprocessing repository.",
            )
            self._ensure_not_canceled(record)
            self.agent_service.preprocess_repo(request)
            request = self._prepare_generation_request(
                request_snapshot,
                staging_path,
            )
            logger.info(
                "生成任务仓库预处理完成：task_id=%s duration_ms=%s update_strategy=%s",
                task_id,
                elapsed_ms(stage_started_at),
                request.update_strategy,
            )

            stage_started_at = time.monotonic()
            self._update_progress(
                record,
                stage=TaskStage.GENERATE_DOCUMENTATION,
                progress=15,
                message="Generating documentation.",
            )

            def callback(payload: Dict[str, Any]) -> None:
                self._ensure_not_canceled(record)
                mapped_stage = self._map_agent_stage(payload.get("stage"))
                progress = payload.get("progress")
                message = payload.get("message") or f"Processing {mapped_stage.value}."
                logger.debug(
                    "生成任务收到 agent 进度：task_id=%s stage=%s progress=%s message=%s",
                    task_id,
                    mapped_stage.value,
                    progress,
                    short_log_text(message),
                )
                self._update_progress(
                    record,
                    stage=mapped_stage,
                    progress=progress if isinstance(progress, int) else None,
                    message=str(message),
                )

            wiki_info: Optional[GenerateResponseData] = None
            if self._should_run_agent_generation(normalized):
                logger.info(
                    "生成任务开始调用 agent：task_id=%s mode=%s max_workers=%s",
                    task_id,
                    mode.value,
                    normalized.agent_max_workers,
                )
                wiki_info = self.agent_service.generate_documentation(
                    mode,
                    request,
                    progress_callback=callback,
                    wiki_path_override=staging_path,
                    url_base=f"/api/v1/agents/tasks/{task_id}/partial-wiki/files",
                )
            else:
                logger.info(
                    "生成任务跳过 agent 生成：task_id=%s update_strategy=%s doc_mode=%s",
                    task_id,
                    normalized.update_strategy,
                    normalized.doc_mode,
                )
            self._write_change_documents_if_needed(request_snapshot, staging_path)
            wiki_info = (
                self.agent_service.get_wiki_info(
                    normalized.owner,
                    normalized.repo,
                    mode,
                    wiki_path=staging_path,
                    url_base=f"/api/v1/agents/tasks/{task_id}/partial-wiki/files",
                    platform=normalized.platform,
                )
                or wiki_info
                or GenerateResponseData(
                    owner=normalized.owner,
                    repo=normalized.repo,
                    wiki_path=staging_path,
                    wiki_url=f"/api/v1/agents/tasks/{task_id}/partial-wiki/files",
                    files=[],
                    total_files=0,
                )
            )
            with self._lock:
                record.runtime_snapshot.wiki_info = wiki_info
                self._touch_locked(record)
                self._flush_locked(force=True)
            logger.info(
                "生成任务文档生成阶段完成：task_id=%s total_files=%s duration_ms=%s",
                task_id,
                wiki_info.total_files,
                elapsed_ms(stage_started_at),
            )

            self._ensure_not_canceled(record)
            stage_started_at = time.monotonic()
            self._update_progress(
                record,
                stage=TaskStage.PUBLISHING,
                progress=95,
                message="Publishing documentation.",
            )
            final_info = self._publish(request_snapshot, record)
            logger.info(
                "生成任务发布阶段完成：task_id=%s total_files=%s duration_ms=%s",
                task_id,
                final_info.total_files,
                elapsed_ms(stage_started_at),
            )
            with self._lock:
                record.runtime_snapshot.wiki_info = final_info
                self._transition_locked(
                    record,
                    TaskStatus.SUCCEEDED,
                    TaskStage.SUCCEEDED,
                    "Documentation generation completed successfully.",
                    progress=100,
                )
                self._append_event_locked(
                    record,
                    "task_done",
                    {
                        "status": TaskStatus.SUCCEEDED.value,
                        "message": record.runtime_snapshot.message,
                        "wiki_info": final_info.model_dump(),
                    },
                )
                self._release_active_locked(record)
                self._flush_locked(force=True)
            logger.info(
                "生成任务执行成功：task_id=%s artifact_key=%s total_files=%s duration_ms=%s",
                task_id,
                request_snapshot.artifact_key,
                final_info.total_files,
                elapsed_ms(task_started_at),
            )
        except TaskCanceled:
            logger.info(
                "生成任务被取消：task_id=%s duration_ms=%s",
                task_id,
                elapsed_ms(task_started_at),
            )
            if record:
                with self._lock:
                    record.runtime_snapshot.error = TaskError(
                        code="TASK_CANCELED",
                        message="Generation task was canceled.",
                        details={},
                        retryable=True,
                    )
                    self._transition_locked(
                        record,
                        TaskStatus.CANCELED,
                        TaskStage.CANCELED,
                        "Generation task was canceled.",
                    )
                    self._append_event_locked(
                        record,
                        "task_done",
                        {
                            "status": TaskStatus.CANCELED.value,
                            "error": record.runtime_snapshot.error.model_dump(),
                        },
                    )
                    self._mark_staging_terminal(record, TaskStatus.CANCELED)
                    self._release_active_locked(record)
                    self._flush_locked(force=True)
        except TaskServiceError as exc:
            logger.warning(
                "生成任务业务失败：task_id=%s error_code=%s retryable=%s duration_ms=%s",
                task_id,
                exc.error.code,
                exc.error.retryable,
                elapsed_ms(task_started_at),
            )
            if record:
                with self._lock:
                    record.runtime_snapshot.error = exc.error
                    self._transition_locked(
                        record,
                        TaskStatus.FAILED,
                        TaskStage.FAILED,
                        exc.error.message,
                    )
                    self._append_terminal_failure_events_locked(record)
                    self._mark_staging_terminal(record, TaskStatus.FAILED)
                    self._release_active_locked(record)
                    self._flush_locked(force=True)
        except Exception as exc:
            logger.exception(
                "生成任务执行异常：task_id=%s duration_ms=%s",
                task_id,
                elapsed_ms(task_started_at),
            )
            if record:
                error = TaskError(
                    code="TASK_EXECUTION_FAILED",
                    message=redact_text(
                        f"Documentation generation failed: {type(exc).__name__}: {exc}"
                    ),
                    details={},
                    retryable=True,
                )
                with self._lock:
                    record.runtime_snapshot.error = error
                    self._transition_locked(
                        record,
                        TaskStatus.FAILED,
                        TaskStage.FAILED,
                        error.message,
                    )
                    self._append_terminal_failure_events_locked(record)
                    self._mark_staging_terminal(record, TaskStatus.FAILED)
                    self._release_active_locked(record)
                    self._flush_locked(force=True)
        finally:
            with self._lock:
                self._futures.pop(task_id, None)
                self._schedule_next_locked()
            logger.debug(
                "生成任务执行清理完成：task_id=%s duration_ms=%s",
                task_id,
                elapsed_ms(task_started_at),
            )

    def _publish(
        self,
        request_snapshot: GenerationRequestSnapshot,
        record: Optional[GenerationTaskRecord],
    ) -> GenerateResponseData:
        lock = self._get_fs_lock(request_snapshot.artifact_key)
        with lock:
            started_at = time.monotonic()
            staging_path = self._staging_path(request_snapshot)
            final_path = self._final_path(request_snapshot)
            backup_path = self._backup_path(request_snapshot)
            moved_final_to_backup = False
            moved_staging_to_final = False
            task_id = record.task_id if record else request_snapshot.operation_id
            logger.info(
                "发布 wiki 开始：task_id=%s artifact_key=%s staging_exists=%s final_exists=%s",
                task_id,
                request_snapshot.artifact_key,
                os.path.isdir(staging_path),
                os.path.exists(final_path),
            )

            try:
                self._validate_staging_complete(staging_path)
                if record:
                    self._ensure_not_canceled(record)
                metadata = self._build_metadata(
                    request_snapshot,
                    TaskStatus.SUCCEEDED,
                    final_path=staging_path,
                    error=None,
                )
                self._write_json(
                    os.path.join(staging_path, self.METADATA_FILENAME), metadata
                )

                os.makedirs(os.path.dirname(final_path), exist_ok=True)
                os.makedirs(os.path.dirname(backup_path), exist_ok=True)
                if os.path.exists(backup_path):
                    shutil.rmtree(backup_path)
                if os.path.exists(final_path):
                    os.replace(final_path, backup_path)
                    moved_final_to_backup = True
                    logger.info(
                        "发布 wiki 已备份旧版本：task_id=%s artifact_key=%s",
                        task_id,
                        request_snapshot.artifact_key,
                    )
                if record:
                    self._ensure_not_canceled(record)
                os.replace(staging_path, final_path)
                moved_staging_to_final = True

                final_metadata = self._read_metadata(final_path)
                if (
                    final_metadata.get("artifact_key") != request_snapshot.artifact_key
                    or final_metadata.get("request_key") != request_snapshot.request_key
                    or final_metadata.get("status") != TaskStatus.SUCCEEDED.value
                ):
                    raise TaskServiceError(
                        "TASK_PUBLISH_INCONSISTENT",
                        "Published wiki metadata is inconsistent.",
                        http_status=500,
                        retryable=True,
                    )

                if os.path.exists(backup_path):
                    shutil.rmtree(backup_path)
                self._cleanup_empty_dirs(
                    os.path.dirname(backup_path),
                    stop_at=self._safe_wiki_join(
                        request_snapshot.normalized_request.doc_mode, ".backup"
                    ),
                )

                normalized = request_snapshot.normalized_request
                wiki_url = self._wiki_url(request_snapshot)
                final_info = self.agent_service.get_wiki_info(
                    normalized.owner,
                    normalized.repo,
                    AgentMode(normalized.doc_mode),
                    wiki_path=final_path,
                    platform=normalized.platform,
                ) or GenerateResponseData(
                    owner=normalized.owner,
                    repo=normalized.repo,
                    wiki_path=final_path,
                    wiki_url=wiki_url,
                    files=[],
                    total_files=0,
                )
                logger.info(
                    "发布 wiki 成功：task_id=%s artifact_key=%s total_files=%s duration_ms=%s",
                    task_id,
                    request_snapshot.artifact_key,
                    final_info.total_files,
                    elapsed_ms(started_at),
                )
                return final_info
            except TaskServiceError:
                logger.warning(
                    "发布 wiki 业务失败，准备回滚：task_id=%s artifact_key=%s moved_staging_to_final=%s moved_final_to_backup=%s duration_ms=%s",
                    task_id,
                    request_snapshot.artifact_key,
                    moved_staging_to_final,
                    moved_final_to_backup,
                    elapsed_ms(started_at),
                    exc_info=True,
                )
                self._rollback_publish(
                    staging_path,
                    final_path,
                    backup_path,
                    moved_staging_to_final,
                    moved_final_to_backup,
                )
                raise
            except Exception as exc:
                logger.exception(
                    "发布 wiki 异常，准备回滚：task_id=%s artifact_key=%s moved_staging_to_final=%s moved_final_to_backup=%s duration_ms=%s",
                    task_id,
                    request_snapshot.artifact_key,
                    moved_staging_to_final,
                    moved_final_to_backup,
                    elapsed_ms(started_at),
                )
                try:
                    self._rollback_publish(
                        staging_path,
                        final_path,
                        backup_path,
                        moved_staging_to_final,
                        moved_final_to_backup,
                    )
                except Exception as rollback_exc:
                    logger.exception(
                        "发布 wiki 回滚失败：task_id=%s artifact_key=%s error=%s",
                        task_id,
                        request_snapshot.artifact_key,
                        short_log_text(rollback_exc),
                    )
                    raise TaskServiceError(
                        "TASK_PUBLISH_ROLLBACK_FAILED",
                        f"Publish failed and rollback failed: {rollback_exc}",
                        http_status=500,
                        details={"backup_path": backup_path},
                        retryable=True,
                    ) from rollback_exc
                raise TaskServiceError(
                    "TASK_PUBLISH_FAILED",
                    f"Publish failed: {type(exc).__name__}: {exc}",
                    http_status=500,
                    retryable=True,
                ) from exc

    def _rollback_publish(
        self,
        staging_path: str,
        final_path: str,
        backup_path: str,
        moved_staging_to_final: bool,
        moved_final_to_backup: bool,
    ) -> None:
        if moved_staging_to_final and os.path.exists(final_path):
            if not os.path.exists(staging_path):
                os.makedirs(os.path.dirname(staging_path), exist_ok=True)
                os.replace(final_path, staging_path)
            else:
                shutil.rmtree(final_path)
        if moved_final_to_backup and os.path.exists(backup_path):
            if os.path.exists(final_path):
                shutil.rmtree(final_path)
            os.replace(backup_path, final_path)

    def _cleanup_empty_dirs(self, path: str, *, stop_at: str) -> None:
        current = os.path.abspath(path)
        stop = os.path.abspath(stop_at)
        while current.startswith(stop):
            try:
                os.rmdir(current)
            except OSError:
                return
            if current == stop:
                return
            current = os.path.dirname(current)

    def _check_final_cache(
        self, request_snapshot: GenerationRequestSnapshot
    ) -> Optional[GenerateResponseData]:
        final_path = self._existing_cache_path(request_snapshot)
        if not final_path:
            return None
        metadata_path = os.path.join(final_path, self.METADATA_FILENAME)
        if not os.path.exists(metadata_path):
            return self._wiki_info_from_path(request_snapshot, final_path)
        try:
            metadata = self._read_metadata(final_path)
        except TaskServiceError:
            raise
        except Exception as exc:
            raise TaskServiceError(
                "WIKI_METADATA_INVALID",
                f"Wiki metadata is invalid: {exc}",
                http_status=500,
                retryable=False,
            ) from exc
        if (
            metadata.get("status") != TaskStatus.SUCCEEDED.value
            or metadata.get("artifact_key") != request_snapshot.artifact_key
            or metadata.get("request_key") != request_snapshot.request_key
        ):
            return None
        return self._wiki_info_from_path(request_snapshot, final_path)

    def _existing_cache_path(
        self, request_snapshot: GenerationRequestSnapshot
    ) -> Optional[str]:
        final_path = self._final_path(request_snapshot)
        if os.path.isdir(final_path):
            return final_path

        legacy_path = self._legacy_final_path(request_snapshot)
        normalized = request_snapshot.normalized_request
        if (
            normalized.platform == AgentService.DEFAULT_PLATFORM
            and legacy_path != final_path
            and os.path.isdir(legacy_path)
        ):
            return legacy_path
        return None

    def _wiki_info_from_path(
        self, request_snapshot: GenerationRequestSnapshot, wiki_path: str
    ) -> Optional[GenerateResponseData]:
        normalized = request_snapshot.normalized_request
        wiki_info = self.agent_service.get_wiki_info(
            normalized.owner,
            normalized.repo,
            AgentMode(normalized.doc_mode),
            wiki_path=wiki_path,
            platform=normalized.platform,
        )
        if wiki_info and wiki_info.total_files > 0:
            return wiki_info
        return None

    def _should_check_final_cache(
        self, normalized: NormalizedGenerationRequest
    ) -> bool:
        return normalized.update_strategy == "auto" and not normalized.need_update

    def _prepare_generation_request(
        self,
        request_snapshot: GenerationRequestSnapshot,
        staging_path: str,
    ) -> GenerateRequest:
        normalized = request_snapshot.normalized_request
        request = self._to_generate_request(normalized)
        logger.info(
            "准备生成请求：artifact_key=%s update_strategy=%s doc_mode=%s",
            request_snapshot.artifact_key,
            normalized.update_strategy,
            normalized.doc_mode,
        )
        if (
            normalized.update_strategy == "incremental"
            and normalized.doc_mode == AgentMode.MOE.value
        ):
            snapshot = self._build_change_snapshot(request_snapshot)
            logger.info(
                "MOE 增量快照完成：artifact_key=%s can_diff=%s fallback_reason=%s baseline=%s head=%s changed_files=%s commits=%s",
                request_snapshot.artifact_key,
                snapshot.get("can_diff"),
                snapshot.get("fallback_reason"),
                short_sha(snapshot.get("baseline_sha")),
                short_sha(snapshot.get("head_sha")),
                len(snapshot.get("changed_files") or []),
                len(snapshot.get("commits") or []),
            )
            if self._moe_incremental_ready(request_snapshot, snapshot):
                request._incremental_baseline_sha = snapshot.get("baseline_sha")
                request._incremental_head_sha = snapshot.get("head_sha")
                seeded_path = self._seed_staging_from_published_wiki(
                    request_snapshot, staging_path
                )
                logger.info(
                    "MOE 增量准备就绪：artifact_key=%s baseline=%s head=%s seeded=%s",
                    request_snapshot.artifact_key,
                    short_sha(snapshot.get("baseline_sha")),
                    short_sha(snapshot.get("head_sha")),
                    bool(seeded_path),
                )
            else:
                request.update_strategy = "full"
                logger.warning(
                    "MOE 增量不可用，回退全量生成：artifact_key=%s fallback_reason=%s",
                    request_snapshot.artifact_key,
                    snapshot.get("fallback_reason")
                    or "incremental_cache_missing_or_no_diff",
                )
            return request

        if normalized.update_strategy in {"incremental", "analyze_changes"}:
            seeded_path = self._seed_staging_from_published_wiki(
                request_snapshot, staging_path
            )
            logger.info(
                "生成请求已尝试复用已发布 wiki：artifact_key=%s update_strategy=%s seeded=%s",
                request_snapshot.artifact_key,
                normalized.update_strategy,
                bool(seeded_path),
            )
        return request

    def _should_run_agent_generation(
        self, normalized: NormalizedGenerationRequest
    ) -> bool:
        return not (
            normalized.update_strategy == "analyze_changes"
            and normalized.doc_mode == AgentMode.MOE.value
        )

    def _seed_staging_from_published_wiki(
        self,
        request_snapshot: GenerationRequestSnapshot,
        staging_path: str,
    ) -> Optional[str]:
        published_path = self._existing_cache_path(request_snapshot)
        if not published_path:
            logger.info(
                "没有可复用的已发布 wiki：artifact_key=%s",
                request_snapshot.artifact_key,
            )
            return None
        self.agent_service._copy_wiki_contents(published_path, staging_path)
        logger.info(
            "已复制已发布 wiki 到 staging：artifact_key=%s",
            request_snapshot.artifact_key,
        )
        return published_path

    def _moe_incremental_ready(
        self,
        request_snapshot: GenerationRequestSnapshot,
        change_snapshot: Dict[str, Any],
    ) -> bool:
        if not change_snapshot.get("can_diff"):
            return False
        baseline_sha = change_snapshot.get("baseline_sha")
        head_sha = change_snapshot.get("head_sha")
        if not baseline_sha or not head_sha:
            return False
        if baseline_sha == head_sha:
            return False

        req = request_snapshot.normalized_request
        cache_path = os.path.join(
            self.agent_service.cache_root,
            AgentService.artifact_dir_name(req.platform, req.owner, req.repo),
        )
        required_cache_files = [
            "repo_info.json",
            "selected_files.json",
            "module_structure.json",
        ]
        return os.path.isdir(cache_path) and all(
            os.path.exists(os.path.join(cache_path, filename))
            for filename in required_cache_files
        )

    def _write_change_documents_if_needed(
        self,
        request_snapshot: GenerationRequestSnapshot,
        staging_path: str,
    ) -> None:
        if request_snapshot.normalized_request.update_strategy not in {
            "incremental",
            "analyze_changes",
        }:
            return
        snapshot = self._build_change_snapshot(request_snapshot, wiki_path=staging_path)
        self._write_change_documents(staging_path, snapshot)

    def _build_change_snapshot(
        self,
        request_snapshot: GenerationRequestSnapshot,
        *,
        wiki_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        req = request_snapshot.normalized_request
        published_metadata = self._read_published_metadata(request_snapshot)
        baseline_sha = self._generation_baseline_from_metadata(published_metadata)
        repo_path = self._repo_path(req.platform, req.owner, req.repo)
        _, head_sha = self._git_audit(req.platform, req.owner, req.repo)

        snapshot: Dict[str, Any] = {
            "platform": req.platform,
            "owner": req.owner,
            "repo": req.repo,
            "doc_mode": req.doc_mode,
            "baseline_sha": baseline_sha,
            "head_sha": head_sha,
            "can_diff": False,
            "fallback_reason": None,
            "changed_files": [],
            "commits": [],
            "prs": [],
            "releases": [],
        }

        if wiki_path:
            repo_update_log = self._read_repo_update_log(wiki_path)
            snapshot["prs"] = repo_update_log.get("prs", [])
            snapshot["releases"] = repo_update_log.get("releases", [])

        if not baseline_sha:
            snapshot["fallback_reason"] = "baseline_missing"
            return snapshot
        if not head_sha:
            snapshot["fallback_reason"] = "head_missing"
            return snapshot
        if not repo_path or not os.path.isdir(repo_path):
            snapshot["fallback_reason"] = "repo_missing"
            return snapshot
        if not self._git_commit_exists(repo_path, baseline_sha):
            snapshot["fallback_reason"] = "baseline_unavailable"
            return snapshot

        try:
            snapshot["changed_files"] = self._git_changed_files(
                repo_path, baseline_sha, head_sha
            )
            snapshot["commits"] = self._git_commits_between(
                repo_path, baseline_sha, head_sha
            )
            snapshot["can_diff"] = True
            logger.info(
                "Git 变更快照构建成功：artifact_key=%s baseline=%s head=%s changed_files=%s commits=%s",
                request_snapshot.artifact_key,
                short_sha(baseline_sha),
                short_sha(head_sha),
                len(snapshot["changed_files"]),
                len(snapshot["commits"]),
            )
        except Exception as exc:
            snapshot["fallback_reason"] = f"diff_failed: {exc}"
            logger.warning(
                "Git 变更快照构建失败：artifact_key=%s baseline=%s head=%s error=%s",
                request_snapshot.artifact_key,
                short_sha(baseline_sha),
                short_sha(head_sha),
                short_log_text(exc),
            )
        return snapshot

    def _read_published_metadata(
        self, request_snapshot: GenerationRequestSnapshot
    ) -> Dict[str, Any]:
        published_path = self._existing_cache_path(request_snapshot)
        if not published_path:
            return {}
        metadata_path = os.path.join(published_path, self.METADATA_FILENAME)
        if not os.path.exists(metadata_path):
            return {}
        try:
            return self._read_metadata(published_path)
        except TaskServiceError:
            return {}

    def _generation_baseline_from_metadata(
        self, metadata: Dict[str, Any]
    ) -> Optional[str]:
        generation_head_sha = metadata.get("generation_head_sha")
        if isinstance(generation_head_sha, str) and generation_head_sha:
            return generation_head_sha
        commit_sha = metadata.get("commit_sha")
        if isinstance(commit_sha, str) and commit_sha:
            return commit_sha
        return None

    def _repo_path(self, platform: str, owner: str, repo: str) -> Optional[str]:
        repo_path = os.path.join(
            self.repo_root, AgentService.artifact_dir_name(platform, owner, repo)
        )
        if os.path.isdir(repo_path):
            return repo_path
        legacy_path = os.path.join(
            self.repo_root, AgentService.legacy_artifact_dir_name(owner, repo)
        )
        if platform == AgentService.DEFAULT_PLATFORM and os.path.isdir(legacy_path):
            return legacy_path
        return repo_path

    def _git_commit_exists(self, repo_path: str, commit_sha: str) -> bool:
        try:
            subprocess.run(
                ["git", "-C", repo_path, "cat-file", "-e", f"{commit_sha}^{{commit}}"],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            return True
        except Exception:
            return False

    def _git_changed_files(
        self, repo_path: str, baseline_sha: str, head_sha: str
    ) -> List[Dict[str, Any]]:
        result = subprocess.run(
            [
                "git",
                "-C",
                repo_path,
                "diff",
                "--name-status",
                "-M",
                baseline_sha,
                head_sha,
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        changes: List[Dict[str, Any]] = []
        for line in result.stdout.splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            status_token = parts[0]
            status = status_token[0]
            if status == "R" and len(parts) >= 3:
                changes.append(
                    {
                        "status": "R",
                        "old_path": parts[1],
                        "path": parts[2],
                        "similarity": status_token[1:] or None,
                    }
                )
            elif len(parts) >= 2:
                changes.append({"status": status, "path": parts[1]})
        return changes

    def _git_commits_between(
        self, repo_path: str, baseline_sha: str, head_sha: str
    ) -> List[Dict[str, Any]]:
        result = subprocess.run(
            [
                "git",
                "-C",
                repo_path,
                "log",
                "--pretty=format:%H%x1f%an%x1f%ad%x1f%s",
                "--date=iso-strict",
                f"{baseline_sha}..{head_sha}",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        commits: List[Dict[str, Any]] = []
        for line in result.stdout.splitlines():
            sha, author, date, subject = (line.split("\x1f", 3) + ["", "", "", ""])[:4]
            if sha:
                commits.append(
                    {
                        "sha": sha,
                        "author": author,
                        "date": date,
                        "message": subject,
                    }
                )
        return commits

    def _read_repo_update_log(self, wiki_path: str) -> Dict[str, Any]:
        path = os.path.join(wiki_path, "repo_update_log.json")
        if not os.path.exists(path):
            return {}
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                return {}
            return self._normalize_repo_update_log(data)
        except Exception:
            return {}

    def _normalize_repo_update_log(self, data: Dict[str, Any]) -> Dict[str, Any]:
        normalized = dict(data)
        prs = normalized.get("prs")
        if not isinstance(prs, list):
            pr_number = normalized.get("pr_number")
            if self._has_update_log_value(pr_number):
                normalized["prs"] = [
                    {
                        "number": pr_number,
                        "created_at": normalized.get("pr_created_at_date"),
                        "merged_at": normalized.get("pr_merged_at_date"),
                    }
                ]
            else:
                normalized["prs"] = []

        releases = normalized.get("releases")
        if not isinstance(releases, list):
            release_tag_name = normalized.get("release_tag_name")
            if self._has_update_log_value(release_tag_name):
                normalized["releases"] = [
                    {
                        "tag_name": release_tag_name,
                        "created_at": normalized.get("release_note_created_at_date"),
                        "published_at": normalized.get(
                            "release_note_published_at_date"
                        ),
                    }
                ]
            else:
                normalized["releases"] = []

        return normalized

    @staticmethod
    def _has_update_log_value(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, str):
            return value.strip() not in {"", "N/A", "n/a", "None", "none"}
        return True

    def _write_change_documents(
        self, wiki_path: str, change_snapshot: Dict[str, Any]
    ) -> None:
        changes_dir = os.path.join(wiki_path, "changes")
        os.makedirs(changes_dir, exist_ok=True)
        documents = {
            "CHANGE_SUMMARY.md": self._render_change_summary(change_snapshot),
            "PR_IMPACT.md": self._render_pr_impact(change_snapshot),
            "RELEASE_NOTES.md": self._render_release_notes(change_snapshot),
        }
        for filename, content in documents.items():
            with open(os.path.join(changes_dir, filename), "w", encoding="utf-8") as fh:
                fh.write(content.rstrip() + "\n")

    def _render_change_summary(self, snapshot: Dict[str, Any]) -> str:
        changed_files = snapshot.get("changed_files", [])
        commits = snapshot.get("commits", [])
        lines = [
            "# Change Summary",
            "",
            f"- Repository: {snapshot.get('platform')}:{snapshot.get('owner')}/{snapshot.get('repo')}",
            f"- Documentation mode: {snapshot.get('doc_mode')}",
            f"- Baseline: {snapshot.get('baseline_sha') or 'N/A'}",
            f"- Head: {snapshot.get('head_sha') or 'N/A'}",
            f"- Diff available: {'yes' if snapshot.get('can_diff') else 'no'}",
        ]
        if snapshot.get("fallback_reason"):
            lines.append(f"- Fallback reason: {snapshot.get('fallback_reason')}")
        lines.extend(["", "## Commits", ""])
        if commits:
            for commit in commits[:50]:
                sha = str(commit.get("sha", ""))[:12]
                message = commit.get("message") or ""
                author = commit.get("author") or "unknown"
                lines.append(f"- `{sha}` {message} ({author})")
        else:
            lines.append("No new commits were detected from the local baseline.")

        lines.extend(["", "## Changed Files", ""])
        if changed_files:
            for item in changed_files:
                status = item.get("status", "?")
                if status == "R":
                    lines.append(
                        f"- R `{item.get('old_path')}` -> `{item.get('path')}`"
                    )
                else:
                    lines.append(f"- {status} `{item.get('path')}`")
        else:
            lines.append("No changed files were detected from the local baseline.")
        return "\n".join(lines)

    def _render_pr_impact(self, snapshot: Dict[str, Any]) -> str:
        prs = snapshot.get("prs", [])
        lines = [
            "# PR Impact",
            "",
            f"- Baseline: {snapshot.get('baseline_sha') or 'N/A'}",
            f"- Head: {snapshot.get('head_sha') or 'N/A'}",
            "",
        ]
        if prs:
            lines.append("## Pull Requests")
            lines.append("")
            for pr in prs[:50]:
                number = pr.get("number") or pr.get("id") or "N/A"
                title = pr.get("title") or pr.get("name") or ""
                merged_at = pr.get("merged_at")
                created_at = pr.get("created_at")
                state = (
                    pr.get("state")
                    or pr.get("status")
                    or (
                        "merged" if self._has_update_log_value(merged_at) else "unknown"
                    )
                )
                details = []
                if self._has_update_log_value(created_at):
                    details.append(f"created: {created_at}")
                if self._has_update_log_value(merged_at):
                    details.append(f"merged: {merged_at}")
                title_text = f" {title}" if title else ""
                detail_text = f"; {', '.join(details)}" if details else ""
                lines.append(f"- #{number}{title_text} ({state}{detail_text})")
        else:
            lines.append(
                "No pull request update data is available in the wiki update log."
            )
        return "\n".join(lines)

    def _render_release_notes(self, snapshot: Dict[str, Any]) -> str:
        releases = snapshot.get("releases", [])
        lines = [
            "# Release Notes",
            "",
            f"- Baseline: {snapshot.get('baseline_sha') or 'N/A'}",
            f"- Head: {snapshot.get('head_sha') or 'N/A'}",
            "",
        ]
        if releases:
            lines.append("## Releases")
            lines.append("")
            for release in releases[:50]:
                tag = release.get("tag_name") or release.get("name") or "N/A"
                title = release.get("name") or release.get("title") or ""
                published_at = (
                    release.get("published_at") or release.get("created_at") or ""
                )
                lines.append(f"- `{tag}` {title} {published_at}".rstrip())
        else:
            lines.append("No release update data is available in the wiki update log.")
        return "\n".join(lines)

    def _build_request_snapshot(
        self,
        wrapper: GenerateRequestWrapper,
        *,
        source: TaskSource,
        operation_id: str,
        retry_of_task_id: Optional[str] = None,
    ) -> GenerationRequestSnapshot:
        normalized = self._normalize_request(wrapper)
        operation_id = self._sanitize_fs_part(operation_id, "operation_id")
        artifact_key = (
            f"{normalized.platform}:{normalized.owner}/{normalized.repo}:"
            f"{normalized.doc_mode}"
        )
        request_key = (
            f"{artifact_key}:{normalized.quality_mode}:{normalized.analysis_scope}"
        )
        if normalized.update_strategy != "auto":
            request_key = f"{request_key}:{normalized.update_strategy}"
        return GenerationRequestSnapshot(
            normalized_request=normalized,
            artifact_key=artifact_key,
            request_key=request_key,
            source=source,
            operation_id=operation_id,
            retry_of_task_id=retry_of_task_id,
        )

    def _normalize_request(
        self, wrapper: GenerateRequestWrapper
    ) -> NormalizedGenerationRequest:
        doc_mode = self._sanitize_enum(
            (
                wrapper.mode.value
                if isinstance(wrapper.mode, AgentMode)
                else str(wrapper.mode)
            ),
            {"sub", "moe"},
            "doc_mode",
        )
        request = wrapper.request
        platform = self._sanitize_enum(
            request.platform, {"github", "gitee"}, "platform"
        )
        quality_mode = self._sanitize_enum(
            request.mode, {"fast", "smart"}, "quality_mode"
        )
        analysis_scope = self._sanitize_enum(
            (
                request.branch_mode.value
                if isinstance(request.branch_mode, BranchMode)
                else str(request.branch_mode)
            ),
            {"all", "code", "repo", "check"},
            "analysis_scope",
        )
        update_strategy = self._sanitize_enum(
            getattr(request, "update_strategy", "auto"),
            {"auto", "full", "incremental", "analyze_changes"},
            "update_strategy",
        )
        owner = self._sanitize_fs_part(request.owner, "owner")
        repo = self._sanitize_fs_part(request.repo, "repo")
        return NormalizedGenerationRequest(
            platform=platform,
            owner=owner,
            repo=repo,
            doc_mode=doc_mode,
            quality_mode=quality_mode,
            analysis_scope=analysis_scope,
            update_strategy=update_strategy,
            need_update=bool(request.need_update),
            agent_max_workers=int(request.max_workers),
            log=bool(request.log),
        )

    def _to_generate_request(
        self, normalized: NormalizedGenerationRequest
    ) -> GenerateRequest:
        return GenerateRequest(
            owner=normalized.owner,
            repo=normalized.repo,
            platform=normalized.platform,
            need_update=normalized.need_update,
            branch_mode=BranchMode(normalized.analysis_scope),
            update_strategy=normalized.update_strategy,
            mode=normalized.quality_mode,
            max_workers=normalized.agent_max_workers,
            log=normalized.log,
        )

    def _new_record(
        self,
        task_id: str,
        request_snapshot: GenerationRequestSnapshot,
        *,
        status: TaskStatus,
        stage: TaskStage,
        progress: int,
        message: str,
        wiki_info: Optional[GenerateResponseData] = None,
    ) -> GenerationTaskRecord:
        now = utc_now()
        runtime = GenerationRuntimeSnapshot(
            status=status,
            stage=stage,
            progress=progress,
            message=redact_text(message),
            created_at=now,
            queued_at=now if status == TaskStatus.QUEUED else None,
            started_at=(
                now if status in {TaskStatus.RUNNING, TaskStatus.SUCCEEDED} else None
            ),
            finished_at=now if status in self._terminal_statuses() else None,
            updated_at=now,
            duration_ms=0 if status in self._terminal_statuses() else None,
            wiki_info=wiki_info,
        )
        return GenerationTaskRecord(
            task_id=task_id,
            request_snapshot=request_snapshot,
            runtime_snapshot=runtime,
            events=[],
        )

    def _store_record_locked(self, record: GenerationTaskRecord) -> None:
        self._tasks[record.task_id] = record
        self._task_order.append(record.task_id)
        self._trim_history_locked()

    def _summary(self, record: GenerationTaskRecord) -> GenerationTaskSummary:
        return GenerationTaskSummary(
            task_id=record.task_id,
            request_snapshot=record.request_snapshot.model_copy(deep=True),
            runtime_snapshot=self._runtime_snapshot_for_response(record),
        )

    def _detail(self, record: GenerationTaskRecord) -> GenerationTaskDetail:
        total_logs = len(record.runtime_snapshot.logs)
        return GenerationTaskDetail(
            task_id=record.task_id,
            request_snapshot=record.request_snapshot.model_copy(deep=True),
            runtime_snapshot=self._runtime_snapshot_for_response(record),
            recent_logs=list(record.runtime_snapshot.logs[-50:]),
            logs_truncated=total_logs > 50,
        )

    def _schedule_next_locked(self) -> None:
        positions_before = self._queue_positions_locked()
        scheduled_any = False
        scheduled_ids: List[str] = []
        while self._count_status_locked(TaskStatus.RUNNING) < self.max_concurrent_tasks:
            next_id: Optional[str] = None
            while self._pending_queue:
                candidate = self._pending_queue.popleft()
                record = self._tasks.get(candidate)
                if record and record.runtime_snapshot.status == TaskStatus.QUEUED:
                    next_id = candidate
                    break
            if not next_id:
                break
            record = self._tasks[next_id]
            self._transition_locked(
                record,
                TaskStatus.RUNNING,
                TaskStage.WAITING,
                "Task started.",
                progress=max(record.runtime_snapshot.progress, 1),
            )
            self._append_event_locked(
                record,
                "task_started",
                {
                    "status": TaskStatus.RUNNING.value,
                    "queue_position": None,
                    "message": "Task started.",
                },
            )
            future = self._executor.submit(self._run_task, next_id)
            self._futures[next_id] = future
            scheduled_any = True
            scheduled_ids.append(next_id)
        if scheduled_any:
            self._emit_queue_position_updates_locked(
                positions_before,
                "Queue position updated.",
            )
            self._flush_locked(force=True)
            logger.info(
                "生成任务调度完成：scheduled=%s running_count=%s queued_count=%s",
                scheduled_ids,
                self._count_status_locked(TaskStatus.RUNNING),
                self._count_status_locked(TaskStatus.QUEUED),
            )

    def _queue_positions_locked(self) -> Dict[str, int]:
        positions: Dict[str, int] = {}
        position = 1
        for task_id in self._pending_queue:
            record = self._tasks.get(task_id)
            if (
                record
                and record.runtime_snapshot.status == TaskStatus.QUEUED
                and not record.runtime_snapshot.cancel_requested
            ):
                positions[task_id] = position
                position += 1
        return positions

    def _runtime_snapshot_for_response(
        self, record: GenerationTaskRecord
    ) -> GenerationRuntimeSnapshot:
        snapshot = record.runtime_snapshot.model_copy(deep=True)
        if snapshot.status == TaskStatus.QUEUED:
            snapshot.queue_position = self._queue_positions_locked().get(record.task_id)
        else:
            snapshot.queue_position = None
        return snapshot

    def _emit_queue_position_updates_locked(
        self,
        positions_before: Dict[str, int],
        message: str,
        *,
        exclude_task_ids: Optional[set[str]] = None,
    ) -> None:
        exclude_task_ids = exclude_task_ids or set()
        positions_after = self._queue_positions_locked()
        affected_task_ids = set(positions_before) | set(positions_after)
        for affected_task_id in sorted(affected_task_ids):
            if affected_task_id in exclude_task_ids:
                continue
            before = positions_before.get(affected_task_id)
            after = positions_after.get(affected_task_id)
            if before == after:
                continue
            affected_record = self._tasks.get(affected_task_id)
            if (
                not affected_record
                or affected_record.runtime_snapshot.status != TaskStatus.QUEUED
            ):
                continue
            self._append_event_locked(
                affected_record,
                "task_update",
                {
                    "status": TaskStatus.QUEUED.value,
                    "queue_position": after,
                    "message": message,
                },
            )

    def _transition_locked(
        self,
        record: GenerationTaskRecord,
        to_status: TaskStatus,
        stage: TaskStage,
        message: str,
        *,
        progress: Optional[int] = None,
    ) -> None:
        current = record.runtime_snapshot.status
        if to_status not in self._ALLOWED_TRANSITIONS[current]:
            raise RuntimeError(f"Invalid task transition: {current} -> {to_status}")
        now = utc_now()
        record.runtime_snapshot.status = to_status
        record.runtime_snapshot.stage = stage
        record.runtime_snapshot.message = redact_text(message)
        if progress is not None:
            record.runtime_snapshot.progress = max(
                record.runtime_snapshot.progress, min(100, max(0, int(progress)))
            )
        if to_status == TaskStatus.RUNNING and not record.runtime_snapshot.started_at:
            record.runtime_snapshot.started_at = now
        if to_status in self._terminal_statuses():
            record.runtime_snapshot.finished_at = now
            if to_status == TaskStatus.SUCCEEDED:
                record.runtime_snapshot.progress = 100
            record.runtime_snapshot.duration_ms = duration_ms(
                record.runtime_snapshot.started_at
                or record.runtime_snapshot.created_at,
                record.runtime_snapshot.finished_at,
            )
        record.runtime_snapshot.updated_at = now

    def _update_progress(
        self,
        record: GenerationTaskRecord,
        *,
        stage: TaskStage,
        progress: Optional[int],
        message: str,
    ) -> None:
        with self._lock:
            if record.runtime_snapshot.status != TaskStatus.RUNNING:
                return
            if progress is not None:
                record.runtime_snapshot.progress = max(
                    record.runtime_snapshot.progress, min(99, max(0, int(progress)))
                )
            record.runtime_snapshot.stage = stage
            record.runtime_snapshot.message = redact_text(message)
            record.runtime_snapshot.logs.append(redact_text(message))
            record.runtime_snapshot.logs = record.runtime_snapshot.logs[-100:]
            self._touch_locked(record)
            self._append_event_locked(
                record,
                "task_progress",
                {
                    "stage": stage.value,
                    "progress": record.runtime_snapshot.progress,
                    "message": record.runtime_snapshot.message,
                    "status": record.runtime_snapshot.status.value,
                },
            )
            self._flush_locked(force=False)

    def _append_event_locked(
        self, record: GenerationTaskRecord, event: str, data: Dict[str, Any]
    ) -> None:
        seq = record.runtime_snapshot.seq + 1
        record.runtime_snapshot.seq = seq
        record.runtime_snapshot.updated_at = utc_now()
        safe_data = redact_value(data)
        task_event = GenerationTaskEvent(
            seq=seq,
            event=event,
            at=record.runtime_snapshot.updated_at,
            data=safe_data,
        )
        record.events.append(task_event)
        if len(record.events) > self.event_limit:
            record.events = record.events[-self.event_limit :]
        self._dirty_events += 1

    def _append_terminal_failure_events_locked(
        self, record: GenerationTaskRecord
    ) -> None:
        error = record.runtime_snapshot.error or TaskError(
            code="TASK_FAILED",
            message=record.runtime_snapshot.message or "Generation task failed.",
            details={},
            retryable=True,
        )
        self._append_event_locked(
            record,
            "task_error",
            {
                "status": TaskStatus.FAILED.value,
                "message": error.message,
                "error": error.model_dump(),
            },
        )
        self._append_event_locked(
            record,
            "task_done",
            {
                "status": TaskStatus.FAILED.value,
                "message": record.runtime_snapshot.message,
                "error": error.model_dump(),
            },
        )

    def _touch_locked(self, record: GenerationTaskRecord) -> None:
        record.runtime_snapshot.updated_at = utc_now()

    def _release_active_locked(self, record: GenerationTaskRecord) -> None:
        if (
            self._active_artifacts.get(record.request_snapshot.artifact_key)
            == record.task_id
        ):
            self._active_artifacts.pop(record.request_snapshot.artifact_key, None)

    def _ensure_not_canceled(self, record: GenerationTaskRecord) -> None:
        with self._lock:
            if record.runtime_snapshot.cancel_requested:
                raise TaskCanceled()

    def _count_status_locked(self, status: TaskStatus) -> int:
        return sum(
            1 for task in self._tasks.values() if task.runtime_snapshot.status == status
        )

    def _terminal_statuses(self) -> set[TaskStatus]:
        return {TaskStatus.SUCCEEDED, TaskStatus.FAILED, TaskStatus.CANCELED}

    def _map_agent_stage(self, stage: Any) -> TaskStage:
        stage_text = str(stage or "").lower()
        if stage_text in {"completed", "done", "cached"}:
            return TaskStage.GENERATE_DOCUMENTATION
        if "basic" in stage_text or "preprocess" in stage_text:
            return TaskStage.PREPROCESS_REPO
        if "publish" in stage_text:
            return TaskStage.PUBLISHING
        return TaskStage.GENERATE_DOCUMENTATION

    def _final_path(self, snapshot: GenerationRequestSnapshot) -> str:
        req = snapshot.normalized_request
        return self._safe_wiki_join(req.doc_mode, self._artifact_dir_name(snapshot))

    def _legacy_final_path(self, snapshot: GenerationRequestSnapshot) -> str:
        req = snapshot.normalized_request
        return self._safe_wiki_join(
            req.doc_mode, AgentService.legacy_artifact_dir_name(req.owner, req.repo)
        )

    def _staging_path(self, snapshot: GenerationRequestSnapshot) -> str:
        req = snapshot.normalized_request
        return self._safe_wiki_join(
            req.doc_mode,
            ".staging",
            snapshot.operation_id,
            self._artifact_dir_name(snapshot),
        )

    def _backup_path(self, snapshot: GenerationRequestSnapshot) -> str:
        req = snapshot.normalized_request
        return self._safe_wiki_join(
            req.doc_mode,
            ".backup",
            snapshot.operation_id,
            self._artifact_dir_name(snapshot),
        )

    def _artifact_dir_name(self, snapshot: GenerationRequestSnapshot) -> str:
        req = snapshot.normalized_request
        return AgentService.artifact_dir_name(req.platform, req.owner, req.repo)

    def _wiki_url(self, snapshot: GenerationRequestSnapshot) -> str:
        req = snapshot.normalized_request
        return f"/wikis/{req.doc_mode}/{self._artifact_dir_name(snapshot)}"

    def _safe_wiki_join(self, *parts: str) -> str:
        root = os.path.abspath(self.wiki_root)
        target = os.path.abspath(os.path.join(root, *parts))
        if not self._is_path_inside(root, target) or target == root:
            raise TaskServiceError(
                "VALIDATION_ERROR",
                "Resolved wiki path is outside allowed root.",
                http_status=422,
                retryable=False,
            )
        return target

    @staticmethod
    def _is_path_inside(root: str, target: str) -> bool:
        try:
            return os.path.commonpath([root, target]) == root
        except ValueError:
            return False

    def _sanitize_enum(self, value: str, allowed: set[str], field_name: str) -> str:
        normalized = str(value or "").lower()
        if normalized not in allowed:
            raise TaskServiceError(
                "VALIDATION_ERROR",
                f"Invalid {field_name}.",
                http_status=422,
                details={"field": field_name, "allowed": sorted(allowed)},
                retryable=False,
            )
        return normalized

    def _sanitize_fs_part(self, value: str, field_name: str) -> str:
        text = str(value or "")
        if (
            not text
            or text in {".", ".."}
            or ".." in text
            or "/" in text
            or "\\" in text
            or any(ord(ch) < 32 for ch in text)
            or not self._SAFE_FS_PART.fullmatch(text)
        ):
            raise TaskServiceError(
                "VALIDATION_ERROR",
                f"Invalid {field_name}.",
                http_status=422,
                details={"field": field_name},
                retryable=False,
            )
        return text

    def _safe_relative_path(self, path: str) -> str:
        text = str(path or "")
        if (
            not text
            or text.startswith("/")
            or text.startswith("\\")
            or os.path.splitdrive(text)[0]
            or "\x00" in text
            or any(ord(ch) < 32 for ch in text)
        ):
            raise TaskServiceError(
                "VALIDATION_ERROR",
                "Invalid partial file path.",
                http_status=422,
                retryable=False,
            )
        parts = re.split(r"[/\\]+", text)
        if any(not part or part in {".", ".."} or ":" in part for part in parts):
            raise TaskServiceError(
                "VALIDATION_ERROR",
                "Invalid partial file path.",
                http_status=422,
                retryable=False,
            )
        return os.path.join(*parts)

    def _validate_staging_complete(self, staging_path: str) -> None:
        if not os.path.isdir(staging_path):
            raise TaskServiceError(
                "WIKI_ARTIFACT_INCOMPLETE",
                "Staging wiki artifact does not exist.",
                http_status=500,
                retryable=True,
            )
        for root, _, filenames in os.walk(staging_path):
            for filename in filenames:
                if filename.lower().endswith(".md"):
                    path = os.path.join(root, filename)
                    if os.path.getsize(path) > 0:
                        return
        raise TaskServiceError(
            "WIKI_ARTIFACT_INCOMPLETE",
            "Staging wiki artifact has no non-empty markdown files.",
            http_status=500,
            retryable=True,
        )

    def _list_files_for_url_base(self, root_path: str, url_base: str) -> List[FileInfo]:
        files: List[FileInfo] = []
        if not os.path.isdir(root_path):
            return files
        for root, _, filenames in os.walk(root_path):
            for filename in filenames:
                if filename == self.METADATA_FILENAME:
                    continue
                abs_path = os.path.join(root, filename)
                rel_path = os.path.relpath(abs_path, root_path).replace(os.sep, "/")
                files.append(
                    FileInfo(
                        name=filename,
                        path=rel_path,
                        url=f"{url_base.rstrip('/')}/{quote(rel_path)}",
                        size=os.path.getsize(abs_path),
                    )
                )
        files.sort(key=lambda item: item.path)
        return files

    def _build_metadata(
        self,
        request_snapshot: GenerationRequestSnapshot,
        status: TaskStatus,
        *,
        final_path: str,
        error: Optional[TaskError],
    ) -> Dict[str, Any]:
        req = request_snapshot.normalized_request
        files = [
            file.model_dump() for file in self._list_files_for_url_base(final_path, "")
        ]
        resolved_branch, commit_sha = self._git_audit(req.platform, req.owner, req.repo)
        published_metadata = self._read_published_metadata(request_snapshot)
        generation_baseline_sha = self._generation_baseline_from_metadata(
            published_metadata
        )
        baseline_advanced = (
            status == TaskStatus.SUCCEEDED and req.update_strategy != "analyze_changes"
        )
        generation_head_sha = (
            commit_sha if baseline_advanced else generation_baseline_sha
        )
        return redact_value(
            {
                "schema_version": self.SCHEMA_VERSION,
                "artifact_key": request_snapshot.artifact_key,
                "request_key": request_snapshot.request_key,
                "platform": req.platform,
                "owner": req.owner,
                "repo": req.repo,
                "doc_mode": req.doc_mode,
                "quality_mode": req.quality_mode,
                "analysis_scope": req.analysis_scope,
                "update_strategy": req.update_strategy,
                "source": request_snapshot.source.value,
                "operation_id": request_snapshot.operation_id,
                "retry_of_task_id": request_snapshot.retry_of_task_id,
                "task_id": (
                    request_snapshot.operation_id
                    if not request_snapshot.operation_id.startswith("legacy-")
                    else None
                ),
                "status": status.value,
                "resolved_branch": resolved_branch,
                "commit_sha": commit_sha,
                "generation_baseline_sha": generation_baseline_sha,
                "generation_head_sha": generation_head_sha,
                "baseline_advanced": baseline_advanced,
                "files": files,
                "error": error.model_dump() if error else None,
                "updated_at": utc_now(),
            }
        )

    def _mark_staging_terminal(
        self, record: GenerationTaskRecord, status: TaskStatus
    ) -> None:
        try:
            staging_path = self._staging_path(record.request_snapshot)
            if not os.path.isdir(staging_path):
                return
            metadata = self._build_metadata(
                record.request_snapshot,
                status,
                final_path=staging_path,
                error=record.runtime_snapshot.error,
            )
            self._write_json(
                os.path.join(staging_path, self.METADATA_FILENAME), metadata
            )
        except Exception:
            return

    def _read_metadata(self, wiki_path: str) -> Dict[str, Any]:
        path = os.path.join(wiki_path, self.METADATA_FILENAME)
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                raise ValueError("metadata root is not an object")
            return data
        except TaskServiceError:
            raise
        except Exception as exc:
            raise TaskServiceError(
                "WIKI_METADATA_INVALID",
                f"Wiki metadata is invalid: {exc}",
                http_status=500,
                retryable=False,
            ) from exc

    def _write_json(self, path: str, data: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = (
            f"{path}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
        )
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=2)
            for attempt in range(5):
                try:
                    os.replace(tmp_path, path)
                    return
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05 * (attempt + 1))
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def _git_audit(
        self, platform: str, owner: str, repo: str
    ) -> Tuple[Optional[str], Optional[str]]:
        repo_path = os.path.join(
            self.repo_root, AgentService.artifact_dir_name(platform, owner, repo)
        )
        if platform == AgentService.DEFAULT_PLATFORM and not os.path.isdir(repo_path):
            repo_path = os.path.join(
                self.repo_root, AgentService.legacy_artifact_dir_name(owner, repo)
            )
        if not os.path.isdir(repo_path):
            return None, None
        try:
            branch = subprocess.run(
                ["git", "-C", repo_path, "rev-parse", "--abbrev-ref", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            commit = subprocess.run(
                ["git", "-C", repo_path, "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            return branch or None, commit or None
        except Exception:
            return None, None

    def _get_fs_lock(self, artifact_key: str) -> threading.RLock:
        with self._lock:
            if artifact_key not in self._fs_locks:
                self._fs_locks[artifact_key] = threading.RLock()
            return self._fs_locks[artifact_key]

    def _orphaned_repo_paths_for_record_locked(
        self, record: GenerationTaskRecord
    ) -> List[str]:
        req = record.request_snapshot.normalized_request
        if self._has_other_task_for_repo_locked(record):
            return []
        if self._has_published_wiki(req.platform, req.owner, req.repo):
            return []

        artifact_dirs = [
            AgentService.artifact_dir_name(req.platform, req.owner, req.repo)
        ]
        if req.platform == AgentService.DEFAULT_PLATFORM:
            legacy_dir = AgentService.legacy_artifact_dir_name(req.owner, req.repo)
            if legacy_dir not in artifact_dirs:
                artifact_dirs.append(legacy_dir)

        paths: List[str] = []
        cleanup_roots = [
            self.repo_root,
            os.path.abspath(self.agent_service.chroma_root),
            os.path.abspath(getattr(self.agent_service, "cache_root", "./.cache")),
        ]
        for root in cleanup_roots:
            for artifact_dir in artifact_dirs:
                path = AgentService._safe_join(root, artifact_dir)
                if os.path.lexists(path):
                    paths.append(path)
        return paths

    def _has_other_task_for_repo_locked(self, record: GenerationTaskRecord) -> bool:
        req = record.request_snapshot.normalized_request
        for existing_id, existing in self._tasks.items():
            if existing_id == record.task_id:
                continue
            existing_req = existing.request_snapshot.normalized_request
            if (
                existing_req.platform == req.platform
                and existing_req.owner == req.owner
                and existing_req.repo == req.repo
            ):
                return True
        return False

    def _has_published_wiki(self, platform: str, owner: str, repo: str) -> bool:
        for mode in ("sub", "moe"):
            try:
                wiki_info = self.agent_service.get_wiki_info(
                    owner, repo, mode, platform=platform
                )
            except Exception:
                return True
            if wiki_info and wiki_info.total_files > 0:
                return True
        return False

    def _delete_local_paths_or_raise(self, paths: List[str], message: str) -> None:
        failed_paths: List[str] = []
        for path in paths:
            if not os.path.lexists(path):
                continue
            try:
                AgentService._remove_path(path)
            except OSError:
                failed_paths.append(path)

        if failed_paths:
            raise TaskServiceError(
                "TASK_CLEANUP_FAILED",
                message,
                http_status=500,
                details={"failed_paths": failed_paths},
                retryable=True,
            )

    def _load_persisted_tasks(self) -> None:
        if not os.path.exists(self.persistence_path):
            logger.info(
                "未发现生成任务持久化文件：path=%s",
                path_log_label(self.persistence_path),
            )
            return
        try:
            with open(self.persistence_path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            if payload.get("schema_version") != self.SCHEMA_VERSION:
                raise ValueError("unsupported schema version")
            records = [
                GenerationTaskRecord.model_validate(item)
                for item in payload.get("tasks", [])
                if isinstance(item, dict)
            ]
        except Exception:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
            corrupt_path = os.path.join(
                os.path.dirname(self.persistence_path),
                f"generation_tasks.corrupt.{timestamp}.json",
            )
            logger.exception(
                "生成任务持久化文件读取失败，准备移走损坏文件：path=%s corrupt_path=%s",
                path_log_label(self.persistence_path),
                path_log_label(corrupt_path),
            )
            try:
                os.replace(self.persistence_path, corrupt_path)
            except OSError:
                logger.exception(
                    "移走损坏的生成任务持久化文件失败：path=%s corrupt_path=%s",
                    path_log_label(self.persistence_path),
                    path_log_label(corrupt_path),
                )
                pass
            return

        now = utc_now()
        restarted_failures = 0
        for record in records[-self.history_limit :]:
            status = record.runtime_snapshot.status
            if status in {TaskStatus.QUEUED, TaskStatus.RUNNING}:
                restarted_failures += 1
                record.runtime_snapshot.error = TaskError(
                    code="SERVER_RESTARTED",
                    message="Server restarted before this task completed.",
                    details={},
                    retryable=True,
                )
                record.runtime_snapshot.status = TaskStatus.FAILED
                record.runtime_snapshot.stage = TaskStage.FAILED
                record.runtime_snapshot.message = (
                    "Server restarted before this task completed."
                )
                record.runtime_snapshot.finished_at = now
                record.runtime_snapshot.updated_at = now
                record.runtime_snapshot.duration_ms = duration_ms(
                    record.runtime_snapshot.started_at
                    or record.runtime_snapshot.created_at,
                    record.runtime_snapshot.finished_at,
                )
                self._append_terminal_failure_events_locked(record)
            self._tasks[record.task_id] = record
            self._task_order.append(record.task_id)
        self._flush_locked(force=True)
        logger.info(
            "生成任务持久化文件加载完成：path=%s loaded=%s restarted_failures=%s",
            path_log_label(self.persistence_path),
            len(self._tasks),
            restarted_failures,
        )

    def _flush_locked(
        self, *, force: bool = False, raise_on_error: bool = False
    ) -> None:
        now = time.monotonic()
        if not force and self._dirty_events < 10 and now - self._last_flush_at < 1.0:
            return
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "tasks": [
                self._tasks[task_id].model_dump(mode="json")
                for task_id in self._task_order
                if task_id in self._tasks
            ],
        }
        try:
            self._write_json(self.persistence_path, payload)
        except Exception as exc:
            logger.exception(
                "生成任务持久化失败：path=%s tasks=%s raise_on_error=%s",
                path_log_label(self.persistence_path),
                len(self._tasks),
                raise_on_error,
            )
            # Persistence failures should be visible in task logs without crashing
            # active generation.
            for record in self._tasks.values():
                if record.runtime_snapshot.status in {
                    TaskStatus.QUEUED,
                    TaskStatus.RUNNING,
                }:
                    record.runtime_snapshot.logs.append(
                        redact_text(f"TASK_PERSISTENCE_FAILED: {exc}")
                    )
                    record.runtime_snapshot.logs = record.runtime_snapshot.logs[-100:]
            if raise_on_error:
                raise TaskServiceError(
                    "TASK_PERSISTENCE_FAILED",
                    f"Failed to persist generation task history: {exc}",
                    http_status=500,
                    retryable=True,
                ) from exc
            return
        self._dirty_events = 0
        self._last_flush_at = now
        logger.debug(
            "生成任务持久化成功：path=%s tasks=%s force=%s",
            path_log_label(self.persistence_path),
            len(self._tasks),
            force,
        )

    def _trim_history_locked(self) -> None:
        while len(self._task_order) > self.history_limit:
            task_id = self._task_order.popleft()
            record = self._tasks.get(task_id)
            if (
                record
                and record.runtime_snapshot.status not in self._terminal_statuses()
            ):
                self._task_order.appendleft(task_id)
                break
            self._tasks.pop(task_id, None)

    def _new_task_id(self) -> str:
        return f"task-{uuid.uuid4()}"


_agent_service_singleton = AgentService()
generation_task_service = GenerationTaskService(_agent_service_singleton)
