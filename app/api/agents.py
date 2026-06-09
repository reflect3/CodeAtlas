import asyncio
import json
import logging
import mimetypes
import os
import time
from typing import Any, Dict, Optional

from fastapi import APIRouter, Body, Depends, Header, Path, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from app.models.agents import (
    AgentMode,
    GenerateRequestWrapper,
    WikiFilesResponse,
)
from app.models.common import BaseResponse
from app.models.generation_tasks import (
    RetryGenerationTaskRequest,
    TaskSource,
    TaskStatus,
)
from app.services.agent_service import AgentService
from app.services.generation_task_service import (
    GenerationTaskService,
    TaskServiceError,
    generation_task_service,
)

router = APIRouter()
logger = logging.getLogger(__name__)


def _wrapper_log_context(wrapper: GenerateRequestWrapper) -> Dict[str, Any]:
    request = wrapper.request
    return {
        "mode": (
            wrapper.mode.value if hasattr(wrapper.mode, "value") else str(wrapper.mode)
        ),
        "platform": str(request.platform or ""),
        "owner": request.owner,
        "repo": request.repo,
        "quality_mode": str(request.mode),
        "branch_mode": (
            request.branch_mode.value
            if hasattr(request.branch_mode, "value")
            else str(request.branch_mode)
        ),
        "update_strategy": str(getattr(request, "update_strategy", "auto")),
        "need_update": bool(request.need_update),
        "max_workers": int(request.max_workers),
    }


def _error_detail_keys(details: Any) -> list[str]:
    if not isinstance(details, dict):
        return []
    return sorted(str(key) for key in details.keys())


def _total_files_for_log(data: Any) -> Any:
    if isinstance(data, dict):
        return data.get("total_files")
    return getattr(data, "total_files", None)


def get_generation_task_service() -> GenerationTaskService:
    return generation_task_service


def get_agent_service(
    task_service: GenerationTaskService = Depends(get_generation_task_service),
) -> AgentService:
    return task_service.agent_service


def task_error_response(exc: TaskServiceError) -> JSONResponse:
    logger.warning(
        "生成任务 API 返回业务错误：code=%s http_status=%s retryable=%s detail_keys=%s",
        exc.error.code,
        exc.http_status,
        exc.error.retryable,
        _error_detail_keys(exc.error.details),
    )
    payload = BaseResponse(
        message=exc.error.message,
        code=exc.http_status,
        data={"error": exc.error.model_dump()},
    ).model_dump(mode="json")
    return JSONResponse(
        status_code=exc.http_status,
        content=payload,
        headers=exc.headers,
    )


def sse_payload(
    event: str, data: Dict[str, Any], event_id: Optional[int] = None
) -> str:
    payload = ""
    if event_id is not None:
        payload += f"id: {event_id}\n"
    payload += f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
    return payload


def legacy_stream_response(message: str, code: int, data: Dict[str, Any]) -> str:
    return (
        "data: "
        + BaseResponse(message=message, code=code, data=data).model_dump_json()
        + "\n\n"
    )


def legacy_done_payload(event_data: Dict[str, Any], task_id: str) -> Dict[str, Any]:
    wiki_info = event_data.get("wiki_info")
    if isinstance(wiki_info, dict):
        payload = dict(wiki_info)
    else:
        payload = {}
    payload["generation_complete"] = True
    payload["task_id"] = task_id
    return payload


def has_required_delete_failure(
    agent_service: AgentService, failed_paths: list[str]
) -> bool:
    required_roots = [
        os.path.abspath(agent_service.wiki_root),
        os.path.abspath(agent_service.repo_root),
    ]
    for path in failed_paths:
        path_abs = os.path.abspath(path)
        for root in required_roots:
            try:
                if os.path.commonpath([root, path_abs]) == root:
                    return True
            except ValueError:
                continue
    return False


@router.post("/tasks")
async def create_generation_task(
    wrapper: GenerateRequestWrapper = Body(...),
    task_service: GenerationTaskService = Depends(get_generation_task_service),
):
    context = _wrapper_log_context(wrapper)
    logger.info("创建生成任务 API 请求：%s", context)
    try:
        data = task_service.create_task(wrapper, source=TaskSource.TASK_API)
    except TaskServiceError as exc:
        return task_error_response(exc)
    logger.info(
        "创建生成任务 API 成功：context=%s task_id=%s cache_hit=%s existing_task_id=%s",
        context,
        data.task_id,
        data.cache_hit,
        data.existing_task_id,
    )
    return BaseResponse(
        message="Generation task created.",
        code=200,
        data=data,
    )


@router.get("/tasks")
async def list_generation_tasks(
    limit: int = Query(50, ge=1, le=100),
    task_service: GenerationTaskService = Depends(get_generation_task_service),
) -> BaseResponse:
    return BaseResponse(
        message="Generation tasks retrieved.",
        code=200,
        data=task_service.list_tasks(limit=limit),
    )


@router.get("/tasks/{task_id}")
async def get_generation_task(
    task_id: str = Path(...),
    task_service: GenerationTaskService = Depends(get_generation_task_service),
):
    try:
        data = task_service.get_task(task_id)
    except TaskServiceError as exc:
        return task_error_response(exc)
    return BaseResponse(message="Generation task retrieved.", code=200, data=data)


@router.delete("/tasks/{task_id}")
async def delete_generation_task_history(
    task_id: str = Path(...),
    task_service: GenerationTaskService = Depends(get_generation_task_service),
):
    try:
        data = task_service.delete_task_history(task_id)
    except TaskServiceError as exc:
        return task_error_response(exc)
    return BaseResponse(message="Generation task history deleted.", code=200, data=data)


@router.get("/tasks/{task_id}/events")
async def stream_generation_task_events(
    task_id: str = Path(...),
    after_seq: Optional[int] = Query(None, ge=0),
    last_event_id: Optional[str] = Header(None, alias="Last-Event-ID"),
    task_service: GenerationTaskService = Depends(get_generation_task_service),
):
    try:
        task_service.get_task(task_id)
    except TaskServiceError as exc:
        return task_error_response(exc)
    logger.info(
        "生成任务 SSE 连接建立：task_id=%s after_seq=%s last_event_id=%s",
        task_id,
        after_seq,
        last_event_id,
    )

    def resolved_after_seq() -> int:
        if after_seq is not None:
            return after_seq
        if last_event_id:
            try:
                return max(0, int(last_event_id))
            except ValueError:
                return 0
        return 0

    async def event_generator():
        last_seq = resolved_after_seq()
        last_ping = time.monotonic()
        emitted = 0
        started_at = time.monotonic()
        while True:
            try:
                (
                    snapshot,
                    events,
                    replay_gap,
                    min_retained_seq,
                    latest_seq,
                ) = task_service.get_events_since(task_id, last_seq)
            except TaskServiceError as exc:
                logger.warning(
                    "生成任务 SSE 获取事件失败：task_id=%s last_seq=%s error_code=%s emitted=%s",
                    task_id,
                    last_seq,
                    exc.error.code,
                    emitted,
                )
                yield sse_payload(
                    "task_error",
                    {"error": exc.error.model_dump(mode="json")},
                )
                return

            if replay_gap:
                logger.warning(
                    "生成任务 SSE 发现 replay gap：task_id=%s last_seq=%s min_retained_seq=%s latest_seq=%s",
                    task_id,
                    last_seq,
                    min_retained_seq,
                    latest_seq,
                )
                yield sse_payload(
                    "task_snapshot",
                    {
                        "runtime_snapshot": snapshot.model_dump(mode="json"),
                        "replay_gap": True,
                        "min_retained_seq": min_retained_seq,
                        "latest_seq": latest_seq,
                    },
                )

            for event in events:
                last_seq = max(last_seq, event.seq)
                emitted += 1
                yield sse_payload(
                    event.event,
                    event.model_dump(mode="json"),
                    event_id=event.seq,
                )

            if snapshot.status in {
                TaskStatus.SUCCEEDED,
                TaskStatus.FAILED,
                TaskStatus.CANCELED,
            }:
                if not events or events[-1].event != "task_done":
                    yield sse_payload(
                        "task_done",
                        {
                            "seq": snapshot.seq,
                            "event": "task_done",
                            "at": snapshot.updated_at,
                            "data": {"status": snapshot.status.value},
                        },
                        event_id=snapshot.seq,
                    )
                logger.info(
                    "生成任务 SSE 连接结束：task_id=%s status=%s emitted=%s last_seq=%s duration_ms=%s",
                    task_id,
                    snapshot.status.value,
                    emitted,
                    last_seq,
                    int((time.monotonic() - started_at) * 1000),
                )
                return

            if time.monotonic() - last_ping >= 15:
                last_ping = time.monotonic()
                yield sse_payload("ping", {"ts": time.time()})

            await asyncio.sleep(0.5)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/tasks/{task_id}/cancel")
async def cancel_generation_task(
    task_id: str = Path(...),
    task_service: GenerationTaskService = Depends(get_generation_task_service),
):
    logger.info("取消生成任务 API 请求：task_id=%s", task_id)
    try:
        data, status_code = task_service.cancel_task(task_id)
    except TaskServiceError as exc:
        return task_error_response(exc)
    logger.info(
        "取消生成任务 API 完成：task_id=%s status_code=%s task_status=%s",
        task_id,
        status_code,
        data.runtime_snapshot.status.value,
    )
    return JSONResponse(
        status_code=status_code,
        content=BaseResponse(
            message="Generation task cancellation processed.",
            code=status_code,
            data=data,
        ).model_dump(mode="json"),
    )


@router.post("/tasks/{task_id}/retry")
async def retry_generation_task(
    task_id: str = Path(...),
    body: Optional[RetryGenerationTaskRequest] = Body(None),
    task_service: GenerationTaskService = Depends(get_generation_task_service),
):
    logger.info("重试生成任务 API 请求：task_id=%s", task_id)
    try:
        data = task_service.retry_task(task_id, body)
    except TaskServiceError as exc:
        return task_error_response(exc)
    logger.info(
        "重试生成任务 API 成功：old_task_id=%s new_task_id=%s cache_hit=%s",
        task_id,
        data.task_id,
        data.cache_hit,
    )
    return BaseResponse(message="Generation task retried.", code=200, data=data)


@router.get("/tasks/{task_id}/partial-wiki")
async def get_partial_wiki(
    task_id: str = Path(...),
    task_service: GenerationTaskService = Depends(get_generation_task_service),
):
    try:
        data = task_service.get_partial_wiki(task_id)
    except TaskServiceError as exc:
        return task_error_response(exc)
    return BaseResponse(message="Partial wiki retrieved.", code=200, data=data)


@router.get("/tasks/{task_id}/partial-wiki/files/{path:path}")
async def get_partial_wiki_file(
    task_id: str = Path(...),
    path: str = Path(...),
    task_service: GenerationTaskService = Depends(get_generation_task_service),
):
    try:
        file_path = task_service.resolve_partial_file(task_id, path)
    except TaskServiceError as exc:
        return task_error_response(exc)
    media_type = mimetypes.guess_type(file_path)[0] or "application/octet-stream"
    return FileResponse(file_path, media_type=media_type)


# curl -X POST http://localhost:8000/api/v1/agents/generate
# -H "Content-Type: application/json" -d '{"mode": "sub", "request": {"owner": "octocat", "repo": "Hello-World"}}'
@router.post("/generate")
async def generate_agent_documentation(
    wrapper: GenerateRequestWrapper = Body(...),
    task_service: GenerationTaskService = Depends(get_generation_task_service),
):
    context = _wrapper_log_context(wrapper)
    started_at = time.monotonic()
    logger.info("同步生成 API 请求：%s", context)
    try:
        data = await run_in_threadpool(task_service.run_legacy_generate, wrapper)
    except TaskServiceError as exc:
        return task_error_response(exc)
    logger.info(
        "同步生成 API 成功：context=%s total_files=%s duration_ms=%s",
        context,
        _total_files_for_log(data),
        int((time.monotonic() - started_at) * 1000),
    )
    return BaseResponse(
        message="Agent documentation generated successfully.",
        code=200,
        data=data,
    )


# curl -N http://localhost:8000/api/v1/agents/generate-stream
# -X POST -H "Content-Type: application/json" -d '{"mode": "sub", "request": {"owner": "octocat", "repo": "Hello-World"}}'
@router.post("/generate-stream")
async def generate_agent_documentation_stream(
    wrapper: GenerateRequestWrapper = Body(...),
    task_service: GenerationTaskService = Depends(get_generation_task_service),
):
    context = _wrapper_log_context(wrapper)
    logger.info("兼容流式生成 API 请求：%s", context)
    try:
        created = task_service.create_task(
            wrapper, source=TaskSource.LEGACY_GENERATE_STREAM
        )
    except TaskServiceError as exc:
        return task_error_response(exc)

    task_id = created.task_id
    logger.info(
        "兼容流式生成任务已创建：context=%s task_id=%s cache_hit=%s existing_task_id=%s",
        context,
        task_id,
        created.cache_hit,
        created.existing_task_id,
    )
    if created.cache_hit:
        data = legacy_done_payload(
            {
                "wiki_info": (
                    created.task.runtime_snapshot.wiki_info.model_dump()
                    if created.task.runtime_snapshot.wiki_info
                    else None
                )
            },
            task_id,
        )
        return BaseResponse(
            message="Existing documentation found.",
            code=200,
            data=data,
        )

    async def event_generator():
        last_seq = 0
        emitted = 0
        started_at = time.monotonic()
        while True:
            (
                snapshot,
                events,
                _replay_gap,
                _min_retained_seq,
                _latest_seq,
            ) = task_service.get_events_since(task_id, last_seq)
            for event in events:
                last_seq = max(last_seq, event.seq)
                data = dict(event.data)
                data["task_id"] = task_id
                emitted += 1

                if event.event == "task_done":
                    status = data.get("status")
                    logger.info(
                        "兼容流式生成任务结束：task_id=%s status=%s emitted=%s duration_ms=%s",
                        task_id,
                        status,
                        emitted,
                        int((time.monotonic() - started_at) * 1000),
                    )
                    if status == TaskStatus.SUCCEEDED.value:
                        yield legacy_stream_response(
                            "Documentation generation completed successfully",
                            200,
                            legacy_done_payload(data, task_id),
                        )
                    elif status == TaskStatus.CANCELED.value:
                        yield legacy_stream_response(
                            "Documentation generation canceled",
                            499,
                            {"task_id": task_id, "error": data.get("error")},
                        )
                    else:
                        yield legacy_stream_response(
                            "Documentation generation failed",
                            500,
                            {"task_id": task_id, "error": data.get("error")},
                        )
                    return

                yield legacy_stream_response(
                    str(data.get("message") or "Generation update"),
                    200,
                    data,
                )

            if snapshot.status in {
                TaskStatus.SUCCEEDED,
                TaskStatus.FAILED,
                TaskStatus.CANCELED,
            }:
                logger.info(
                    "兼容流式生成连接结束：task_id=%s status=%s emitted=%s duration_ms=%s",
                    task_id,
                    snapshot.status.value,
                    emitted,
                    int((time.monotonic() - started_at) * 1000),
                )
                return
            await asyncio.sleep(0.5)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# curl http://localhost:8000/api/v1/agents/list
@router.get("/list")
async def list_documentation(
    agent_service: AgentService = Depends(get_agent_service),
) -> BaseResponse:
    # List all generated wikis
    return BaseResponse(
        message="List of generated wikis retrieved successfully.",
        code=200,
        data=agent_service.list_wikis(),
    )


@router.delete("/wikis/{owner}/{repo}")
async def delete_repository_documentation(
    owner: str,
    repo: str,
    mode: str = Query(AgentMode.SUB.value),
    platform: str = Query(AgentService.DEFAULT_PLATFORM),
    agent_service: AgentService = Depends(get_agent_service),
    task_service: GenerationTaskService = Depends(get_generation_task_service),
):
    """Delete all local artifacts for a repository."""
    try:
        task_service._sanitize_enum(mode, {"sub", "moe"}, "doc_mode")
        platform = task_service._sanitize_enum(
            platform, AgentService.SUPPORTED_PLATFORMS, "platform"
        )
        for doc_mode in ("sub", "moe"):
            existing_task_id = task_service.get_active_conflict(
                owner, repo, doc_mode, platform=platform
            )
            if existing_task_id:
                raise TaskServiceError(
                    "TASK_CONFLICT",
                    "A generation task for this repository is already active.",
                    http_status=409,
                    details={"existing_task_id": existing_task_id},
                    retryable=True,
                )
    except TaskServiceError as exc:
        return task_error_response(exc)

    try:
        deleted_task_ids = task_service.delete_repository_task_history(
            owner, repo, platform=platform
        )
    except TaskServiceError as exc:
        return task_error_response(exc)

    try:
        data = agent_service.delete_repository_files(owner, repo, platform=platform)
        data.deleted_task_ids = deleted_task_ids
    except ValueError as exc:
        return task_error_response(
            TaskServiceError(
                "VALIDATION_ERROR",
                str(exc),
                http_status=422,
                retryable=False,
            )
        )

    if has_required_delete_failure(agent_service, data.failed_paths):
        return JSONResponse(
            status_code=500,
            content=BaseResponse(
                message="Failed to delete required repository artifacts.",
                code=500,
                data=data,
            ).model_dump(mode="json"),
        )
    return BaseResponse(
        message=(
            "Repository documentation deleted, but some cached artifacts could not be removed."
            if data.failed_paths
            else (
                "Repository artifacts deleted successfully."
                if data.deleted_paths
                else "Repository artifacts were already absent."
            )
        ),
        code=200,
        data=data,
    )


# curl "http://localhost:8000/api/v1/agents/wikis/octocat/Hello-World?mode=moe"
@router.get("/wikis/{owner}/{repo}")
async def get_wiki_files(
    owner: str,
    repo: str,
    mode: str = Query(AgentMode.SUB.value),
    platform: str = Query(AgentService.DEFAULT_PLATFORM),
    agent_service: AgentService = Depends(get_agent_service),
    task_service: GenerationTaskService = Depends(get_generation_task_service),
) -> BaseResponse:
    """Get currently published wiki files for a repository."""
    try:
        mode = task_service._sanitize_enum(mode, {"sub", "moe"}, "doc_mode")
        platform = task_service._sanitize_enum(
            platform, AgentService.SUPPORTED_PLATFORMS, "platform"
        )
        wiki_info = agent_service.get_wiki_info(owner, repo, mode, platform=platform)
    except TaskServiceError as exc:
        return task_error_response(exc)
    except ValueError as exc:
        return task_error_response(
            TaskServiceError(
                "VALIDATION_ERROR",
                str(exc),
                http_status=422,
                retryable=False,
            )
        )

    if not wiki_info:
        return BaseResponse(
            code=200,
            message="No wiki files found yet",
            data=WikiFilesResponse(files=[], total_files=0),
        )

    return BaseResponse(
        code=200,
        message="Success",
        data=WikiFilesResponse(
            files=wiki_info.files, total_files=wiki_info.total_files
        ),
    )
