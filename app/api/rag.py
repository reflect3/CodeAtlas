import logging
import time

from fastapi import APIRouter, Body, Depends
from fastapi.responses import JSONResponse, StreamingResponse

from app.models.common import BaseResponse
from app.models.rag import RAGQueryRequest, RAGStreamStepData
from app.services.rag_service import RAGBusinessError, RAGService


router = APIRouter()
rag_service = RAGService()
logger = logging.getLogger(__name__)


def _request_log_context(request: RAGQueryRequest) -> dict:
    return {
        "platform": str(request.platform or ""),
        "owner": request.owner,
        "repo": request.repo,
        "doc_mode": str(request.doc_mode),
        "rag_mode": str(request.mode),
        "question_len": len(request.question or ""),
        "history_count": len(request.history or []),
    }


def get_rag_service() -> RAGService:
    return rag_service


def _rag_error_payload(exc: RAGBusinessError) -> BaseResponse:
    return BaseResponse(
        message=exc.error.message,
        code=exc.http_status,
        data={"error": exc.error.model_dump(mode="json")},
    )


def _stream_error_item(exc: RAGBusinessError) -> RAGStreamStepData:
    return RAGStreamStepData(
        answer=exc.error.message,
        delta=None,
        node="Error",
        sources=[],
        references=[],
        error=exc.error,
    )


@router.post("/ask")
async def ask_repository_question(
    request: RAGQueryRequest = Body(...),
    rag_service: RAGService = Depends(get_rag_service),
) -> BaseResponse:
    # Ask a question about a specific repository using RAG
    started_at = time.monotonic()
    context = _request_log_context(request)
    logger.info("RAG 请求开始：%s", context)
    try:
        result = rag_service.ask(request)
    except RAGBusinessError as exc:
        logger.warning(
            "RAG 业务失败：context=%s error_code=%s http_status=%s retryable=%s duration_ms=%s",
            context,
            exc.error.code,
            exc.http_status,
            exc.error.retryable,
            int((time.monotonic() - started_at) * 1000),
        )
        return JSONResponse(
            status_code=exc.http_status,
            content=_rag_error_payload(exc).model_dump(mode="json"),
        )
    except Exception as exc:
        logger.exception(
            "RAG 请求异常：context=%s duration_ms=%s",
            context,
            int((time.monotonic() - started_at) * 1000),
        )
        business_error = RAGBusinessError(
            "RAG_FAILED",
            f"RAG request failed: {type(exc).__name__}: {exc}",
            http_status=500,
            suggestion="Retry the request. If it keeps failing, inspect backend logs.",
            retryable=True,
        )
        return JSONResponse(
            status_code=500,
            content=_rag_error_payload(business_error).model_dump(mode="json"),
        )
    logger.info(
        "RAG 请求成功：context=%s answer_len=%s sources=%s references=%s duration_ms=%s",
        context,
        len(result.answer or ""),
        len(result.sources or []),
        len(result.references or []),
        int((time.monotonic() - started_at) * 1000),
    )
    return BaseResponse(
        message="RAG query executed successfully.",
        code=200,
        data=result,
    )


@router.post("/ask-stream")
async def ask_repository_question_stream(
    request: RAGQueryRequest = Body(...),
    rag_service: RAGService = Depends(get_rag_service),
):
    # Ask a question about a specific repository using RAG with SSE streaming
    context = _request_log_context(request)
    logger.info("RAG 流式请求建立：%s", context)

    def event_generator():
        started_at = time.monotonic()
        emitted = 0
        try:
            for item in rag_service.stream(request):
                emitted += 1
                yield f"data: {BaseResponse(message='RAG update', code=200, data=item).model_dump_json()}\n\n"
            logger.info(
                "RAG 流式请求完成：context=%s emitted=%s duration_ms=%s",
                context,
                emitted,
                int((time.monotonic() - started_at) * 1000),
            )
        except RAGBusinessError as exc:
            logger.warning(
                "RAG 流式业务失败：context=%s error_code=%s http_status=%s retryable=%s emitted=%s duration_ms=%s",
                context,
                exc.error.code,
                exc.http_status,
                exc.error.retryable,
                emitted,
                int((time.monotonic() - started_at) * 1000),
            )
            error_item = _stream_error_item(exc)
            yield f"data: {BaseResponse(message=exc.error.message, code=exc.http_status, data=error_item).model_dump_json()}\n\n"
        except Exception as exc:
            logger.exception(
                "RAG 流式请求异常：context=%s emitted=%s duration_ms=%s",
                context,
                emitted,
                int((time.monotonic() - started_at) * 1000),
            )
            business_error = RAGBusinessError(
                "RAG_FAILED",
                f"RAG request failed: {type(exc).__name__}: {exc}",
                http_status=500,
                suggestion="Retry the request. If it keeps failing, inspect backend logs.",
                retryable=True,
            )
            error_item = RAGStreamStepData(
                answer=business_error.error.message,
                delta=None,
                node="Error",
                sources=[],
                references=[],
                error=business_error.error,
            )
            yield f"data: {BaseResponse(message='RAG error', code=500, data=error_item).model_dump_json()}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
