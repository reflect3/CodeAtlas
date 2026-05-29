import traceback

from fastapi import APIRouter, Body, Depends
from fastapi.responses import JSONResponse, StreamingResponse

from app.models.common import BaseResponse
from app.models.rag import RAGQueryRequest, RAGStreamStepData
from app.services.rag_service import RAGBusinessError, RAGService


router = APIRouter()
rag_service = RAGService()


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
    try:
        result = rag_service.ask(request)
    except RAGBusinessError as exc:
        return JSONResponse(
            status_code=exc.http_status,
            content=_rag_error_payload(exc).model_dump(mode="json"),
        )
    except Exception as exc:
        traceback.print_exc()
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

    def event_generator():
        try:
            for item in rag_service.stream(request):
                yield f"data: {BaseResponse(message='RAG update', code=200, data=item).model_dump_json()}\n\n"
        except RAGBusinessError as exc:
            error_item = _stream_error_item(exc)
            yield f"data: {BaseResponse(message=exc.error.message, code=exc.http_status, data=error_item).model_dump_json()}\n\n"
        except Exception as exc:
            traceback.print_exc()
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
