import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.rag import get_rag_service, router as rag_router
from app.models.rag import (
    RAGAnswerData,
    RAGCodeReference,
    RAGSource,
    RAGStreamStepData,
)
from app.services.rag_service import RAGBusinessError


class FakeRAGService:
    def __init__(self, error=None):
        self.error = error
        self.ask_requests = []
        self.stream_requests = []

    def ask(self, request):
        self.ask_requests.append(request)
        if self.error:
            raise self.error
        return RAGAnswerData(
            answer="answer [S1]",
            thinking="I checked the retrieved README first.",
            sources=["README.md"],
            references=[
                RAGSource(
                    id="S1",
                    title="Readme",
                    path="README.md",
                    url="/wikis/sub/github_owner_repo/README.md",
                    doc_mode="sub",
                )
            ],
            code_references=[
                RAGCodeReference(
                    id="C1",
                    path="app/main.py",
                    start_line=1,
                    end_line=2,
                    symbol="main",
                    kind="function",
                )
            ],
        )

    def stream(self, request):
        self.stream_requests.append(request)
        if self.error:
            raise self.error
        yield RAGStreamStepData(answer="", node="Retrieve", sources=[], references=[])
        yield RAGStreamStepData(
            answer="answer [S1]",
            thinking="I checked the retrieved README first.",
            thinking_delta="I checked the retrieved README first.",
            node="Generate",
            sources=["README.md"],
            references=[
                RAGSource(
                    id="S1",
                    title="Readme",
                    path="README.md",
                    url="/wikis/sub/github_owner_repo/README.md",
                    doc_mode="sub",
                )
            ],
            code_references=[
                RAGCodeReference(
                    id="C1",
                    path="app/main.py",
                    start_line=1,
                    end_line=2,
                    symbol="main",
                    kind="function",
                )
            ],
        )


def make_client(service) -> TestClient:
    app = FastAPI()
    app.include_router(rag_router, prefix="/rag")
    app.dependency_overrides[get_rag_service] = lambda: service
    return TestClient(app)


def request_body(**overrides):
    data = {
        "owner": "owner",
        "repo": "repo",
        "platform": "github",
        "mode": "cite",
        "doc_mode": "sub",
        "session_id": "session-1",
        "history": [{"role": "user", "content": "previous"}],
        "question": "question",
    }
    data.update(overrides)
    return data


def test_rag_ask_returns_references_and_request_fields():
    service = FakeRAGService()
    response = make_client(service).post("/rag/ask", json=request_body())

    assert response.status_code == 200
    payload = response.json()
    assert payload["code"] == 200
    assert payload["data"]["thinking"] == "I checked the retrieved README first."
    assert payload["data"]["references"][0]["path"] == "README.md"
    assert payload["data"]["code_references"][0]["path"] == "app/main.py"
    assert "secret snippet" not in json.dumps(payload["data"], ensure_ascii=False)
    request = service.ask_requests[0]
    assert request.mode == "cite"
    assert request.doc_mode == "sub"
    assert request.session_id == "session-1"
    assert request.history[0].content == "previous"


def test_rag_ask_business_error_returns_json_response():
    service = FakeRAGService(
        error=RAGBusinessError(
            "WIKI_NOT_FOUND",
            "No published wiki exists.",
            http_status=404,
            suggestion="Generate documentation first.",
            retryable=False,
        )
    )
    response = make_client(service).post("/rag/ask", json=request_body())

    assert response.status_code == 404
    payload = response.json()
    assert payload["code"] == 404
    assert payload["data"]["error"]["code"] == "WIKI_NOT_FOUND"
    assert payload["data"]["error"]["retryable"] is False


def test_rag_stream_business_error_returns_sse_error_event():
    service = FakeRAGService(
        error=RAGBusinessError(
            "WIKI_EMPTY",
            "Wiki is empty.",
            http_status=422,
            suggestion="Regenerate documentation.",
            retryable=False,
        )
    )
    response = make_client(service).post("/rag/ask-stream", json=request_body())

    assert response.status_code == 200
    text = response.text
    assert text.startswith("data: ")
    payload = json.loads(text.removeprefix("data: ").strip())
    assert payload["code"] == 422
    assert payload["data"]["node"] == "Error"
    assert payload["data"]["error"]["code"] == "WIKI_EMPTY"
    assert payload["data"]["references"] == []


def test_rag_stream_success_includes_references():
    service = FakeRAGService()
    response = make_client(service).post("/rag/ask-stream", json=request_body())

    assert response.status_code == 200
    events = [
        json.loads(chunk.removeprefix("data: ").strip())
        for chunk in response.text.strip().split("\n\n")
        if chunk.startswith("data: ")
    ]
    assert events[-1]["data"]["node"] == "Generate"
    assert events[-1]["data"]["thinking"] == "I checked the retrieved README first."
    assert (
        events[-1]["data"]["thinking_delta"] == "I checked the retrieved README first."
    )
    assert events[-1]["data"]["references"][0]["id"] == "S1"
    assert events[-1]["data"]["code_references"][0]["id"] == "C1"
    assert "secret snippet" not in json.dumps(events[-1]["data"], ensure_ascii=False)
