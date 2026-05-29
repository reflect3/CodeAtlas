import os
import re
import shutil
import time

import pytest
from langchain_core.documents import Document

from agents.rag_agent import RAGAgent, RAGAgentError
from app.models.rag import RAGAnswerData, RAGQueryRequest, RAGSource, RAGStreamStepData
from app.services.agent_service import AgentService
from app.services.rag_service import RAGBusinessError, RAGService


class FakeRAGAgent:
    instances = []

    def __init__(self, mode="fast", wikis_dir=".wikis"):
        self.mode = mode
        self.wikis_dir = wikis_dir
        self.initialized = []
        self.asked = []
        self.streamed = []
        self.source_files = []
        FakeRAGAgent.instances.append(self)

    def init_repo(
        self,
        repo_dir,
        wiki_path=None,
        wiki_url="",
        doc_mode="sub",
        wiki_fingerprint="",
        source_files=None,
    ):
        self.source_files = list(source_files or [])
        self.initialized.append(
            {
                "repo_dir": repo_dir,
                "wiki_path": wiki_path,
                "wiki_url": wiki_url,
                "doc_mode": doc_mode,
                "wiki_fingerprint": wiki_fingerprint,
                "source_files": self.source_files,
            }
        )

    def _references(self):
        return [
            RAGSource(
                id=f"S{index + 1}",
                title=item.get("title") or item["path"],
                path=item["path"],
                url=item.get("url") or "",
                doc_mode=item.get("doc_mode") or "sub",
            )
            for index, item in enumerate(self.source_files)
        ]

    def ask(
        self,
        question,
        repo_name,
        repo_dir,
        source_repo_path=None,
        history_messages=None,
        thread_id=None,
    ):
        self.asked.append(
            {
                "question": question,
                "repo_name": repo_name,
                "repo_dir": repo_dir,
                "source_repo_path": source_repo_path,
                "history_messages": list(history_messages or []),
                "thread_id": thread_id,
            }
        )
        references = self._references()
        answer = f"{self.mode}:{question}"
        if self.mode == "cite" and references:
            answer = f"{answer} [{references[0].id}]"
        return RAGAnswerData(
            answer=answer,
            thinking=f"thinking:{question}",
            sources=[ref.path for ref in references],
            references=references,
        )

    def stream(
        self,
        question,
        repo_name,
        repo_dir,
        source_repo_path=None,
        history_messages=None,
        thread_id=None,
    ):
        self.streamed.append(
            {
                "question": question,
                "repo_name": repo_name,
                "repo_dir": repo_dir,
                "source_repo_path": source_repo_path,
                "history_messages": list(history_messages or []),
                "thread_id": thread_id,
            }
        )
        references = self._references()
        yield RAGStreamStepData(
            answer=f"{self.mode}:{question}",
            thinking=f"thinking:{question}",
            thinking_delta=f"thinking:{question}",
            delta=None,
            node="Generate",
            sources=[ref.path for ref in references],
            references=references,
        )


def configure_local_roots(service: AgentService, tmp_path):
    service.wiki_root = str(tmp_path / ".wikis")
    service.repo_root = str(tmp_path / ".repos")
    service.chroma_root = str(tmp_path / ".chroma_dbs")
    service.cache_root = str(tmp_path / ".cache")
    (tmp_path / ".wikis" / "sub").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".wikis" / "moe").mkdir(parents=True, exist_ok=True)


def make_service(tmp_path):
    FakeRAGAgent.instances = []
    agent_service = AgentService()
    configure_local_roots(agent_service, tmp_path)
    return RAGService(agent_factory=FakeRAGAgent, agent_service=agent_service)


def write_wiki_file(
    tmp_path, doc_mode, rel_path, content, repo_dir="github_owner_repo"
):
    path = tmp_path / ".wikis" / doc_mode / repo_dir / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def rag_request(**overrides):
    data = {
        "owner": "owner",
        "repo": "repo",
        "platform": "github",
        "doc_mode": "sub",
        "mode": "fast",
        "question": "question",
    }
    data.update(overrides)
    return RAGQueryRequest(**data)


def test_doc_mode_sub_and_moe_index_only_selected_wiki(tmp_path):
    service = make_service(tmp_path)
    write_wiki_file(tmp_path, "sub", "sub.md", "# Sub\nsub docs\n")
    write_wiki_file(tmp_path, "moe", "moe.md", "# Moe\nmoe docs\n")

    sub_answer = service.ask(rag_request(doc_mode="sub", question="sub?"))
    moe_answer = service.ask(rag_request(doc_mode="moe", question="moe?"))

    assert sub_answer.references[0].path == "sub.md"
    assert sub_answer.references[0].doc_mode == "sub"
    assert moe_answer.references[0].path == "moe.md"
    assert moe_answer.references[0].doc_mode == "moe"
    assert "sub" in FakeRAGAgent.instances[0].initialized[0]["wiki_path"]
    assert "moe" in FakeRAGAgent.instances[1].initialized[0]["wiki_path"]


def test_staging_and_backup_are_not_indexed_or_returned(tmp_path):
    service = make_service(tmp_path)
    write_wiki_file(tmp_path, "sub", "README.md", "# Published\ncontent\n")
    write_wiki_file(tmp_path, "sub", ".staging/draft.md", "# Draft\nsecret\n")
    write_wiki_file(tmp_path, "sub", ".backup/old.md", "# Old\nsecret\n")

    answer = service.ask(rag_request())

    assert [ref.path for ref in answer.references] == ["README.md"]
    source_files = FakeRAGAgent.instances[0].initialized[0]["source_files"]
    assert [item["path"] for item in source_files] == ["README.md"]


def test_same_fingerprint_reuses_cache_and_changed_wiki_rebuilds(tmp_path):
    service = make_service(tmp_path)
    wiki_file = write_wiki_file(tmp_path, "sub", "README.md", "# Doc\nfirst\n")

    first = service.ask(rag_request(question="first"))
    second = service.ask(rag_request(question="second"))

    assert first.references[0].path == "README.md"
    assert second.references[0].path == "README.md"
    assert len(FakeRAGAgent.instances) == 1
    assert len(service._agents) == 1

    time.sleep(0.01)
    wiki_file.write_text("# Doc\nfirst plus more bytes\n", encoding="utf-8")
    os.utime(wiki_file, None)

    service.ask(rag_request(question="third"))

    assert len(FakeRAGAgent.instances) == 2
    assert len(service._agents) == 1


def test_wiki_delete_evicts_cache_and_returns_not_found(tmp_path):
    service = make_service(tmp_path)
    write_wiki_file(tmp_path, "sub", "README.md", "# Doc\ncontent\n")

    service.ask(rag_request())
    assert len(service._agents) == 1

    shutil.rmtree(tmp_path / ".wikis" / "sub" / "github_owner_repo")

    with pytest.raises(RAGBusinessError) as exc_info:
        service.ask(rag_request(question="after delete"))

    assert exc_info.value.error.code == "WIKI_NOT_FOUND"
    assert exc_info.value.http_status == 404
    assert service._agents == {}


def test_empty_wiki_returns_wiki_empty(tmp_path):
    service = make_service(tmp_path)
    write_wiki_file(tmp_path, "sub", "README.md", "   \n")

    with pytest.raises(RAGBusinessError) as exc_info:
        service.ask(rag_request())

    assert exc_info.value.error.code == "WIKI_EMPTY"
    assert exc_info.value.http_status == 422


def test_invalid_repository_parameters_return_validation_error(tmp_path):
    service = make_service(tmp_path)

    with pytest.raises(RAGBusinessError) as exc_info:
        service.ask(rag_request(owner="../bad"))

    assert exc_info.value.error.code == "VALIDATION_ERROR"
    assert exc_info.value.http_status == 422


def test_request_thread_ids_are_independent_and_history_is_request_scoped(tmp_path):
    service = make_service(tmp_path)
    write_wiki_file(tmp_path, "sub", "README.md", "# Doc\ncontent\n")
    history = [{"role": "user", "content": f"message-{i}" * 500} for i in range(25)]

    service.ask(rag_request(question="with history", history=history))
    service.ask(rag_request(question="without history", history=[]))

    agent = FakeRAGAgent.instances[0]
    first_call, second_call = agent.asked
    assert len(first_call["history_messages"]) == 20
    assert all(len(item.content) <= 4000 for item in first_call["history_messages"])
    assert second_call["history_messages"] == []
    assert first_call["thread_id"] != second_call["thread_id"]
    assert first_call["thread_id"].startswith("rag-github-sub-github_owner_repo-")
    assert second_call["thread_id"].startswith("rag-github-sub-github_owner_repo-")
    assert "/" not in first_call["thread_id"]
    assert ":" not in first_call["thread_id"]
    assert re.fullmatch(r"[A-Za-z0-9_.-]+", first_call["thread_id"])


def test_service_passes_current_clone_path_to_agent(tmp_path):
    service = make_service(tmp_path)
    write_wiki_file(tmp_path, "sub", "README.md", "# Doc\ncontent\n")
    clone_dir = tmp_path / ".repos" / "github_owner_repo"
    clone_dir.mkdir(parents=True)

    service.ask(rag_request(question="Where is RAGService implemented?"))

    assert FakeRAGAgent.instances[0].asked[0]["source_repo_path"] == str(clone_dir)


def test_service_uses_legacy_github_clone_path_when_current_clone_missing(tmp_path):
    service = make_service(tmp_path)
    write_wiki_file(tmp_path, "sub", "README.md", "# Doc\ncontent\n")
    legacy_clone_dir = tmp_path / ".repos" / "owner_repo"
    legacy_clone_dir.mkdir(parents=True)

    service.ask(rag_request(question="Where is the implementation?"))

    assert FakeRAGAgent.instances[0].asked[0]["source_repo_path"] == str(
        legacy_clone_dir
    )


def test_service_passes_none_when_clone_is_missing(tmp_path):
    service = make_service(tmp_path)
    write_wiki_file(tmp_path, "sub", "README.md", "# Doc\ncontent\n")

    service.ask(rag_request(question="Where is the implementation?"))

    assert FakeRAGAgent.instances[0].asked[0]["source_repo_path"] is None


def test_cite_mode_returns_inline_marker_and_references(tmp_path):
    service = make_service(tmp_path)
    write_wiki_file(tmp_path, "sub", "README.md", "# Doc\ncontent\n")

    answer = service.ask(rag_request(mode="cite", question="cite?"))

    assert "[S1]" in answer.answer
    assert answer.references


def test_service_stream_preserves_thinking_fields(tmp_path):
    service = make_service(tmp_path)
    write_wiki_file(tmp_path, "sub", "README.md", "# Doc\ncontent\n")

    events = list(service.stream(rag_request(question="stream?")))

    assert events[0].answer == "fast:stream?"
    assert events[0].thinking == "thinking:stream?"
    assert events[0].thinking_delta == "thinking:stream?"


def test_current_repo_without_vectorstore_does_not_fallback_to_other_repo():
    agent = RAGAgent(mode="fast")
    agent.vectorstores = {"other_repo": object()}

    with pytest.raises(RAGAgentError) as exc_info:
        agent._retrieve_node(
            {
                "question": "question",
                "repo_dir": "missing_repo",
                "retrieval_count": 0,
                "accumulated_docs": [],
                "messages": [],
            }
        )

    assert exc_info.value.code == "INDEX_UNAVAILABLE"


def test_fast_rrf_fusion_skips_cross_encoder(monkeypatch):
    agent = RAGAgent(mode="fast")
    low = Document(page_content="low", metadata={"source": "low.md"})
    high = Document(page_content="high", metadata={"source": "high.md"})

    monkeypatch.setattr(
        agent,
        "_get_cross_encoder",
        lambda: pytest.fail("fast mode must not load CrossEncoder"),
    )

    fused = agent._rrf_fusion([(low, 0.1, 0), (high, 0.9, 0)])
    selected = agent._select_final_documents(
        "question", [(low, 0.1, 0), (high, 0.9, 0)]
    )

    assert agent.use_cross_encoder is False
    assert fused == [(high, 0.9), (low, 0.1)]
    assert selected == [high, low]


def test_smart_rerank_uses_cross_encoder_when_enabled(monkeypatch):
    class FakeCrossEncoder:
        def __init__(self):
            self.pairs = []

        def predict(self, pairs):
            self.pairs = pairs
            return [0.1, 0.9]

    agent = RAGAgent(mode="smart")
    fake_cross_encoder = FakeCrossEncoder()
    high = Document(page_content="high", metadata={"source": "high.md"})
    low = Document(page_content="low", metadata={"source": "low.md"})

    monkeypatch.setattr(agent, "_get_cross_encoder", lambda: fake_cross_encoder)

    selected = agent._select_final_documents(
        "question", [(high, 0.9, 0), (low, 0.1, 0)]
    )

    assert agent.use_cross_encoder is True
    assert fake_cross_encoder.pairs == [("question", "high"), ("question", "low")]
    assert selected == [low, high]


def test_init_repo_discovers_nested_wiki_without_explicit_path(tmp_path, monkeypatch):
    class FakeChroma:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.docs = []

        def get(self):
            return {"ids": []}

        def add_documents(self, docs):
            self.docs.extend(docs)

    wiki_dir = tmp_path / ".wikis" / "moe" / "github_owner_repo"
    wiki_dir.mkdir(parents=True)
    (wiki_dir / "README.md").write_text("# Moe Doc\ncontent\n", encoding="utf-8")

    monkeypatch.setattr("agents.rag_agent.create_embeddings", lambda _model: object())
    monkeypatch.setattr("agents.rag_agent.Chroma", FakeChroma)

    agent = RAGAgent(wikis_dir=str(tmp_path / ".wikis"), mode="fast")
    agent.init_repo("owner_repo")

    vectorstore = agent.vectorstores["owner_repo"]
    assert len(vectorstore.docs) == 1
    assert vectorstore.docs[0].metadata["source_path"] == "README.md"
    assert vectorstore.docs[0].metadata["doc_mode"] == "moe"
    assert agent.repo_wiki_meta["owner_repo"]["wiki_path"] == str(wiki_dir)
