import logging
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AIMessageChunk

from agents.rag_bm25 import WikiBM25Index
from agents.rag_agent import RAGAgent, RAGAgentError, RetrievalCandidate
from app.models.rag import RAGAnswerData, RAGQueryRequest, RAGSource, RAGStreamStepData
from app.services.agent_service import AgentService
from app.services.rag_service import RAGBusinessError, RAGService


def dense_candidate(
    doc: Document, score: float, rank: int, round_num: int = 0
) -> RetrievalCandidate:
    return RetrievalCandidate(
        document=doc,
        raw_score=score,
        retriever="dense",
        round_num=round_num,
        rank=rank,
        identity=RAGAgent._get_doc_source(doc),
    )


class FakeRAGAgent:
    instances = []

    def __init__(self, mode="fast", wikis_dir=".wikis"):
        self.mode = mode
        self.wikis_dir = wikis_dir
        self.initialized = []
        self.asked = []
        self.streamed = []
        self.source_files = []
        self.candidate_prepared = []
        FakeRAGAgent.instances.append(self)

    def init_repo(
        self,
        repo_dir,
        wiki_path=None,
        wiki_url="",
        doc_mode="sub",
        wiki_fingerprint="",
        source_files=None,
        wiki_fingerprint_is_effective=False,
    ):
        self.source_files = list(source_files or [])
        self.initialized.append(
            {
                "repo_dir": repo_dir,
                "wiki_path": wiki_path,
                "wiki_url": wiki_url,
                "doc_mode": doc_mode,
                "wiki_fingerprint": wiki_fingerprint,
                "wiki_fingerprint_is_effective": wiki_fingerprint_is_effective,
                "source_files": self.source_files,
            }
        )

    def prepare_source_candidate_terms_with_key(self, repo_dir, source_repo_path):
        cache_key = (
            repo_dir,
            os.path.abspath(source_repo_path) if source_repo_path else "",
            "test-snapshot",
        )
        self.candidate_prepared.append(
            {
                "repo_dir": repo_dir,
                "source_repo_path": source_repo_path,
                "source_candidate_cache_key": cache_key,
            }
        )
        return cache_key, None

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
        source_candidate_cache_key=None,
        source_repo_branch="",
        source_repo_commit="",
        history_messages=None,
        thread_id=None,
    ):
        self.asked.append(
            {
                "question": question,
                "repo_name": repo_name,
                "repo_dir": repo_dir,
                "source_repo_path": source_repo_path,
                "source_candidate_cache_key": source_candidate_cache_key,
                "source_repo_branch": source_repo_branch,
                "source_repo_commit": source_repo_commit,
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
        source_candidate_cache_key=None,
        source_repo_branch="",
        source_repo_commit="",
        history_messages=None,
        thread_id=None,
    ):
        self.streamed.append(
            {
                "question": question,
                "repo_name": repo_name,
                "repo_dir": repo_dir,
                "source_repo_path": source_repo_path,
                "source_candidate_cache_key": source_candidate_cache_key,
                "source_repo_branch": source_repo_branch,
                "source_repo_commit": source_repo_commit,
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


def test_wiki_fingerprint_uses_content_even_when_size_and_mtime_match(tmp_path):
    service = make_service(tmp_path)
    wiki_file = write_wiki_file(tmp_path, "sub", "README.md", "# Doc\nalpha\n")
    wiki_path = str(tmp_path / ".wikis" / "sub" / "github_owner_repo")

    first_fingerprint, _ = service._fingerprint_wiki(wiki_path, "sub", [])
    original_stat = os.stat(wiki_file)

    wiki_file.write_text("# Doc\nbravo\n", encoding="utf-8")
    os.utime(
        wiki_file,
        ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
    )

    second_fingerprint, _ = service._fingerprint_wiki(wiki_path, "sub", [])

    assert wiki_file.stat().st_size == original_stat.st_size
    assert wiki_file.stat().st_mtime_ns == original_stat.st_mtime_ns
    assert second_fingerprint != first_fingerprint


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


def test_concurrent_same_repo_requests_share_agent_without_request_crosstalk(tmp_path):
    class BlockingFakeRAGAgent(FakeRAGAgent):
        barrier = threading.Barrier(2)

        def ask(
            self,
            question,
            repo_name,
            repo_dir,
            source_repo_path=None,
            source_candidate_cache_key=None,
            source_repo_branch="",
            source_repo_commit="",
            history_messages=None,
            thread_id=None,
        ):
            self.barrier.wait(timeout=3)
            return super().ask(
                question,
                repo_name,
                repo_dir,
                source_repo_path=source_repo_path,
                source_candidate_cache_key=source_candidate_cache_key,
                source_repo_branch=source_repo_branch,
                source_repo_commit=source_repo_commit,
                history_messages=history_messages,
                thread_id=thread_id,
            )

    FakeRAGAgent.instances = []
    agent_service = AgentService()
    configure_local_roots(agent_service, tmp_path)
    service = RAGService(
        agent_factory=BlockingFakeRAGAgent, agent_service=agent_service
    )
    write_wiki_file(tmp_path, "sub", "README.md", "# Doc\ncontent\n")

    first_history = [{"role": "user", "content": "first-history"}]
    second_history = [{"role": "assistant", "content": "second-history"}]
    requests = [
        rag_request(question="first concurrent question", history=first_history),
        rag_request(question="second concurrent question", history=second_history),
    ]

    with ThreadPoolExecutor(max_workers=2) as executor:
        answers = list(executor.map(service.ask, requests))

    assert [answer.answer for answer in answers] == [
        "fast:first concurrent question",
        "fast:second concurrent question",
    ]
    assert len(FakeRAGAgent.instances) == 1
    agent = FakeRAGAgent.instances[0]
    calls = {call["question"]: call for call in agent.asked}
    assert set(calls) == {"first concurrent question", "second concurrent question"}
    assert calls["first concurrent question"]["history_messages"][0].content == (
        "first-history"
    )
    assert calls["second concurrent question"]["history_messages"][0].content == (
        "second-history"
    )
    assert (
        calls["first concurrent question"]["thread_id"]
        != calls["second concurrent question"]["thread_id"]
    )
    assert calls["first concurrent question"]["repo_dir"] == "github_owner_repo"
    assert calls["second concurrent question"]["repo_dir"] == "github_owner_repo"


def test_service_passes_current_clone_path_to_agent(tmp_path):
    service = make_service(tmp_path)
    write_wiki_file(tmp_path, "sub", "README.md", "# Doc\ncontent\n")
    clone_dir = tmp_path / ".repos" / "github_owner_repo"
    clone_dir.mkdir(parents=True)

    service.ask(rag_request(question="Where is RAGService implemented?"))

    assert FakeRAGAgent.instances[0].asked[0]["source_repo_path"] == str(clone_dir)
    assert FakeRAGAgent.instances[0].asked[0]["source_candidate_cache_key"] == (
        "github_owner_repo",
        os.path.abspath(clone_dir),
        "test-snapshot",
    )


def test_service_prepares_source_candidate_terms_after_resolving_clone_path(tmp_path):
    service = make_service(tmp_path)
    write_wiki_file(tmp_path, "sub", "README.md", "# Doc\ncontent\n")
    clone_dir = tmp_path / ".repos" / "github_owner_repo"
    clone_dir.mkdir(parents=True)

    service.ask(rag_request(question="Where is RAGService implemented?"))

    assert FakeRAGAgent.instances[0].candidate_prepared == [
        {
            "repo_dir": "github_owner_repo",
            "source_repo_path": str(clone_dir),
            "source_candidate_cache_key": (
                "github_owner_repo",
                os.path.abspath(clone_dir),
                "test-snapshot",
            ),
        }
    ]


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


def test_agent_stream_defers_blocking_generate_llm_invoke(monkeypatch):
    class FakeLLM:
        def __init__(self):
            self.invoke_message_counts = []
            self.stream_message_counts = []

        def invoke(self, messages):
            self.invoke_message_counts.append(len(messages))
            if len(messages) > 1:
                raise AssertionError("streaming should not invoke blocking generation")
            return AIMessage(content="yes")

        def stream(self, messages):
            self.stream_message_counts.append(len(messages))
            yield AIMessageChunk(content="streamed answer")

    class FakeVectorstore:
        def similarity_search_with_score(self, _question, k):
            return [
                (
                    Document(
                        page_content="Repository overview.",
                        metadata={"source": "README.md"},
                    ),
                    0.1,
                )
            ]

    fake_llm = FakeLLM()
    monkeypatch.setattr("agents.rag_agent.CONFIG.get_llm", lambda: fake_llm)

    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    agent.vectorstores = {"repo": FakeVectorstore()}

    events = list(
        agent.stream(
            "What does this repository do?",
            "github:owner/repo",
            "repo",
            thread_id="test-stream-defers-generate",
        )
    )

    assert fake_llm.invoke_message_counts == [1]
    assert fake_llm.stream_message_counts == [2]
    assert events[-1].node == "Generate"
    assert events[-1].answer == "streamed answer"


def test_agent_stream_clarify_does_not_call_generation(monkeypatch):
    class FakeLLM:
        def __init__(self):
            self.stream_called = False

        def stream(self, _messages):
            self.stream_called = True
            raise AssertionError("Clarify must not stream generation")

    fake_llm = FakeLLM()
    monkeypatch.setattr("agents.rag_agent.CONFIG.get_llm", lambda: fake_llm)

    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    monkeypatch.setattr(
        agent,
        "_invoke_query_analysis_with_outcome",
        lambda _prompt: type(
            "Invocation",
            (),
            {
                "analysis": agent._normalize_query_analysis(
                    type(
                        "Analysis",
                        (),
                        {
                            "is_repo_related": True,
                            "doc_retrieval_query": "",
                            "source_search_terms": [],
                            "needs_clarification": True,
                            "clarification_question": "请说明具体流程。",
                            "reason": "ambiguous",
                        },
                    )()
                ),
                "outcome": "test_success",
            },
        )(),
    )

    events = list(
        agent.stream(
            "这个流程怎么实现",
            "github:owner/repo",
            "repo",
            thread_id="test-stream-clarify",
        )
    )

    assert fake_llm.stream_called is False
    assert events[-1].node == "Clarify"
    assert events[-1].answer == "请说明具体流程。"
    assert events[-1].references == []
    assert events[-1].code_references == []


def test_agent_ask_clarify_returns_question_without_references(monkeypatch):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    monkeypatch.setattr(
        agent,
        "_invoke_query_analysis_with_outcome",
        lambda _prompt: type(
            "Invocation",
            (),
            {
                "analysis": agent._normalize_query_analysis(
                    type(
                        "Analysis",
                        (),
                        {
                            "is_repo_related": True,
                            "doc_retrieval_query": "",
                            "source_search_terms": [],
                            "needs_clarification": True,
                            "clarification_question": "请说明具体模块。",
                            "reason": "ambiguous",
                        },
                    )()
                ),
                "outcome": "test_success",
            },
        )(),
    )

    answer = agent.ask(
        "这个模块在哪里",
        "github:owner/repo",
        "repo",
        thread_id="test-ask-clarify",
    )

    assert answer.answer == "请说明具体模块。"
    assert answer.references == []
    assert answer.code_references == []


def test_generate_rag_node_invokes_llm_when_not_deferred(monkeypatch):
    class FakeLLM:
        def __init__(self):
            self.invoke_message_counts = []

        def invoke(self, messages):
            self.invoke_message_counts.append(len(messages))
            return AIMessage(content="complete rag answer")

    fake_llm = FakeLLM()
    monkeypatch.setattr("agents.rag_agent.CONFIG.get_llm", lambda: fake_llm)

    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    result = agent._generate_rag_node(
        {
            "messages": [],
            "question": "question",
            "original_question": "question",
            "documents": [],
            "accumulated_docs": [],
            "answer": "",
            "thinking": "",
            "is_sufficient": False,
            "retrieval_count": 0,
            "is_repo_related": True,
            "repo_name": "github:owner/repo",
            "repo_dir": "repo",
            "source_repo_path": None,
            "source_search_needed": False,
            "source_search_context": "",
            "source_search_status": "not_run",
            "query_analysis_status": "not_run",
            "query_analysis_reason": "",
            "query_analysis_source_search_terms": [],
            "defer_generation": False,
        }
    )

    assert fake_llm.invoke_message_counts == [2]
    assert result["answer"] == "complete rag answer"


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


def test_fast_parent_child_retrieval_overfetches_child_candidates():
    class FakeVectorstore:
        def __init__(self):
            self.calls = []

        def similarity_search_with_score(self, question, k):
            self.calls.append((question, k))
            return []

    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    vectorstore = FakeVectorstore()
    agent.vectorstores = {"repo": vectorstore}
    agent.repo_parent_stores = {"repo": {"p1": {"text": "parent"}}}

    result = agent._retrieve_node(
        {
            "question": "question",
            "repo_dir": "repo",
            "retrieval_count": 0,
            "accumulated_docs": [],
            "messages": [],
        }
    )

    assert vectorstore.calls == [("question", agent.rerank_top_n)]
    assert result["accumulated_docs"] == []


def test_retrieve_node_adds_bm25_candidates_without_pre_rrf_dedupe():
    class FakeVectorstore:
        def similarity_search_with_score(self, question, k):
            return [
                (
                    Document(
                        page_content="dense",
                        metadata={"chunk_id": "shared", "parent_id": "p1"},
                    ),
                    0.25,
                )
            ]

    class FakeBM25:
        def __init__(self):
            self.calls = []

        def search(self, question, k):
            self.calls.append((question, k))
            return [
                (
                    Document(
                        page_content="bm25",
                        metadata={"chunk_id": "shared", "parent_id": "p1"},
                    ),
                    9.0,
                )
            ]

    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    agent.vectorstores = {"repo": FakeVectorstore()}
    agent.repo_bm25_indexes = {"repo": FakeBM25()}

    result = agent._retrieve_node(
        {
            "question": "RAGService",
            "repo_dir": "repo",
            "retrieval_count": 0,
            "accumulated_docs": [],
            "messages": [],
        }
    )

    assert agent.repo_bm25_indexes["repo"].calls == [("RAGService", agent.retrieval_k)]
    assert [candidate.retriever for candidate in result["accumulated_docs"]] == [
        "dense",
        "bm25",
    ]
    assert len(result["documents"]) == 1


def test_retrieve_node_top_k_multiplier_zero_skips_bm25(caplog):
    class FakeVectorstore:
        def similarity_search_with_score(self, question, k):
            return []

    class FakeBM25:
        def search(self, question, k):
            raise AssertionError("BM25 should be skipped")

    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    agent.bm25_top_k_multiplier = 0
    agent.vectorstores = {"repo": FakeVectorstore()}
    agent.repo_bm25_indexes = {"repo": FakeBM25()}

    with caplog.at_level(logging.INFO):
        result = agent._retrieve_node(
            {
                "question": "RAGService",
                "repo_dir": "repo",
                "retrieval_count": 0,
                "accumulated_docs": [],
                "messages": [],
            }
        )

    assert result["accumulated_docs"] == []
    assert "bm25_skipped_reason=top_k_multiplier_zero" in caplog.text


def test_bm25_sidecar_malformed_manifest_rebuilds(tmp_path):
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    bm25_path = tmp_path / "bm25.json"
    bm25_path.write_text(
        '{"manifest":{"chunk_count":{}},"documents":[],"tokenized_corpus":[]}',
        encoding="utf-8",
    )
    agent._get_bm25_store_path = lambda *_args: str(bm25_path)
    docs = [
        Document(
            page_content="RAGService prepares repositories",
            metadata={"chunk_id": "c1", "source_path": "app/services/rag_service.py"},
        )
    ]

    agent._load_or_rebuild_bm25_index("repo", "sub", "fingerprint", docs)

    assert agent.repo_bm25_status["repo"] == "ok"
    assert agent.repo_bm25_indexes["repo"].documents[0].metadata["chunk_id"] == "c1"


def test_bm25_sidecar_rebuild_failure_degrades_vector_only(tmp_path, monkeypatch):
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    agent._get_bm25_store_path = lambda *_args: str(tmp_path / "missing-bm25.json")

    def fail_build(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(WikiBM25Index, "from_documents", fail_build)

    agent._load_or_rebuild_bm25_index("repo", "sub", "fingerprint", [])

    assert "repo" not in agent.repo_bm25_indexes
    assert agent.repo_bm25_status["repo"] == "rebuild_error:RuntimeError"


def test_bm25_sidecar_filtered_doc_count_loads_without_rebuild(tmp_path, monkeypatch):
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    bm25_path = tmp_path / "bm25.json"
    agent._get_bm25_store_path = lambda *_args: str(bm25_path)
    docs = [
        Document(
            page_content="RAGService prepares repositories",
            metadata={"chunk_id": "c1", "source_path": "app/services/rag_service.py"},
        ),
        Document(
            page_content="This child is filtered because it has no chunk id",
            metadata={"source_path": "docs/missing.md"},
        ),
    ]

    agent._load_or_rebuild_bm25_index("repo", "sub", "fingerprint", docs)
    assert agent.repo_bm25_status["repo"] == "ok"
    assert agent.repo_bm25_indexes["repo"].manifest["chunk_count"] == 1

    calls = []

    def fail_if_rebuilt(*_args, **_kwargs):
        calls.append("rebuilt")
        raise RuntimeError("should not rebuild")

    agent.repo_bm25_indexes.clear()
    monkeypatch.setattr(WikiBM25Index, "from_documents", fail_if_rebuilt)

    agent._load_or_rebuild_bm25_index("repo", "sub", "fingerprint", docs)

    assert calls == []
    assert agent.repo_bm25_status["repo"] == "ok"
    assert agent.repo_bm25_indexes["repo"].manifest["chunk_count"] == 1


def test_fast_rrf_fusion_skips_cross_encoder(monkeypatch):
    agent = RAGAgent(mode="fast")
    low = Document(page_content="low", metadata={"source": "low.md"})
    high = Document(page_content="high", metadata={"source": "high.md"})

    monkeypatch.setattr(
        agent,
        "_get_cross_encoder",
        lambda: pytest.fail("fast mode must not load CrossEncoder"),
    )

    candidates = [
        dense_candidate(low, 0.1, 2),
        dense_candidate(high, 0.9, 1),
    ]

    fused = agent._rrf_fusion(candidates)
    selected = agent._select_final_documents("question", candidates)

    assert agent.use_cross_encoder is False
    assert [doc for doc, _ in fused] == [high, low]
    assert selected == [high, low]


def test_hybrid_rrf_preserves_dense_and_bm25_evidence():
    agent = RAGAgent(mode="fast")
    dense_only = Document(
        page_content="dense only", metadata={"chunk_id": "dense-only"}
    )
    both_dense = Document(page_content="both dense", metadata={"chunk_id": "both"})
    both_bm25 = Document(page_content="both bm25", metadata={"chunk_id": "both"})

    fused = agent._rrf_fusion(
        [
            RetrievalCandidate(both_dense, 0.8, "dense", 0, 2, "both"),
            RetrievalCandidate(dense_only, 0.9, "dense", 0, 1, "dense-only"),
            RetrievalCandidate(both_bm25, 7.0, "bm25", 0, 1, "both"),
        ]
    )

    assert [doc.metadata["chunk_id"] for doc, _ in fused] == ["both", "dense-only"]
    assert fused[0][1] > fused[1][1]


def test_hybrid_rrf_uses_best_rank_once_per_retriever_across_rounds():
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    repeated = Document(page_content="repeat", metadata={"chunk_id": "repeat"})
    competitor = Document(
        page_content="competitor", metadata={"chunk_id": "competitor"}
    )

    fused = agent._rrf_fusion(
        [
            RetrievalCandidate(repeated, 0.9, "dense", 0, 1, "repeat"),
            RetrievalCandidate(repeated, 0.95, "dense", 1, 1, "repeat"),
            RetrievalCandidate(competitor, 0.8, "dense", 0, 2, "competitor"),
            RetrievalCandidate(competitor, 8.0, "bm25", 0, 1, "competitor"),
        ]
    )

    scores = {doc.metadata["chunk_id"]: score for doc, score in fused}
    assert scores["repeat"] == pytest.approx(1 / (agent.rrf_k + 1))
    assert scores["competitor"] == pytest.approx(
        1 / (agent.rrf_k + 2) + 1 / (agent.rrf_k + 1)
    )
    assert [doc.metadata["chunk_id"] for doc, _ in fused] == ["competitor", "repeat"]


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
        "question", [dense_candidate(high, 0.9, 1), dense_candidate(low, 0.1, 2)]
    )

    assert agent.use_cross_encoder is True
    assert fake_cross_encoder.pairs == [("question", "high"), ("question", "low")]
    assert selected == [low, high]


def test_smart_cross_encoder_keeps_parent_backfill_fallback_candidates(monkeypatch):
    class FakeCrossEncoder:
        def __init__(self):
            self.pairs = []

        def predict(self, pairs):
            self.pairs = pairs
            return [0.9, 0.8, 0.7]

    def parent(parent_id, index):
        return {
            "parent_id": parent_id,
            "source_path": f"{parent_id}.md",
            "source_title": parent_id,
            "source_url": "",
            "doc_mode": "sub",
            "heading_path": f"Section {index}",
            "heading_level": 2,
            "parent_index": index,
            "parent_start": index * 100,
            "parent_end": index * 100 + 50,
            "text": f"parent {parent_id}",
            "child_ids": [f"{parent_id}-child"],
            "chunk_strategy_version": RAGAgent.WIKI_CHUNK_STRATEGY_VERSION,
        }

    agent = RAGAgent(mode="smart")
    agent.rerank_top_n = 3
    agent.final_top_k = 4
    agent.repo_parent_stores = {
        "repo": {f"p{index}": parent(f"p{index}", index) for index in range(1, 5)}
    }
    agent.repo_parent_orders = {"repo": [f"p{index}" for index in range(1, 5)]}
    fake_cross_encoder = FakeCrossEncoder()
    monkeypatch.setattr(agent, "_get_cross_encoder", lambda: fake_cross_encoder)

    accumulated_docs = [
        dense_candidate(
            Document(
                page_content=f"duplicate child {index}",
                metadata={"parent_id": "p1", "chunk_id": f"p1-c{index}"},
            ),
            1.0 - index * 0.01,
            index + 1,
        )
        for index in range(3)
    ]
    accumulated_docs.extend(
        dense_candidate(
            Document(
                page_content=f"child {index}",
                metadata={"parent_id": f"p{index}", "chunk_id": f"p{index}-child"},
            ),
            0.8 - index * 0.01,
            index + 2,
        )
        for index in range(2, 5)
    )

    selected = agent._select_final_documents("question", accumulated_docs, "repo")

    assert fake_cross_encoder.pairs == [
        ("question", "duplicate child 0"),
        ("question", "duplicate child 1"),
        ("question", "duplicate child 2"),
    ]
    assert [doc.metadata["parent_id"] for doc in selected] == [
        "p1",
        "p2",
        "p3",
        "p4",
    ]


def test_wiki_chunk_documents_preserve_parent_child_metadata(monkeypatch):
    monkeypatch.setattr(RAGAgent, "WIKI_PARENT_MAX_CHARS", 90)
    monkeypatch.setattr(RAGAgent, "WIKI_CHILD_MAX_CHARS", 45)
    monkeypatch.setattr(RAGAgent, "WIKI_CHILD_OVERLAP_CHARS", 5)
    content = "\n".join(
        [
            "# Overview",
            "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda",
            "mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega",
            "## Details",
            "detail text",
        ]
    )
    doc = Document(
        page_content=content,
        metadata={
            "source_path": "README.md",
            "source_url": "/wikis/sub/repo/README.md",
            "source_title": "Readme",
            "doc_mode": "sub",
        },
    )

    first_children, first_parents = RAGAgent._build_wiki_chunk_documents([doc])
    second_children, second_parents = RAGAgent._build_wiki_chunk_documents([doc])

    assert first_parents
    assert first_children
    assert [parent["parent_id"] for parent in first_parents] == [
        parent["parent_id"] for parent in second_parents
    ]
    assert [child.metadata["chunk_id"] for child in first_children] == [
        child.metadata["chunk_id"] for child in second_children
    ]
    assert any(parent["heading_path"] == "Overview" for parent in first_parents)
    assert any(
        parent["heading_path"] == "Overview > Details" for parent in first_parents
    )
    assert all(
        len(child.page_content) <= RAGAgent.WIKI_CHILD_MAX_CHARS
        for child in first_children
    )
    assert {
        "chunk_id",
        "parent_id",
        "source_path",
        "source_url",
        "source_title",
        "doc_mode",
        "heading_path",
        "heading_level",
        "parent_index",
        "child_index",
        "chunk_start",
        "chunk_end",
        "chunk_strategy_version",
    } <= set(first_children[0].metadata)
    for parent in first_parents:
        assert content[parent["parent_start"] : parent["parent_end"]] == parent["text"]
    for child in first_children:
        assert (
            content[child.metadata["chunk_start"] : child.metadata["chunk_end"]]
            == child.page_content
        )


def test_parent_store_round_trip_and_corrupt_store_fails(tmp_path):
    path = tmp_path / "parents.json"
    parents = [
        {
            "parent_id": "p1",
            "source_path": "README.md",
            "source_url": "",
            "source_title": "Readme",
            "doc_mode": "sub",
            "heading_path": "Overview",
            "heading_level": 1,
            "parent_index": 0,
            "parent_start": 0,
            "parent_end": 10,
            "text": "parent text",
            "child_ids": ["c1"],
            "chunk_strategy_version": RAGAgent.WIKI_CHUNK_STRATEGY_VERSION,
        }
    ]

    RAGAgent._write_parent_store(str(path), parents)
    store, order = RAGAgent._load_parent_store(str(path))

    assert order == ["p1"]
    assert store["p1"]["text"] == "parent text"

    path.write_text("{bad json", encoding="utf-8")
    with pytest.raises(RAGAgentError) as exc_info:
        RAGAgent._load_parent_store(str(path))
    assert exc_info.value.code == "INDEX_UNAVAILABLE"


def test_child_hits_map_to_unique_parent_context():
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    agent.repo_parent_stores = {
        "repo": {
            "p1": {
                "parent_id": "p1",
                "source_path": "README.md",
                "source_title": "Readme",
                "source_url": "",
                "doc_mode": "sub",
                "heading_path": "Overview",
                "heading_level": 1,
                "parent_index": 0,
                "parent_start": 0,
                "parent_end": 11,
                "text": "parent one",
                "child_ids": ["c1", "c2"],
                "chunk_strategy_version": RAGAgent.WIKI_CHUNK_STRATEGY_VERSION,
            },
            "p2": {
                "parent_id": "p2",
                "source_path": "README.md",
                "source_title": "Readme",
                "source_url": "",
                "doc_mode": "sub",
                "heading_path": "Details",
                "heading_level": 2,
                "parent_index": 1,
                "parent_start": 12,
                "parent_end": 22,
                "text": "parent two",
                "child_ids": ["c3"],
                "chunk_strategy_version": RAGAgent.WIKI_CHUNK_STRATEGY_VERSION,
            },
        }
    }
    agent.repo_parent_orders = {"repo": ["p1", "p2"]}
    child_a = Document(
        page_content="child a", metadata={"parent_id": "p1", "chunk_id": "c1"}
    )
    child_b = Document(
        page_content="child b", metadata={"parent_id": "p1", "chunk_id": "c2"}
    )
    child_c = Document(
        page_content="child c", metadata={"parent_id": "p2", "chunk_id": "c3"}
    )

    selected = agent._select_final_documents(
        "question",
        [
            dense_candidate(child_a, 0.9, 1),
            dense_candidate(child_b, 0.8, 2),
            dense_candidate(child_c, 0.7, 3),
        ],
        "repo",
    )

    assert [doc.metadata["parent_id"] for doc in selected] == ["p1", "p2"]
    assert [doc.page_content for doc in selected] == ["parent one", "parent two"]


def test_fast_parent_backfill_uses_lower_ranked_children_after_dedupe():
    agent = RAGAgent(mode="fast", use_cross_encoder=False)

    def parent(parent_id, index):
        return {
            "parent_id": parent_id,
            "source_path": "README.md",
            "source_title": "Readme",
            "source_url": "",
            "doc_mode": "sub",
            "heading_path": f"Section {index}",
            "heading_level": 2,
            "parent_index": index,
            "parent_start": index * 1000,
            "parent_end": index * 1000 + 900,
            "text": f"{parent_id} " + ("x" * 900),
            "child_ids": [f"{parent_id}-child"],
            "chunk_strategy_version": RAGAgent.WIKI_CHUNK_STRATEGY_VERSION,
        }

    agent.repo_parent_stores = {
        "repo": {f"p{index}": parent(f"p{index}", index) for index in range(1, 6)}
    }
    agent.repo_parent_orders = {"repo": [f"p{index}" for index in range(1, 6)]}

    accumulated_docs = [
        dense_candidate(
            Document(
                page_content=f"duplicate child {index}",
                metadata={"parent_id": "p1", "chunk_id": f"p1-c{index}"},
            ),
            1.0 - index * 0.01,
            index + 1,
        )
        for index in range(5)
    ]
    accumulated_docs.extend(
        dense_candidate(
            Document(
                page_content=f"child {index}",
                metadata={"parent_id": f"p{index}", "chunk_id": f"p{index}-child"},
            ),
            0.8 - index * 0.01,
            index + 4,
        )
        for index in range(2, 6)
    )

    selected = agent._select_final_documents("question", accumulated_docs, "repo")

    assert [doc.metadata["parent_id"] for doc in selected] == [
        "p1",
        "p2",
        "p3",
        "p4",
        "p5",
    ]


def test_smart_parent_expansion_uses_adjacent_parent_index_across_headings():
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    agent.repo_parent_stores = {
        "repo": {
            "p1": {
                "parent_id": "p1",
                "source_path": "README.md",
                "source_title": "Readme",
                "source_url": "",
                "doc_mode": "sub",
                "heading_path": "Overview",
                "heading_level": 1,
                "parent_index": 0,
                "parent_start": 0,
                "parent_end": 100,
                "text": "previous parent",
                "child_ids": ["c1"],
                "chunk_strategy_version": RAGAgent.WIKI_CHUNK_STRATEGY_VERSION,
            },
            "p2": {
                "parent_id": "p2",
                "source_path": "README.md",
                "source_title": "Readme",
                "source_url": "",
                "doc_mode": "sub",
                "heading_path": "Details",
                "heading_level": 2,
                "parent_index": 1,
                "parent_start": 101,
                "parent_end": 200,
                "text": "selected parent",
                "child_ids": ["c2"],
                "chunk_strategy_version": RAGAgent.WIKI_CHUNK_STRATEGY_VERSION,
            },
            "p3": {
                "parent_id": "p3",
                "source_path": "README.md",
                "source_title": "Readme",
                "source_url": "",
                "doc_mode": "sub",
                "heading_path": "Appendix",
                "heading_level": 2,
                "parent_index": 2,
                "parent_start": 201,
                "parent_end": 300,
                "text": "next parent",
                "child_ids": ["c3"],
                "chunk_strategy_version": RAGAgent.WIKI_CHUNK_STRATEGY_VERSION,
            },
        }
    }
    agent.repo_parent_orders = {"repo": ["p1", "p2", "p3"]}
    child_a = Document(
        page_content="child a", metadata={"parent_id": "p2", "chunk_id": "c2"}
    )

    selected = agent._select_final_documents(
        "question",
        [dense_candidate(child_a, 0.9, 1)],
        "repo",
    )

    assert [doc.metadata["parent_id"] for doc in selected] == ["p2", "p1", "p3"]
    assert selected[1].metadata["expanded_from_parent_id"] == "p2"
    assert selected[2].metadata["expanded_from_parent_id"] == "p2"


def test_parent_neighbor_index_rebuilds_when_parent_store_is_replaced():
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    agent.repo_parent_stores = {
        "repo": {
            "old": {"parent_id": "old", "source_path": "README.md", "parent_index": 0},
            "selected": {
                "parent_id": "selected",
                "source_path": "README.md",
                "parent_index": 1,
            },
        }
    }

    assert agent._neighbor_parent_ids(
        "repo", agent.repo_parent_stores["repo"]["selected"]
    ) == ("old", "")

    agent.repo_parent_stores = {
        "repo": {
            "new": {"parent_id": "new", "source_path": "README.md", "parent_index": 0},
            "selected": {
                "parent_id": "selected",
                "source_path": "README.md",
                "parent_index": 1,
            },
        }
    }

    assert agent._neighbor_parent_ids(
        "repo", agent.repo_parent_stores["repo"]["selected"]
    ) == ("new", "")


def test_fast_mode_short_parent_selection_expands_one_neighbor():
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    agent.repo_parent_stores = {
        "repo": {
            "p1": {
                "parent_id": "p1",
                "source_path": "README.md",
                "source_title": "Readme",
                "source_url": "",
                "doc_mode": "sub",
                "heading_path": "Overview",
                "heading_level": 1,
                "parent_index": 0,
                "parent_start": 0,
                "parent_end": 5,
                "text": "short",
                "child_ids": ["c1"],
                "chunk_strategy_version": RAGAgent.WIKI_CHUNK_STRATEGY_VERSION,
            },
            "p2": {
                "parent_id": "p2",
                "source_path": "README.md",
                "source_title": "Readme",
                "source_url": "",
                "doc_mode": "sub",
                "heading_path": "Overview",
                "heading_level": 1,
                "parent_index": 1,
                "parent_start": 6,
                "parent_end": 15,
                "text": "neighbor",
                "child_ids": ["c2"],
                "chunk_strategy_version": RAGAgent.WIKI_CHUNK_STRATEGY_VERSION,
            },
        }
    }
    agent.repo_parent_orders = {"repo": ["p1", "p2"]}
    child = Document(
        page_content="child", metadata={"parent_id": "p1", "chunk_id": "c1"}
    )

    selected = agent._select_final_documents(
        "question", [dense_candidate(child, 0.9, 1)], "repo"
    )

    assert [doc.metadata["parent_id"] for doc in selected] == ["p1", "p2"]
    assert selected[1].metadata["expanded_from_parent_id"] == "p1"


def test_fast_mode_long_parent_selection_does_not_expand_neighbors():
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    agent.repo_parent_stores = {
        "repo": {
            "p1": {
                "parent_id": "p1",
                "source_path": "README.md",
                "source_title": "Readme",
                "source_url": "",
                "doc_mode": "sub",
                "heading_path": "Overview",
                "heading_level": 1,
                "parent_index": 0,
                "parent_start": 0,
                "parent_end": 1200,
                "text": "long parent " * 120,
                "child_ids": ["c1"],
                "chunk_strategy_version": RAGAgent.WIKI_CHUNK_STRATEGY_VERSION,
            },
            "p2": {
                "parent_id": "p2",
                "source_path": "README.md",
                "source_title": "Readme",
                "source_url": "",
                "doc_mode": "sub",
                "heading_path": "Details",
                "heading_level": 2,
                "parent_index": 1,
                "parent_start": 1201,
                "parent_end": 1300,
                "text": "neighbor",
                "child_ids": ["c2"],
                "chunk_strategy_version": RAGAgent.WIKI_CHUNK_STRATEGY_VERSION,
            },
        }
    }
    agent.repo_parent_orders = {"repo": ["p1", "p2"]}
    child = Document(
        page_content="child", metadata={"parent_id": "p1", "chunk_id": "c1"}
    )

    selected = agent._select_final_documents(
        "question", [dense_candidate(child, 0.9, 1)], "repo"
    )

    assert [doc.metadata["parent_id"] for doc in selected] == ["p1"]
    assert all("expanded_from_parent_id" not in doc.metadata for doc in selected)


def test_parent_context_budget_skip_is_logged(caplog):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    agent.WIKI_MAX_PARENT_CONTEXT_CHARS = 16
    agent.repo_parent_stores = {
        "repo": {
            "p1": {
                "parent_id": "p1",
                "source_path": "README.md",
                "source_title": "Readme",
                "source_url": "",
                "doc_mode": "sub",
                "heading_path": "Overview",
                "heading_level": 1,
                "parent_index": 0,
                "parent_start": 0,
                "parent_end": 8,
                "text": "selected",
                "child_ids": ["c1"],
                "chunk_strategy_version": RAGAgent.WIKI_CHUNK_STRATEGY_VERSION,
            },
            "p2": {
                "parent_id": "p2",
                "source_path": "README.md",
                "source_title": "Readme",
                "source_url": "",
                "doc_mode": "sub",
                "heading_path": "Details",
                "heading_level": 2,
                "parent_index": 1,
                "parent_start": 9,
                "parent_end": 25,
                "text": "large neighbor",
                "child_ids": ["c2"],
                "chunk_strategy_version": RAGAgent.WIKI_CHUNK_STRATEGY_VERSION,
            },
        }
    }
    agent.repo_parent_orders = {"repo": ["p1", "p2"]}
    caplog.set_level(logging.INFO, logger="agents.rag_agent")
    child = Document(
        page_content="child", metadata={"parent_id": "p1", "chunk_id": "c1"}
    )

    selected = agent._select_final_documents(
        "question", [dense_candidate(child, 0.9, 1)], "repo"
    )

    assert [doc.metadata["parent_id"] for doc in selected] == ["p1"]
    assert "rag_parent_context_budget_skip" in caplog.text
    assert "parent_id=p2" in caplog.text


def test_cite_context_reuses_file_level_source_label_for_multiple_parents():
    agent = RAGAgent(mode="cite", use_cross_encoder=False)
    docs = [
        Document(
            page_content="first parent",
            metadata={
                "parent_id": "p1",
                "source_path": "README.md",
                "source_title": "Readme",
                "doc_mode": "sub",
                "heading_path": "Overview",
            },
        ),
        Document(
            page_content="second parent",
            metadata={
                "parent_id": "p2",
                "source_path": "README.md",
                "source_title": "Readme",
                "doc_mode": "sub",
                "heading_path": "Details",
                "expanded_from_parent_id": "p1",
            },
        ),
    ]

    context = agent._build_context_from_docs(docs)
    references = agent._extract_references_from_docs(docs)

    assert len(references) == 1
    assert context.count("[S1] Readme") == 2
    assert "[S2]" not in context
    assert "Context expansion: neighboring parent window" in context
    assert "Context expansion: neighboring section" not in context


def test_effective_wiki_fingerprint_includes_chunk_strategy(monkeypatch, tmp_path):
    service = make_service(tmp_path)
    write_wiki_file(tmp_path, "sub", "README.md", "# Doc\ncontent\n")
    raw_fingerprint, _ = service._fingerprint_wiki(
        str(tmp_path / ".wikis" / "sub" / "github_owner_repo"),
        "sub",
        [],
    )
    expected = RAGAgent.effective_wiki_fingerprint(raw_fingerprint)

    service.ask(rag_request())

    assert FakeRAGAgent.instances[0].initialized[0]["wiki_fingerprint"] == expected
    assert FakeRAGAgent.instances[0].initialized[0]["wiki_fingerprint_is_effective"]

    original = RAGAgent.effective_wiki_fingerprint("same-wiki")
    monkeypatch.setattr(RAGAgent, "WIKI_CHILD_MAX_CHARS", 777)
    changed = RAGAgent.effective_wiki_fingerprint("same-wiki")
    assert changed != original


def test_direct_agent_init_repo_normalizes_raw_fingerprint(tmp_path, monkeypatch):
    class FakeChroma:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.docs = []

        def get(self):
            return {"ids": []}

        def add_documents(self, docs):
            self.docs.extend(docs)

    wiki_dir = tmp_path / ".wikis" / "sub" / "github_owner_repo"
    wiki_dir.mkdir(parents=True)
    (wiki_dir / "README.md").write_text("# Doc\ncontent\n", encoding="utf-8")

    persist_calls = []

    def fake_persist(repo_dir, doc_mode="legacy", wiki_fingerprint="legacy"):
        persist_calls.append(wiki_fingerprint)
        return str(tmp_path / ".chroma_dbs" / repo_dir / doc_mode / wiki_fingerprint)

    monkeypatch.setattr("agents.rag_agent.create_embeddings", lambda _model: object())
    monkeypatch.setattr("agents.rag_agent.Chroma", FakeChroma)
    agent = RAGAgent(wikis_dir=str(tmp_path / ".wikis"), mode="fast")
    monkeypatch.setattr(agent, "_get_vectorstore_persist_directory", fake_persist)

    agent.init_repo("github_owner_repo", wiki_fingerprint="raw-wiki")

    assert persist_calls
    assert persist_calls[0] == RAGAgent.effective_wiki_fingerprint("raw-wiki")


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
    (wiki_dir / ".hidden").mkdir()
    (wiki_dir / ".hidden" / "secret.md").write_text(
        "# Hidden\nsecret\n", encoding="utf-8"
    )
    (wiki_dir / ".staging").mkdir()
    (wiki_dir / ".staging" / "draft.md").write_text(
        "# Draft\nsecret\n", encoding="utf-8"
    )

    monkeypatch.setattr("agents.rag_agent.create_embeddings", lambda _model: object())
    monkeypatch.setattr("agents.rag_agent.Chroma", FakeChroma)

    agent = RAGAgent(wikis_dir=str(tmp_path / ".wikis"), mode="fast")
    monkeypatch.setattr(
        agent,
        "_get_vectorstore_persist_directory",
        lambda repo_dir, doc_mode="legacy", wiki_fingerprint="legacy": str(
            tmp_path / ".chroma_dbs" / repo_dir / doc_mode / wiki_fingerprint
        ),
    )
    agent.init_repo("owner_repo")

    vectorstore = agent.vectorstores["owner_repo"]
    assert len(vectorstore.docs) == 1
    assert vectorstore.docs[0].metadata["source_path"] == "README.md"
    assert vectorstore.docs[0].metadata["doc_mode"] == "moe"
    assert agent.repo_wiki_meta["owner_repo"]["wiki_path"] == str(wiki_dir)
