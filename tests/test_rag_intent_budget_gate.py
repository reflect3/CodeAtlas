import logging
from types import SimpleNamespace

from langchain_core.documents import Document

from agents.rag_agent import RAGAgent
from agents.rag_source_search import (
    SourceCodeSearcher,
    SourceSearchLimits,
    SourceSearchResult,
    SourceSnippet,
)


def _state(question):
    return {
        "messages": [],
        "question": question,
        "original_question": question,
        "documents": [],
        "accumulated_docs": [],
        "answer": "",
        "thinking": "",
        "is_sufficient": False,
        "retrieval_count": 0,
        "is_repo_related": True,
        "repo_name": "github:owner/repo",
        "repo_dir": "github_owner_repo",
        "source_repo_path": None,
        "source_search_needed": False,
        "source_search_context": "",
        "source_search_status": "not_run",
        "query_analysis_status": "ok",
        "query_analysis_reason": "",
        "query_analysis_source_search_terms": [],
        "intent_type": "doc",
        "doc_budget": "high",
        "source_budget": "none",
        "intent_gate_status": "not_run",
        "intent_gate_reason": "",
        "wiki_max_rounds": 5,
        "wiki_retrieval_k": 10,
        "wiki_rerank_top_n": 30,
        "wiki_judge_max_calls": 5,
        "wiki_dense_candidate_cap": 50,
        "wiki_bm25_candidate_cap": 50,
        "wiki_retrieval_rounds": 0,
        "wiki_judge_calls": 0,
        "source_max_scanned_files": 0,
        "source_max_candidate_files": 0,
        "source_max_snippets": 0,
        "source_max_context_chars": 0,
        "source_rewrite_max_calls": 0,
        "source_salvage_max_calls": 0,
        "source_rewrite_count": 0,
        "source_salvage_count": 0,
        "source_evidence_status": "not_run",
        "code_references": [],
        "wiki_evidence": {},
        "source_evidence": {},
        "merged_evidence": {},
        "defer_generation": False,
    }


class FakeVectorstore:
    def __init__(self):
        self.calls = []

    def similarity_search_with_score(self, question, k):
        self.calls.append((question, k))
        return [
            (
                Document(
                    page_content="wiki context", metadata={"source_path": "README.md"}
                ),
                0.1,
            )
        ]


class CapturingSourceSearcher:
    def __init__(self, result):
        self.real = SourceCodeSearcher(SourceSearchLimits())
        self.result = result
        self.calls = []

    def analyze_query_terms(self, *args, **kwargs):
        return self.real.analyze_query_terms(*args, **kwargs)

    def select_candidate_terms(self, *args, **kwargs):
        return self.real.select_candidate_terms(*args, **kwargs)

    def search(self, *args, **kwargs):
        self.calls.append({"args": args, "kwargs": kwargs})
        return self.result

    def search_many(self, *args, **kwargs):
        self.calls.append({"args": args, "kwargs": kwargs, "many": True})
        return self.result


def test_document_intent_resolves_wiki_only_budget_and_skips_source(caplog):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    state = _state("README 讲了什么")

    with caplog.at_level(logging.INFO, logger="agents.rag_agent"):
        output = agent._intent_budget_gate_node(state)

    assert output["intent_type"] == "doc"
    assert output["doc_budget"] == "high"
    assert output["source_budget"] == "none"
    assert output["wiki_max_rounds"] == 5
    assert output["wiki_retrieval_k"] == 10
    assert output["source_max_scanned_files"] == 0
    assert agent._route_after_intent_budget_gate(output) == "retrieve"
    assert "rag_intent_budget_gate status=ok" in caplog.text
    assert "intent_type=doc" in caplog.text


def test_source_intent_is_source_first_with_low_doc_fallback_budget():
    agent = RAGAgent(mode="cite", use_cross_encoder=False)
    output = agent._intent_budget_gate_node(_state("哪些接口可能有性能问题"))

    assert output["intent_type"] == "source"
    assert output["doc_budget"] == "low"
    assert output["source_budget"] == "high"
    assert output["wiki_max_rounds"] == 1
    assert output["wiki_judge_max_calls"] == 0
    assert output["source_max_scanned_files"] <= 3000
    assert output["source_max_candidate_files"] <= 20
    assert output["source_max_snippets"] <= 5
    assert agent._route_after_intent_budget_gate(output) == "source_search"
    assert (
        agent._route_after_source_search(
            {
                **output,
                "source_evidence_status": "sufficient",
                "wiki_retrieval_rounds": 0,
            }
        )
        == "evidence_merge"
    )
    assert (
        agent._route_after_source_search(
            {
                **output,
                "source_evidence_status": "insufficient_no_terms",
                "wiki_retrieval_rounds": 0,
            }
        )
        == "retrieve"
    )


def test_source_budget_warns_when_env_cap_is_raised_above_intent_cap(
    monkeypatch, caplog
):
    monkeypatch.setattr(
        "agents.rag_agent.CONFIG.RAG_SOURCE_SEARCH_MAX_SNIPPETS", 20, raising=False
    )
    agent = RAGAgent(mode="smart", use_cross_encoder=False)

    with caplog.at_level(logging.WARNING, logger="agents.rag_agent"):
        caps = agent._resolve_source_budget_caps("low")

    assert caps["source_max_snippets"] == 2
    assert "rag_source_budget_cap_clamped" in caplog.text
    assert "source_budget=low" in caplog.text
    assert "field=source_max_snippets" in caplog.text
    assert "configured_cap=20" in caplog.text
    assert "effective_cap=2" in caplog.text


def test_source_budget_keeps_lower_env_cap_without_warning(monkeypatch, caplog):
    monkeypatch.setattr(
        "agents.rag_agent.CONFIG.RAG_SOURCE_SEARCH_MAX_SNIPPETS", 1, raising=False
    )
    agent = RAGAgent(mode="smart", use_cross_encoder=False)

    with caplog.at_level(logging.WARNING, logger="agents.rag_agent"):
        caps = agent._resolve_source_budget_caps("low")

    assert caps["source_max_snippets"] == 1
    assert "rag_source_budget_cap_clamped" not in caplog.text


def test_mixed_intent_resolves_dual_budget_and_high_source_for_security():
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    output = agent._intent_budget_gate_node(_state("权限模型设计有没有漏洞"))

    assert output["intent_type"] == "mixed"
    assert output["doc_budget"] == "medium"
    assert output["source_budget"] == "high"
    assert output["wiki_max_rounds"] == 2
    assert output["wiki_judge_max_calls"] == 1
    assert output["source_max_scanned_files"] <= 3000
    assert agent._route_after_intent_budget_gate(output) == "source_search"


def test_source_search_node_applies_request_local_source_budget_and_code_refs(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "app" / "config_loader.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "def load_configuration():",
                "    config_path = 'config/application.yml'",
                "    return config_path",
            ]
        ),
        encoding="utf-8",
    )
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    agent.source_searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )
    state = {
        **_state("配置在哪里读取"),
        **agent._intent_budget_gate_node(_state("配置在哪里读取")),
        "source_repo_path": str(repo),
        "query_analysis_source_search_terms": ["configuration", "config"],
    }

    output = agent._source_search_node(state)

    assert output["source_search_needed"] is True
    assert output["source_search_status"] == "ok"
    assert output["source_evidence_status"] == "sufficient"
    assert output["code_references"][0].path == "app/config_loader.py"
    assert "load_configuration" in output["source_search_context"]
    diagnostics = output["source_evidence"]["diagnostics"]
    assert diagnostics["needed"] is True
    assert diagnostics["source_search_requested"] is True


def test_source_search_node_applies_request_local_source_budget_to_fake_searcher():
    snippet = SourceSnippet(
        path="app/services/rag_service.py",
        start_line=10,
        end_line=12,
        text="def ask():\n    return 'secret snippet'",
        kind="function",
        symbol="ask",
    )
    result = SourceSearchResult(
        True,
        "ok",
        context=snippet.context_block(),
        snippets=[snippet],
        diagnostics={"status": "ok"},
    )
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    searcher = CapturingSourceSearcher(result)
    agent.source_searcher = searcher
    state = {
        **_state("从源码看项目缺点在哪里"),
        **agent._intent_budget_gate_node(_state("从源码看项目缺点在哪里")),
    }

    output = agent._source_search_node(state)

    assert output["source_evidence_status"] == "sufficient"
    assert output["code_references"][0].id == "C1"
    assert output["code_references"][0].path == "app/services/rag_service.py"
    assert (
        "[C1] app/services/rag_service.py:10-12 ask" in output["source_search_context"]
    )
    limits = searcher.calls[0]["kwargs"]["limits"]
    assert limits.max_scanned_files <= 3000
    assert limits.max_candidate_files <= 20
    assert limits.max_snippets <= 5
    assert limits.max_context_chars <= 12000


def test_generate_payload_uses_merged_context_and_public_code_refs_without_snippet_text(
    monkeypatch,
):
    class FakeLLM:
        def __init__(self):
            self.messages = []

        def invoke(self, messages):
            self.messages = messages
            return SimpleNamespace(content="answer [C1]")

    fake_llm = FakeLLM()
    monkeypatch.setattr("agents.rag_agent.CONFIG.get_llm", lambda: fake_llm)
    agent = RAGAgent(mode="cite", use_cross_encoder=False)
    code_ref = agent._code_references_from_snippets(
        [
            SourceSnippet(
                path="app/main.py",
                start_line=1,
                end_line=2,
                text="def main():\n    return 'secret snippet'",
                kind="function",
                symbol="main",
            )
        ]
    )[0]
    state = {
        **_state("从源码看项目缺点在哪里"),
        "is_repo_related": True,
        "intent_type": "source",
        "doc_budget": "low",
        "source_budget": "high",
        "source_evidence_status": "sufficient",
        "source_search_context": "[C1] app/main.py:1-2 main\n\nFile: app/main.py:1-2\n```text\ndef main():\n    return 'secret snippet'\n```",
        "source_evidence": {
            "snippets": [],
            "context": "[C1] app/main.py:1-2 main\n\nFile: app/main.py:1-2\n```text\ndef main():\n    return 'secret snippet'\n```",
            "code_references": [code_ref],
            "budget": "high",
            "status": "sufficient",
            "diagnostics": {},
        },
        "merged_evidence": {},
        "code_references": [code_ref],
    }

    output = agent._generate_rag_node(state)

    assert output["answer"] == "answer [C1]"
    assert output["code_references"] == [code_ref]
    public_json = output["code_references"][0].model_dump(mode="json")
    assert public_json == {
        "id": "C1",
        "path": "app/main.py",
        "start_line": 1,
        "end_line": 2,
        "symbol": "main",
        "kind": "function",
        "branch": "",
        "source_branch": "",
        "commit": "",
    }
    assert "secret snippet" in fake_llm.messages[1].content
    assert "secret snippet" not in str(public_json)
