import logging
import os
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from agents.rag_agent import RAGAgent
from agents.rag_source_search import (
    SourceCodeSearcher,
    SourceSearchResult,
    SourceSearchLimits,
    should_search_source,
)


def test_source_search_trigger_is_code_specific():
    assert not should_search_source("What does this repository do?")
    assert should_search_source("Where is RAGService implemented?")
    assert should_search_source("app/services/rag_service.py")


def test_source_search_prefers_tree_sitter_symbol_snippet(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "app" / "services" / "rag_service.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "class RAGService:",
                "    def ask(self, question):",
                "        return question",
                "",
                "def unrelated():",
                "    return None",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search(
        "Where is RAGService implemented?",
        str(repo),
        repo_dir="github_owner_repo",
    )

    assert result.status == "ok"
    assert result.snippets[0].path == "app/services/rag_service.py"
    assert result.snippets[0].kind == "class"
    assert result.snippets[0].symbol == "RAGService"
    assert "class RAGService" in result.context


def test_source_search_uses_lexical_fallback_for_vue(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "web" / "src" / "Widget.vue"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "<script setup>",
                "function useWidget() {",
                "  return 'widget'",
                "}",
                "</script>",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search("Where is useWidget implemented?", str(repo))

    assert result.status == "ok"
    assert result.snippets[0].path == "web/src/Widget.vue"
    assert result.snippets[0].kind == "lexical"
    assert "function useWidget" in result.context


def test_source_search_skips_symlinked_source_files_outside_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside_secret.py"
    outside.write_text("class SecretLeak:\n    pass\n", encoding="utf-8")
    link = repo / "leak.py"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")

    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search("Where is SecretLeak implemented?", str(repo))

    assert result.status == "no_matches"
    assert "SecretLeak" not in result.context
    assert result.diagnostics["skipped_unsafe_files"] == 1


def test_source_search_missing_clone_downgrades_to_context_note():
    searcher = SourceCodeSearcher(SourceSearchLimits())

    result = searcher.search("Where is RAGService implemented?", None)

    assert result.status == "unavailable"
    assert result.needed is True
    assert "local cloned repository is unavailable" in result.context
    assert result.diagnostics["downgrade_reason"] == "local_clone_missing"


def test_source_search_generic_only_query_returns_no_query_terms_without_scan(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))

    def fail_collect(*_args, **_kwargs):
        raise AssertionError("generic-only queries must not scan source files")

    monkeypatch.setattr(searcher, "_collect_candidates", fail_collect)

    result = searcher.search("模块实现在哪里", str(repo))

    assert result.status == "no_query_terms"
    assert result.reason == "no_query_terms"
    assert result.diagnostics["raw_terms"] == ["模块实现在哪里"]
    assert result.diagnostics["effective_terms"] == []
    assert result.diagnostics["query_terms"] == 0
    assert result.diagnostics["status"] == "no_query_terms"


def test_source_search_english_generic_only_query_returns_no_query_terms(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))

    def fail_collect(*_args, **_kwargs):
        raise AssertionError("generic-only queries must not scan source files")

    monkeypatch.setattr(searcher, "_collect_candidates", fail_collect)

    result = searcher.search("Where is the module implementation?", str(repo))

    assert result.status == "no_query_terms"
    assert result.diagnostics["effective_terms"] == []
    assert result.diagnostics["query_terms"] == 0


def test_source_search_weak_only_query_terms_do_not_scan_without_rewrite(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))

    def fail_collect(*_args, **_kwargs):
        raise AssertionError("weak-only queries must not scan source files")

    monkeypatch.setattr(searcher, "_collect_candidates", fail_collect)

    result = searcher.search("Where is the service implemented?", str(repo))

    assert result.status == "no_query_terms"
    assert result.reason == "weak_query_terms"
    assert result.diagnostics["term_strength"] == "weak"
    assert result.diagnostics["effective_terms"] == ["service"]
    assert result.diagnostics["search_terms"] == []


def test_source_search_expands_chinese_business_terms(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "auth" / "login.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "def login_user(username, password):",
                "    return username, password",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search("登录模块在哪里实现", str(repo))

    assert result.status == "ok"
    assert result.snippets[0].path == "auth/login.py"
    assert "login" in result.diagnostics["effective_terms"]
    assert "登录" in result.diagnostics["effective_terms"]
    assert "模块" not in result.diagnostics["effective_terms"]
    assert "def login_user" in result.context


def test_source_search_expands_repo_task_domain_terms(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "app" / "services" / "repo_clone.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "def clone_repository_task(repo_url):",
                "    return repo_url",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search("仓库克隆任务在哪里实现", str(repo))

    assert result.status == "ok"
    assert result.snippets[0].path == "app/services/repo_clone.py"
    assert "clone" in result.diagnostics["effective_terms"]
    assert "task" in result.diagnostics["effective_terms"]
    assert "仓库" not in result.diagnostics["effective_terms"]
    assert "def clone_repository_task" in result.context


def test_source_search_rewrite_terms_are_filtered_before_scanning(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))

    def fail_collect(*_args, **_kwargs):
        raise AssertionError("generic rewrite terms must not scan source files")

    monkeypatch.setattr(searcher, "_collect_candidates", fail_collect)

    result = searcher.search(
        "Where is the module implementation?",
        str(repo),
        rewrite_terms=["module", "implementation", "where"],
    )

    assert result.status == "no_query_terms"
    assert result.diagnostics["effective_terms"] == []
    assert result.diagnostics["search_terms"] == []


def test_source_search_rejected_rewrite_terms_are_diagnostics_only_without_scan(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))

    def fail_collect(*_args, **_kwargs):
        raise AssertionError("rejected rewrite terms must not scan source files")

    monkeypatch.setattr(searcher, "_collect_candidates", fail_collect)

    result = searcher.search(
        "Where is the module implementation?",
        str(repo),
        rewrite_terms=["please", "relevant", "the", "and", "query"],
    )

    assert result.status == "no_query_terms"
    assert result.diagnostics["rejected_terms"] == [
        "relevant",
        "please",
        "query",
        "and",
        "the",
    ]
    for rejected in result.diagnostics["rejected_terms"]:
        assert rejected not in result.diagnostics["raw_terms"]
    assert result.diagnostics["effective_terms"] == []
    assert result.diagnostics["search_terms"] == []


def test_source_search_rewrite_terms_participate_in_normal_search(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "billing" / "refund_service.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "def process_refund(order_id):",
                "    return order_id",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search(
        "Where is the module implementation?",
        str(repo),
        rewrite_terms=["refund"],
    )

    assert result.status == "ok"
    assert result.snippets[0].path == "billing/refund_service.py"
    assert "refund" in result.diagnostics["effective_terms"]
    assert "refund" in result.diagnostics["search_terms"]
    assert "def process_refund" in result.context


def test_source_search_weak_terms_do_not_participate_in_scoring(tmp_path):
    repo = tmp_path / "repo"
    weak_only = repo / "billing" / "service.py"
    strong_match = repo / "billing" / "refund.py"
    weak_only.parent.mkdir(parents=True)
    weak_only.write_text(
        "\n".join(
            [
                "class BillingService:",
                "    def process(self):",
                "        return 'service'",
            ]
        ),
        encoding="utf-8",
    )
    strong_match.write_text(
        "\n".join(
            [
                "def process_refund(order_id):",
                "    return order_id",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search(
        "Where is the service implemented?",
        str(repo),
        rewrite_terms=["refund"],
        rewrite_status="used",
    )

    assert result.status == "ok"
    assert set(result.diagnostics["effective_terms"]) == {"refund", "service"}
    assert result.diagnostics["weak_terms"] == ["service"]
    assert result.diagnostics["search_terms"] == ["refund"]
    assert result.snippets[0].path == "billing/refund.py"


def test_source_search_logs_timing_breakdown_without_raw_snippets(tmp_path, caplog):
    repo = tmp_path / "repo"
    source = repo / "app" / "services" / "rag_service.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "class RAGService:",
                "    def ask(self, question):",
                "        return question",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    with caplog.at_level(logging.INFO, logger="agents.rag_source_search"):
        result = searcher.search("Where is RAGService implemented?", str(repo))

    for key in [
        "total_ms",
        "intent_ms",
        "walk_ms",
        "stat_ms",
        "read_ms",
        "score_ms",
        "parse_ms",
        "symbol_ms",
        "lexical_ms",
        "format_ms",
    ]:
        assert key in result.diagnostics
    assert "timing_ms=total:" in caplog.text
    assert "read:" in caplog.text
    assert "parse:" in caplog.text
    assert "rewrite_status=not_attempted" in caplog.text
    assert "rewrite_terms=" in caplog.text
    assert "raw_terms=" in caplog.text
    assert "rejected_terms=" in caplog.text
    assert "expanded_terms=" in caplog.text
    assert "effective_terms=" in caplog.text
    assert result.diagnostics["status"] == "ok"
    assert "ragservice" in result.diagnostics["effective_terms"]
    assert "class RAGService" not in caplog.text


def test_source_search_summary_logs_rewrite_status_and_terms(tmp_path, caplog):
    repo = tmp_path / "repo"
    source = repo / "billing" / "refund_service.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "class RefundService:",
                "    def process_refund(self):",
                "        return 'ok'",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    with caplog.at_level(logging.INFO, logger="agents.rag_source_search"):
        result = searcher.search(
            "Where is the service implemented?",
            str(repo),
            rewrite_terms=["refund"],
            rewrite_status="used",
        )

    assert result.status == "ok"
    assert result.diagnostics["rewrite_status"] == "used"
    assert result.diagnostics["rewrite_terms"] == ["refund"]
    assert "rejected_terms" in result.diagnostics
    assert "rewrite_status=used" in caplog.text
    assert "rewrite_terms=['refund']" in caplog.text
    assert "class RefundService" not in caplog.text


def test_rag_rewrite_node_logs_status_and_timing(monkeypatch, caplog):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    monkeypatch.setattr(agent, "_invoke_llm", lambda _prompt: "Where is RAGService?")

    with caplog.at_level(logging.INFO, logger="agents.rag_agent"):
        output = agent._rewrite_node(_source_search_state("Where is it?"))

    assert output["question"] == "Where is RAGService?"
    assert "rag_rewrite status=ok" in caplog.text
    assert "changed=True" in caplog.text
    assert "elapsed_ms=" in caplog.text


def test_rag_generation_uses_source_context_without_exposing_code_references(
    monkeypatch,
):
    class FakeLLM:
        def __init__(self):
            self.messages = []

        def invoke(self, messages):
            self.messages = messages
            return SimpleNamespace(content="answer")

    fake_llm = FakeLLM()
    monkeypatch.setattr("agents.rag_agent.CONFIG.get_llm", lambda: fake_llm)
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    doc = Document(
        page_content="wiki context",
        metadata={
            "source_path": "README.md",
            "source_title": "Readme",
            "doc_mode": "sub",
        },
    )

    output = agent._generate_rag_node(
        {
            "messages": [],
            "question": "Where is it implemented?",
            "original_question": "Where is it implemented?",
            "documents": [doc],
            "accumulated_docs": [(doc, 0.9, 0)],
            "answer": "",
            "is_sufficient": True,
            "retrieval_count": 1,
            "is_repo_related": True,
            "repo_name": "github:owner/repo",
            "repo_dir": "github_owner_repo",
            "source_repo_path": None,
            "source_search_needed": True,
            "source_search_context": "File: app/main.py:1-3\n```text\n1: def main():\n```",
            "source_search_status": "ok",
        }
    )

    assert output["documents"] == [doc]
    assert "Direct source-code context" in fake_llm.messages[1].content
    assert "app/main.py:1-3" in fake_llm.messages[1].content
    assert "README.md" in [
        ref.path for ref in agent._extract_references_from_docs([doc])
    ]


def _source_search_state(question, *, messages=None):
    return {
        "messages": messages or [],
        "question": question,
        "original_question": question,
        "documents": [],
        "accumulated_docs": [],
        "answer": "",
        "thinking": "",
        "is_sufficient": True,
        "retrieval_count": 1,
        "is_repo_related": True,
        "repo_name": "github:owner/repo",
        "repo_dir": "github_owner_repo",
        "source_repo_path": None,
        "source_search_needed": False,
        "source_search_context": "",
        "source_search_status": "not_run",
    }


class CapturingSourceSearcher:
    def __init__(self, status="ok"):
        self.status = status
        self.real = SourceCodeSearcher(SourceSearchLimits())
        self.calls = []

    def analyze_query_terms(self, *args, **kwargs):
        return self.real.analyze_query_terms(*args, **kwargs)

    def search(self, *args, **kwargs):
        self.calls.append({"args": args, "kwargs": kwargs})
        return SourceSearchResult(
            True,
            self.status,
            context="source context",
            diagnostics={"status": self.status},
        )


def test_source_search_node_does_not_rewrite_strong_identifier_question(
    monkeypatch, caplog
):
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    searcher = CapturingSourceSearcher()
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )

    with caplog.at_level(logging.INFO, logger="agents.rag_agent"):
        output = agent._source_search_node(
            _source_search_state("Where is RAGService implemented?")
        )

    assert output["source_search_status"] == "ok"
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == []
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "skipped"
    assert "rewrite=skipped" in output["messages"][-1].content
    assert "rag_source_rewrite status=skipped reason=local_terms_strong" in caplog.text


def test_source_search_node_keeps_rag_rewrite_for_source_intent_question(
    monkeypatch,
):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    searcher = CapturingSourceSearcher()
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )
    state = _source_search_state("Where is RepositoryMap implemented?")
    state["original_question"] = "Where is RAGService implemented?"

    output = agent._source_search_node(state)

    assert output["source_search_status"] == "ok"
    assert searcher.calls[0]["kwargs"]["rewritten_question"] == (
        "Where is RepositoryMap implemented?"
    )
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == []
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "skipped"
    assert "rewrite=skipped" in output["messages"][-1].content


def test_source_search_node_does_not_rewrite_effective_chinese_business_terms(
    monkeypatch,
):
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    searcher = CapturingSourceSearcher()
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )

    output = agent._source_search_node(_source_search_state("登录模块在哪里实现"))

    assert output["source_search_status"] == "ok"
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == []
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "skipped"
    assert "rewrite=skipped" in output["messages"][-1].content


def test_source_search_node_rewrites_weak_terms_after_source_intent(
    monkeypatch, caplog
):
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    searcher = CapturingSourceSearcher()
    agent.source_searcher = searcher
    prompts = []

    def fake_invoke(prompt):
        prompts.append(prompt.content)
        return '{"query": "refund payment", "terms": ["refund", "payment"]}'

    monkeypatch.setattr(agent, "_invoke_llm", fake_invoke)

    with caplog.at_level(logging.INFO, logger="agents.rag_agent"):
        output = agent._source_search_node(
            _source_search_state(
                "Where is the service implemented?",
                messages=[
                    HumanMessage(content="How does refund work?"),
                    AIMessage(content="It is handled by the payment flow."),
                ],
            )
        )

    assert prompts
    assert "How does refund work?" in prompts[0]
    assert 'Only the "terms" array is used for retrieval' in prompts[0]
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == ["refund", "payment"]
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "used"
    assert searcher.calls[0]["kwargs"]["rewritten_question"] == (
        "Where is the service implemented?"
    )
    assert "rewrite=used" in output["messages"][-1].content
    assert "rag_source_rewrite status=attempted" in caplog.text
    assert "rag_source_rewrite status=used" in caplog.text


def test_source_search_node_does_not_rewrite_general_repository_question(
    monkeypatch, caplog
):
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    searcher = CapturingSourceSearcher(status="skipped")
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )

    with caplog.at_level(logging.INFO, logger="agents.rag_agent"):
        output = agent._source_search_node(
            _source_search_state("What does this repository do?")
        )

    assert output["source_search_status"] == "skipped"
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == []
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "skipped"
    assert "rewrite=skipped" in output["messages"][-1].content
    assert (
        "rag_source_rewrite status=skipped reason=source_search_not_requested"
        in caplog.text
    )


def test_source_search_node_ignores_rag_rewrite_for_general_original_question(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))
    agent.source_searcher = searcher
    captured_search_kwargs = []
    real_search = searcher.search

    def guarded_search(question, source_repo_path, **kwargs):
        captured_search_kwargs.append(kwargs)
        return real_search(question, source_repo_path, **kwargs)

    monkeypatch.setattr(searcher, "search", guarded_search)
    monkeypatch.setattr(
        searcher,
        "_collect_candidates",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("general original question must not scan source files")
        ),
    )
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )
    state = _source_search_state("Where is RAGService implemented?")
    state["original_question"] = "What does this repository do?"
    state["source_repo_path"] = str(repo)

    output = agent._source_search_node(state)

    assert output["source_search_needed"] is False
    assert output["source_search_status"] == "skipped"
    assert captured_search_kwargs[0]["rewritten_question"] == ""
    assert captured_search_kwargs[0]["rewrite_status"] == "skipped"
    assert "rewrite=skipped" in output["messages"][-1].content


def test_source_search_node_rewrite_failure_downgrades_without_scanning(
    tmp_path, monkeypatch, caplog
):
    repo = tmp_path / "repo"
    repo.mkdir()
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))
    agent.source_searcher = searcher
    monkeypatch.setattr(
        searcher,
        "_collect_candidates",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("rewrite failure must not scan weak source queries")
        ),
    )
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(ValueError("bad rewrite")),
    )
    state = _source_search_state("Where is the service implemented?")
    state["source_repo_path"] = str(repo)

    with caplog.at_level(logging.INFO, logger="agents.rag_agent"):
        output = agent._source_search_node(state)

    assert output["source_search_status"] == "no_query_terms"
    assert "rewrite=failed" in output["messages"][-1].content
    assert "reason=weak_query_terms" in output["messages"][-1].content
    assert "rag_source_rewrite status=failed reason=ValueError" in caplog.text


def test_source_search_node_ignores_rewrite_query_without_effective_terms(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))
    agent.source_searcher = searcher
    monkeypatch.setattr(
        searcher,
        "_collect_candidates",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("rewrite query without effective terms must not scan")
        ),
    )
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: '{"query": "service implementation", "terms": ["service"]}',
    )
    state = _source_search_state("Where is the service implemented?")
    state["source_repo_path"] = str(repo)

    output = agent._source_search_node(state)

    assert output["source_search_status"] == "no_query_terms"
    assert "rewrite=empty" in output["messages"][-1].content
    assert "reason=weak_query_terms" in output["messages"][-1].content


def test_source_search_rewrite_parser_deduplicates_and_truncates_terms():
    payload = RAGAgent._parse_source_search_rewrite(
        """
        ```json
        {
          "query": "refund payment service",
          "terms": [
            " refund ",
            "refund",
            "",
            123,
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "payment",
            "extra1",
            "extra2",
            "extra3",
            "extra4",
            "extra5",
            "extra6",
            "extra7",
            "extra8",
            "extra9",
            "extra10"
          ]
        }
        ```
        """
    )

    assert payload["query"] == "refund payment service"
    assert payload["terms"] == [
        "refund",
        "123",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "payment",
        "extra1",
        "extra2",
        "extra3",
        "extra4",
        "extra5",
        "extra6",
        "extra7",
        "extra8",
    ]
