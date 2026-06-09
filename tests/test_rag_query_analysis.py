import logging

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agents.rag_agent import RAGAgent, RAGQueryAnalysis, RAGQueryAnalysisInvocation


def _state(question="Where is RAGAgent implemented?"):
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
        "is_repo_related": False,
        "repo_name": "github:owner/repo",
        "repo_dir": "github_owner_repo",
        "source_repo_path": None,
        "source_search_needed": False,
        "source_search_context": "",
        "source_search_status": "not_run",
        "query_analysis_status": "not_run",
        "query_analysis_reason": "",
        "query_analysis_source_search_terms": [],
        "clarification_needed": False,
        "clarification_question": "",
        "clarification_reason": "",
    }


def _start_targets(agent):
    return [
        edge.target
        for edge in agent.app.get_graph().edges
        if edge.source == "__start__"
    ]


def test_fast_graph_does_not_register_query_analysis():
    agent = RAGAgent(mode="fast", use_cross_encoder=False)

    assert "query_analysis" not in agent.app.get_graph().nodes
    assert _start_targets(agent) == ["check_intent"]


@pytest.mark.parametrize("mode", ["smart", "cite"])
def test_smart_and_cite_graph_enter_query_analysis(mode):
    agent = RAGAgent(mode=mode, use_cross_encoder=False)

    assert "query_analysis" in agent.app.get_graph().nodes
    assert _start_targets(agent) == ["query_analysis"]
    query_edges = {
        (edge.target, edge.data)
        for edge in agent.app.get_graph().edges
        if edge.source == "query_analysis"
    }
    assert query_edges == {
        ("intent_budget_gate", "intent_gate"),
        ("clarify", "clarify"),
        ("generate_direct", "direct"),
        ("check_intent", "legacy"),
    }


def test_query_analysis_route_is_status_first():
    assert (
        RAGAgent._route_after_query_analysis(
            {"query_analysis_status": "failed", "is_repo_related": False}
        )
        == "legacy"
    )
    assert (
        RAGAgent._route_after_query_analysis(
            {"query_analysis_status": "ok", "is_repo_related": True}
        )
        == "intent_gate"
    )
    assert (
        RAGAgent._route_after_query_analysis(
            {"query_analysis_status": "ok", "is_repo_related": False}
        )
        == "direct"
    )
    assert (
        RAGAgent._route_after_query_analysis(
            {
                "query_analysis_status": "ok",
                "is_repo_related": False,
                "clarification_needed": True,
            }
        )
        == "direct"
    )
    assert (
        RAGAgent._route_after_query_analysis(
            {
                "query_analysis_status": "ok",
                "is_repo_related": True,
                "clarification_needed": True,
            }
        )
        == "clarify"
    )
    assert RAGAgent._route_after_query_analysis({"is_repo_related": True}) == "legacy"


def test_query_analysis_node_success_rewrites_repository_retrieval_query(
    monkeypatch, caplog
):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    monkeypatch.setattr(
        agent,
        "_invoke_query_analysis_with_outcome",
        lambda _prompt: RAGQueryAnalysisInvocation(
            analysis=RAGQueryAnalysis(
                is_repo_related=True,
                doc_retrieval_query=" RAGAgent structured routing ",
                source_search_terms=["RAGAgent", "rag_agent.py"],
                reason="repo question",
            ),
            outcome="test_success",
        ),
    )

    with caplog.at_level(logging.INFO, logger="agents.rag_agent"):
        output = agent._query_analysis_node(_state())

    assert output["query_analysis_status"] == "ok"
    assert output["is_repo_related"] is True
    assert output["question"] == "RAGAgent structured routing"
    assert output["original_question"] == "Where is RAGAgent implemented?"
    assert output["query_analysis_source_search_terms"] == [
        "RAGAgent",
        "rag_agent.py",
    ]
    assert "source_term_values=['RAGAgent', 'rag_agent.py']" in caplog.text


def test_query_analysis_node_success_keeps_non_repo_question_unchanged(monkeypatch):
    agent = RAGAgent(mode="cite", use_cross_encoder=False)
    monkeypatch.setattr(
        agent,
        "_invoke_query_analysis_with_outcome",
        lambda _prompt: RAGQueryAnalysisInvocation(
            analysis=RAGQueryAnalysis(
                is_repo_related=False,
                doc_retrieval_query="",
                source_search_terms=["ignored"],
                reason="outside repo",
            ),
            outcome="test_success",
        ),
    )

    output = agent._query_analysis_node(_state("What is Python?"))

    assert output["query_analysis_status"] == "ok"
    assert output["is_repo_related"] is False
    assert output["clarification_needed"] is False
    assert "question" not in output
    assert RAGAgent._route_after_query_analysis(output) == "direct"


def test_query_analysis_node_failure_routes_to_legacy_without_mutating_question(
    monkeypatch, caplog
):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    monkeypatch.setattr(
        agent,
        "_invoke_query_analysis_with_outcome",
        lambda _prompt: (_ for _ in ()).throw(ValueError("bad planner")),
    )

    with caplog.at_level(logging.WARNING, logger="agents.rag_agent"):
        output = agent._query_analysis_node(_state())

    assert output["query_analysis_status"] == "failed"
    assert output["query_analysis_source_search_terms"] == []
    assert "question" not in output
    assert RAGAgent._route_after_query_analysis(output) == "legacy"
    assert "rag_query_analysis status=failed fallback=legacy" in caplog.text


def test_invoke_query_analysis_accepts_native_structured_output(monkeypatch):
    class StructuredLLM:
        def invoke(self, _messages):
            return {
                "parsed": RAGQueryAnalysis(
                    is_repo_related=True,
                    doc_retrieval_query="RAGAgent routing",
                    source_search_terms=["RAGAgent"],
                    reason="ok",
                ),
                "parsing_error": None,
            }

    class FakeLLM:
        def with_structured_output(self, schema, include_raw=False):
            assert schema is RAGQueryAnalysis
            assert include_raw is True
            return StructuredLLM()

        def invoke(self, _messages):
            raise AssertionError("json fallback not expected")

    monkeypatch.setattr(
        "agents.rag_agent.CONFIG.LLM_SUPPORTS_STRUCTURED_OUTPUT", True, raising=False
    )
    monkeypatch.setattr("agents.rag_agent.CONFIG.get_llm", lambda: FakeLLM())
    agent = RAGAgent(mode="smart", use_cross_encoder=False)

    invocation = agent._invoke_query_analysis_with_outcome(
        agent._create_query_analysis_prompt("question", "repo", "")
    )

    assert invocation.analysis.doc_retrieval_query == "RAGAgent routing"
    assert invocation.outcome == "native_structured_success"
    assert (
        agent._invoke_query_analysis_with_outcome(
            agent._create_query_analysis_prompt("question", "repo", "")
        ).analysis.doc_retrieval_query
        == "RAGAgent routing"
    )
    assert not hasattr(agent, "_last_query_analysis_outcome")


def test_invoke_query_analysis_recovers_native_failure_with_json(monkeypatch):
    class FakeLLM:
        def with_structured_output(self, _schema, include_raw=False):
            raise RuntimeError("native failed")

        def invoke(self, _messages):
            return AIMessage(
                content=(
                    '{"is_repo_related": true, '
                    '"doc_retrieval_query": "RAGAgent routing", '
                    '"source_search_terms": ["RAGAgent"], '
                    '"reason": "ok"}'
                )
            )

    monkeypatch.setattr(
        "agents.rag_agent.CONFIG.LLM_SUPPORTS_STRUCTURED_OUTPUT", True, raising=False
    )
    monkeypatch.setattr("agents.rag_agent.CONFIG.get_llm", lambda: FakeLLM())
    agent = RAGAgent(mode="smart", use_cross_encoder=False)

    invocation = agent._invoke_query_analysis_with_outcome(
        agent._create_query_analysis_prompt("question", "repo", "")
    )

    assert invocation.analysis.doc_retrieval_query == "RAGAgent routing"
    assert invocation.outcome == "json_fallback_success"


def test_invoke_query_analysis_recovers_invalid_native_content_with_json(monkeypatch):
    class StructuredLLM:
        def invoke(self, _messages):
            return {
                "parsed": RAGQueryAnalysis(
                    is_repo_related=True,
                    doc_retrieval_query="",
                    source_search_terms=[],
                    reason="missing retrieval query",
                ),
                "parsing_error": None,
            }

    class FakeLLM:
        def with_structured_output(self, _schema, include_raw=False):
            return StructuredLLM()

        def invoke(self, _messages):
            return AIMessage(
                content=(
                    '{"is_repo_related": true, '
                    '"doc_retrieval_query": "RAGAgent routing", '
                    '"source_search_terms": ["RAGAgent"], '
                    '"reason": "json recovered"}'
                )
            )

    monkeypatch.setattr(
        "agents.rag_agent.CONFIG.LLM_SUPPORTS_STRUCTURED_OUTPUT", True, raising=False
    )
    monkeypatch.setattr("agents.rag_agent.CONFIG.get_llm", lambda: FakeLLM())
    agent = RAGAgent(mode="smart", use_cross_encoder=False)

    invocation = agent._invoke_query_analysis_with_outcome(
        agent._create_query_analysis_prompt("question", "repo", "")
    )

    assert invocation.analysis.doc_retrieval_query == "RAGAgent routing"
    assert invocation.outcome == "json_fallback_success"


def test_query_analysis_skips_native_structured_output_when_capability_disabled(
    monkeypatch,
):
    class FakeLLM:
        def with_structured_output(self, _schema, include_raw=False):
            raise AssertionError("native structured output should be skipped")

        def invoke(self, _messages):
            return AIMessage(
                content=(
                    '{"is_repo_related": false, "doc_retrieval_query": "", '
                    '"source_search_terms": [], "reason": "outside"}'
                )
            )

    monkeypatch.setattr("agents.rag_agent.CONFIG.LLM_PLATFORM", "glm", raising=False)
    monkeypatch.setattr(
        "agents.rag_agent.CONFIG.LLM_SUPPORTS_STRUCTURED_OUTPUT", False, raising=False
    )
    monkeypatch.setattr("agents.rag_agent.CONFIG.get_llm", lambda: FakeLLM())
    agent = RAGAgent(mode="smart", use_cross_encoder=False)

    invocation = agent._invoke_query_analysis_with_outcome(
        agent._create_query_analysis_prompt("question", "repo", "")
    )

    assert invocation.analysis.is_repo_related is False
    assert invocation.outcome == "json_success"


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "{}",
        (
            '{"is_repo_related": true, "doc_retrieval_query": "", '
            '"source_search_terms": [], "reason": "missing query"}'
        ),
        (
            '{"is_repo_related": "yes", "doc_retrieval_query": "query", '
            '"source_search_terms": [], "reason": "wrong type"}'
        ),
        (
            '{"is_repo_related": true, "doc_retrieval_query": "query", '
            '"source_search_terms": []}'
        ),
    ],
)
def test_invalid_query_analysis_payloads_fail_whole_step(content):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)

    with pytest.raises(Exception):
        analysis = agent._parse_query_analysis_json(content)
        agent._normalize_query_analysis(analysis)


def test_query_analysis_payload_accepts_optional_clarify_fields():
    analysis = RAGAgent._parse_query_analysis_json(
        '{"is_repo_related": true, '
        '"doc_retrieval_query": "", '
        '"source_search_terms": [], '
        '"reason": "ambiguous", '
        '"needs_clarification": true, '
        '"clarification_question": "Which flow?"}'
    )
    normalized = RAGAgent._normalize_query_analysis(analysis)

    assert normalized.needs_clarification is True
    assert normalized.clarification_question == "Which flow?"
    assert normalized.doc_retrieval_query == ""


def test_query_analysis_payload_rejects_unknown_clarify_fields():
    with pytest.raises(ValueError, match="invalid_query_analysis_keys"):
        RAGAgent._parse_query_analysis_json(
            '{"is_repo_related": true, '
            '"doc_retrieval_query": "query", '
            '"source_search_terms": [], '
            '"reason": "ok", '
            '"needs_clarification": false, '
            '"clarification_question": "", '
            '"confidence": 0.5}'
        )


def test_query_analysis_node_uses_llm_clarification_when_allowed(monkeypatch):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    monkeypatch.setattr(
        agent,
        "_invoke_query_analysis_with_outcome",
        lambda _prompt: RAGQueryAnalysisInvocation(
            analysis=RAGQueryAnalysis(
                is_repo_related=True,
                doc_retrieval_query="",
                source_search_terms=[],
                needs_clarification=True,
                clarification_question="请说明具体流程。",
                reason="ambiguous flow",
            ),
            outcome="test_success",
        ),
    )

    output = agent._query_analysis_node(_state("这个流程怎么实现"))

    assert output["clarification_needed"] is True
    assert output["clarification_question"] == "请说明具体流程。"
    assert output["clarification_reason"] == "llm_needs_clarification"
    assert "question" not in output
    assert RAGAgent._route_after_query_analysis(output) == "clarify"


def test_query_analysis_node_heuristic_clarifies_empty_history(monkeypatch):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    monkeypatch.setattr(
        agent,
        "_invoke_query_analysis_with_outcome",
        lambda _prompt: RAGQueryAnalysisInvocation(
            analysis=RAGQueryAnalysis(
                is_repo_related=True,
                doc_retrieval_query="这个流程怎么实现",
                source_search_terms=[],
                reason="repo question",
            ),
            outcome="test_success",
        ),
    )

    output = agent._query_analysis_node(_state("这个流程怎么实现"))

    assert output["clarification_needed"] is True
    assert "不能确定" in output["clarification_question"]
    assert "具体文件" in output["clarification_question"]
    assert output["clarification_reason"] == "ambiguous_reference_no_history"
    assert RAGAgent._route_after_query_analysis(output) == "clarify"


def test_query_analysis_node_does_not_heuristically_clarify_with_history(monkeypatch):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    monkeypatch.setattr(
        agent,
        "_invoke_query_analysis_with_outcome",
        lambda _prompt: RAGQueryAnalysisInvocation(
            analysis=RAGQueryAnalysis(
                is_repo_related=True,
                doc_retrieval_query="payment flow implementation",
                source_search_terms=[],
                reason="history resolved",
            ),
            outcome="test_success",
        ),
    )
    state = _state("这个流程怎么实现")
    state["messages"] = [HumanMessage(content="上文讨论的是支付流程。")]

    output = agent._query_analysis_node(state)

    assert output["clarification_needed"] is False
    assert output["question"] == "payment flow implementation"
    assert RAGAgent._route_after_query_analysis(output) == "intent_gate"


def test_query_analysis_node_does_not_clarify_when_terms_exist(monkeypatch):
    agent = RAGAgent(mode="cite", use_cross_encoder=False)
    monkeypatch.setattr(
        agent,
        "_invoke_query_analysis_with_outcome",
        lambda _prompt: RAGQueryAnalysisInvocation(
            analysis=RAGQueryAnalysis(
                is_repo_related=True,
                doc_retrieval_query="RAGAgent flow",
                source_search_terms=["RAGAgent"],
                needs_clarification=True,
                clarification_question="Which flow?",
                reason="ambiguous but has terms",
            ),
            outcome="test_success",
        ),
    )

    output = agent._query_analysis_node(_state("这个流程怎么实现"))

    assert output["clarification_needed"] is False
    assert output["question"] == "RAGAgent flow"
    assert RAGAgent._route_after_query_analysis(output) == "intent_gate"


def test_query_analysis_node_does_not_clarify_broad_doc_question(monkeypatch):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    monkeypatch.setattr(
        agent,
        "_invoke_query_analysis_with_outcome",
        lambda _prompt: RAGQueryAnalysisInvocation(
            analysis=RAGQueryAnalysis(
                is_repo_related=True,
                doc_retrieval_query="project structure",
                source_search_terms=[],
                needs_clarification=True,
                clarification_question="Which module?",
                reason="broad question",
            ),
            outcome="test_success",
        ),
    )

    output = agent._query_analysis_node(_state("项目结构是什么"))

    assert output["clarification_needed"] is False
    assert output["question"] == "project structure"
    assert RAGAgent._route_after_query_analysis(output) == "intent_gate"
