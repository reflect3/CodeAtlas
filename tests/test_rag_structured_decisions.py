import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from agents.rag_agent import (
    RAGAgent,
    RAGDocumentSufficiencyDecision,
    RAGIntentCheckDecision,
    RetrievalCandidate,
)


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
        "intent_gate_status": "ok",
        "intent_type": "doc",
        "wiki_max_rounds": 3,
        "wiki_judge_max_calls": 3,
        "wiki_retrieval_rounds": 1,
        "wiki_judge_calls": 0,
    }


def _state_with_doc(question="Where is RAGAgent implemented?"):
    state = _state(question)
    doc = Document(
        page_content="RAGAgent is implemented in agents/rag_agent.py",
        metadata={"source_path": "agents/rag_agent.py"},
    )
    state["accumulated_docs"] = [
        RetrievalCandidate(
            document=doc,
            raw_score=0.9,
            retriever="dense",
            round_num=0,
            rank=1,
            identity=RAGAgent._get_doc_source(doc),
        )
    ]
    return state


def test_intent_check_accepts_native_structured_output(monkeypatch, caplog):
    class StructuredLLM:
        def invoke(self, _messages):
            return {
                "parsed": RAGIntentCheckDecision(
                    is_repo_related=True,
                    reason="repo question",
                ),
                "parsing_error": None,
            }

    class FakeLLM:
        def with_structured_output(self, schema, include_raw=False):
            assert schema is RAGIntentCheckDecision
            assert include_raw is True
            return StructuredLLM()

        def invoke(self, _messages):
            raise AssertionError("json fallback not expected")

    monkeypatch.setattr(
        "agents.rag_agent.CONFIG.LLM_SUPPORTS_STRUCTURED_OUTPUT", True, raising=False
    )
    monkeypatch.setattr("agents.rag_agent.CONFIG.get_llm", lambda: FakeLLM())
    agent = RAGAgent(mode="fast", use_cross_encoder=False)

    with caplog.at_level("INFO", logger="agents.rag_agent"):
        output = agent._check_intent_node(_state())

    assert output["is_repo_related"] is True
    assert "rag_intent_check status=ok outcome=native_structured_success" in caplog.text


def test_intent_check_recovers_native_failure_with_json(monkeypatch, caplog):
    class FakeLLM:
        def with_structured_output(self, _schema, include_raw=False):
            raise RuntimeError("native failed")

        def invoke(self, _messages):
            return AIMessage(
                content='{"is_repo_related": false, "reason": "outside"}'
            )

    monkeypatch.setattr(
        "agents.rag_agent.CONFIG.LLM_SUPPORTS_STRUCTURED_OUTPUT", True, raising=False
    )
    monkeypatch.setattr("agents.rag_agent.CONFIG.get_llm", lambda: FakeLLM())
    agent = RAGAgent(mode="fast", use_cross_encoder=False)

    with caplog.at_level("INFO", logger="agents.rag_agent"):
        output = agent._check_intent_node(_state("What is Python?"))

    assert output["is_repo_related"] is False
    assert "rag_intent_check status=ok outcome=json_fallback_success" in caplog.text


def test_intent_check_rejects_plain_text_yes_substring(monkeypatch, caplog):
    class FakeLLM:
        def with_structured_output(self, _schema, include_raw=False):
            raise AssertionError("native structured output should be skipped")

        def invoke(self, _messages):
            return AIMessage(
                content="No, this is outside the repo. Do not answer yes."
            )

    monkeypatch.setattr(
        "agents.rag_agent.CONFIG.LLM_SUPPORTS_STRUCTURED_OUTPUT", False, raising=False
    )
    monkeypatch.setattr("agents.rag_agent.CONFIG.get_llm", lambda: FakeLLM())
    agent = RAGAgent(mode="fast", use_cross_encoder=False)

    with caplog.at_level("WARNING", logger="agents.rag_agent"):
        output = agent._check_intent_node(_state("What is Python?"))

    assert output["is_repo_related"] is False
    assert "rag_intent_check status=failed fallback=direct" in caplog.text


def test_document_sufficiency_accepts_json_boolean_false(monkeypatch, caplog):
    class FakeLLM:
        def invoke(self, _messages):
            return AIMessage(
                content='{"is_sufficient": false, "reason": "missing details"}'
            )

    monkeypatch.setattr(
        "agents.rag_agent.CONFIG.LLM_SUPPORTS_STRUCTURED_OUTPUT", False, raising=False
    )
    monkeypatch.setattr("agents.rag_agent.CONFIG.get_llm", lambda: FakeLLM())
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    monkeypatch.setattr(agent, "_select_final_documents", lambda *_args: [])
    monkeypatch.setattr(agent, "_build_context_from_docs", lambda _docs: "wiki context")

    with caplog.at_level("INFO", logger="agents.rag_agent"):
        output = agent._judge_node(_state_with_doc())

    assert output["is_sufficient"] is False
    assert output["wiki_judge_calls"] == 1
    assert "rag_judge status=ok outcome=json_success" in caplog.text


def test_document_sufficiency_rejects_insufficient_substring_false_positive(
    monkeypatch, caplog
):
    class FakeLLM:
        def invoke(self, _messages):
            return AIMessage(content="No, the context is insufficient.")

    monkeypatch.setattr(
        "agents.rag_agent.CONFIG.LLM_SUPPORTS_STRUCTURED_OUTPUT", False, raising=False
    )
    monkeypatch.setattr("agents.rag_agent.CONFIG.get_llm", lambda: FakeLLM())
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    monkeypatch.setattr(agent, "_select_final_documents", lambda *_args: [])
    monkeypatch.setattr(agent, "_build_context_from_docs", lambda _docs: "wiki context")

    with caplog.at_level("WARNING", logger="agents.rag_agent"):
        output = agent._judge_node(_state_with_doc())

    assert output["is_sufficient"] is False
    assert output["wiki_judge_calls"] == 1
    assert "rag_judge status=failed fallback=insufficient" in caplog.text


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "{}",
        '{"is_repo_related": "yes", "reason": "wrong type"}',
        '{"is_repo_related": true}',
        '{"is_repo_related": true, "reason": "ok", "extra": 1}',
    ],
)
def test_invalid_intent_check_payloads_fail_parsing(content):
    with pytest.raises(Exception):
        RAGAgent._parse_intent_check_json(content)


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "{}",
        '{"is_sufficient": "yes", "reason": "wrong type"}',
        '{"is_sufficient": true}',
        '{"is_sufficient": true, "reason": "ok", "extra": 1}',
    ],
)
def test_invalid_document_sufficiency_payloads_fail_parsing(content):
    with pytest.raises(Exception):
        RAGAgent._parse_document_sufficiency_json(content)


def test_legacy_yes_no_prompt_text_removed():
    intent_prompt = RAGAgent._create_intent_check_prompt("question", "repo").content
    judge_prompt = RAGAgent._create_judge_prompt("question", "context").content
    combined = f"{intent_prompt}\n{judge_prompt}"

    assert 'Reply with ONLY "yes" or "no"' not in combined
    assert '"yes" if' not in combined
    assert '"no" if' not in combined
    assert "is_repo_related" in intent_prompt
    assert "is_sufficient" in judge_prompt
