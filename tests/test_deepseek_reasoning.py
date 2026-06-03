from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

from agents.moe_agent.summarization import ConversationSummarizer
from agents.rag_agent import RAGAgent
from config import ChatDeepSeekWithReasoning


def test_deepseek_payload_preserves_assistant_reasoning_content():
    llm = ChatDeepSeekWithReasoning(
        model="deepseek-v4-pro",
        api_key="test-key",
    )
    messages = [
        HumanMessage(content="Read the architecture notes."),
        AIMessage(
            content="",
            additional_kwargs={"reasoning_content": "I should inspect a file first."},
            tool_calls=[
                {
                    "name": "read_file",
                    "args": {"path": "ARCHITECTURE.md"},
                    "id": "call_1",
                }
            ],
        ),
        ToolMessage(content="# Architecture", tool_call_id="call_1"),
        HumanMessage(content="Continue."),
    ]

    payload = llm._get_request_payload(messages)

    assistant_message = payload["messages"][1]
    assert assistant_message["role"] == "assistant"
    assert assistant_message["reasoning_content"] == "I should inspect a file first."
    assert assistant_message["tool_calls"][0]["id"] == "call_1"


def test_summarizer_keeps_deepseek_tool_reasoning_messages_intact():
    class FakeSummaryModel:
        def invoke(self, _prompt):
            return AIMessage(content="Earlier setup was summarized.")

    reasoning_message = AIMessage(
        content="",
        additional_kwargs={"reasoning_content": "Need the file before answering."},
        tool_calls=[
            {
                "name": "read_file",
                "args": {"path": "ARCHITECTURE.md"},
                "id": "call_1",
            }
        ],
    )
    messages = [
        HumanMessage(content="Old setup that can be summarized."),
        reasoning_message,
        ToolMessage(content="# Architecture", tool_call_id="call_1"),
        HumanMessage(content="Continue generating docs."),
    ]
    summarizer = ConversationSummarizer(
        model=FakeSummaryModel(),
        max_tokens_before_summary=0,
        messages_to_keep=1,
    )

    update = summarizer.build_messages_update(messages)

    assert update is not None
    updated_messages = update["messages"]
    assert reasoning_message in updated_messages
    assert updated_messages.index(reasoning_message) > 0
    assert (
        reasoning_message.additional_kwargs["reasoning_content"]
        == "Need the file before answering."
    )


def test_rag_stream_surfaces_deepseek_reasoning_chunks(monkeypatch):
    class FakeLLM:
        def stream(self, _messages):
            yield AIMessageChunk(
                content="",
                additional_kwargs={"reasoning_content": "Need README first. "},
            )
            yield AIMessageChunk(content="Final answer.")

    monkeypatch.setattr("agents.rag_agent.CONFIG.get_llm", lambda: FakeLLM())

    agent = RAGAgent(mode="fast")
    events = list(
        agent._stream_generation(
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
                "is_repo_related": False,
                "repo_name": "github:owner/repo",
                "repo_dir": "owner_repo",
                "source_repo_path": None,
                "source_search_needed": False,
                "source_search_context": "",
                "source_search_status": "not_run",
                "query_analysis_status": "not_run",
                "query_analysis_reason": "",
                "query_analysis_source_search_terms": [],
            }
        )
    )

    assert events[0].thinking_delta == "Need README first. "
    assert events[0].delta is None
    assert events[-1].answer == "Final answer."
    assert events[-1].thinking == "Need README first. "
