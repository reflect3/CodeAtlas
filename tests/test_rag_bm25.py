import json

import pytest
from langchain_core.documents import Document

from agents.rag_bm25 import (
    BM25_SCHEMA_VERSION,
    BM25_TOKENIZER_VERSION,
    WikiBM25Index,
    WikiBM25IndexMiss,
    build_bm25_document_text,
    tokenize_wiki_bm25_text,
)


def expected_manifest(chunk_count=2, **overrides):
    manifest = {
        "repo_dir": "repo",
        "doc_mode": "sub",
        "effective_wiki_fingerprint": "effective-fingerprint",
        "chunk_strategy_version": "wiki-parent-child-v1",
        "chunk_count": chunk_count,
    }
    manifest.update(overrides)
    return manifest


def test_bm25_tokenizer_handles_code_identifiers_paths_and_chinese_terms():
    tokens = tokenize_wiki_bm25_text(
        "`RAGAgent._retrieve_node` app/services/rag_service.py "
        "LargeChat.vue similarity_search_with_score 登录模块在哪里"
    )

    assert "ragagent._retrieve_node" in tokens
    assert "ragagent" in tokens
    assert "retrieve" in tokens
    assert "node" in tokens
    assert "app/services/rag_service.py" in tokens
    assert "rag_service" in tokens
    assert "rag" in tokens
    assert "service" in tokens
    assert "largechat" in tokens
    assert "large" in tokens
    assert "chat" in tokens
    assert "similarity_search_with_score" in tokens
    assert "登录模块在哪里" in tokens
    assert "login" in tokens


def test_bm25_tokenizer_drops_generic_question_words():
    tokens = tokenize_wiki_bm25_text("Where is RAGService implemented?")

    assert "ragservice" in tokens
    assert "where" not in tokens
    assert "is" not in tokens
    assert "implemented" not in tokens


def test_bm25_document_text_applies_path_and_title_weights():
    doc = Document(
        page_content="body",
        metadata={
            "source_path": "agents/rag_agent.py",
            "source_title": "RAG Agent",
            "heading_path": "Retrieve",
        },
    )

    text = build_bm25_document_text(doc, path_weight=3, title_weight=2)

    assert text.splitlines().count("agents/rag_agent.py") == 3
    assert text.splitlines().count("RAG Agent") == 2
    assert text.splitlines().count("Retrieve") == 2
    assert text.splitlines()[-1] == "body"


def test_bm25_index_round_trips_documents_and_metadata(tmp_path):
    docs = [
        Document(
            page_content="RAGService prepares repositories",
            metadata={
                "chunk_id": "c1",
                "parent_id": "p1",
                "source_path": "app/services/rag_service.py",
                "source_title": "RAG Service",
                "heading_path": "Prepare",
                "doc_mode": "sub",
                "chunk_strategy_version": "wiki-parent-child-v1",
            },
        ),
        Document(
            page_content="LargeChat renders the chat panel",
            metadata={
                "chunk_id": "c2",
                "parent_id": "p2",
                "source_path": "web/LargeChat.vue",
                "source_title": "Large Chat",
                "heading_path": "UI",
                "doc_mode": "sub",
                "chunk_strategy_version": "wiki-parent-child-v1",
            },
        ),
    ]
    path = tmp_path / "bm25.json"

    index = WikiBM25Index.from_documents(docs, expected_manifest())
    index.save(str(path))
    loaded = WikiBM25Index.load(str(path), expected_manifest())

    results = loaded.search("Where is RAGService prepared?", k=3)

    assert results
    assert results[0][0].metadata["chunk_id"] == "c1"
    assert results[0][0].metadata["source_path"] == "app/services/rag_service.py"


def test_bm25_search_exact_identifier_wins_zero_score_tie():
    docs = [
        Document(
            page_content="The service overview explains generic wiring.",
            metadata={
                "chunk_id": "a",
                "source_path": "docs/service.md",
                "source_title": "Service Overview",
            },
        ),
        Document(
            page_content="RAGService prepares repositories.",
            metadata={
                "chunk_id": "z",
                "source_path": "app/services/rag_service.py",
                "source_title": "RAG Service",
            },
        ),
    ]
    index = WikiBM25Index.from_documents(docs, expected_manifest())

    class ZeroBM25:
        def get_scores(self, query_tokens):
            return [0.0, 0.0]

    index._bm25 = ZeroBM25()

    results = index.search("Where is RAGService service implemented?", k=2)

    assert [doc.metadata["chunk_id"] for doc, _score in results] == ["z", "a"]
    assert [score for _doc, score in results] == [0.0, 0.0]


def test_bm25_index_manifest_mismatch_is_sidecar_miss(tmp_path):
    path = tmp_path / "bm25.json"
    payload = {
        "manifest": {
            **expected_manifest(),
            "schema_version": BM25_SCHEMA_VERSION,
            "tokenizer_version": BM25_TOKENIZER_VERSION,
            "effective_wiki_fingerprint": "old",
        },
        "documents": [],
        "tokenized_corpus": [],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(WikiBM25IndexMiss):
        WikiBM25Index.load(str(path), expected_manifest())


def test_bm25_index_malformed_manifest_type_is_sidecar_miss(tmp_path):
    path = tmp_path / "bm25.json"
    payload = {
        "manifest": {
            **expected_manifest(),
            "schema_version": BM25_SCHEMA_VERSION,
            "tokenizer_version": BM25_TOKENIZER_VERSION,
            "chunk_count": {"bad": "type"},
            "path_weight": 3,
            "title_weight": 2,
        },
        "documents": [
            {
                "page_content": "RAGService prepares repositories",
                "metadata": {"chunk_id": "c1"},
            }
        ],
        "tokenized_corpus": [["ragservice"]],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(WikiBM25IndexMiss):
        WikiBM25Index.load(str(path), expected_manifest())


def test_bm25_index_non_object_payload_is_sidecar_miss(tmp_path):
    path = tmp_path / "bm25.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(WikiBM25IndexMiss):
        WikiBM25Index.load(str(path), expected_manifest())


def test_bm25_index_weight_change_invalidates_sidecar(tmp_path):
    docs = [
        Document(
            page_content="RAGService prepares repositories",
            metadata={"chunk_id": "c1", "source_path": "app/services/rag_service.py"},
        )
    ]
    path = tmp_path / "bm25.json"
    index = WikiBM25Index.from_documents(
        docs,
        expected_manifest(chunk_count=1, path_weight=3, title_weight=2),
        path_weight=3,
        title_weight=2,
    )
    index.save(str(path))

    with pytest.raises(WikiBM25IndexMiss, match="path_weight"):
        WikiBM25Index.load(
            str(path),
            expected_manifest(chunk_count=1, path_weight=5, title_weight=2),
        )
