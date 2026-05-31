import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from typing import Any, Dict, Iterable, List, Tuple

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from agents.rag_source_search import (
    BACKTICK_RE,
    CALL_SYMBOL_RE,
    CAMEL_RE,
    CHINESE_BUSINESS_TERM_EXPANSIONS,
    CHINESE_SPAN_RE,
    DOTTED_SYMBOL_RE,
    IDENTIFIER_RE,
    PATH_RE,
    SOURCE_SEARCH_REJECTED_TERMS,
    STOPWORDS,
    SourceCodeSearcher,
)


logger = logging.getLogger(__name__)

BM25_SCHEMA_VERSION = 1
BM25_TOKENIZER_VERSION = "code-wiki-bm25-v2"
BM25_REJECTED_TERMS = SOURCE_SEARCH_REJECTED_TERMS | STOPWORDS


class WikiBM25IndexMiss(ValueError):
    """Raised when a persisted sidecar cannot be used for the current wiki."""


def _normalize_token(value: str) -> str:
    return SourceCodeSearcher._normalize_term(value)


def _add_token(tokens: List[str], value: str) -> None:
    token = _normalize_token(value)
    if len(token) < 2:
        return
    if token in BM25_REJECTED_TERMS:
        return
    tokens.append(token)


def _add_identifier_tokens(tokens: List[str], value: str) -> None:
    _add_token(tokens, value)
    for part in SourceCodeSearcher._split_identifier(value):
        _add_token(tokens, part)


def _expand_chinese_span(span: str) -> Iterable[str]:
    yield span
    for chinese_term, aliases in CHINESE_BUSINESS_TERM_EXPANSIONS.items():
        if chinese_term in span:
            yield chinese_term
            yield from aliases


def tokenize_wiki_bm25_text(text: str) -> List[str]:
    """Tokenize wiki text for both BM25 corpus documents and queries."""
    if not text:
        return []

    tokens: List[str] = []

    for match in BACKTICK_RE.findall(text):
        _add_identifier_tokens(tokens, match)

    for match in PATH_RE.findall(text):
        _add_token(tokens, match)
        for part in re.split(r"[/\\.\s]+", match):
            _add_identifier_tokens(tokens, part)

    for regex in (DOTTED_SYMBOL_RE, CALL_SYMBOL_RE, CAMEL_RE, IDENTIFIER_RE):
        for match in regex.findall(text):
            value = match.rstrip("(").strip()
            _add_identifier_tokens(tokens, value)
            if regex is DOTTED_SYMBOL_RE:
                for part in value.split("."):
                    _add_identifier_tokens(tokens, part)

    for match in re.findall(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,}", text):
        _add_identifier_tokens(tokens, match)

    for span in CHINESE_SPAN_RE.findall(text):
        for value in _expand_chinese_span(span):
            _add_token(tokens, value)

    return tokens


def _unique_tokens(tokens: List[str]) -> List[str]:
    seen = set()
    unique: List[str] = []
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        unique.append(token)
    return unique


def build_bm25_document_text(
    doc: Document, *, path_weight: int = 3, title_weight: int = 2
) -> str:
    metadata = getattr(doc, "metadata", {}) or {}
    parts: List[str] = []

    def extend_weighted(value: Any, weight: int) -> None:
        text = str(value or "").strip()
        if not text:
            return
        parts.extend([text] * max(1, int(weight)))

    extend_weighted(metadata.get("source_path") or metadata.get("source"), path_weight)
    extend_weighted(metadata.get("source_title"), title_weight)
    extend_weighted(metadata.get("heading_path"), 2)
    if doc.page_content:
        parts.append(doc.page_content)
    return "\n".join(parts)


@dataclass
class WikiBM25Index:
    manifest: Dict[str, Any]
    documents: List[Document]
    tokenized_corpus: List[List[str]]
    _bm25: BM25Okapi = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.tokenized_corpus:
            raise WikiBM25IndexMiss("empty_index")
        self._bm25 = BM25Okapi(self.tokenized_corpus)

    @classmethod
    def from_documents(
        cls,
        child_docs: List[Document],
        expected_manifest: Dict[str, Any],
        *,
        path_weight: int = 3,
        title_weight: int = 2,
    ) -> "WikiBM25Index":
        documents: List[Document] = []
        tokenized_corpus: List[List[str]] = []
        skipped_missing_chunk_id = 0
        skipped_empty_tokens = 0

        for doc in child_docs:
            metadata = dict(getattr(doc, "metadata", {}) or {})
            if not metadata.get("chunk_id"):
                skipped_missing_chunk_id += 1
                continue
            weighted_text = build_bm25_document_text(
                doc, path_weight=path_weight, title_weight=title_weight
            )
            tokens = tokenize_wiki_bm25_text(weighted_text)
            if not tokens:
                skipped_empty_tokens += 1
                continue
            documents.append(Document(page_content=doc.page_content, metadata=metadata))
            tokenized_corpus.append(tokens)

        if skipped_missing_chunk_id:
            logger.warning(
                "rag_bm25_build skipped_missing_chunk_id=%s",
                skipped_missing_chunk_id,
            )
        if skipped_empty_tokens:
            logger.warning(
                "rag_bm25_build skipped_empty_token_docs=%s",
                skipped_empty_tokens,
            )

        manifest = dict(expected_manifest)
        manifest.update(
            {
                "schema_version": BM25_SCHEMA_VERSION,
                "tokenizer_version": BM25_TOKENIZER_VERSION,
                "chunk_count": len(documents),
                "path_weight": max(1, int(path_weight)),
                "title_weight": max(1, int(title_weight)),
                "rank_bm25_version": _rank_bm25_version(),
            }
        )
        return cls(manifest, documents, tokenized_corpus)

    @classmethod
    def load(cls, path: str, expected_manifest: Dict[str, Any]) -> "WikiBM25Index":
        started = time.perf_counter()
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise WikiBM25IndexMiss("unreadable") from exc

        if not isinstance(payload, dict):
            raise WikiBM25IndexMiss("invalid_payload")

        manifest = payload.get("manifest")
        if not isinstance(manifest, dict):
            raise WikiBM25IndexMiss("missing_manifest")
        _validate_manifest(manifest, expected_manifest)

        records = payload.get("documents")
        tokenized_corpus = payload.get("tokenized_corpus")
        if not isinstance(records, list) or not isinstance(tokenized_corpus, list):
            raise WikiBM25IndexMiss("invalid_payload")
        if len(records) != len(tokenized_corpus):
            raise WikiBM25IndexMiss("document_token_count_mismatch")
        try:
            manifest_chunk_count = int(manifest.get("chunk_count"))
        except (TypeError, ValueError) as exc:
            raise WikiBM25IndexMiss("invalid_manifest_chunk_count") from exc
        if manifest_chunk_count != len(records):
            raise WikiBM25IndexMiss("chunk_count_mismatch")

        documents: List[Document] = []
        corpus: List[List[str]] = []
        for record, tokens in zip(records, tokenized_corpus):
            if not isinstance(record, dict) or not isinstance(tokens, list):
                raise WikiBM25IndexMiss("invalid_document_record")
            metadata = record.get("metadata")
            if not isinstance(metadata, dict) or not metadata.get("chunk_id"):
                raise WikiBM25IndexMiss("invalid_document_metadata")
            documents.append(
                Document(
                    page_content=str(record.get("page_content") or ""),
                    metadata=metadata,
                )
            )
            clean_tokens = [str(token) for token in tokens if str(token)]
            if not clean_tokens:
                raise WikiBM25IndexMiss("empty_document_tokens")
            corpus.append(clean_tokens)

        index = cls(manifest, documents, corpus)
        logger.info(
            "rag_bm25_load_success repo=%s doc_mode=%s chunk_count=%s "
            "tokenizer_version=%s elapsed_ms=%s",
            manifest.get("repo_dir", ""),
            manifest.get("doc_mode", ""),
            len(documents),
            manifest.get("tokenizer_version", ""),
            round((time.perf_counter() - started) * 1000, 2),
        )
        return index

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "manifest": self.manifest,
            "documents": [
                {"page_content": doc.page_content, "metadata": doc.metadata}
                for doc in self.documents
            ],
            "tokenized_corpus": self.tokenized_corpus,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)

    def search(self, query: str, k: int) -> List[Tuple[Document, float]]:
        if k <= 0 or not self.documents:
            return []
        query_tokens = _unique_tokens(tokenize_wiki_bm25_text(query))
        if not query_tokens:
            return []
        query_token_set = set(query_tokens)
        important_query_token_set = {
            token for token in query_token_set if token not in BM25_REJECTED_TERMS
        }
        scores = self._bm25.get_scores(query_tokens)
        matching_indexes = [
            index
            for index, tokens in enumerate(self.tokenized_corpus)
            if query_token_set.intersection(tokens)
        ]

        def overlap_key(index: int) -> Tuple[int, int, int, int]:
            token_set = set(self.tokenized_corpus[index])
            important_overlap = important_query_token_set.intersection(token_set)
            total_overlap = query_token_set.intersection(token_set)
            return (
                len(important_overlap),
                sum(len(token) for token in important_overlap),
                len(total_overlap),
                sum(len(token) for token in total_overlap),
            )

        ranked = sorted(
            ((index, scores[index]) for index in matching_indexes),
            key=lambda item: (
                -float(item[1]),
                -overlap_key(item[0])[0],
                -overlap_key(item[0])[1],
                -overlap_key(item[0])[2],
                -overlap_key(item[0])[3],
                str(self.documents[item[0]].metadata.get("chunk_id") or ""),
            ),
        )
        results: List[Tuple[Document, float]] = []
        for index, score in ranked[:k]:
            score = float(score)
            results.append((self.documents[index], score))
        return results


def _validate_manifest(
    manifest: Dict[str, Any], expected_manifest: Dict[str, Any]
) -> None:
    required_exact = (
        "schema_version",
        "tokenizer_version",
        "chunk_strategy_version",
        "doc_mode",
        "effective_wiki_fingerprint",
        "path_weight",
        "title_weight",
    )
    defaults = {
        "schema_version": BM25_SCHEMA_VERSION,
        "tokenizer_version": BM25_TOKENIZER_VERSION,
        "path_weight": 3,
        "title_weight": 2,
    }
    for key in required_exact:
        expected = expected_manifest.get(key, defaults.get(key))
        if manifest.get(key) != expected:
            raise WikiBM25IndexMiss(f"manifest_mismatch:{key}")


def _rank_bm25_version() -> str:
    try:
        return importlib_metadata.version("rank-bm25")
    except importlib_metadata.PackageNotFoundError:
        return ""
