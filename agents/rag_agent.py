import logging
import os
import json
import re
import subprocess
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import (
    TypedDict,
    List,
    Annotated,
    Sequence,
    Tuple,
    Dict,
    Optional,
    Any,
    Literal,
)
from textwrap import dedent

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, ConfigDict, Field
from sentence_transformers import CrossEncoder

from config import CONFIG
from agents.embeddings import create_embeddings
from agents.rag_bm25 import WikiBM25Index, WikiBM25IndexMiss
from agents.rag_source_search import (
    SourceCandidateTerms,
    SourceCodeSearcher,
    SourceSearchLimits,
    SourceSearchQueryGroup,
    has_source_detail_wording,
    should_search_source,
)
from app.models.rag import (
    RAGAnswerData,
    RAGChatMessage,
    RAGCodeReference,
    RAGSource,
    RAGStreamStepData,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievalCandidate:
    document: Document
    raw_score: float
    retriever: Literal["dense", "bm25"]
    round_num: int
    rank: int
    identity: str


# Accumulated retrieval evidence before identity-level fusion.
AccumulatedDoc = RetrievalCandidate
SourceCandidateCacheKey = Tuple[str, str, str]


class RAGAgentError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class RAGState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    question: str
    original_question: str
    documents: List[Document]
    accumulated_docs: List[AccumulatedDoc]
    answer: str
    thinking: str
    is_sufficient: bool
    retrieval_count: int
    is_repo_related: bool
    repo_name: str
    repo_dir: str  # Key for vectorstore lookup
    source_repo_path: Optional[str]
    source_candidate_cache_key: SourceCandidateCacheKey
    source_repo_branch: str
    source_repo_commit: str
    source_search_needed: bool
    source_search_context: str
    source_search_status: str
    query_analysis_status: str
    query_analysis_reason: str
    query_analysis_source_search_terms: List[str]
    clarification_needed: bool
    clarification_question: str
    clarification_reason: str
    intent_type: str
    doc_budget: str
    source_budget: str
    intent_gate_status: str
    intent_gate_reason: str
    wiki_max_rounds: int
    wiki_retrieval_k: int
    wiki_rerank_top_n: int
    wiki_judge_max_calls: int
    wiki_dense_candidate_cap: int
    wiki_bm25_candidate_cap: int
    wiki_retrieval_rounds: int
    wiki_judge_calls: int
    source_max_scanned_files: int
    source_max_candidate_files: int
    source_max_snippets: int
    source_max_context_chars: int
    source_rewrite_max_calls: int
    source_salvage_max_calls: int
    source_rewrite_count: int
    source_salvage_count: int
    source_evidence_status: str
    code_references: List[RAGCodeReference]
    wiki_evidence: Dict[str, Any]
    source_evidence: Dict[str, Any]
    merged_evidence: Dict[str, Any]
    defer_generation: bool


class RAGQueryAnalysis(BaseModel):
    model_config = ConfigDict(strict=True)

    is_repo_related: bool
    doc_retrieval_query: str
    source_search_terms: List[str] = Field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: str = ""
    reason: str = ""


@dataclass(frozen=True)
class RAGQueryAnalysisInvocation:
    analysis: RAGQueryAnalysis
    outcome: str


class RAGQueryAnalysisInvocationError(RuntimeError):
    def __init__(self, outcome: str, cause: Exception):
        super().__init__(str(cause))
        self.outcome = outcome
        self.cause = cause


class RAGIntentCheckDecision(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    is_repo_related: bool = Field(
        description="Whether the question is specifically about the current repository."
    )
    reason: str = ""


@dataclass(frozen=True)
class RAGIntentCheckInvocation:
    decision: RAGIntentCheckDecision
    outcome: str


class RAGIntentCheckInvocationError(RuntimeError):
    def __init__(self, outcome: str, cause: Exception):
        super().__init__(str(cause))
        self.outcome = outcome
        self.cause = cause


class RAGDocumentSufficiencyDecision(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    is_sufficient: bool = Field(
        description="Whether the retrieved evidence is sufficient to answer the question."
    )
    reason: str = ""


@dataclass(frozen=True)
class RAGDocumentSufficiencyInvocation:
    decision: RAGDocumentSufficiencyDecision
    outcome: str


class RAGDocumentSufficiencyInvocationError(RuntimeError):
    def __init__(self, outcome: str, cause: Exception):
        super().__init__(str(cause))
        self.outcome = outcome
        self.cause = cause


@dataclass(frozen=True)
class RAGIntentBudgetDecision:
    intent_type: Literal["doc", "source", "mixed"]
    doc_budget: Literal["none", "low", "medium", "high"]
    source_budget: Literal["none", "low", "medium", "high"]
    reason: str
    resolved: Dict[str, int]


class RAGAgent:
    """RAG Agent for repository-related question answering with intelligent retrieval.

    Two modes:
    - fast: default mode, less retrieval attempts, faster response
    - smart: more retrieval attempts, larger history window, better effect

    Features:
    - Accumulative retrieval: Documents from all retrieval rounds are accumulated
    - RRF fusion: Reciprocal Rank Fusion to merge multi-round results
    - Cross-Encoder reranking: Fine-grained reranking in smart/cite modes
    """

    THINKING_METADATA_KEYS = (
        "reasoning_content",
        "reasoning_delta",
        "reasoning",
        "reasoning_text",
        "thinking_delta",
        "thinking_content",
        "thinking",
    )
    SOURCE_SEARCH_REWRITE_MAX_TERMS = 12
    SOURCE_SEARCH_REWRITE_MAX_GROUPS = 4
    SOURCE_SEARCH_REWRITE_MAX_GROUP_TERMS = 6
    WIKI_CHUNK_STRATEGY_VERSION = "wiki-parent-child-v1"
    WIKI_PARENT_MAX_CHARS = 6000
    WIKI_CHILD_MAX_CHARS = 1200
    WIKI_CHILD_OVERLAP_CHARS = 160
    WIKI_MAX_PARENT_CONTEXT_CHARS = 18000
    WIKI_FAST_NEIGHBOR_PARENT_MAX_CHARS = 800
    DOC_BUDGET_TABLE: Dict[str, Dict[str, int]] = {
        "none": {
            "wiki_max_rounds": 0,
            "wiki_retrieval_k": 0,
            "wiki_dense_candidate_cap": 0,
            "wiki_bm25_candidate_cap": 0,
            "wiki_rerank_top_n": 0,
            "wiki_judge_max_calls": 0,
        },
        "low": {
            "wiki_max_rounds": 1,
            "wiki_retrieval_k": 4,
            "wiki_dense_candidate_cap": 4,
            "wiki_bm25_candidate_cap": 4,
            "wiki_rerank_top_n": 8,
            "wiki_judge_max_calls": 0,
        },
        "medium": {
            "wiki_max_rounds": 2,
            "wiki_retrieval_k": 8,
            "wiki_dense_candidate_cap": 16,
            "wiki_bm25_candidate_cap": 16,
            "wiki_rerank_top_n": 20,
            "wiki_judge_max_calls": 1,
        },
        "high": {
            "wiki_max_rounds": 5,
            "wiki_retrieval_k": 10,
            "wiki_dense_candidate_cap": 50,
            "wiki_bm25_candidate_cap": 50,
            "wiki_rerank_top_n": 30,
            "wiki_judge_max_calls": 5,
        },
    }
    SOURCE_BUDGET_TABLE: Dict[str, Dict[str, int]] = {
        "none": {
            "source_max_scanned_files": 0,
            "source_max_candidate_files": 0,
            "source_max_snippets": 0,
            "source_max_context_chars": 0,
            "source_rewrite_max_calls": 0,
            "source_salvage_max_calls": 0,
        },
        "low": {
            "source_max_scanned_files": 500,
            "source_max_candidate_files": 8,
            "source_max_snippets": 2,
            "source_max_context_chars": 4000,
            "source_rewrite_max_calls": 0,
            "source_salvage_max_calls": 0,
        },
        "medium": {
            "source_max_scanned_files": 1500,
            "source_max_candidate_files": 12,
            "source_max_snippets": 4,
            "source_max_context_chars": 8000,
            "source_rewrite_max_calls": 1,
            "source_salvage_max_calls": 0,
        },
        "high": {
            "source_max_scanned_files": 3000,
            "source_max_candidate_files": 20,
            "source_max_snippets": 5,
            "source_max_context_chars": 12000,
            "source_rewrite_max_calls": 1,
            "source_salvage_max_calls": 1,
        },
    }
    SOURCE_INSUFFICIENT_STATUSES = {
        "insufficient_no_terms",
        "insufficient_no_matches",
        "insufficient_clone_missing",
        "insufficient_disabled",
        "insufficient_error",
    }

    def __init__(
        self,
        wikis_dir: str = ".wikis",
        embeddings_model_name: Optional[str] = None,
        max_retrieval_attempts: int = 2,
        retrieval_k: int = 5,
        history_window_size: int = 10,
        mode: str = "fast",
        # RRF and reranking parameters
        rrf_k: int = 60,
        rerank_top_n: int = 20,
        final_top_k: int = 10,
        use_cross_encoder: bool = True,
        cross_encoder_model: Optional[str] = None,
    ):
        # normalize mode
        mode = (mode or "fast").lower()
        if mode not in {"fast", "smart", "cite"}:
            mode = "fast"

        # If user doesn't explicitly set parameters, override defaults based on mode
        if mode in {"smart", "cite"}:
            max_retrieval_attempts = 5
            retrieval_k = 10
            history_window_size = 20
            rerank_top_n = 30
        else:  # fast mode
            max_retrieval_attempts = 1
            retrieval_k = 5
            history_window_size = 10
            rerank_top_n = 20

        # final_top_k always equals retrieval_k
        final_top_k = retrieval_k

        self.wikis_dir = wikis_dir
        self.embeddings_model_name = embeddings_model_name or CONFIG.EMBEDDING_MODEL
        self.max_retrieval_attempts = max_retrieval_attempts
        self.retrieval_k = retrieval_k
        self.history_window_size = history_window_size
        self.mode = mode
        self.memory = InMemorySaver()
        self.vectorstores = {}
        self.repo_wiki_meta: Dict[str, Dict[str, Any]] = {}
        self.repo_parent_stores: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.repo_parent_orders: Dict[str, List[str]] = {}
        self.repo_parent_neighbor_indexes: Dict[str, Dict[Tuple[str, int], str]] = {}
        self.repo_parent_neighbor_store_ids: Dict[str, int] = {}
        self.repo_bm25_indexes: Dict[str, WikiBM25Index] = {}
        self.repo_bm25_status: Dict[str, str] = {}
        self.source_searcher = SourceCodeSearcher()
        self.repo_source_candidate_terms: Dict[
            SourceCandidateCacheKey, SourceCandidateTerms
        ] = {}
        self._source_candidate_terms_lock = threading.Lock()

        # RRF and reranking settings
        self.rrf_k = rrf_k
        self.rerank_top_n = rerank_top_n
        self.final_top_k = final_top_k
        self.hybrid_retrieval_enabled = bool(
            getattr(CONFIG, "RAG_HYBRID_RETRIEVAL_ENABLED", True)
        )
        self.bm25_top_k_multiplier = max(
            0, int(getattr(CONFIG, "RAG_BM25_TOP_K_MULTIPLIER", 1))
        )
        self.bm25_path_weight = max(1, int(getattr(CONFIG, "RAG_BM25_PATH_WEIGHT", 3)))
        self.bm25_title_weight = max(
            1, int(getattr(CONFIG, "RAG_BM25_TITLE_WEIGHT", 2))
        )
        self.rrf_dense_weight = max(
            0.0, float(getattr(CONFIG, "RAG_RRF_DENSE_WEIGHT", 1.0))
        )
        self.rrf_bm25_weight = max(
            0.0, float(getattr(CONFIG, "RAG_RRF_BM25_WEIGHT", 1.0))
        )
        if self.rrf_dense_weight == 0 and self.rrf_bm25_weight == 0:
            logger.warning(
                "rag_hybrid_config invalid_rrf_weights dense=%s bm25=%s fallback=1.0/1.0",
                self.rrf_dense_weight,
                self.rrf_bm25_weight,
            )
            self.rrf_dense_weight = 1.0
            self.rrf_bm25_weight = 1.0
        # Fast mode should avoid CrossEncoder cold-start and inference cost.
        self.use_cross_encoder = use_cross_encoder and mode != "fast"
        self.cross_encoder_model = cross_encoder_model or CONFIG.RERANK_MODEL
        self._cross_encoder = None  # Lazy-loaded

        self.app = self._build_graph()

    @staticmethod
    def _safe_model_path_part(model_name: str) -> str:
        """Create a filesystem-safe directory name for a model id."""
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name).strip("_") or "default"

    def _embedding_model_hash(self) -> str:
        import hashlib

        return hashlib.sha256(self.embeddings_model_name.encode("utf-8")).hexdigest()[
            :16
        ]

    @classmethod
    def _wiki_chunk_strategy_config(cls) -> Dict[str, Any]:
        return {
            "version": cls.WIKI_CHUNK_STRATEGY_VERSION,
            "parent_max_chars": cls.WIKI_PARENT_MAX_CHARS,
            "child_max_chars": cls.WIKI_CHILD_MAX_CHARS,
            "child_overlap_chars": cls.WIKI_CHILD_OVERLAP_CHARS,
            "split_by_markdown_headings": True,
            "fallback_recursive": True,
        }

    @classmethod
    def effective_wiki_fingerprint(cls, wiki_fingerprint: str) -> str:
        """Include chunking strategy in the persisted RAG index identity."""
        import hashlib

        payload = {
            "wiki_fingerprint": wiki_fingerprint or "legacy",
            "chunk_strategy": cls._wiki_chunk_strategy_config(),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(encoded).hexdigest()

    def _get_vectorstore_persist_directory(
        self,
        repo_dir: str,
        doc_mode: str = "legacy",
        wiki_fingerprint: str = "legacy",
    ) -> str:
        """Use doc-mode and wiki-fingerprint scoped Chroma directories."""
        return os.path.join(
            ".chroma_dbs",
            repo_dir,
            "rag",
            doc_mode,
            self._embedding_model_hash(),
            wiki_fingerprint,
        )

    def _get_parent_store_path(
        self, repo_dir: str, doc_mode: str, wiki_fingerprint: str
    ) -> str:
        return os.path.join(
            self._get_vectorstore_persist_directory(
                repo_dir, doc_mode, wiki_fingerprint
            ),
            "parents.json",
        )

    def _get_bm25_store_path(
        self, repo_dir: str, doc_mode: str, wiki_fingerprint: str
    ) -> str:
        return os.path.join(
            self._get_vectorstore_persist_directory(
                repo_dir, doc_mode, wiki_fingerprint
            ),
            "bm25.json",
        )

    def _expected_bm25_manifest(
        self,
        repo_dir: str,
        doc_mode: str,
        wiki_fingerprint: str,
        child_count: int,
    ) -> Dict[str, Any]:
        return {
            "repo_dir": repo_dir,
            "doc_mode": doc_mode,
            "effective_wiki_fingerprint": wiki_fingerprint,
            "chunk_strategy_version": self.WIKI_CHUNK_STRATEGY_VERSION,
            "chunk_count": child_count,
            "path_weight": self.bm25_path_weight,
            "title_weight": self.bm25_title_weight,
        }

    @classmethod
    def _stable_chunk_id(cls, *parts: Any) -> str:
        import hashlib

        encoded = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(encoded).hexdigest()[:24]

    @staticmethod
    def _heading_title(line: str) -> str:
        title = re.sub(r"^#{1,6}\s+", "", line.strip())
        title = re.sub(r"\s+#+\s*$", "", title).strip()
        return title

    @classmethod
    def _markdown_sections(cls, text: str) -> List[Dict[str, Any]]:
        heading_pattern = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
        headings: List[Dict[str, Any]] = []
        stack: List[Tuple[int, str]] = []
        in_fence = False
        offset = 0

        for line in text.splitlines(keepends=True):
            stripped = line.strip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                in_fence = not in_fence
            if not in_fence:
                match = heading_pattern.match(line.rstrip("\r\n"))
                if match:
                    level = len(match.group(1))
                    title = cls._heading_title(line)
                    stack = [(lvl, name) for lvl, name in stack if lvl < level]
                    stack.append((level, title))
                    headings.append(
                        {
                            "start": offset,
                            "level": level,
                            "heading_path": " > ".join(name for _, name in stack),
                        }
                    )
            offset += len(line)

        if not headings:
            return [
                {
                    "start": 0,
                    "end": len(text),
                    "heading_level": 0,
                    "heading_path": "",
                }
            ]

        sections: List[Dict[str, Any]] = []
        if headings[0]["start"] > 0 and text[: headings[0]["start"]].strip():
            sections.append(
                {
                    "start": 0,
                    "end": headings[0]["start"],
                    "heading_level": 0,
                    "heading_path": "",
                }
            )
        for index, heading in enumerate(headings):
            end = (
                headings[index + 1]["start"] if index + 1 < len(headings) else len(text)
            )
            sections.append(
                {
                    "start": heading["start"],
                    "end": end,
                    "heading_level": heading["level"],
                    "heading_path": heading["heading_path"],
                }
            )
        return [
            section
            for section in sections
            if text[section["start"] : section["end"]].strip()
        ]

    @staticmethod
    def _find_split_end(text: str, start: int, max_chars: int) -> int:
        hard_end = min(len(text), start + max_chars)
        if hard_end >= len(text):
            return len(text)
        window = text[start:hard_end]
        min_size = max(1, int(max_chars * 0.5))
        for separator in ("\n\n", "\n", ". ", " "):
            pos = window.rfind(separator)
            if pos >= min_size:
                return start + pos + len(separator)
        return hard_end

    @staticmethod
    def _trim_text_range(text: str, start: int, end: int) -> Tuple[int, int]:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        return start, end

    @classmethod
    def _split_text_ranges(
        cls, text: str, max_chars: int, overlap_chars: int = 0
    ) -> List[Tuple[int, int]]:
        if len(text) <= max_chars:
            return [(0, len(text))]

        ranges: List[Tuple[int, int]] = []
        start = 0
        while start < len(text):
            end = cls._find_split_end(text, start, max_chars)
            if end <= start:
                end = min(len(text), start + max_chars)
            ranges.append((start, end))
            if end >= len(text):
                break
            next_start = max(start + 1, end - overlap_chars)
            while next_start < len(text) and text[next_start].isspace():
                next_start += 1
            start = next_start
        return ranges

    @classmethod
    def _build_wiki_chunk_documents(
        cls, docs: List[Document]
    ) -> Tuple[List[Document], List[Dict[str, Any]]]:
        child_docs: List[Document] = []
        parents: List[Dict[str, Any]] = []

        for doc in docs:
            text = doc.page_content or ""
            metadata = getattr(doc, "metadata", {}) or {}
            source_path = cls._normalize_source_path(
                str(metadata.get("source_path") or metadata.get("source") or "")
            )
            parent_index = 0

            for section in cls._markdown_sections(text):
                section_text = text[section["start"] : section["end"]]
                section_ranges = cls._split_text_ranges(
                    section_text, cls.WIKI_PARENT_MAX_CHARS
                )
                for local_start, local_end in section_ranges:
                    parent_start = section["start"] + local_start
                    parent_end = section["start"] + local_end
                    parent_start, parent_end = cls._trim_text_range(
                        text, parent_start, parent_end
                    )
                    parent_text = text[parent_start:parent_end]
                    if not parent_text:
                        continue

                    heading_path = str(section.get("heading_path") or "")
                    parent_id = cls._stable_chunk_id(
                        cls.WIKI_CHUNK_STRATEGY_VERSION,
                        source_path,
                        heading_path,
                        parent_index,
                        parent_text,
                    )
                    parent = {
                        "parent_id": parent_id,
                        "source_path": source_path,
                        "source_url": str(metadata.get("source_url") or ""),
                        "source_title": str(metadata.get("source_title") or ""),
                        "doc_mode": str(metadata.get("doc_mode") or "legacy"),
                        "heading_path": heading_path,
                        "heading_level": int(section.get("heading_level") or 0),
                        "parent_index": parent_index,
                        "parent_start": parent_start,
                        "parent_end": parent_end,
                        "text": parent_text,
                        "child_ids": [],
                        "chunk_strategy_version": cls.WIKI_CHUNK_STRATEGY_VERSION,
                    }

                    child_ranges = cls._split_text_ranges(
                        parent_text,
                        cls.WIKI_CHILD_MAX_CHARS,
                        cls.WIKI_CHILD_OVERLAP_CHARS,
                    )
                    for child_index, (child_start, child_end) in enumerate(
                        child_ranges
                    ):
                        child_start, child_end = cls._trim_text_range(
                            parent_text, child_start, child_end
                        )
                        child_text = parent_text[child_start:child_end]
                        if not child_text:
                            continue
                        chunk_start = parent_start + child_start
                        chunk_end = parent_start + child_end
                        chunk_id = cls._stable_chunk_id(
                            parent_id, child_index, child_text
                        )
                        parent["child_ids"].append(chunk_id)
                        child_docs.append(
                            Document(
                                page_content=child_text,
                                metadata={
                                    "chunk_id": chunk_id,
                                    "parent_id": parent_id,
                                    "source": source_path,
                                    "source_path": source_path,
                                    "source_url": parent["source_url"],
                                    "source_title": parent["source_title"],
                                    "doc_mode": parent["doc_mode"],
                                    "heading_path": heading_path,
                                    "heading_level": parent["heading_level"],
                                    "parent_index": parent_index,
                                    "child_index": child_index,
                                    "chunk_start": chunk_start,
                                    "chunk_end": chunk_end,
                                    "chunk_strategy_version": cls.WIKI_CHUNK_STRATEGY_VERSION,
                                },
                            )
                        )
                    parents.append(parent)
                    parent_index += 1

        return child_docs, parents

    @staticmethod
    def _write_parent_store(path: str, parents: List[Dict[str, Any]]) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "chunk_strategy_version": RAGAgent.WIKI_CHUNK_STRATEGY_VERSION,
            "parents": parents,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)

    @staticmethod
    def _load_parent_store(path: str) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise RAGAgentError(
                "INDEX_UNAVAILABLE",
                "Wiki parent chunk store is missing or unreadable.",
            ) from exc

        if (
            payload.get("chunk_strategy_version")
            != RAGAgent.WIKI_CHUNK_STRATEGY_VERSION
        ):
            raise RAGAgentError(
                "INDEX_UNAVAILABLE",
                "Wiki parent chunk store was built with an incompatible strategy.",
            )
        parents = payload.get("parents")
        if not isinstance(parents, list):
            raise RAGAgentError(
                "INDEX_UNAVAILABLE",
                "Wiki parent chunk store has an invalid format.",
            )

        parent_store: Dict[str, Dict[str, Any]] = {}
        order: List[str] = []
        for parent in parents:
            if not isinstance(parent, dict):
                continue
            parent_id = str(parent.get("parent_id") or "")
            if not parent_id or not parent.get("text"):
                continue
            parent_store[parent_id] = parent
            order.append(parent_id)
        if not parent_store:
            raise RAGAgentError(
                "INDEX_UNAVAILABLE",
                "Wiki parent chunk store contains no usable parents.",
            )
        return parent_store, order

    @staticmethod
    def _extract_sources_from_docs(docs: List[Document]) -> List[str]:
        """Extract unique, human-readable source paths from retrieved documents."""
        sources: List[str] = []
        seen = set()
        for doc in docs or []:
            metadata = getattr(doc, "metadata", {}) or {}
            src = (
                metadata.get("source_path")
                or metadata.get("source")
                or metadata.get("file_path")
                or metadata.get("path")
                or metadata.get("absolute_source")
            )
            if not src:
                continue
            if src in seen:
                continue
            seen.add(src)
            sources.append(src)
        return sources

    @staticmethod
    def _extract_references_from_docs(docs: List[Document]) -> List[RAGSource]:
        references: List[RAGSource] = []
        seen = set()
        for doc in docs or []:
            metadata = getattr(doc, "metadata", {}) or {}
            path = (
                metadata.get("source_path")
                or metadata.get("source")
                or metadata.get("file_path")
                or metadata.get("path")
                or metadata.get("absolute_source")
                or ""
            )
            path = str(path).replace("\\", "/").strip()
            if not path or path in seen:
                continue
            seen.add(path)
            ref_id = f"S{len(references) + 1}"
            doc_mode = str(metadata.get("doc_mode") or "sub")
            if doc_mode not in {"sub", "moe"}:
                doc_mode = "sub"
            references.append(
                RAGSource(
                    id=ref_id,
                    title=str(metadata.get("source_title") or os.path.basename(path)),
                    path=path,
                    url=str(metadata.get("source_url") or ""),
                    doc_mode=doc_mode,
                )
            )
        return references

    @staticmethod
    def _create_judge_prompt(question: str, context: str) -> HumanMessage:
        """Create prompt to judge document sufficiency."""
        return HumanMessage(
            content=dedent(
                f"""
                Evaluate whether the retrieved documents are sufficient to answer the user's question.

                User question:
                {question}

                Retrieved documents (combined):
                {context}

                Evaluation criteria (for "sufficient"):
                - Contain direct or highly relevant information for the core of the question
                - Include concrete technical details (code, APIs, configuration, etc.)

                Return ONLY valid JSON or structured output with exactly these keys:
                {{
                  "is_sufficient": true,
                  "reason": "short diagnostic reason"
                }}

                Rules:
                - "is_sufficient" must be a JSON boolean true or false, not a string.
                - Use true only when the retrieved documents satisfy the criteria above.
                - Use false when more information is needed.
                - Do not include confidence scores, alternate answers, or final answers.
                """
            ).strip(),
        )

    @staticmethod
    def _create_intent_check_prompt(question: str, repo_name: str) -> HumanMessage:
        """Create prompt to check if question is repository-related."""
        return HumanMessage(
            content=dedent(
                f"""
                Decide if the question is specifically about the repository "{repo_name}".

                User question:
                {question}

                Return ONLY valid JSON or structured output with exactly these keys:
                {{
                  "is_repo_related": true,
                  "reason": "short diagnostic reason"
                }}

                Repository-related questions include:
                - This repository in general (introduction, overview, what it does, etc.)
                - This repository's codebase, architecture, or design
                - Specific files, modules, classes, or functions in this repo
                - How to use, configure, or extend this repo
                - Understanding or learning about this repository

                Non-repository questions include:
                - About general programming concepts unrelated to this repo
                - About other projects or repositories
                - Pure chit-chat with no connection to this repository

                Rules:
                - "is_repo_related" must be a JSON boolean true or false, not a string.
                - Use true only for questions specifically about the current repository.
                - Use false for out-of-scope questions.
                - Do not include confidence scores, alternate classifications, or final answers.
                """
            ).strip(),
        )

    @staticmethod
    def _create_rewrite_prompt(original_question: str, repo_name: str) -> HumanMessage:
        """Create prompt to rewrite question for better retrieval."""
        return HumanMessage(
            content=dedent(
                f"""
                Refine the user's question about the repository "{repo_name}" so it is clearer
                and better suited for document retrieval.

                Original question:
                {original_question}

                Guidelines:
                - Make vague questions more specific and technical
                - Use repository-specific terms (files, modules, APIs) when appropriate
                - Keep it concise but precise

                Output ONLY the refined question text (no explanations or extra text).
                If the original question is already good, you may return it unchanged.
                """
            ).strip(),
        )

    @staticmethod
    def _create_query_analysis_prompt(
        question: str, repo_name: str, history: str
    ) -> HumanMessage:
        """Create prompt for structured repository-query analysis."""
        return HumanMessage(
            content=dedent(
                f"""
                Analyze the user's question for repository "{repo_name}".

                Conversation history:
                {history or "(no prior conversation)"}

                Current question:
                {question}

                Return ONLY valid JSON or structured output with exactly these keys:
                {{
                  "is_repo_related": true,
                  "doc_retrieval_query": "concise document retrieval query",
                  "source_search_terms": ["term1", "term2"],
                  "reason": "short diagnostic reason",
                  "needs_clarification": false,
                  "clarification_question": ""
                }}

                Rules:
                - Return "is_repo_related": false only for questions outside the current repository.
                - For repository-related questions, "doc_retrieval_query" must be a concise retrieval query.
                - If a repository-related question contains a vague reference that cannot
                  be resolved from bounded conversation history, set
                  "needs_clarification": true and provide one short clarification
                  question in "clarification_question".
                - For non-repository questions, "doc_retrieval_query" may be empty.
                - For non-repository questions, keep "needs_clarification": false and
                  do not use clarification to handle out-of-scope requests.
                - "source_search_terms" must contain only concrete file names, paths,
                  identifiers, API names, class/function names, or business/domain terms
                  likely to appear in source code.
                - Do not include generic terms such as where, implementation, service,
                  function, class, module, 哪里, 实现, or 模块.
                - Use bounded conversation history only to resolve vague references such
                  as "it" or "this flow".
                - Do not ask for clarification for broad documentation or architecture
                  questions such as README, project structure, overall architecture,
                  or what this repository does.
                - Do not provide confidence scores, alternate queries, multi-query plans,
                  long explanations, or final answers.
                """
            ).strip(),
        )

    @staticmethod
    def _create_source_search_rewrite_prompt(
        question: str,
        repo_name: str,
        history: str,
        candidate_terms: Optional[Sequence[str]] = None,
    ) -> HumanMessage:
        """Create a bounded source-search-only rewrite prompt."""
        candidate_block = RAGAgent._format_source_candidate_terms(candidate_terms or ())
        return HumanMessage(
            content=dedent(
                f"""
                Extract concise source-code search terms for repository "{repo_name}".

                Conversation history:
                {history or "(no prior conversation)"}

                Current question:
                {question}

                Repository candidate terms:
                {candidate_block}

                Return ONLY valid JSON with this shape:
                {{
                  "query": "optional diagnostic summary",
                  "queries": [
                    {{"name": "business_entity", "terms": ["term1", "term2"]}},
                    {{"name": "permission_framework", "terms": ["term3", "term4"]}}
                  ]
                }}

                Rules:
                - Only the terms arrays inside "queries" are used for retrieval;
                  "query" is optional diagnostic text and is not used for
                  source-code search.
                - Create separate query groups for distinct retrieval intents.
                  Do not put unrelated business entities, identifiers, fields,
                  frameworks, or permissions into one mixed group.
                - Include only concrete file names, paths, class/function/API identifiers,
                  or business/domain object terms that can plausibly appear in source code.
                - Prefer terms copied exactly from the repository candidate terms when
                  they are available. Do not invent arbitrary identifiers that are absent
                  from the candidate terms unless the identifier or path appears explicitly
                  in the current question.
                - Use recent conversation history only to resolve vague references in the
                  current question.
                - If the current question plus history does not identify a concrete code or
                  business object, return {{"query": "", "queries": []}}.
                - Keep terms short and bounded. Do not include generic words like module,
                  implementation, where, service, function, class, 模块, 实现, 哪里.
                """
            ).strip(),
        )

    @staticmethod
    def _format_source_candidate_terms(candidate_terms: Sequence[str]) -> str:
        if not candidate_terms:
            return "(not available)"
        return "\n".join(
            f"- {SourceCodeSearcher._truncate_term(str(term))}"
            for term in candidate_terms
        )

    @staticmethod
    def _get_answer_system_prompt() -> SystemMessage:
        """Global system prompt for repository-based answering."""
        return SystemMessage(
            content=dedent(
                """
                You are a Repository Analysis Assistant.
                Your job is to answer questions strictly based on the provided repository context.

                Global rules:
                - Write all generated documentation in Simplified Chinese. Keep code identifiers, file paths, API names, class/function names, and configuration keys in their original language.
                - Use ONLY the given context as your source of truth
                - Be clear, technical, and concise
                - Reference relevant files, functions, or code snippets when helpful
                - If the context lacks required information, say so explicitly
                """
            ).strip(),
        )

    @staticmethod
    def _create_rag_generation_prompt(
        history: str, context: str, question: str, cite_mode: bool = False
    ) -> HumanMessage:
        """Create user prompt for RAG-based answer generation."""
        citation_instructions = (
            "\n                - Cite wiki labels inline using [S1], [S2], etc. for documentation facts"
            "\n                - Cite code labels inline using [C1], [C2], etc. for source-code evidence"
            "\n                - Only use citation labels that appear in the context"
            if cite_mode
            else ""
        )
        return HumanMessage(
            content=dedent(
                f"""
                Conversation history:
                {history or "(no prior conversation)"}

                Repository context (code, docs, related files):
                ---BEGIN CONTEXT---
                {context}
                ---END CONTEXT---

                User question:
                {question}

                Instructions for this answer:
                - Use ONLY the context above to answer
                - If the context does not contain enough information, say so directly
                - Be specific and technical; quote or reference code and files when useful
                {citation_instructions}
                """
            ).strip(),
        )

    @staticmethod
    def _create_direct_generation_prompt(history: str, question: str) -> HumanMessage:
        """Create user prompt for direct answer generation to decline unrelated questions."""
        return HumanMessage(
            content=dedent(
                f"""
                Conversation history:
                {history or "(no prior conversation)"}

                User question:
                {question}

                You have determined that this question is NOT related to the current repository.

                Instructions for this answer:
                - State that you are a Repository Analysis Assistant limited to this repository
                - Politely decline to answer because it is out of scope
                - Do NOT use general world knowledge to answer
                - Invite the user to ask repository-related questions instead
                """
            ).strip(),
        )

    def _build_graph(self):
        """Build and compile the LangGraph state graph."""
        graph = StateGraph(RAGState)

        # Add nodes
        if self.mode in {"smart", "cite"}:
            graph.add_node("query_analysis", self._query_analysis_node)
            graph.add_node("clarify", self._clarify_node)
        graph.add_node("check_intent", self._check_intent_node)
        graph.add_node("rewrite", self._rewrite_node)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("judge", self._judge_node)
        graph.add_node("source_search", self._source_search_node)
        graph.add_node("intent_budget_gate", self._intent_budget_gate_node)
        graph.add_node("evidence_merge", self._evidence_merge_node)
        graph.add_node("generate_rag", self._generate_rag_node)
        graph.add_node("generate_direct", self._generate_direct_node)

        # Add edges
        if self.mode in {"smart", "cite"}:
            graph.add_edge(START, "query_analysis")
            graph.add_conditional_edges(
                "query_analysis",
                self._route_after_query_analysis,
                {
                    "intent_gate": "intent_budget_gate",
                    "clarify": "clarify",
                    "direct": "generate_direct",
                    "legacy": "check_intent",
                },
            )
        else:
            graph.add_edge(START, "check_intent")
        graph.add_conditional_edges(
            "check_intent",
            lambda s: (
                "direct"
                if not s.get("is_repo_related", False)
                else ("retrieve" if self.mode == "fast" else "rewrite")
            ),
            {
                "retrieve": "retrieve",
                "rewrite": "rewrite",
                "direct": "generate_direct",
            },
        )
        graph.add_edge("rewrite", "retrieve")
        graph.add_conditional_edges(
            "intent_budget_gate",
            self._route_after_intent_budget_gate,
            {
                "retrieve": "retrieve",
                "source_search": "source_search",
            },
        )
        graph.add_conditional_edges(
            "retrieve",
            self._route_after_retrieve,
            {
                "judge": "judge",
                "source_search": "source_search",
                "evidence_merge": "evidence_merge",
            },
        )
        graph.add_conditional_edges(
            "judge",
            self._route_after_judge,
            {
                "retrieve": "retrieve",
                "source_search": "source_search",
                "evidence_merge": "evidence_merge",
            },
        )
        graph.add_conditional_edges(
            "source_search",
            self._route_after_source_search,
            {
                "retrieve": "retrieve",
                "evidence_merge": "evidence_merge",
                "generate": "generate_rag",
            },
        )
        graph.add_edge("evidence_merge", "generate_rag")
        if self.mode in {"smart", "cite"}:
            graph.add_edge("clarify", END)
        graph.add_edge("generate_rag", END)
        graph.add_edge("generate_direct", END)

        return graph.compile(checkpointer=self.memory)

    @staticmethod
    def _route_after_query_analysis(state: RAGState) -> str:
        status = state.get("query_analysis_status", "not_run")
        if status != "ok":
            return "legacy"
        if not state.get("is_repo_related", False):
            return "direct"
        if state.get("clarification_needed", False):
            return "clarify"
        return "intent_gate"

    @staticmethod
    def _contains_any(text: str, terms: Sequence[str]) -> bool:
        return any(term and term in text for term in terms)

    @classmethod
    def _has_document_scope_signal(cls, question: str, lowered: str) -> bool:
        return cls._contains_any(
            question,
            (
                "只看文档",
                "根据文档",
                "文档里",
                "README",
                "readme",
                "说明文档",
            ),
        ) or cls._contains_any(
            lowered,
            (
                "documentation",
                "document only",
                "docs only",
                "readme",
            ),
        )

    @classmethod
    def _has_architecture_signal(cls, question: str, lowered: str) -> bool:
        return cls._contains_any(
            question,
            (
                "架构",
                "设计",
                "模型",
                "整体流程",
                "项目结构",
                "模块结构",
                "结构",
            ),
        ) or cls._contains_any(
            lowered,
            (
                "architecture",
                "design",
                "model",
                "structure",
                "overall flow",
            ),
        )

    @classmethod
    def _has_security_signal(cls, question: str, lowered: str) -> bool:
        return cls._contains_any(
            question,
            (
                "权限",
                "漏洞",
                "越权",
                "鉴权",
                "授权",
                "认证",
                "访问控制",
                "数据隔离",
                "安全",
                "能不能看到",
                "能否访问",
                "查看别人的",
            ),
        ) or cls._contains_any(
            lowered,
            (
                "security",
                "vulnerability",
                "permission",
                "authorization",
                "authentication",
                "access control",
                "data isolation",
                "privilege",
                "auth",
            ),
        )

    @classmethod
    def _has_performance_signal(cls, question: str, lowered: str) -> bool:
        return cls._contains_any(
            question,
            (
                "性能",
                "慢接口",
                "接口慢",
                "瓶颈",
                "N+1",
                "查询问题",
                "性能问题",
            ),
        ) or cls._contains_any(
            lowered,
            (
                "performance",
                "slow endpoint",
                "bottleneck",
                "n+1",
                "slow query",
                "api performance",
            ),
        )

    @classmethod
    def _has_source_scope_signal(cls, question: str, lowered: str) -> bool:
        return (
            should_search_source(question)
            or cls._contains_any(
                question,
                (
                    "源码",
                    "代码",
                    "实现",
                    "函数",
                    "文件",
                    "类",
                    "方法",
                    "调用链",
                    "配置在哪里",
                    "接口",
                    "从源码",
                    "代码结构",
                ),
            )
            or cls._contains_any(
                lowered,
                (
                    "source",
                    "source code",
                    "implementation",
                    "implemented",
                    "function",
                    "class",
                    "file",
                    "path",
                    "call chain",
                    "config",
                    "api",
                    "endpoint",
                    "from source",
                ),
            )
        )

    @classmethod
    def _has_qualitative_signal(cls, question: str, lowered: str) -> bool:
        return cls._contains_any(
            question,
            ("优点", "缺点", "亮点", "问题", "风险", "优势", "劣势"),
        ) or cls._contains_any(
            lowered,
            ("advantage", "disadvantage", "strength", "weakness", "risk", "problem"),
        )

    @classmethod
    def _requires_high_source_budget(cls, question: str, lowered: str) -> bool:
        return (
            cls._has_security_signal(question, lowered)
            or cls._has_performance_signal(question, lowered)
            or cls._contains_any(question, ("从源码", "源码看"))
            or cls._contains_any(lowered, ("from source", "source-level"))
        )

    @classmethod
    def _classify_rag_intent(
        cls, question: str, planner_terms: Sequence[str]
    ) -> Tuple[Literal["doc", "source", "mixed"], str]:
        lowered = question.lower()
        doc_scope = cls._has_document_scope_signal(question, lowered)
        arch_signal = cls._has_architecture_signal(question, lowered)
        security_signal = cls._has_security_signal(question, lowered)
        performance_signal = cls._has_performance_signal(question, lowered)
        source_signal = cls._has_source_scope_signal(question, lowered)
        qualitative_signal = cls._has_qualitative_signal(question, lowered)
        planner_has_terms = bool(planner_terms)

        if doc_scope and not (source_signal or security_signal or performance_signal):
            return "doc", "explicit_document_scope"
        if arch_signal and (source_signal or security_signal or performance_signal):
            return "mixed", "architecture_plus_source_or_risk"
        if doc_scope and (source_signal or security_signal or performance_signal):
            return "mixed", "document_object_plus_source_or_risk"
        if security_signal:
            return "source", "security_requires_source_evidence"
        if performance_signal:
            return "source", "performance_requires_source_evidence"
        if source_signal:
            return "source", "source_detail_wording"
        if arch_signal:
            return "doc", "architecture_document_context"
        if qualitative_signal:
            return "doc", "qualitative_document_context"
        if planner_has_terms and has_source_detail_wording(question):
            return "source", "planner_terms_with_source_detail_wording"
        return "doc", "default_document_context"

    def _base_source_limits(self) -> SourceSearchLimits:
        limits = getattr(self.source_searcher, "limits", None)
        if isinstance(limits, SourceSearchLimits):
            return limits
        return SourceSearchLimits.from_config()

    @staticmethod
    def _configured_source_limit(name: str, default: int) -> int:
        return max(0, int(getattr(CONFIG, name, default)))

    def _cap_source_budget_value(
        self,
        source_budget: str,
        field: str,
        base_value: int,
        budget_value: int,
        config_name: str,
        config_default: int,
    ) -> int:
        configured_value = self._configured_source_limit(config_name, config_default)
        effective = min(base_value, budget_value)
        if (
            configured_value != config_default
            and configured_value > budget_value
            and effective == budget_value
        ):
            logger.warning(
                "rag_source_budget_cap_clamped source_budget=%s field=%s "
                "configured_cap=%s budget_cap=%s effective_cap=%s",
                source_budget,
                field,
                configured_value,
                budget_value,
                effective,
            )
        return effective

    def _resolve_source_budget_caps(self, source_budget: str) -> Dict[str, int]:
        table = self.SOURCE_BUDGET_TABLE.get(
            source_budget, self.SOURCE_BUDGET_TABLE["none"]
        )
        if source_budget == "none":
            return dict(table)

        base = self._base_source_limits()
        return {
            "source_max_scanned_files": self._cap_source_budget_value(
                source_budget,
                "source_max_scanned_files",
                base.max_scanned_files,
                table["source_max_scanned_files"],
                "RAG_SOURCE_SEARCH_MAX_SCANNED_FILES",
                3000,
            ),
            "source_max_candidate_files": self._cap_source_budget_value(
                source_budget,
                "source_max_candidate_files",
                base.max_candidate_files,
                table["source_max_candidate_files"],
                "RAG_SOURCE_SEARCH_MAX_CANDIDATE_FILES",
                20,
            ),
            "source_max_snippets": self._cap_source_budget_value(
                source_budget,
                "source_max_snippets",
                base.max_snippets,
                table["source_max_snippets"],
                "RAG_SOURCE_SEARCH_MAX_SNIPPETS",
                5,
            ),
            "source_max_context_chars": self._cap_source_budget_value(
                source_budget,
                "source_max_context_chars",
                base.max_context_chars,
                table["source_max_context_chars"],
                "RAG_SOURCE_SEARCH_MAX_CONTEXT_CHARS",
                12000,
            ),
            "source_rewrite_max_calls": table["source_rewrite_max_calls"],
            "source_salvage_max_calls": table["source_salvage_max_calls"],
        }

    def _resolve_intent_budget(
        self, intent_type: Literal["doc", "source", "mixed"], question: str
    ) -> RAGIntentBudgetDecision:
        lowered = question.lower()
        if intent_type == "doc":
            doc_budget = "high"
            source_budget = "none"
        elif intent_type == "source":
            doc_budget = "low"
            source_budget = "high"
        else:
            doc_budget = "medium"
            source_budget = (
                "high"
                if self._requires_high_source_budget(question, lowered)
                else "medium"
            )

        resolved = dict(self.DOC_BUDGET_TABLE[doc_budget])
        resolved.update(self._resolve_source_budget_caps(source_budget))
        return RAGIntentBudgetDecision(
            intent_type=intent_type,
            doc_budget=doc_budget,
            source_budget=source_budget,
            reason=f"{intent_type}:{doc_budget}/{source_budget}",
            resolved=resolved,
        )

    @staticmethod
    def _bounded_reason(reason: str, limit: int = 120) -> str:
        reason = re.sub(r"\s+", "_", str(reason or "").strip())
        return reason[:limit] or "unspecified"

    def _intent_budget_gate_node(self, state: RAGState) -> RAGState:
        original_question = state.get("original_question", state["question"])
        planner_terms = state.get("query_analysis_source_search_terms", [])
        intent_type, reason = self._classify_rag_intent(
            original_question, planner_terms
        )
        decision = self._resolve_intent_budget(intent_type, original_question)
        gate_reason = self._bounded_reason(reason)
        resolved = decision.resolved

        logger.info(
            "rag_intent_budget_gate status=ok mode=%s repo_dir=%s intent_type=%s "
            "doc_budget=%s source_budget=%s reason=%s question_chars=%s "
            "planner_terms=%s wiki_max_rounds=%s wiki_retrieval_k=%s "
            "wiki_rerank_top_n=%s wiki_judge_max_calls=%s "
            "source_max_scanned_files=%s source_max_candidate_files=%s "
            "source_max_snippets=%s source_max_context_chars=%s",
            self.mode,
            state.get("repo_dir", ""),
            decision.intent_type,
            decision.doc_budget,
            decision.source_budget,
            gate_reason,
            len(original_question),
            len(planner_terms or []),
            resolved["wiki_max_rounds"],
            resolved["wiki_retrieval_k"],
            resolved["wiki_rerank_top_n"],
            resolved["wiki_judge_max_calls"],
            resolved["source_max_scanned_files"],
            resolved["source_max_candidate_files"],
            resolved["source_max_snippets"],
            resolved["source_max_context_chars"],
        )

        return {
            "intent_type": decision.intent_type,
            "doc_budget": decision.doc_budget,
            "source_budget": decision.source_budget,
            "intent_gate_status": "ok",
            "intent_gate_reason": gate_reason,
            **resolved,
            "messages": state["messages"]
            + [
                SystemMessage(
                    content=(
                        f"[IntentBudget]: intent={decision.intent_type} "
                        f"doc={decision.doc_budget} source={decision.source_budget}"
                    )
                )
            ],
        }

    @staticmethod
    def _route_after_intent_budget_gate(state: RAGState) -> str:
        intent_type = state.get("intent_type") or "doc"
        if state.get("intent_gate_status") != "ok" and state.get(
            "source_search_context"
        ):
            intent_type = "source"
        if intent_type == "doc":
            return "retrieve"
        return "source_search"

    def _route_after_retrieve(self, state: RAGState) -> str:
        if (
            state.get("intent_gate_status") == "ok"
            and state.get("intent_type") == "source"
        ):
            return "evidence_merge"
        if self.mode == "fast":
            return "source_search"
        return "judge"

    def _route_after_judge(self, state: RAGState) -> str:
        if state.get("intent_gate_status") == "ok":
            if not state.get("is_sufficient", False) and state.get(
                "wiki_retrieval_rounds", 0
            ) < state.get("wiki_max_rounds", self.max_retrieval_attempts):
                return "retrieve"
            return "evidence_merge"
        return "source_search" if state.get("is_sufficient", False) else "retrieve"

    @staticmethod
    def _route_after_source_search(state: RAGState) -> str:
        if state.get("intent_gate_status") != "ok":
            return "generate"

        intent_type = state.get("intent_type", "doc")
        if intent_type == "mixed":
            return (
                "retrieve"
                if state.get("doc_budget") != "none"
                and state.get("wiki_retrieval_rounds", 0)
                < state.get("wiki_max_rounds", 0)
                else "evidence_merge"
            )
        if intent_type == "source":
            if state.get("source_evidence_status") == "sufficient":
                return "evidence_merge"
            return (
                "retrieve"
                if state.get("doc_budget") != "none"
                and state.get("wiki_retrieval_rounds", 0)
                < state.get("wiki_max_rounds", 0)
                else "evidence_merge"
            )
        return "evidence_merge"

    def _invoke_llm(self, prompt: HumanMessage) -> str:
        """Invoke LLM with prompt and return response."""
        llm = CONFIG.get_llm()
        return llm.invoke([prompt]).content.strip()

    def _query_analysis_node(self, state: RAGState) -> RAGState:
        """Analyze smart/cite questions with one validated structured planner call."""
        original_question = state.get("original_question", state["question"])
        repo_name = state.get("repo_name", "")
        repo_dir = state.get("repo_dir", "")
        started = time.perf_counter()
        try:
            prompt = self._create_query_analysis_prompt(
                original_question, repo_name, self._get_history(state)
            )
            invocation = self._invoke_query_analysis_with_outcome(prompt)
            normalized = self._normalize_query_analysis(invocation.analysis)
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.info(
                "rag_query_analysis status=ok outcome=%s mode=%s repo_dir=%s "
                "repo_name=%s is_repo_related=%s question_chars=%s "
                "retrieval_query_chars=%s source_terms=%s "
                "source_term_values=%s needs_clarification=%s elapsed_ms=%s",
                invocation.outcome,
                self.mode,
                repo_dir,
                repo_name,
                normalized.is_repo_related,
                len(original_question),
                len(normalized.doc_retrieval_query),
                len(normalized.source_search_terms),
                SourceCodeSearcher._loggable_terms(normalized.source_search_terms),
                normalized.needs_clarification,
                elapsed_ms,
            )
            history = self._get_history(state)
            clar_needed = False
            clar_question = ""
            clar_reason = ""
            update: RAGState = {
                "query_analysis_status": "ok",
                "query_analysis_reason": normalized.reason,
                "query_analysis_source_search_terms": normalized.source_search_terms,
                "is_repo_related": normalized.is_repo_related,
                "original_question": original_question,
                "clarification_needed": False,
                "clarification_question": "",
                "clarification_reason": "",
                "messages": state["messages"]
                + [
                    SystemMessage(
                        content="[QueryAnalysis]: status=ok route=pending"
                    )
                ],
            }
            if normalized.is_repo_related:
                heuristic_needed, heuristic_question, heuristic_reason = (
                    self._should_clarify_query(
                        original_question, history, normalized, repo_name
                    )
                )
                clar_allowed = (
                    not normalized.source_search_terms
                    and not self._is_broad_doc_question(original_question)
                )
                clar_needed = bool(
                    clar_allowed
                    and (normalized.needs_clarification or heuristic_needed)
                )
                if clar_needed:
                    clar_question = (
                        normalized.clarification_question
                        or heuristic_question
                        or self._default_clarification_question(
                            original_question, repo_name
                        )
                    )
                    clar_reason = (
                        "llm_needs_clarification"
                        if normalized.needs_clarification
                        else heuristic_reason
                    )
                    update["clarification_needed"] = True
                    update["clarification_question"] = clar_question
                    update["clarification_reason"] = clar_reason
                else:
                    update["question"] = normalized.doc_retrieval_query or original_question
            route = self._route_after_query_analysis(update)
            update["messages"] = state["messages"] + [
                SystemMessage(
                    content=(
                        f"[QueryAnalysis]: status=ok route={route} "
                        f"terms={len(normalized.source_search_terms)} "
                        f"clarify={clar_needed}"
                    )
                )
            ]
            return update
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            outcome = "failed"
            diagnostic_exc = exc
            if isinstance(exc, RAGQueryAnalysisInvocationError):
                outcome = exc.outcome
                diagnostic_exc = exc.cause
            reason = self._exception_diagnostic(diagnostic_exc)
            logger.warning(
                "rag_query_analysis status=failed fallback=legacy reason=%s "
                "outcome=%s mode=%s repo_dir=%s repo_name=%s question_chars=%s "
                "elapsed_ms=%s",
                reason,
                outcome,
                self.mode,
                repo_dir,
                repo_name,
                len(original_question),
                elapsed_ms,
            )
            return {
                "query_analysis_status": "failed",
                "query_analysis_reason": reason,
                "query_analysis_source_search_terms": [],
                "clarification_needed": False,
                "clarification_question": "",
                "clarification_reason": "",
                "messages": state["messages"]
                + [
                    SystemMessage(
                        content=f"[QueryAnalysis]: status=failed fallback=legacy reason={reason}"
                    )
                ],
            }

    def _invoke_query_analysis_with_outcome(
        self, prompt: HumanMessage
    ) -> RAGQueryAnalysisInvocation:
        """Invoke the structured query planner and return request-local diagnostics."""
        llm = CONFIG.get_llm()
        native_error = ""
        if bool(getattr(CONFIG, "LLM_SUPPORTS_STRUCTURED_OUTPUT", False)) and hasattr(
            llm, "with_structured_output"
        ):
            try:
                structured_llm = llm.with_structured_output(
                    RAGQueryAnalysis, include_raw=True
                )
                result = structured_llm.invoke([prompt])
                analysis = self._coerce_structured_query_analysis(result)
                analysis = self._normalize_query_analysis(analysis)
                return RAGQueryAnalysisInvocation(
                    analysis=analysis,
                    outcome="native_structured_success",
                )
            except Exception as exc:
                native_error = type(exc).__name__
                logger.info(
                    "rag_query_analysis native_status=failed fallback=json reason=%s",
                    native_error,
                )

        try:
            response = llm.invoke([prompt])
            content = self._extract_answer_text(response)
            analysis = self._parse_query_analysis_json(content)
            analysis = self._normalize_query_analysis(analysis)
        except Exception as exc:
            outcome = "json_failed_after_native" if native_error else "json_failed"
            raise RAGQueryAnalysisInvocationError(outcome, exc) from exc

        outcome = "json_fallback_success" if native_error else "json_success"
        invocation = RAGQueryAnalysisInvocation(
            analysis=analysis,
            outcome=outcome,
        )
        if native_error:
            logger.info(
                "rag_query_analysis native_status=failed json_status=ok reason=%s",
                native_error,
            )
        return invocation

    @classmethod
    def _coerce_structured_query_analysis(cls, result: Any) -> RAGQueryAnalysis:
        if not isinstance(result, dict):
            raise ValueError("invalid_native_result")
        if result.get("parsing_error") is not None:
            raise ValueError("native_parsing_error")
        parsed = result.get("parsed")
        if parsed is None:
            raise ValueError("native_parsed_none")
        if isinstance(parsed, RAGQueryAnalysis):
            return parsed
        if isinstance(parsed, BaseModel):
            parsed = parsed.model_dump()
        if isinstance(parsed, dict):
            cls._validate_query_analysis_payload(parsed)
            return RAGQueryAnalysis.model_validate(parsed)
        raise ValueError("invalid_native_parsed")

    @classmethod
    def _parse_query_analysis_json(cls, content: str) -> RAGQueryAnalysis:
        parsed = json.loads(cls._strip_json_fences(content))
        if not isinstance(parsed, dict) or not parsed:
            raise ValueError("invalid_json_payload")
        cls._validate_query_analysis_payload(parsed)
        return RAGQueryAnalysis.model_validate(parsed)

    @staticmethod
    def _validate_query_analysis_payload(payload: Dict[str, Any]) -> None:
        required_keys = {
            "is_repo_related",
            "doc_retrieval_query",
            "source_search_terms",
            "reason",
        }
        optional_keys = {"needs_clarification", "clarification_question"}
        payload_keys = set(payload.keys())
        if not required_keys.issubset(payload_keys) or not payload_keys.issubset(
            required_keys | optional_keys
        ):
            raise ValueError("invalid_query_analysis_keys")

    @classmethod
    def _normalize_query_analysis(cls, analysis: RAGQueryAnalysis) -> RAGQueryAnalysis:
        doc_retrieval_query = str(analysis.doc_retrieval_query or "").strip()[:500]
        needs_clarification = bool(analysis.needs_clarification)
        if analysis.is_repo_related and not needs_clarification and not doc_retrieval_query:
            raise ValueError("missing_doc_retrieval_query")
        return RAGQueryAnalysis(
            is_repo_related=analysis.is_repo_related,
            doc_retrieval_query=doc_retrieval_query,
            source_search_terms=cls._normalize_source_search_terms(
                analysis.source_search_terms
            ),
            needs_clarification=needs_clarification,
            clarification_question=cls._bounded_plain_text(
                analysis.clarification_question, 300
            ),
            reason=cls._bounded_diagnostic(analysis.reason),
        )

    @staticmethod
    def _bounded_plain_text(value: str, limit: int = 300) -> str:
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        return text[:limit]

    @classmethod
    def _has_ambiguous_reference(cls, question: str) -> bool:
        text = str(question or "")
        lowered = text.lower()
        chinese_ambiguous = cls._contains_any(
            text,
            (
                "这个流程",
                "这个服务",
                "这个模块",
                "这个接口",
                "这个功能",
                "这里",
                "它",
            ),
        )
        english_ambiguous = bool(
            re.search(
                r"\b(this\s+(flow|service|module|endpoint|feature)|this|it)\b",
                lowered,
            )
        )
        return chinese_ambiguous or english_ambiguous

    @classmethod
    def _is_broad_doc_question(cls, question: str) -> bool:
        text = str(question or "")
        lowered = text.lower()
        return cls._has_document_scope_signal(text, lowered) or cls._contains_any(
            text,
            (
                "这个项目是做什么",
                "项目是做什么",
                "项目结构",
                "整体架构",
                "有哪些模块",
                "模块有哪些",
                "介绍一下这个项目",
            ),
        ) or cls._contains_any(
            lowered,
            (
                "what does this repository do",
                "what does this project do",
                "project structure",
                "overall architecture",
                "architecture",
                "structure",
                "readme",
            ),
        )

    @staticmethod
    def _default_clarification_question(_question: str, _repo_name: str) -> str:
        return (
            "我还不能确定你指的是仓库里的哪一部分。"
            "请补充具体文件、类名、函数名、接口名、模块名或业务对象。"
        )

    def _should_clarify_query(
        self,
        original_question: str,
        history: str,
        analysis: RAGQueryAnalysis,
        repo_name: str,
    ) -> Tuple[bool, str, str]:
        if not analysis.is_repo_related:
            return False, "", ""
        if analysis.source_search_terms:
            return False, "", ""
        if self._is_broad_doc_question(original_question):
            return False, "", ""
        if not self._has_ambiguous_reference(original_question):
            return False, "", ""
        if str(history or "").strip():
            return False, "", ""
        return (
            True,
            self._default_clarification_question(original_question, repo_name),
            "ambiguous_reference_no_history",
        )

    def _invoke_intent_check_with_outcome(
        self, prompt: HumanMessage
    ) -> RAGIntentCheckInvocation:
        """Invoke repository intent check with validated structured output."""
        llm = CONFIG.get_llm()
        native_error = ""
        if bool(getattr(CONFIG, "LLM_SUPPORTS_STRUCTURED_OUTPUT", False)) and hasattr(
            llm, "with_structured_output"
        ):
            try:
                structured_llm = llm.with_structured_output(
                    RAGIntentCheckDecision, include_raw=True
                )
                result = structured_llm.invoke([prompt])
                decision = self._coerce_structured_intent_check(result)
                decision = self._normalize_intent_check_decision(decision)
                return RAGIntentCheckInvocation(
                    decision=decision,
                    outcome="native_structured_success",
                )
            except Exception as exc:
                native_error = type(exc).__name__
                logger.info(
                    "rag_intent_check native_status=failed fallback=json reason=%s",
                    native_error,
                )

        try:
            response = llm.invoke([prompt])
            content = self._extract_answer_text(response)
            decision = self._parse_intent_check_json(content)
            decision = self._normalize_intent_check_decision(decision)
        except Exception as exc:
            outcome = "json_failed_after_native" if native_error else "json_failed"
            raise RAGIntentCheckInvocationError(outcome, exc) from exc

        outcome = "json_fallback_success" if native_error else "json_success"
        invocation = RAGIntentCheckInvocation(decision=decision, outcome=outcome)
        if native_error:
            logger.info(
                "rag_intent_check native_status=failed json_status=ok reason=%s",
                native_error,
            )
        return invocation

    @classmethod
    def _coerce_structured_intent_check(
        cls, result: Any
    ) -> RAGIntentCheckDecision:
        if not isinstance(result, dict):
            raise ValueError("invalid_native_result")
        if result.get("parsing_error") is not None:
            raise ValueError("native_parsing_error")
        parsed = result.get("parsed")
        if parsed is None:
            raise ValueError("native_parsed_none")
        if isinstance(parsed, RAGIntentCheckDecision):
            return parsed
        if isinstance(parsed, BaseModel):
            parsed = parsed.model_dump()
        if isinstance(parsed, dict):
            cls._validate_intent_check_payload(parsed)
            return RAGIntentCheckDecision.model_validate(parsed)
        raise ValueError("invalid_native_parsed")

    @classmethod
    def _parse_intent_check_json(cls, content: str) -> RAGIntentCheckDecision:
        parsed = json.loads(cls._strip_json_fences(content))
        if not isinstance(parsed, dict) or not parsed:
            raise ValueError("invalid_json_payload")
        cls._validate_intent_check_payload(parsed)
        return RAGIntentCheckDecision.model_validate(parsed)

    @staticmethod
    def _validate_intent_check_payload(payload: Dict[str, Any]) -> None:
        expected_keys = {"is_repo_related", "reason"}
        if set(payload.keys()) != expected_keys:
            raise ValueError("invalid_intent_check_keys")

    @classmethod
    def _normalize_intent_check_decision(
        cls, decision: RAGIntentCheckDecision
    ) -> RAGIntentCheckDecision:
        return RAGIntentCheckDecision(
            is_repo_related=decision.is_repo_related,
            reason=cls._bounded_diagnostic(decision.reason),
        )

    def _invoke_document_sufficiency_with_outcome(
        self, prompt: HumanMessage
    ) -> RAGDocumentSufficiencyInvocation:
        """Invoke document sufficiency check with validated structured output."""
        llm = CONFIG.get_llm()
        native_error = ""
        if bool(getattr(CONFIG, "LLM_SUPPORTS_STRUCTURED_OUTPUT", False)) and hasattr(
            llm, "with_structured_output"
        ):
            try:
                structured_llm = llm.with_structured_output(
                    RAGDocumentSufficiencyDecision, include_raw=True
                )
                result = structured_llm.invoke([prompt])
                decision = self._coerce_structured_document_sufficiency(result)
                decision = self._normalize_document_sufficiency_decision(decision)
                return RAGDocumentSufficiencyInvocation(
                    decision=decision,
                    outcome="native_structured_success",
                )
            except Exception as exc:
                native_error = type(exc).__name__
                logger.info(
                    "rag_judge native_status=failed fallback=json reason=%s",
                    native_error,
                )

        try:
            response = llm.invoke([prompt])
            content = self._extract_answer_text(response)
            decision = self._parse_document_sufficiency_json(content)
            decision = self._normalize_document_sufficiency_decision(decision)
        except Exception as exc:
            outcome = "json_failed_after_native" if native_error else "json_failed"
            raise RAGDocumentSufficiencyInvocationError(outcome, exc) from exc

        outcome = "json_fallback_success" if native_error else "json_success"
        invocation = RAGDocumentSufficiencyInvocation(
            decision=decision,
            outcome=outcome,
        )
        if native_error:
            logger.info(
                "rag_judge native_status=failed json_status=ok reason=%s",
                native_error,
            )
        return invocation

    @classmethod
    def _coerce_structured_document_sufficiency(
        cls, result: Any
    ) -> RAGDocumentSufficiencyDecision:
        if not isinstance(result, dict):
            raise ValueError("invalid_native_result")
        if result.get("parsing_error") is not None:
            raise ValueError("native_parsing_error")
        parsed = result.get("parsed")
        if parsed is None:
            raise ValueError("native_parsed_none")
        if isinstance(parsed, RAGDocumentSufficiencyDecision):
            return parsed
        if isinstance(parsed, BaseModel):
            parsed = parsed.model_dump()
        if isinstance(parsed, dict):
            cls._validate_document_sufficiency_payload(parsed)
            return RAGDocumentSufficiencyDecision.model_validate(parsed)
        raise ValueError("invalid_native_parsed")

    @classmethod
    def _parse_document_sufficiency_json(
        cls, content: str
    ) -> RAGDocumentSufficiencyDecision:
        parsed = json.loads(cls._strip_json_fences(content))
        if not isinstance(parsed, dict) or not parsed:
            raise ValueError("invalid_json_payload")
        cls._validate_document_sufficiency_payload(parsed)
        return RAGDocumentSufficiencyDecision.model_validate(parsed)

    @staticmethod
    def _validate_document_sufficiency_payload(payload: Dict[str, Any]) -> None:
        expected_keys = {"is_sufficient", "reason"}
        if set(payload.keys()) != expected_keys:
            raise ValueError("invalid_document_sufficiency_keys")

    @classmethod
    def _normalize_document_sufficiency_decision(
        cls, decision: RAGDocumentSufficiencyDecision
    ) -> RAGDocumentSufficiencyDecision:
        return RAGDocumentSufficiencyDecision(
            is_sufficient=decision.is_sufficient,
            reason=cls._bounded_diagnostic(decision.reason),
        )

    @staticmethod
    def _bounded_diagnostic(value: Any, limit: int = 300) -> str:
        return str(value or "").strip()[:limit]

    @classmethod
    def _exception_diagnostic(cls, exc: Exception) -> str:
        detail = str(exc).strip()
        if detail:
            return cls._bounded_diagnostic(f"{type(exc).__name__}:{detail}")
        return cls._bounded_diagnostic(type(exc).__name__)

    def _check_intent_node(self, state: RAGState) -> RAGState:
        """Determine if question is repository-related."""
        question = state["question"]
        repo_name = state["repo_name"]
        repo_dir = state.get("repo_dir", "")
        started = time.perf_counter()

        prompt = self._create_intent_check_prompt(question, repo_name)
        try:
            invocation = self._invoke_intent_check_with_outcome(prompt)
            decision = self._normalize_intent_check_decision(invocation.decision)
            is_repo_related = decision.is_repo_related
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.info(
                "rag_intent_check status=ok outcome=%s mode=%s repo_dir=%s "
                "repo_name=%s is_repo_related=%s reason=%s question_chars=%s "
                "elapsed_ms=%s",
                invocation.outcome,
                self.mode,
                repo_dir,
                repo_name,
                is_repo_related,
                decision.reason,
                len(question),
                elapsed_ms,
            )
            system_message = (
                f"[Intent]: {'Repository' if is_repo_related else 'General'} question"
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            outcome = "failed"
            diagnostic_exc = exc
            if isinstance(exc, RAGIntentCheckInvocationError):
                outcome = exc.outcome
                diagnostic_exc = exc.cause
            reason = self._exception_diagnostic(diagnostic_exc)
            is_repo_related = False
            logger.warning(
                "rag_intent_check status=failed fallback=direct reason=%s "
                "outcome=%s mode=%s repo_dir=%s repo_name=%s question_chars=%s "
                "elapsed_ms=%s",
                reason,
                outcome,
                self.mode,
                repo_dir,
                repo_name,
                len(question),
                elapsed_ms,
            )
            system_message = "[Intent]: General question (structured parse failed)"

        return {
            "is_repo_related": is_repo_related,
            "original_question": question,
            "messages": state["messages"]
            + [SystemMessage(content=system_message)],
        }

    def _rewrite_node(self, state: RAGState) -> RAGState:
        """Refine question for better retrieval."""
        original_question = state["question"]
        repo_name = state["repo_name"]

        prompt = self._create_rewrite_prompt(original_question, repo_name)
        started = time.perf_counter()
        try:
            refined_question = self._invoke_llm(prompt)
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.warning(
                "rag_rewrite status=failed reason=%s mode=%s repo_dir=%s "
                "repo_name=%s question_chars=%s elapsed_ms=%s",
                type(exc).__name__,
                self.mode,
                state.get("repo_dir", ""),
                repo_name,
                len(original_question),
                elapsed_ms,
            )
            raise
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        changed = refined_question.strip() != original_question.strip()
        logger.info(
            "rag_rewrite status=ok mode=%s repo_dir=%s repo_name=%s changed=%s "
            "question_chars=%s refined_chars=%s elapsed_ms=%s",
            self.mode,
            state.get("repo_dir", ""),
            repo_name,
            changed,
            len(original_question),
            len(refined_question),
            elapsed_ms,
        )

        return {
            "question": refined_question,
            "messages": state["messages"]
            + [
                SystemMessage(
                    content=f"[Rewrite]: '{original_question}' -> '{refined_question}'"
                )
            ],
        }

    def _judge_node(self, state: RAGState) -> RAGState:
        """Judge if accumulated documents are sufficient.

        Uses accumulated_docs (all documents from all retrieval rounds) for judgment.
        If documents are insufficient, retry with larger k .
        """
        original_question = state.get("original_question", state["question"])
        accumulated_docs: List[AccumulatedDoc] = state.get("accumulated_docs") or []
        retrieval_count = state.get("retrieval_count", 0)
        wiki_rounds = state.get("wiki_retrieval_rounds", retrieval_count)
        wiki_judge_calls = state.get("wiki_judge_calls", 0)
        wiki_max_rounds = state.get("wiki_max_rounds", self.max_retrieval_attempts)
        wiki_judge_max_calls = state.get(
            "wiki_judge_max_calls", self.max_retrieval_attempts
        )

        if wiki_judge_max_calls <= 0:
            return {
                "is_sufficient": True,
                "messages": state["messages"]
                + [SystemMessage(content="[Judge]: Skipped by retrieval budget")],
            }

        if wiki_rounds >= wiki_max_rounds or wiki_judge_calls >= wiki_judge_max_calls:
            return {
                "is_sufficient": True,
                "retrieval_count": max(retrieval_count, wiki_rounds),
                "wiki_judge_calls": wiki_judge_calls,
                "messages": state["messages"]
                + [
                    SystemMessage(
                        content=f"[Judge]: Max budget reached (rounds={wiki_rounds}, "
                        f"judge_calls={wiki_judge_calls}), using "
                        f"{len(accumulated_docs)} accumulated docs"
                    )
                ],
            }

        if not accumulated_docs:
            # No documents found, retry with larger k
            return {
                "is_sufficient": False,
                "retrieval_count": retrieval_count + 1,
                "wiki_judge_calls": wiki_judge_calls,
                "messages": state["messages"]
                + [
                    SystemMessage(
                        content=f"[Judge]: No documents found, retrying with larger k"
                    )
                ],
            }

        # Judge against the same parent-backed context used for generation.
        selected_docs = self._select_final_documents(
            original_question, accumulated_docs, state.get("repo_dir", ""), state
        )
        wiki_context = self._build_context_from_docs(selected_docs)
        if state.get("intent_type") == "mixed":
            context = self._merge_context_sections(
                intent_type="mixed",
                wiki_context=wiki_context,
                source_context=state.get("source_search_context", ""),
                source_evidence_status=state.get("source_evidence_status", "not_run"),
            )
        else:
            context = wiki_context

        next_judge_calls = wiki_judge_calls + 1
        prompt = self._create_judge_prompt(original_question, context)
        started = time.perf_counter()
        try:
            invocation = self._invoke_document_sufficiency_with_outcome(prompt)
            decision = self._normalize_document_sufficiency_decision(
                invocation.decision
            )
            is_sufficient = decision.is_sufficient
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.info(
                "rag_judge status=ok outcome=%s mode=%s repo_dir=%s "
                "is_sufficient=%s reason=%s question_chars=%s context_chars=%s "
                "wiki_judge_calls=%s elapsed_ms=%s",
                invocation.outcome,
                self.mode,
                state.get("repo_dir", ""),
                is_sufficient,
                decision.reason,
                len(original_question),
                len(context),
                next_judge_calls,
                elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            outcome = "failed"
            diagnostic_exc = exc
            if isinstance(exc, RAGDocumentSufficiencyInvocationError):
                outcome = exc.outcome
                diagnostic_exc = exc.cause
            reason = self._exception_diagnostic(diagnostic_exc)
            is_sufficient = False
            logger.warning(
                "rag_judge status=failed fallback=insufficient reason=%s "
                "outcome=%s mode=%s repo_dir=%s question_chars=%s "
                "context_chars=%s wiki_judge_calls=%s elapsed_ms=%s",
                reason,
                outcome,
                self.mode,
                state.get("repo_dir", ""),
                len(original_question),
                len(context),
                next_judge_calls,
                elapsed_ms,
            )

        if not is_sufficient:
            # Documents insufficient, retry with larger k
            return {
                "is_sufficient": False,
                "retrieval_count": retrieval_count + 1,
                "wiki_judge_calls": next_judge_calls,
                "messages": state["messages"]
                + [
                    SystemMessage(
                        content=f"[Judge]: Insufficient (attempt {retrieval_count + 1}), "
                        f"accumulated {len(accumulated_docs)} docs, retrying with larger k"
                    )
                ],
            }

        return {
            "is_sufficient": True,
            "retrieval_count": retrieval_count + 1,
            "wiki_judge_calls": next_judge_calls,
            "messages": state["messages"]
            + [
                SystemMessage(
                    content=f"[Judge]: Sufficient (attempt {retrieval_count + 1}), "
                    f"accumulated {len(accumulated_docs)} docs"
                )
            ],
        }

    def _retrieve_node(self, state: RAGState) -> RAGState:
        """Retrieve ranked dense/BM25 child candidates and accumulate evidence."""
        question = state["question"]
        repo_dir = state["repo_dir"]
        retrieval_count = state.get("retrieval_count", 0)
        wiki_retrieval_k = state.get("wiki_retrieval_k", self.retrieval_k)
        wiki_dense_cap = state.get(
            "wiki_dense_candidate_cap",
            self.retrieval_k * max(1, self.max_retrieval_attempts),
        )
        wiki_bm25_cap = state.get(
            "wiki_bm25_candidate_cap",
            self.retrieval_k * max(1, self.max_retrieval_attempts),
        )

        # Scale k based on retrieval round: k, 2k, 3k, ...
        current_k = wiki_retrieval_k * (retrieval_count + 1)
        if wiki_dense_cap:
            current_k = min(current_k, wiki_dense_cap)
        if self.mode == "fast" and repo_dir in self.repo_parent_stores:
            # Child chunks are retrieval candidates, but generation consumes
            # unique parents. Overfetch children so duplicate parent hits do not
            # starve the final parent context in fast mode.
            current_k = max(current_k, self.rerank_top_n)

        accumulated_docs: List[AccumulatedDoc] = list(
            state.get("accumulated_docs") or []
        )
        new_candidates: List[RetrievalCandidate] = []

        if repo_dir and repo_dir in self.vectorstores:
            docs_with_scores = self.vectorstores[repo_dir].similarity_search_with_score(
                question, k=current_k
            )
        else:
            raise RAGAgentError(
                "INDEX_UNAVAILABLE",
                f"No vectorstore is available for repository '{repo_dir}'.",
            )

        # Note: Chroma returns (doc, distance), lower distance = more similar
        # We convert distance to similarity score: score = 1 / (1 + distance)
        for rank, (doc, distance) in enumerate(docs_with_scores, start=1):
            similarity_score = 1.0 / (1.0 + distance)
            new_candidates.append(
                RetrievalCandidate(
                    document=doc,
                    raw_score=similarity_score,
                    retriever="dense",
                    round_num=retrieval_count,
                    rank=rank,
                    identity=self._get_doc_source(doc),
                )
            )

        bm25_results: List[Tuple[Document, float]] = []
        bm25_skipped_reason = ""
        bm25_available = repo_dir in self.repo_bm25_indexes
        bm25_k = 0
        if not self.hybrid_retrieval_enabled:
            bm25_skipped_reason = "hybrid_disabled"
        elif self.bm25_top_k_multiplier == 0:
            bm25_skipped_reason = "top_k_multiplier_zero"
        elif not bm25_available:
            bm25_skipped_reason = self.repo_bm25_status.get(repo_dir) or "unavailable"
        else:
            bm25_k = current_k * self.bm25_top_k_multiplier
            if wiki_bm25_cap:
                bm25_k = min(bm25_k, wiki_bm25_cap)
            try:
                bm25_results = self.repo_bm25_indexes[repo_dir].search(
                    question, k=bm25_k
                )
            except Exception as exc:
                bm25_skipped_reason = f"query_error:{type(exc).__name__}"
                self.repo_bm25_status[repo_dir] = bm25_skipped_reason
                logger.warning(
                    "rag_bm25_query_failed repo=%s doc_mode=%s reason=%s exception=%s",
                    repo_dir,
                    (self.repo_wiki_meta.get(repo_dir) or {}).get("doc_mode", ""),
                    bm25_skipped_reason,
                    type(exc).__name__,
                )

        for rank, (doc, score) in enumerate(bm25_results, start=1):
            new_candidates.append(
                RetrievalCandidate(
                    document=doc,
                    raw_score=float(score),
                    retriever="bm25",
                    round_num=retrieval_count,
                    rank=rank,
                    identity=self._get_doc_source(doc),
                )
            )

        new_accumulated_docs = accumulated_docs + new_candidates
        current_docs = self._unique_documents_by_identity(new_accumulated_docs)
        candidate_count = len(new_accumulated_docs)
        unique_child_count = len(current_docs)

        logger.info(
            "rag_retrieve round=%s dense_k=%s bm25_k=%s dense_count=%s bm25_count=%s "
            "candidate_count=%s unique_child_count=%s hybrid_enabled=%s "
            "bm25_available=%s bm25_skipped_reason=%s",
            retrieval_count,
            current_k,
            bm25_k,
            len(docs_with_scores),
            len(bm25_results),
            candidate_count,
            unique_child_count,
            self.hybrid_retrieval_enabled,
            bm25_available,
            bm25_skipped_reason,
        )

        return {
            "documents": current_docs,
            "accumulated_docs": new_accumulated_docs,
            "wiki_retrieval_rounds": state.get("wiki_retrieval_rounds", 0) + 1,
            "messages": state["messages"]
            + [
                SystemMessage(
                    content=(
                        f"[Retrieve]: round={retrieval_count} dense={len(docs_with_scores)} "
                        f"bm25={len(bm25_results)} candidates={candidate_count} "
                        f"unique_children={unique_child_count}"
                    )
                )
            ],
        }

    def _unique_documents_by_identity(
        self, accumulated_docs: List[AccumulatedDoc]
    ) -> List[Document]:
        seen = set()
        docs: List[Document] = []
        for candidate in self._normalize_retrieval_candidates(accumulated_docs):
            if candidate.identity in seen:
                continue
            seen.add(candidate.identity)
            docs.append(candidate.document)
        return docs

    @staticmethod
    def _get_doc_source(doc: Document) -> str:
        """Extract source identifier from document for deduplication."""
        metadata = getattr(doc, "metadata", {}) or {}
        return (
            metadata.get("chunk_id")
            or metadata.get("parent_id")
            or metadata.get("child_id")
            or metadata.get("parent")
            or metadata.get("source_path")
            or metadata.get("source")
            or metadata.get("file_path")
            or metadata.get("path")
            or metadata.get("absolute_source")
            or str(id(doc))  # Fallback to object id
        )

    def _rrf_fusion(
        self, accumulated_docs: List[AccumulatedDoc]
    ) -> List[Tuple[Document, float]]:
        """Apply weighted RRF across dense and BM25 ranked child candidates."""
        if not accumulated_docs:
            return []

        candidates = self._normalize_retrieval_candidates(accumulated_docs)
        best_by_identity_retriever: Dict[Tuple[str, str], RetrievalCandidate] = {}
        source_to_doc: Dict[str, RetrievalCandidate] = {}
        rrf_scores: Dict[str, float] = defaultdict(float)
        dense_scores: Dict[str, float] = defaultdict(float)
        bm25_scores: Dict[str, float] = defaultdict(float)

        for candidate in candidates:
            key = (candidate.identity, candidate.retriever)
            current = best_by_identity_retriever.get(key)
            if current and (current.rank, -current.raw_score) <= (
                candidate.rank,
                -candidate.raw_score,
            ):
                continue
            best_by_identity_retriever[key] = candidate

        for candidate in best_by_identity_retriever.values():
            weight = (
                self.rrf_dense_weight
                if candidate.retriever == "dense"
                else self.rrf_bm25_weight
            )
            if weight > 0:
                rrf_scores[candidate.identity] += weight / (self.rrf_k + candidate.rank)
            if candidate.retriever == "dense":
                dense_scores[candidate.identity] = max(
                    dense_scores[candidate.identity], candidate.raw_score
                )
            else:
                bm25_scores[candidate.identity] = max(
                    bm25_scores[candidate.identity], candidate.raw_score
                )
            chosen = source_to_doc.get(candidate.identity)
            if chosen is None or self._candidate_doc_sort_key(
                candidate
            ) < self._candidate_doc_sort_key(chosen):
                source_to_doc[candidate.identity] = candidate

        retriever_counts: Dict[str, int] = defaultdict(int)
        best_ranks: Dict[str, int] = defaultdict(lambda: 10**9)
        for identity, retriever in best_by_identity_retriever:
            retriever_counts[identity] += 1
            best_ranks[identity] = min(
                best_ranks[identity],
                best_by_identity_retriever[(identity, retriever)].rank,
            )

        result = [
            (source_to_doc[identity].document, rrf_score)
            for identity, rrf_score in rrf_scores.items()
        ]
        result.sort(
            key=lambda item: (
                -item[1],
                -retriever_counts[self._get_doc_source(item[0])],
                best_ranks[self._get_doc_source(item[0])],
                -dense_scores[self._get_doc_source(item[0])],
                -bm25_scores[self._get_doc_source(item[0])],
                self._get_doc_source(item[0]),
            )
        )
        return result

    @staticmethod
    def _candidate_doc_sort_key(candidate: RetrievalCandidate) -> Tuple[int, int, str]:
        retriever_priority = 0 if candidate.retriever == "dense" else 1
        return (candidate.rank, retriever_priority, candidate.identity)

    def _normalize_retrieval_candidates(
        self, accumulated_docs: List[AccumulatedDoc]
    ) -> List[RetrievalCandidate]:
        for item in accumulated_docs:
            if not isinstance(item, RetrievalCandidate):
                raise TypeError(
                    "accumulated_docs must contain RetrievalCandidate items"
                )
        return list(accumulated_docs)

    def _get_cross_encoder(self) -> CrossEncoder:
        """Lazy-load the CrossEncoder model."""
        if self._cross_encoder is None:
            print(f"Loading CrossEncoder model: {self.cross_encoder_model}")
            self._cross_encoder = CrossEncoder(self.cross_encoder_model)
        return self._cross_encoder

    def _rerank_with_cross_encoder(
        self,
        question: str,
        docs_with_scores: List[Tuple[Document, float]],
        rerank_top_n: Optional[int] = None,
    ) -> List[Tuple[Document, float]]:
        """Rerank documents using Cross-Encoder for fine-grained relevance scoring.

        Args:
            question: The user's question
            docs_with_scores: List of (Document, rrf_score) from RRF fusion

        Returns:
            CrossEncoder-ranked candidates followed by unreranked fallback
            candidates in their original RRF order.
        """
        if not docs_with_scores:
            return []

        if not self.use_cross_encoder:
            # Without CrossEncoder there is no expensive rerank candidate set.
            # Preserve all ranked children until parent backfill applies the
            # final top-k limit after parent dedupe.
            return docs_with_scores

        # Take top-N candidates for reranking (cross-encoder is expensive)
        top_n = self.rerank_top_n if rerank_top_n is None else max(0, rerank_top_n)
        candidates = docs_with_scores[:top_n]
        fallback_candidates = docs_with_scores[top_n:]

        # Prepare query-document pairs for cross-encoder
        pairs = [(question, doc.page_content) for doc, _ in candidates]

        # Get cross-encoder scores
        cross_encoder = self._get_cross_encoder()
        scores = cross_encoder.predict(pairs)

        # Build result with cross-encoder scores
        result = [(doc, float(score)) for (doc, _), score in zip(candidates, scores)]

        # Sort by cross-encoder score (descending)
        result.sort(key=lambda x: x[1], reverse=True)
        # Parent backfill can collapse multiple high-scoring child chunks into
        # one parent. Keep lower RRF-ranked children as bounded fallback context
        # without paying CrossEncoder cost for the full candidate list.
        result.extend(fallback_candidates)

        return result

    def _parent_to_document(
        self,
        parent: Dict[str, Any],
        *,
        selected_child_id: str = "",
        expanded_from_parent_id: str = "",
    ) -> Document:
        metadata = {
            key: value
            for key, value in parent.items()
            if key not in {"text", "child_ids"}
        }
        metadata["source"] = parent.get("source_path", "")
        if selected_child_id:
            metadata["chunk_id"] = selected_child_id
        if expanded_from_parent_id:
            metadata["expanded_from_parent_id"] = expanded_from_parent_id
        return Document(page_content=str(parent.get("text") or ""), metadata=metadata)

    @staticmethod
    def _build_parent_neighbor_index(
        parent_store: Dict[str, Dict[str, Any]],
    ) -> Dict[Tuple[str, int], str]:
        index: Dict[Tuple[str, int], str] = {}
        for parent_id, parent in parent_store.items():
            source_path = str(parent.get("source_path") or "")
            try:
                parent_index = int(parent.get("parent_index"))
            except (TypeError, ValueError):
                continue
            index[(source_path, parent_index)] = parent_id
        return index

    def _neighbor_parent_ids(
        self, repo_dir: str, parent: Dict[str, Any]
    ) -> Tuple[str, str]:
        parent_store = self.repo_parent_stores.get(repo_dir) or {}
        source_path = parent.get("source_path")
        try:
            parent_index = int(parent.get("parent_index"))
        except (TypeError, ValueError):
            return "", ""

        neighbor_index = self.repo_parent_neighbor_indexes.get(repo_dir)
        if neighbor_index is None or self.repo_parent_neighbor_store_ids.get(
            repo_dir
        ) != id(parent_store):
            neighbor_index = self._build_parent_neighbor_index(parent_store)
            self.repo_parent_neighbor_indexes[repo_dir] = neighbor_index
            self.repo_parent_neighbor_store_ids[repo_dir] = id(parent_store)

        return (
            neighbor_index.get((str(source_path or ""), parent_index - 1), ""),
            neighbor_index.get((str(source_path or ""), parent_index + 1), ""),
        )

    @staticmethod
    def _log_parent_context_budget_skip(
        parent: Dict[str, Any], parent_chars: int, total_chars: int, budget: int
    ) -> None:
        logger.info(
            "rag_parent_context_budget_skip parent_id=%s source_path=%s "
            "parent_index=%s parent_chars=%s total_chars=%s budget=%s",
            parent.get("parent_id", ""),
            parent.get("source_path", ""),
            parent.get("parent_index", ""),
            parent_chars,
            total_chars,
            budget,
        )

    def _backfill_parent_documents(
        self,
        repo_dir: str,
        docs_with_scores: List[Tuple[Document, float]],
        final_top_k: Optional[int] = None,
    ) -> List[Document]:
        top_k = self.final_top_k if final_top_k is None else max(0, final_top_k)
        parent_store = self.repo_parent_stores.get(repo_dir) or {}
        if not parent_store:
            return [doc for doc, _ in docs_with_scores[:top_k]]

        selected: List[Document] = []
        seen_parent_ids = set()
        total_chars = 0

        for child_doc, _score in docs_with_scores:
            child_metadata = getattr(child_doc, "metadata", {}) or {}
            parent_id = str(child_metadata.get("parent_id") or "")
            parent = parent_store.get(parent_id)
            if not parent or parent_id in seen_parent_ids:
                continue

            parent_doc = self._parent_to_document(
                parent, selected_child_id=str(child_metadata.get("chunk_id") or "")
            )
            parent_chars = len(parent_doc.page_content)
            if total_chars + parent_chars > self.WIKI_MAX_PARENT_CONTEXT_CHARS:
                self._log_parent_context_budget_skip(
                    parent,
                    parent_chars,
                    total_chars,
                    self.WIKI_MAX_PARENT_CONTEXT_CHARS,
                )
                continue
            selected.append(parent_doc)
            seen_parent_ids.add(parent_id)
            total_chars += parent_chars
            if len(selected) >= top_k:
                break

        if not selected:
            return selected

        expanded: List[Document] = []
        for parent_doc in list(selected):
            parent_id = str(parent_doc.metadata.get("parent_id") or "")
            parent = parent_store.get(parent_id)
            if not parent:
                continue

            neighbor_ids = [
                neighbor_id
                for neighbor_id in self._neighbor_parent_ids(repo_dir, parent)
                if neighbor_id
            ]
            if self.mode == "fast":
                if (
                    len(str(parent.get("text") or ""))
                    >= self.WIKI_FAST_NEIGHBOR_PARENT_MAX_CHARS
                ):
                    continue
                neighbor_ids = neighbor_ids[:1]
            elif self.mode not in {"smart", "cite"}:
                continue

            for neighbor_id in neighbor_ids:
                if neighbor_id in seen_parent_ids:
                    continue
                neighbor = parent_store.get(neighbor_id)
                if not neighbor:
                    continue
                neighbor_doc = self._parent_to_document(
                    neighbor, expanded_from_parent_id=parent_id
                )
                neighbor_chars = len(neighbor_doc.page_content)
                if total_chars + neighbor_chars > self.WIKI_MAX_PARENT_CONTEXT_CHARS:
                    self._log_parent_context_budget_skip(
                        neighbor,
                        neighbor_chars,
                        total_chars,
                        self.WIKI_MAX_PARENT_CONTEXT_CHARS,
                    )
                    continue
                expanded.append(neighbor_doc)
                seen_parent_ids.add(neighbor_id)
                total_chars += neighbor_chars
        return selected + expanded

    def _select_final_documents(
        self,
        question: str,
        accumulated_docs: List[AccumulatedDoc],
        repo_dir: str = "",
        state: Optional[RAGState] = None,
    ) -> List[Document]:
        """Select final documents for answer generation.

        Pipeline:
        1. RRF fusion to merge multi-round results
        2. Cross-Encoder reranking for fine-grained relevance
        3. Map child hits to parent context and apply final_top_k after parent dedupe

        Args:
            question: The user's original question
            accumulated_docs: All accumulated documents from retrieval rounds

        Returns:
            List of top-K documents for answer generation
        """
        if not accumulated_docs:
            return []

        rrf_results = self._rrf_fusion(accumulated_docs)
        rerank_top_n = (
            state.get("wiki_rerank_top_n", self.rerank_top_n)
            if state
            else self.rerank_top_n
        )
        final_top_k = (
            state.get("wiki_retrieval_k", self.final_top_k)
            if state
            else self.final_top_k
        )
        reranked_results = self._rerank_with_cross_encoder(
            question, rrf_results, rerank_top_n=rerank_top_n
        )
        return self._backfill_parent_documents(
            repo_dir, reranked_results, final_top_k=final_top_k
        )

    def _source_candidate_cache_key(
        self, repo_dir: str, source_repo_path: Optional[str]
    ) -> SourceCandidateCacheKey:
        repo_key = str(repo_dir or "")
        normalized_path = ""
        snapshot_key = ""
        if source_repo_path:
            normalized_path = os.path.abspath(source_repo_path)
            if os.path.isdir(source_repo_path):
                snapshot_key = self.source_searcher.candidate_snapshot_key(
                    normalized_path
                )
        return (repo_key, normalized_path, snapshot_key)

    @staticmethod
    def _coerce_source_candidate_cache_key(
        value: Any,
    ) -> Optional[SourceCandidateCacheKey]:
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            return None
        return (str(value[0] or ""), str(value[1] or ""), str(value[2] or ""))

    def prepare_source_candidate_terms_with_key(
        self, repo_dir: str, source_repo_path: Optional[str]
    ) -> Tuple[SourceCandidateCacheKey, SourceCandidateTerms]:
        cache_key = self._source_candidate_cache_key(repo_dir, source_repo_path)
        repo_key, normalized_path, snapshot_key = cache_key
        if not repo_key:
            return cache_key, SourceCandidateTerms.empty("missing_repo_dir")

        with self._source_candidate_terms_lock:
            existing = self.repo_source_candidate_terms.get(cache_key)
            if existing is not None:
                return cache_key, existing

            try:
                candidates = self.source_searcher.build_candidate_terms(
                    source_repo_path
                )
            except Exception as exc:
                candidates = SourceCandidateTerms.empty(
                    "failed",
                    repo_path=normalized_path,
                    snapshot_key=snapshot_key,
                    diagnostics={"reason": type(exc).__name__},
                )
                logger.warning(
                    "rag_source_candidates status=failed repo_dir=%s repo_path=%s "
                    "reason=%s",
                    repo_key,
                    normalized_path,
                    type(exc).__name__,
                )
            candidate_key = (
                repo_key,
                normalized_path,
                candidates.snapshot_key or snapshot_key,
            )
            self.repo_source_candidate_terms[candidate_key] = candidates
            return candidate_key, candidates

    def prepare_source_candidate_terms(
        self, repo_dir: str, source_repo_path: Optional[str]
    ) -> SourceCandidateTerms:
        _, candidates = self.prepare_source_candidate_terms_with_key(
            repo_dir, source_repo_path
        )
        return candidates

    def _source_candidate_terms_for_state(
        self, state: RAGState
    ) -> SourceCandidateTerms:
        cache_key = self._coerce_source_candidate_cache_key(
            state.get("source_candidate_cache_key")
        )
        if cache_key is None:
            cache_key = self._source_candidate_cache_key(
                state.get("repo_dir", ""), state.get("source_repo_path")
            )
        with self._source_candidate_terms_lock:
            return self.repo_source_candidate_terms.get(
                cache_key, SourceCandidateTerms.empty("not_built")
            )

    def _source_candidate_prompt_terms(self, state: RAGState) -> List[str]:
        candidates = self._source_candidate_terms_for_state(state)
        if not candidates.available:
            return []
        return self.source_searcher.select_candidate_terms(
            candidates,
            state.get("original_question", state["question"]),
            self._get_history(state),
        )

    def _filter_source_terms_by_candidates(
        self, state: RAGState, terms: Sequence[str]
    ) -> List[str]:
        cleaned_terms = [
            str(term or "").strip() for term in terms or () if str(term or "").strip()
        ]
        candidates = self._source_candidate_terms_for_state(state)
        if not candidates.available:
            return cleaned_terms

        allowed_terms = set(candidates.normalized_terms)
        allowed_terms.update(
            self.source_searcher.analyze_query_terms(
                state.get("original_question", state["question"]), ""
            ).strong_terms
        )

        filtered: List[str] = []
        seen_terms = set()
        for term in cleaned_terms:
            if not self._source_term_allowed_by_candidates(term, allowed_terms):
                continue
            dedupe_key = term.lower()
            if dedupe_key in seen_terms:
                continue
            seen_terms.add(dedupe_key)
            filtered.append(term)
        return filtered

    def _filter_source_groups_by_candidates(
        self, state: RAGState, query_groups: Sequence[SourceSearchQueryGroup]
    ) -> List[SourceSearchQueryGroup]:
        candidates = self._source_candidate_terms_for_state(state)
        if not candidates.available:
            return list(query_groups or ())

        filtered_groups: List[SourceSearchQueryGroup] = []
        for group in query_groups or ():
            filtered_terms = self._filter_source_terms_by_candidates(
                state, list(group.terms)
            )
            if not filtered_terms:
                continue
            filtered_groups.append(
                SourceSearchQueryGroup(group.name, tuple(filtered_terms))
            )
        return filtered_groups

    def _source_term_allowed_by_candidates(
        self, term: str, allowed_terms: set[str]
    ) -> bool:
        normalized = SourceCodeSearcher._normalize_term(term)
        if normalized in allowed_terms:
            return True
        term_info = self.source_searcher.analyze_query_terms(
            "", "", rewrite_terms=[term]
        )
        term_variants = set(term_info.search_terms).union(
            term_info.strong_terms, term_info.structured_terms
        )
        return bool(term_variants.intersection(allowed_terms))

    @staticmethod
    def _source_terms_searchable(term_info: Any) -> bool:
        return bool(getattr(term_info, "search_terms", ())) and getattr(
            term_info, "term_quality", ""
        ) in {"strong", "effective_structured"}

    @staticmethod
    def _source_terms_salvageable(term_info: Any) -> bool:
        return bool(getattr(term_info, "opaque_chinese_terms", ())) and getattr(
            term_info, "term_quality", ""
        ) in {"effective_opaque_chinese", "effective_structured"}

    def _source_query_groups_searchable(
        self, query_groups: Sequence[SourceSearchQueryGroup]
    ) -> Tuple[bool, List[str], int]:
        accepted_terms: List[str] = []
        searchable_groups = 0
        for group in query_groups or ():
            term_info = self.source_searcher.analyze_query_terms(
                "", "", rewrite_terms=list(group.terms)
            )
            if not self._source_terms_searchable(term_info):
                continue
            searchable_groups += 1
            accepted_terms.extend(term_info.search_terms)
        return bool(searchable_groups), accepted_terms, searchable_groups

    def _log_source_gate(
        self,
        state: RAGState,
        local_terms: Any,
        planner_term_info: Any,
        planner_terms: Sequence[str],
        accepted_planner_terms: Sequence[str],
        source_intent: bool,
        intent_upgraded_by_planner: bool,
        rewrite_status: str,
        rewrite_reason: str,
    ) -> None:
        logger.info(
            "rag_source_gate mode=%s repo_dir=%s source_intent=%s "
            "intent_upgraded_by_planner=%s local_term_strength=%s "
            "local_term_quality=%s local_structured_terms=%s local_opaque_terms=%s "
            "planner_term_strength=%s planner_term_quality=%s planner_terms=%s "
            "accepted_planner_terms=%s rewrite_status=%s rewrite_reason=%s",
            self.mode,
            state.get("repo_dir", ""),
            source_intent,
            intent_upgraded_by_planner,
            getattr(local_terms, "term_strength", "empty"),
            getattr(local_terms, "term_quality", "empty"),
            SourceCodeSearcher._loggable_terms(
                list(getattr(local_terms, "structured_terms", ()))
            ),
            SourceCodeSearcher._loggable_terms(
                list(getattr(local_terms, "opaque_chinese_terms", ()))
            ),
            getattr(planner_term_info, "term_strength", "empty"),
            getattr(planner_term_info, "term_quality", "empty"),
            SourceCodeSearcher._loggable_terms(list(planner_terms or ())),
            SourceCodeSearcher._loggable_terms(list(accepted_planner_terms or ())),
            rewrite_status,
            rewrite_reason,
        )

    def _maybe_salvage_source_search(
        self,
        *,
        state: RAGState,
        result: Any,
        source_intent: bool,
        base_source_intent: bool,
        local_terms: Any,
        planner_terms: Sequence[str],
        planner_term_info: Any,
        planner_terms_used: bool,
        first_rewrite_status: str,
        salvage_allowed: bool = True,
        source_limits: Optional[SourceSearchLimits] = None,
    ) -> Tuple[Any, str, int, int]:
        if not isinstance(getattr(result, "diagnostics", None), dict):
            return result, first_rewrite_status, 0, 0

        result.diagnostics.setdefault("salvage_attempted", False)
        result.diagnostics.setdefault("salvage_strategy", "none")
        result.diagnostics.setdefault("salvage_status", "not_run")

        if (
            result.status != "no_matches"
            or not source_intent
            or not salvage_allowed
            or first_rewrite_status != "skipped"
            or not self._source_terms_salvageable(local_terms)
        ):
            return result, first_rewrite_status, 0, 0

        salvage_strategy = "none"
        salvage_status = "not_run"
        salvage_result = None
        salvage_rewrite_status = first_rewrite_status
        salvage_rewrite_count = 0

        if (
            not planner_terms_used
            and planner_terms
            and self._source_terms_searchable(planner_term_info)
        ):
            salvage_strategy = "planner"
            salvage_rewrite_status = "salvaged_planner"
            search_kwargs = {
                "rewritten_question": "",
                "rewrite_terms": list(planner_terms),
                "rewrite_status": salvage_rewrite_status,
                "repo_dir": state.get("repo_dir", ""),
                "source_search_requested": source_intent,
            }
            if source_limits is not None:
                search_kwargs["limits"] = source_limits
            salvage_result = self.source_searcher.search(
                state.get("original_question", state["question"]),
                state.get("source_repo_path"),
                **search_kwargs,
            )
            salvage_status = salvage_result.status
        elif base_source_intent:
            salvage_strategy = "rewrite"
            salvage_rewrite_count = 1
            rewrite_query, salvage_terms, salvage_groups, rewrite_error = (
                self._rewrite_source_search_query(state)
            )
            salvage_term_info = self.source_searcher.analyze_query_terms(
                "", "", rewrite_terms=salvage_terms
            )
            groups_searchable, group_terms, group_count = (
                self._source_query_groups_searchable(salvage_groups)
            )
            if groups_searchable:
                salvage_rewrite_status = "salvaged_rewrite"
                search_kwargs = {
                    "rewritten_question": "",
                    "rewrite_status": salvage_rewrite_status,
                    "repo_dir": state.get("repo_dir", ""),
                    "source_search_requested": source_intent,
                }
                if source_limits is not None:
                    search_kwargs["limits"] = source_limits
                salvage_result = self.source_searcher.search_many(
                    state.get("original_question", state["question"]),
                    state.get("source_repo_path"),
                    salvage_groups,
                    **search_kwargs,
                )
                salvage_status = salvage_result.status
            elif self._source_terms_searchable(salvage_term_info):
                salvage_rewrite_status = "salvaged_rewrite"
                search_kwargs = {
                    "rewritten_question": "",
                    "rewrite_terms": list(salvage_terms),
                    "rewrite_status": salvage_rewrite_status,
                    "repo_dir": state.get("repo_dir", ""),
                    "source_search_requested": source_intent,
                }
                if source_limits is not None:
                    search_kwargs["limits"] = source_limits
                salvage_result = self.source_searcher.search(
                    state.get("original_question", state["question"]),
                    state.get("source_repo_path"),
                    **search_kwargs,
                )
                salvage_status = salvage_result.status
            else:
                salvage_status = "failed" if rewrite_error else "no_query_terms"
            logger.info(
                "rag_source_salvage_rewrite mode=%s repo_dir=%s query_chars=%s "
                "terms=%s accepted_terms=%s query_groups=%s "
                "accepted_group_terms=%s status=%s",
                self.mode,
                state.get("repo_dir", ""),
                len(rewrite_query),
                len(salvage_terms),
                len(salvage_term_info.search_terms),
                group_count,
                len(group_terms),
                salvage_status,
            )

        final_result = salvage_result or result
        final_result.diagnostics["salvage_attempted"] = True
        final_result.diagnostics["salvage_strategy"] = salvage_strategy
        final_result.diagnostics["salvage_status"] = salvage_status

        logger.info(
            "rag_source_salvage attempted=True strategy=%s status=%s mode=%s "
            "repo_dir=%s first_status=%s first_rewrite_status=%s",
            salvage_strategy,
            salvage_status,
            self.mode,
            state.get("repo_dir", ""),
            result.status,
            first_rewrite_status,
        )

        return final_result, salvage_rewrite_status, 1, salvage_rewrite_count

    def _source_search_node(self, state: RAGState) -> RAGState:
        original_question = state.get("original_question", state["question"])
        rewritten_question = state.get("question", "")
        planner_success = state.get("query_analysis_status", "not_run") == "ok"
        source_rewritten_question = "" if planner_success else rewritten_question
        gate_active = state.get("intent_gate_status") == "ok"
        gate_source_requested = gate_active and state.get("source_budget") != "none"
        if gate_active and not gate_source_requested:
            logger.info(
                "rag_source_gate mode=%s repo_dir=%s source_intent=False "
                "intent_upgraded_by_planner=False local_term_strength=empty "
                "local_term_quality=empty local_structured_terms=[] "
                "local_opaque_terms=[] planner_term_strength=empty "
                "planner_term_quality=empty planner_terms=[] accepted_planner_terms=[] "
                "rewrite_status=skipped rewrite_reason=source_budget_none",
                self.mode,
                state.get("repo_dir", ""),
            )
            source_evidence = {
                "snippets": [],
                "context": "",
                "code_references": [],
                "budget": state.get("source_budget", "none"),
                "status": "skipped",
                "diagnostics": {"reason": "source_budget_none"},
            }
            return {
                "source_search_needed": False,
                "source_search_context": "",
                "source_search_status": "skipped",
                "source_evidence_status": "skipped",
                "source_evidence": source_evidence,
                "code_references": [],
                "messages": state["messages"]
                + [
                    SystemMessage(
                        content="[SourceSearch]: status=skipped needed=False snippets=0 rewrite=skipped"
                    )
                ],
            }

        base_source_intent = should_search_source(original_question)
        planner_terms = self._filter_source_terms_by_candidates(
            state, state.get("query_analysis_source_search_terms", [])
        )
        local_terms = self.source_searcher.analyze_query_terms(
            original_question, source_rewritten_question
        )
        planner_term_info = self.source_searcher.analyze_query_terms(
            "", "", rewrite_terms=planner_terms
        )
        planner_terms_searchable = self._source_terms_searchable(planner_term_info)
        intent_upgraded_by_planner = (
            planner_success
            and bool(state.get("is_repo_related", False))
            and planner_terms_searchable
            and has_source_detail_wording(original_question)
            and not base_source_intent
        )
        source_intent = (
            gate_source_requested or base_source_intent or intent_upgraded_by_planner
        )
        rewrite_query = ""
        rewrite_terms: List[str] = []
        rewrite_groups: List[SourceSearchQueryGroup] = []
        rewrite_status = "not_attempted"
        rewrite_reason = ""
        accepted_planner_terms: List[str] = []
        rewrite_count = 0
        rewrite_allowed = not gate_active or state.get(
            "source_rewrite_count", 0
        ) < state.get("source_rewrite_max_calls", 1)
        salvage_allowed = not gate_active or state.get(
            "source_salvage_count", 0
        ) < state.get("source_salvage_max_calls", 1)
        source_limits = self._source_limits_for_state(state)

        if source_intent:
            if local_terms.term_quality == "strong":
                rewrite_reason = "local_terms_strong"
                rewrite_status = "skipped"
            elif planner_success and planner_terms_searchable:
                rewrite_terms = list(planner_terms or [])
                accepted_planner_terms = list(planner_term_info.search_terms)
                rewrite_status = "used"
                rewrite_reason = f"planner_terms_{planner_term_info.term_quality}"
            elif local_terms.term_quality == "effective_structured":
                rewrite_reason = "local_terms_effective_structured"
                rewrite_status = "skipped"
            else:
                group_terms: List[str] = []
                if rewrite_allowed:
                    rewrite_count = 1
                    rewrite_status = "attempted"
                    rewrite_query, rewrite_terms, rewrite_groups, rewrite_error = (
                        self._rewrite_source_search_query(state)
                    )
                    rewrite_term_info = self.source_searcher.analyze_query_terms(
                        "", "", rewrite_terms=rewrite_terms
                    )
                    groups_searchable, group_terms, group_count = (
                        self._source_query_groups_searchable(rewrite_groups)
                    )
                    if rewrite_error:
                        rewrite_reason = rewrite_error
                    if groups_searchable:
                        rewrite_status = "used"
                        rewrite_reason = f"query_groups_{group_count}"
                    elif self._source_terms_searchable(rewrite_term_info):
                        rewrite_status = "used"
                        rewrite_reason = rewrite_term_info.term_quality
                    else:
                        rewrite_terms = []
                        rewrite_groups = []
                        rewrite_status = "failed" if rewrite_error else "empty"
                        if not rewrite_reason:
                            rewrite_reason = rewrite_term_info.term_quality
                else:
                    rewrite_status = "skipped"
                    rewrite_reason = "source_rewrite_budget_exhausted"

            if rewrite_status in {"used", "empty"} and planner_success:
                logger.info(
                    "rag_source_rewrite status=%s reason=%s planner=ok mode=%s "
                    "repo_dir=%s query_chars=%s terms=%s query_groups=%s "
                    "accepted_terms=%s",
                    rewrite_status,
                    rewrite_reason,
                    self.mode,
                    state.get("repo_dir", ""),
                    len(rewrite_query),
                    len(rewrite_terms),
                    len(rewrite_groups),
                    len(accepted_planner_terms or rewrite_terms),
                )
            elif rewrite_status == "skipped":
                logger.info(
                    "rag_source_rewrite status=skipped reason=%s mode=%s repo_dir=%s "
                    "question_chars=%s rewritten_chars=%s",
                    rewrite_reason,
                    self.mode,
                    state.get("repo_dir", ""),
                    len(original_question),
                    len(source_rewritten_question),
                )
            else:
                logger.info(
                    "rag_source_rewrite status=%s reason=%s mode=%s repo_dir=%s "
                    "query_chars=%s terms=%s query_groups=%s accepted_terms=%s",
                    rewrite_status,
                    rewrite_reason,
                    self.mode,
                    state.get("repo_dir", ""),
                    len(rewrite_query),
                    len(rewrite_terms),
                    len(rewrite_groups),
                    len(group_terms if rewrite_groups else rewrite_terms),
                )
        else:
            rewrite_reason = "source_search_not_requested"
            rewrite_status = "skipped"
            logger.info(
                "rag_source_rewrite status=skipped reason=%s mode=%s repo_dir=%s "
                "question_chars=%s rewritten_chars=%s",
                rewrite_reason,
                self.mode,
                state.get("repo_dir", ""),
                len(original_question),
                len(source_rewritten_question),
            )

        self._log_source_gate(
            state,
            local_terms,
            planner_term_info,
            planner_terms,
            accepted_planner_terms,
            source_intent,
            intent_upgraded_by_planner,
            rewrite_status,
            rewrite_reason,
        )

        if rewrite_groups:
            search_kwargs = {
                "rewritten_question": (
                    source_rewritten_question if source_intent else ""
                ),
                "rewrite_status": rewrite_status,
                "repo_dir": state.get("repo_dir", ""),
                "source_search_requested": source_intent,
            }
            if source_limits is not None:
                search_kwargs["limits"] = source_limits
            result = self.source_searcher.search_many(
                original_question,
                state.get("source_repo_path"),
                rewrite_groups,
                **search_kwargs,
            )
        else:
            search_kwargs = {
                "rewritten_question": (
                    source_rewritten_question if source_intent else ""
                ),
                "rewrite_terms": rewrite_terms,
                "rewrite_status": rewrite_status,
                "repo_dir": state.get("repo_dir", ""),
                "source_search_requested": source_intent,
            }
            if source_limits is not None:
                search_kwargs["limits"] = source_limits
            result = self.source_searcher.search(
                original_question,
                state.get("source_repo_path"),
                **search_kwargs,
            )
        result, rewrite_status, salvage_count, salvage_rewrite_count = (
            self._maybe_salvage_source_search(
                state=state,
                result=result,
                source_intent=source_intent,
                base_source_intent=base_source_intent,
                local_terms=local_terms,
                planner_terms=planner_terms,
                planner_term_info=planner_term_info,
                planner_terms_used=bool(accepted_planner_terms),
                first_rewrite_status=rewrite_status,
                salvage_allowed=salvage_allowed,
                source_limits=source_limits,
            )
        )
        source_evidence_status = self._normalize_source_evidence_status(result)
        code_references = self._code_references_from_snippets(
            result.snippets,
            branch=state.get("source_repo_branch", ""),
            commit=state.get("source_repo_commit", ""),
        )
        source_context = self._with_code_reference_labels(
            result.context, code_references
        )
        source_evidence = {
            "snippets": list(result.snippets),
            "context": source_context,
            "code_references": code_references,
            "budget": state.get("source_budget", "high" if source_intent else "none"),
            "status": source_evidence_status,
            "diagnostics": self._source_diagnostics_for_evidence(result),
        }
        reason = f" reason={result.reason}" if result.reason else ""
        return {
            "source_search_needed": result.needed,
            "source_search_context": source_context,
            "source_search_status": result.status,
            "source_evidence_status": source_evidence_status,
            "source_evidence": source_evidence,
            "code_references": code_references,
            "source_rewrite_count": state.get("source_rewrite_count", 0)
            + rewrite_count
            + salvage_rewrite_count,
            "source_salvage_count": state.get("source_salvage_count", 0)
            + salvage_count,
            "messages": state["messages"]
            + [
                SystemMessage(
                    content=(
                        f"[SourceSearch]: status={result.status} "
                        f"needed={result.needed} snippets={len(result.snippets)}"
                        f" rewrite={rewrite_status}{reason}"
                    )
                )
            ],
        }

    def _rewrite_source_search_query(
        self, state: RAGState
    ) -> Tuple[str, List[str], List[SourceSearchQueryGroup], str]:
        original_question = state.get("original_question", state["question"])
        repo_name = state.get("repo_name", "")
        repo_dir = state.get("repo_dir", "")
        started = time.perf_counter()
        candidate_prompt_terms = self._source_candidate_prompt_terms(state)
        try:
            prompt = self._create_source_search_rewrite_prompt(
                original_question,
                repo_name,
                self._get_history(state),
                candidate_terms=candidate_prompt_terms,
            )
            payload = self._parse_source_search_rewrite(self._invoke_llm(prompt))
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            reason = f"{type(exc).__name__}"
            logger.warning(
                "rag_source_rewrite status=failed reason=%s mode=%s repo_dir=%s "
                "repo_name=%s question_chars=%s elapsed_ms=%s",
                reason,
                self.mode,
                repo_dir,
                repo_name,
                len(original_question),
                elapsed_ms,
            )
            return "", [], [], reason
        query = payload.get("query", "")
        terms = self._filter_source_terms_by_candidates(state, payload.get("terms", []))
        query_groups = [
            SourceSearchQueryGroup(
                name=str(group.get("name") or ""),
                terms=tuple(group.get("terms") or ()),
            )
            for group in payload.get("queries", [])
            if isinstance(group, dict)
        ]
        query_groups = self._filter_source_groups_by_candidates(state, query_groups)
        if query_groups:
            terms = [term for group in query_groups for term in group.terms]
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(
            "rag_source_rewrite status=attempted mode=%s repo_dir=%s repo_name=%s "
            "question_chars=%s query_chars=%s terms=%s query_groups=%s "
            "candidate_terms=%s elapsed_ms=%s",
            self.mode,
            repo_dir,
            repo_name,
            len(original_question),
            len(query),
            len(terms),
            len(query_groups),
            len(candidate_prompt_terms),
            elapsed_ms,
        )
        return query, terms, query_groups, ""

    @classmethod
    def _parse_source_search_rewrite(cls, content: str) -> Dict[str, Any]:
        parsed = json.loads(cls._strip_json_fences(content))
        if not isinstance(parsed, dict):
            return {"query": "", "terms": [], "queries": []}

        query = str(parsed.get("query") or "").strip()[:300]
        queries = cls._normalize_source_search_query_groups(parsed.get("queries"))
        terms = cls._normalize_source_search_terms(parsed.get("terms"))
        if queries:
            terms = cls._flatten_source_search_query_terms(queries)
        return {
            "query": query,
            "terms": terms,
            "queries": queries,
        }

    @classmethod
    def _normalize_source_search_query_groups(
        cls, raw_queries: Any
    ) -> List[Dict[str, Any]]:
        groups: List[Dict[str, Any]] = []
        used_names = set()
        remaining_terms = cls.SOURCE_SEARCH_REWRITE_MAX_TERMS
        if not isinstance(raw_queries, list):
            return groups

        for raw_group in raw_queries:
            if not isinstance(raw_group, dict):
                continue
            if len(groups) >= cls.SOURCE_SEARCH_REWRITE_MAX_GROUPS:
                break
            if remaining_terms <= 0:
                break
            terms = cls._normalize_source_search_terms(
                raw_group.get("terms"),
                limit=min(cls.SOURCE_SEARCH_REWRITE_MAX_GROUP_TERMS, remaining_terms),
            )
            if not terms:
                continue
            name = cls._normalize_source_search_group_name(
                raw_group.get("name"), len(groups) + 1
            )
            dedupe_name = name.lower()
            if dedupe_name in used_names:
                name = f"{name}_{len(groups) + 1}"
                dedupe_name = name.lower()
            used_names.add(dedupe_name)
            groups.append({"name": name, "terms": terms})
            remaining_terms -= len(terms)
        return groups

    @staticmethod
    def _normalize_source_search_group_name(raw_name: Any, index: int) -> str:
        name = str(raw_name or "").strip().lower()
        name = re.sub(r"[^a-z0-9_]+", "_", name)
        name = re.sub(r"_+", "_", name).strip("_")
        return (name or f"query_{index}")[:40]

    @staticmethod
    def _flatten_source_search_query_terms(
        groups: Sequence[Dict[str, Any]],
    ) -> List[str]:
        terms: List[str] = []
        for group in groups:
            for term in group.get("terms", []):
                terms.append(str(term))
        return terms

    @classmethod
    def _normalize_source_search_terms(
        cls, raw_terms: Any, *, limit: Optional[int] = None
    ) -> List[str]:
        terms: List[str] = []
        seen_terms = set()
        max_terms = limit or cls.SOURCE_SEARCH_REWRITE_MAX_TERMS
        if isinstance(raw_terms, list):
            for term in raw_terms:
                cleaned = str(term or "").strip()
                if not cleaned:
                    continue
                cleaned = cleaned[:80]
                dedupe_key = cleaned.lower()
                if dedupe_key in seen_terms:
                    continue
                seen_terms.add(dedupe_key)
                terms.append(cleaned)
                if len(terms) >= max_terms:
                    break
        return terms

    @staticmethod
    def _strip_json_fences(content: str) -> str:
        stripped = (content or "").strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
            stripped = re.sub(r"\s*```$", "", stripped)
        return stripped.strip()

    @staticmethod
    def _join_source_search_query_parts(*parts: str) -> str:
        return " ".join(part.strip() for part in parts if part and part.strip())

    def _build_context_from_docs(self, docs: List[Document]) -> str:
        sections = []
        reference_by_path = {
            ref.path: ref.id for ref in self._extract_references_from_docs(docs)
        }
        for index, doc in enumerate(docs, start=1):
            metadata = getattr(doc, "metadata", {}) or {}
            path = str(metadata.get("source_path") or metadata.get("source") or "")
            heading_path = str(metadata.get("heading_path") or "")
            title = metadata.get("source_title") or path or f"document-{index}"
            label = reference_by_path.get(path, f"S{index}")
            header_lines = []
            if self.mode == "cite":
                header_lines.append(f"[{label}] {title}")
            else:
                header_lines.append(str(title))
            if path:
                header_lines.append(f"Source path: {path}")
            if heading_path:
                header_lines.append(f"Section: {heading_path}")
            if metadata.get("expanded_from_parent_id"):
                header_lines.append("Context expansion: neighboring parent window")
            sections.append("\n".join(header_lines + [doc.page_content]))
        return "\n\n".join(sections)

    @staticmethod
    def _with_source_search_context(wiki_context: str, source_context: str) -> str:
        if not source_context:
            return wiki_context
        if not wiki_context:
            return f"Direct source-code context:\n{source_context}"
        return (
            "Wiki documentation context:\n"
            f"{wiki_context}\n\n"
            "Direct source-code context:\n"
            f"{source_context}"
        )

    @staticmethod
    def _source_downgrade_note(status: str) -> str:
        if status == "insufficient_no_terms":
            return (
                "Source evidence note: direct source-code search was requested, "
                "but no specific searchable code, path, symbol, or business terms "
                "were available after filtering."
            )
        if status == "insufficient_no_matches":
            return (
                "Source evidence note: local source-code search ran, but no direct "
                "matching source snippets were found."
            )
        if status == "insufficient_clone_missing":
            return (
                "Source evidence note: direct source-code search was requested, "
                "but the local cloned repository was unavailable."
            )
        if status == "insufficient_disabled":
            return (
                "Source evidence note: direct source-code search was requested, "
                "but source search is disabled."
            )
        if status == "insufficient_error":
            return (
                "Source evidence note: direct source-code search was requested, "
                "but source search failed before usable source evidence was found."
            )
        return ""

    @classmethod
    def _merge_context_sections(
        cls,
        *,
        intent_type: str,
        wiki_context: str,
        source_context: str,
        source_evidence_status: str,
    ) -> str:
        sections: List[str] = []
        source_note = cls._source_downgrade_note(source_evidence_status)

        if intent_type in {"source", "mixed"} and source_context:
            sections.append(f"Direct source-code context:\n{source_context}")
        if wiki_context:
            heading = "Wiki documentation context"
            if intent_type == "source":
                heading = "Fallback wiki documentation context"
            sections.append(f"{heading}:\n{wiki_context}")
        if intent_type in {"source", "mixed"} and source_note:
            sections.append(source_note)
        return "\n\n".join(sections)

    @staticmethod
    def _normalize_source_evidence_status(result: Any) -> str:
        status = str(getattr(result, "status", "") or "")
        if status == "ok" and getattr(result, "snippets", None):
            return "sufficient"
        if status == "skipped":
            return "skipped"
        if status == "no_query_terms":
            return "insufficient_no_terms"
        if status == "no_matches":
            return "insufficient_no_matches"
        if status == "unavailable":
            return "insufficient_clone_missing"
        if status == "disabled":
            return "insufficient_disabled"
        if status == "error":
            return "insufficient_error"
        if status == "ok":
            return "insufficient_no_matches"
        return "insufficient_error" if status else "not_run"

    @staticmethod
    def _code_references_from_snippets(
        snippets: Sequence[Any], *, branch: str = "", commit: str = ""
    ) -> List[RAGCodeReference]:
        references: List[RAGCodeReference] = []
        seen = set()
        branch = str(branch or "")
        commit = str(commit or "")
        for snippet in snippets or ():
            path = str(getattr(snippet, "path", "") or "").replace("\\", "/").strip()
            try:
                start_line = int(getattr(snippet, "start_line", 0) or 0)
                end_line = int(getattr(snippet, "end_line", 0) or 0)
            except (TypeError, ValueError):
                continue
            if not path or start_line <= 0 or end_line <= 0:
                continue
            key = (path, start_line, end_line)
            if key in seen:
                continue
            seen.add(key)
            references.append(
                RAGCodeReference(
                    id=f"C{len(references) + 1}",
                    path=path,
                    start_line=start_line,
                    end_line=end_line,
                    symbol=str(getattr(snippet, "symbol", "") or ""),
                    kind=str(getattr(snippet, "kind", "") or ""),
                    branch=branch,
                    source_branch=branch,
                    commit=commit,
                )
            )
        return references

    @staticmethod
    def _with_code_reference_labels(
        source_context: str, code_references: Sequence[RAGCodeReference]
    ) -> str:
        if not source_context or not code_references:
            return source_context
        lines = ["Code reference labels:"]
        for ref in code_references:
            symbol = f" {ref.symbol}" if ref.symbol else ""
            lines.append(
                f"[{ref.id}] {ref.path}:{ref.start_line}-{ref.end_line}{symbol}"
            )
        return "\n".join(lines) + "\n\n" + source_context

    def _source_limits_for_state(self, state: RAGState) -> Optional[SourceSearchLimits]:
        if state.get("intent_gate_status") != "ok":
            return None
        source_budget = state.get("source_budget", "none")
        if source_budget == "none":
            return None
        base = self._base_source_limits()
        return SourceSearchLimits(
            enabled=base.enabled,
            max_scanned_files=max(0, int(state.get("source_max_scanned_files", 0))),
            max_candidate_files=max(0, int(state.get("source_max_candidate_files", 0))),
            max_snippets=max(0, int(state.get("source_max_snippets", 0))),
            max_file_bytes=base.max_file_bytes,
            snippet_context_lines=base.snippet_context_lines,
            max_context_chars=max(0, int(state.get("source_max_context_chars", 0))),
        )

    @staticmethod
    def _source_diagnostics_for_evidence(result: Any) -> Dict[str, Any]:
        diagnostics = dict(getattr(result, "diagnostics", {}) or {})
        bounded_keys = {
            "status",
            "needed",
            "base_needed",
            "needed_by_terms",
            "source_search_requested",
            "downgrade_reason",
            "term_strength",
            "term_quality",
            "query_terms",
            "max_scanned_files",
            "max_candidate_files",
            "max_snippets",
            "context_chars",
            "salvage_attempted",
            "salvage_strategy",
            "salvage_status",
        }
        return {key: diagnostics[key] for key in bounded_keys if key in diagnostics}

    def _wiki_evidence_from_state(
        self, state: RAGState, final_docs: Optional[List[Document]] = None
    ) -> Dict[str, Any]:
        docs = list(final_docs or state.get("documents") or [])
        context = self._build_context_from_docs(docs)
        status = "not_run"
        if state.get("wiki_retrieval_rounds", 0) > 0:
            status = "ok" if docs else "empty"
        return {
            "documents": docs,
            "context": context,
            "references": self._extract_references_from_docs(docs),
            "budget": state.get("doc_budget", "high"),
            "rounds": state.get(
                "wiki_retrieval_rounds", state.get("retrieval_count", 0)
            ),
            "status": status,
        }

    def _source_evidence_from_state(self, state: RAGState) -> Dict[str, Any]:
        status = state.get("source_evidence_status", "not_run")
        if status == "not_run" and state.get("source_search_context"):
            status = (
                "sufficient"
                if state.get("source_search_status") == "ok"
                else self._source_downgrade_status_from_search_status(
                    state.get("source_search_status", "not_run")
                )
            )
        return dict(
            state.get("source_evidence")
            or {
                "snippets": [],
                "context": state.get("source_search_context", ""),
                "code_references": state.get("code_references", []),
                "budget": state.get("source_budget", "none"),
                "status": status,
                "diagnostics": {},
            }
        )

    @staticmethod
    def _source_downgrade_status_from_search_status(status: str) -> str:
        mapping = {
            "skipped": "skipped",
            "no_query_terms": "insufficient_no_terms",
            "no_matches": "insufficient_no_matches",
            "unavailable": "insufficient_clone_missing",
            "disabled": "insufficient_disabled",
            "error": "insufficient_error",
        }
        return mapping.get(str(status or ""), "not_run")

    def _build_merged_evidence(
        self,
        state: RAGState,
        *,
        final_docs: Optional[List[Document]] = None,
    ) -> Dict[str, Any]:
        wiki_evidence = self._wiki_evidence_from_state(state, final_docs)
        source_evidence = self._source_evidence_from_state(state)
        intent_type = state.get("intent_type") or "doc"
        if state.get("intent_gate_status") != "ok" and source_evidence.get("context"):
            intent_type = "source"
        if intent_type == "doc":
            judge_basis = "wiki"
        elif intent_type == "mixed":
            judge_basis = "merged"
        else:
            judge_basis = (
                "source" if source_evidence.get("status") == "sufficient" else "merged"
            )
        context = self._merge_context_sections(
            intent_type=intent_type,
            wiki_context=str(wiki_evidence.get("context") or ""),
            source_context=str(source_evidence.get("context") or ""),
            source_evidence_status=str(source_evidence.get("status") or "not_run"),
        )
        return {
            "intent_type": intent_type,
            "wiki": wiki_evidence,
            "source": source_evidence,
            "context": context,
            "judge_basis": judge_basis,
        }

    @classmethod
    def _extract_text_value(cls, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            return "".join(cls._extract_text_value(item) for item in value)
        if isinstance(value, dict):
            for key in ("text", "content", "summary"):
                if key in value:
                    text = cls._extract_text_value(value.get(key))
                    if text:
                        return text
        return ""

    @staticmethod
    def _is_thinking_content_type(value: Any) -> bool:
        if not isinstance(value, str):
            return False
        normalized = value.lower()
        return "reason" in normalized or "think" in normalized

    @classmethod
    def _extract_thinking_from_mapping(cls, mapping: Dict[str, Any]) -> str:
        for key in cls.THINKING_METADATA_KEYS:
            if key not in mapping:
                continue
            text = cls._extract_text_value(mapping.get(key))
            if text:
                return text

        for value in mapping.values():
            if isinstance(value, dict):
                text = cls._extract_thinking_from_mapping(value)
                if text:
                    return text
            if isinstance(value, list):
                text = cls._extract_thinking_from_content(value)
                if text:
                    return text
        return ""

    @classmethod
    def _extract_thinking_from_content(cls, content: Any) -> str:
        if not isinstance(content, list):
            return ""

        parts: List[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if cls._is_thinking_content_type(item.get("type")):
                text = cls._extract_text_value(item)
                if text:
                    parts.append(text)
        return "".join(parts)

    @classmethod
    def _extract_thinking_text(cls, message: Any) -> str:
        for attr_name in ("additional_kwargs", "response_metadata"):
            metadata = getattr(message, attr_name, None)
            if isinstance(metadata, dict):
                text = cls._extract_thinking_from_mapping(metadata)
                if text:
                    return text

        return cls._extract_thinking_from_content(getattr(message, "content", None))

    @classmethod
    def _extract_answer_text(cls, message: Any) -> str:
        content = getattr(message, "content", message)
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    if cls._is_thinking_content_type(item.get("type")):
                        continue
                    text = cls._extract_text_value(item)
                    if text:
                        parts.append(text)
                elif isinstance(item, str):
                    parts.append(item)
            return "".join(parts)
        return str(content)

    @staticmethod
    def _has_citation_marker(
        answer: str,
        references: List[RAGSource],
        code_references: Optional[List[RAGCodeReference]] = None,
    ) -> bool:
        if not answer:
            return False
        ids = [ref.id for ref in references or []] + [
            ref.id for ref in code_references or []
        ]
        if not ids:
            return False
        return any(re.search(rf"\[{re.escape(ref_id)}\]", answer) for ref_id in ids)

    @staticmethod
    def _citation_suffix(
        references: List[RAGSource],
        code_references: Optional[List[RAGCodeReference]] = None,
    ) -> str:
        if not references and not code_references:
            return ""
        lines = ["", "", "引用来源："]
        for ref in references:
            display = ref.title or ref.path
            lines.append(f"- [{ref.id}] {display} ({ref.path})")
        for ref in code_references or []:
            symbol = f" {ref.symbol}" if ref.symbol else ""
            lines.append(
                f"- [{ref.id}] {ref.path}:{ref.start_line}-{ref.end_line}{symbol}"
            )
        return "\n".join(lines)

    def _ensure_citation_markers(
        self,
        answer: str,
        references: List[RAGSource],
        code_references: Optional[List[RAGCodeReference]] = None,
    ) -> tuple[str, str]:
        if self.mode != "cite" or (not references and not code_references):
            return answer, ""
        if self._has_citation_marker(answer, references, code_references):
            return answer, ""
        suffix = self._citation_suffix(references, code_references)
        return answer + suffix, suffix

    def _evidence_merge_node(self, state: RAGState) -> RAGState:
        original_question = state.get("original_question", state["question"])
        accumulated_docs: List[AccumulatedDoc] = state.get("accumulated_docs") or []
        if accumulated_docs:
            final_docs = self._select_final_documents(
                original_question, accumulated_docs, state.get("repo_dir", ""), state
            )
        else:
            final_docs = list(state.get("documents") or [])
        merged_evidence = self._build_merged_evidence(state, final_docs=final_docs)
        wiki_evidence = merged_evidence.get("wiki") or {}
        source_evidence = merged_evidence.get("source") or {}
        logger.info(
            "rag_evidence_merge mode=%s repo_dir=%s intent_type=%s judge_basis=%s "
            "wiki_status=%s wiki_rounds=%s source_status=%s code_refs=%s",
            self.mode,
            state.get("repo_dir", ""),
            merged_evidence.get("intent_type", ""),
            merged_evidence.get("judge_basis", ""),
            wiki_evidence.get("status", ""),
            wiki_evidence.get("rounds", 0),
            source_evidence.get("status", ""),
            len(source_evidence.get("code_references") or []),
        )
        return {
            "documents": final_docs,
            "wiki_evidence": wiki_evidence,
            "source_evidence": source_evidence,
            "merged_evidence": merged_evidence,
            "code_references": list(source_evidence.get("code_references") or []),
            "messages": state["messages"]
            + [
                SystemMessage(
                    content=(
                        f"[EvidenceMerge]: basis={merged_evidence.get('judge_basis', '')} "
                        f"wiki={wiki_evidence.get('status', '')} "
                        f"source={source_evidence.get('status', '')}"
                    )
                )
            ],
        }

    def _clarify_node(self, state: RAGState) -> RAGState:
        """Return a clarification question without running retrieval or generation."""
        original_question = state.get("original_question", state.get("question", ""))
        repo_name = state.get("repo_name", "")
        question = (
            self._bounded_plain_text(state.get("clarification_question", ""), 300)
            or self._default_clarification_question(original_question, repo_name)
        )
        reason = self._bounded_reason(
            state.get("clarification_reason", "") or "unspecified"
        )
        source_evidence = {
            "snippets": [],
            "context": "",
            "code_references": [],
            "status": "skipped",
            "diagnostics": {"reason": "clarification_needed"},
        }
        return {
            "answer": question,
            "thinking": "",
            "documents": [],
            "accumulated_docs": [],
            "source_search_needed": False,
            "source_search_context": "",
            "source_search_status": "skipped",
            "source_evidence_status": "skipped",
            "source_evidence": source_evidence,
            "wiki_evidence": {},
            "merged_evidence": {},
            "code_references": [],
            "messages": state["messages"]
            + [SystemMessage(content=f"[Clarify]: reason={reason}")],
        }

    def _generate_rag_node(self, state: RAGState) -> RAGState:
        """Generate answer using RAG context with RRF fusion and Cross-Encoder reranking.

        Pipeline:
        1. Get accumulated documents from all retrieval rounds
        2. Apply RRF fusion to merge results
        3. Rerank with Cross-Encoder for fine-grained relevance
        4. Select top-K documents for answer generation
        """
        original_question = state.get("original_question", state["question"])
        accumulated_docs: List[AccumulatedDoc] = state.get("accumulated_docs") or []
        history = self._get_history(state)

        # Select final documents using RRF + Cross-Encoder pipeline
        final_docs = list(state.get("documents") or [])
        if accumulated_docs:
            final_docs = self._select_final_documents(
                original_question, accumulated_docs, state.get("repo_dir", ""), state
            )

        references = self._extract_references_from_docs(final_docs)
        merged_evidence = state.get("merged_evidence") or self._build_merged_evidence(
            state, final_docs=final_docs
        )
        context = str(merged_evidence.get("context") or "")
        source_evidence = merged_evidence.get("source") or {}
        code_references = list(
            source_evidence.get("code_references") or state.get("code_references") or []
        )

        if state.get("defer_generation", False):
            return {
                "answer": "",
                "thinking": "",
                "documents": final_docs,
                "merged_evidence": merged_evidence,
                "code_references": code_references,
                "messages": state["messages"]
                + [
                    SystemMessage(
                        content=f"[Generate]: Prepared RAG streaming answer using {len(final_docs)} "
                        f"docs (from {len(accumulated_docs)} accumulated)"
                    )
                ],
            }

        system_prompt = self._get_answer_system_prompt()
        user_prompt = self._create_rag_generation_prompt(
            history, context, original_question, cite_mode=self.mode == "cite"
        )
        llm = CONFIG.get_llm()
        response = llm.invoke([system_prompt, user_prompt])
        answer = self._extract_answer_text(response)
        thinking = self._extract_thinking_text(response)
        answer, _ = self._ensure_citation_markers(answer, references, code_references)

        return {
            "answer": answer,
            "thinking": thinking,
            "documents": final_docs,  # Update documents with final selection
            "merged_evidence": merged_evidence,
            "code_references": code_references,
            "messages": state["messages"]
            + [
                AIMessage(content=answer),
                SystemMessage(
                    content=f"[Generate]: Generated RAG answer using {len(final_docs)} "
                    f"docs (from {len(accumulated_docs)} accumulated)"
                ),
            ],
        }

    def _generate_direct_node(self, state: RAGState) -> RAGState:
        """Generate answer directly without RAG."""
        question = state["question"]
        history = self._get_history(state)

        if state.get("defer_generation", False):
            return {
                "answer": "",
                "thinking": "",
                "messages": state["messages"]
                + [
                    SystemMessage(
                        content="[Generate]: Prepared direct streaming answer"
                    )
                ],
            }

        system_prompt = self._get_answer_system_prompt()
        user_prompt = self._create_direct_generation_prompt(history, question)
        llm = CONFIG.get_llm()
        response = llm.invoke([system_prompt, user_prompt])
        answer = self._extract_answer_text(response)
        thinking = self._extract_thinking_text(response)

        return {
            "answer": answer,
            "thinking": thinking,
            "messages": state["messages"]
            + [
                AIMessage(content=answer),
                SystemMessage(content="[Generate]: Generated direct answer"),
            ],
        }

    def _get_history(self, state: RAGState) -> str:
        """Extract and format conversation history."""
        history = [
            msg
            for msg in state["messages"]
            if isinstance(msg, (HumanMessage, AIMessage))
        ]

        if len(history) > self.history_window_size:
            history = history[-self.history_window_size :]

        return "\n".join(
            [
                f"{'User' if isinstance(msg, HumanMessage) else 'Assistant'}: {msg.content}"
                for msg in history
            ]
        )

    @staticmethod
    def _normalize_source_path(path: str) -> str:
        return path.replace("\\", "/").strip("/")

    @staticmethod
    def _source_title_from_content(rel_path: str, content: str) -> str:
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                title = stripped[2:].strip()
                if title:
                    return title
        filename = os.path.basename(rel_path)
        return re.sub(r"\.md$", "", filename, flags=re.IGNORECASE) or rel_path

    def _default_source_files(
        self, wiki_path: str, wiki_url: str, doc_mode: str
    ) -> List[Dict[str, str]]:
        source_files: List[Dict[str, str]] = []
        for root, dirs, filenames in os.walk(wiki_path):
            dirs[:] = [
                name
                for name in dirs
                if name not in {".staging", ".backup"} and not name.startswith(".")
            ]
            for filename in filenames:
                if filename == ".codeatlas_wiki.json" or not filename.lower().endswith(
                    ".md"
                ):
                    continue
                abs_path = os.path.join(root, filename)
                rel_path = self._normalize_source_path(
                    os.path.relpath(abs_path, wiki_path)
                )
                try:
                    with open(abs_path, "r", encoding="utf-8") as fh:
                        content = fh.read()
                except OSError:
                    continue
                if not content.strip():
                    continue
                source_files.append(
                    {
                        "path": rel_path,
                        "abs_path": os.path.abspath(abs_path),
                        "url": f"{wiki_url.rstrip('/')}/{rel_path}" if wiki_url else "",
                        "title": self._source_title_from_content(rel_path, content),
                        "doc_mode": doc_mode,
                    }
                )
        return source_files

    @staticmethod
    def _contains_non_empty_markdown(path: str) -> bool:
        if not os.path.isdir(path):
            return False
        for root, dirs, filenames in os.walk(path):
            dirs[:] = [
                name
                for name in dirs
                if name not in {".staging", ".backup"} and not name.startswith(".")
            ]
            for filename in filenames:
                if filename == ".codeatlas_wiki.json" or not filename.lower().endswith(
                    ".md"
                ):
                    continue
                try:
                    with open(
                        os.path.join(root, filename), "r", encoding="utf-8"
                    ) as fh:
                        if fh.read().strip():
                            return True
                except OSError:
                    continue
        return False

    def _infer_doc_mode_from_path(self, wiki_path: str) -> Optional[str]:
        try:
            rel_parts = os.path.relpath(
                os.path.abspath(wiki_path), os.path.abspath(self.wikis_dir)
            ).split(os.sep)
        except ValueError:
            return None
        if rel_parts and rel_parts[0] in {"sub", "moe"}:
            return rel_parts[0]
        return None

    def _discover_wiki_path(self, repo_dir: str, doc_mode: str) -> Optional[str]:
        """Find generated wiki docs for direct CLI/RAGAgent usage."""
        if not os.path.isdir(self.wikis_dir):
            return None

        mode_order = [doc_mode] if doc_mode in {"sub", "moe"} else ["sub", "moe"]
        platform_names = ["github", "gitee"]
        candidate_names = [repo_dir] + [
            f"{platform}_{repo_dir}" for platform in platform_names
        ]

        candidates: List[str] = [os.path.join(self.wikis_dir, repo_dir)]
        for mode_name in mode_order:
            for candidate_name in candidate_names:
                candidates.append(
                    os.path.join(self.wikis_dir, mode_name, candidate_name)
                )

        seen = {os.path.abspath(path) for path in candidates}
        for root, dirs, _ in os.walk(self.wikis_dir):
            dirs[:] = [
                name
                for name in sorted(dirs)
                if name not in {".staging", ".backup"} and not name.startswith(".")
            ]
            for dirname in dirs:
                if dirname not in candidate_names:
                    continue
                candidate = os.path.join(root, dirname)
                candidate_abs = os.path.abspath(candidate)
                if candidate_abs in seen:
                    continue
                seen.add(candidate_abs)
                candidates.append(candidate)

        for candidate in candidates:
            if self._contains_non_empty_markdown(candidate):
                return candidate
        return None

    def _load_vectorstores(
        self,
        repo_dir: str,
        wiki_path: Optional[str] = None,
        wiki_url: str = "",
        doc_mode: str = "legacy",
        wiki_fingerprint: str = "legacy",
        source_files: Optional[List[Dict[str, str]]] = None,
    ):
        """Load one vectorstore for the exact wiki path selected by the service."""
        vectorstores = {}

        if wiki_path is None:
            wiki_path = self._discover_wiki_path(repo_dir, doc_mode)
            if wiki_path and doc_mode == "legacy":
                doc_mode = self._infer_doc_mode_from_path(wiki_path) or doc_mode
        if not wiki_path or not os.path.isdir(wiki_path):
            return vectorstores

        source_files = source_files or self._default_source_files(
            wiki_path, wiki_url, doc_mode
        )
        source_by_abs = {
            os.path.abspath(str(item.get("abs_path") or "")): item
            for item in source_files
            if item.get("abs_path")
        }
        source_by_rel = {
            self._normalize_source_path(str(item.get("path") or "")): item
            for item in source_files
            if item.get("path")
        }

        repo_docs: List[Document] = []
        skipped_empty_docs = 0
        wiki_abs = os.path.abspath(wiki_path)
        for item in sorted(
            source_files,
            key=lambda source_file: str(source_file.get("path") or ""),
        ):
            rel_source = self._normalize_source_path(str(item.get("path") or ""))
            abs_source = os.path.abspath(
                str(item.get("abs_path") or os.path.join(wiki_path, rel_source))
            )
            try:
                if os.path.commonpath([wiki_abs, abs_source]) != wiki_abs:
                    continue
            except ValueError:
                continue
            source_info = source_by_abs.get(abs_source) or source_by_rel.get(rel_source)
            if not source_info:
                source_info = {
                    "path": rel_source,
                    "abs_path": abs_source,
                    "url": f"{wiki_url.rstrip('/')}/{rel_source}" if wiki_url else "",
                    "title": "",
                    "doc_mode": doc_mode,
                }

            source_path = self._normalize_source_path(
                str(source_info.get("path") or rel_source)
            )
            source_parts = set(source_path.split("/"))
            if (
                not source_path
                or any(part.startswith(".") for part in source_parts)
                or ".staging/" in source_path
                or ".backup/" in source_path
            ):
                continue
            if os.path.basename(source_path) == ".codeatlas_wiki.json":
                continue

            try:
                with open(abs_source, "r", encoding="utf-8") as fh:
                    content = fh.read()
            except OSError:
                continue
            if not content.strip():
                skipped_empty_docs += 1
                continue

            repo_docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "absolute_source": str(
                            source_info.get("abs_path") or abs_source
                        ),
                        "source": source_path,
                        "source_path": source_path,
                        "source_url": str(source_info.get("url") or ""),
                        "source_title": str(
                            source_info.get("title")
                            or self._source_title_from_content(source_path, content)
                        ),
                        "doc_mode": str(source_info.get("doc_mode") or doc_mode),
                    },
                )
            )

        if not repo_docs:
            return vectorstores

        child_docs, parent_entries = self._build_wiki_chunk_documents(repo_docs)
        if not child_docs or not parent_entries:
            return vectorstores

        persist_directory = self._get_vectorstore_persist_directory(
            repo_dir, doc_mode, wiki_fingerprint
        )
        parent_store_path = self._get_parent_store_path(
            repo_dir, doc_mode, wiki_fingerprint
        )
        vectorstore = Chroma(
            collection_name=repo_dir,
            embedding_function=create_embeddings(self.embeddings_model_name),
            persist_directory=persist_directory,
        )

        if not vectorstore.get()["ids"]:
            print(f"Indexing wiki chunks for: {repo_dir} from {wiki_path}")
            if skipped_empty_docs:
                print(f"Skipped {skipped_empty_docs} empty wiki documents")
            self._write_parent_store(parent_store_path, parent_entries)
            vectorstore.add_documents(child_docs)
        else:
            print(f"Using existing vectorstore for: {repo_dir}")

        parent_store, parent_order = self._load_parent_store(parent_store_path)

        vectorstores[repo_dir] = vectorstore
        self.repo_parent_stores[repo_dir] = parent_store
        self.repo_parent_orders[repo_dir] = parent_order
        self.repo_parent_neighbor_indexes[repo_dir] = self._build_parent_neighbor_index(
            parent_store
        )
        self.repo_parent_neighbor_store_ids[repo_dir] = id(parent_store)
        self.repo_wiki_meta[repo_dir] = {
            "wiki_path": wiki_path,
            "wiki_url": wiki_url,
            "doc_mode": doc_mode,
            "wiki_fingerprint": wiki_fingerprint,
            "chunk_strategy_version": self.WIKI_CHUNK_STRATEGY_VERSION,
        }
        self._load_or_rebuild_bm25_index(
            repo_dir,
            doc_mode,
            wiki_fingerprint,
            child_docs,
        )
        return vectorstores

    def _load_or_rebuild_bm25_index(
        self,
        repo_dir: str,
        doc_mode: str,
        wiki_fingerprint: str,
        child_docs: List[Document],
    ) -> None:
        self.repo_bm25_indexes.pop(repo_dir, None)
        if not self.hybrid_retrieval_enabled:
            self.repo_bm25_status[repo_dir] = "hybrid_disabled"
            return

        path = self._get_bm25_store_path(repo_dir, doc_mode, wiki_fingerprint)
        expected_manifest = self._expected_bm25_manifest(
            repo_dir, doc_mode, wiki_fingerprint, len(child_docs)
        )
        started = time.perf_counter()
        miss_reason = ""

        try:
            self.repo_bm25_indexes[repo_dir] = WikiBM25Index.load(
                path, expected_manifest
            )
            self.repo_bm25_status[repo_dir] = "ok"
            return
        except WikiBM25IndexMiss as exc:
            miss_reason = str(exc) or type(exc).__name__
            logger.info(
                "rag_bm25_sidecar_miss repo=%s doc_mode=%s reason=%s "
                "chunk_count=%s elapsed_ms=%s",
                repo_dir,
                doc_mode,
                miss_reason,
                len(child_docs),
                round((time.perf_counter() - started) * 1000, 2),
            )
        except Exception as exc:
            miss_reason = f"load_error:{type(exc).__name__}"
            logger.warning(
                "rag_bm25_sidecar_load_failed repo=%s doc_mode=%s reason=%s "
                "chunk_count=%s elapsed_ms=%s",
                repo_dir,
                doc_mode,
                miss_reason,
                len(child_docs),
                round((time.perf_counter() - started) * 1000, 2),
            )

        rebuild_started = time.perf_counter()
        try:
            index = WikiBM25Index.from_documents(
                child_docs,
                expected_manifest,
                path_weight=self.bm25_path_weight,
                title_weight=self.bm25_title_weight,
            )
            index.save(path)
            self.repo_bm25_indexes[repo_dir] = index
            self.repo_bm25_status[repo_dir] = "ok"
            logger.info(
                "rag_bm25_sidecar_rebuilt repo=%s doc_mode=%s reason=%s "
                "chunk_count=%s elapsed_ms=%s",
                repo_dir,
                doc_mode,
                miss_reason,
                len(index.documents),
                round((time.perf_counter() - rebuild_started) * 1000, 2),
            )
        except Exception as exc:
            reason = f"rebuild_error:{type(exc).__name__}"
            self.repo_bm25_status[repo_dir] = reason
            logger.warning(
                "rag_bm25_sidecar_failed repo=%s doc_mode=%s reason=%s " "exception=%s",
                repo_dir,
                doc_mode,
                reason,
                type(exc).__name__,
            )

    def _stream_and_print(self, stream):
        """Process stream and print messages."""
        final_state = None
        for s in stream:
            message = s["messages"][-1]
            if hasattr(message, "pretty_print"):
                message.pretty_print()
            else:
                print(message)
            final_state = s
        # print the final answer
        if final_state is not None:
            answer = final_state.get("answer")
            if answer:
                print("\n=== Answer ===")
                print(answer)
            # print referenced document sources, if any
            docs = final_state.get("documents") or []
            sources = self._extract_sources_from_docs(docs)
            if sources:
                print("\n=== Sources ===")
                for idx, src in enumerate(sources, start=1):
                    print(f"[{idx}] {src}")
        return final_state

    def _log_state(self, state: RAGState, file_name: str):
        """Log the current state to a file."""
        log_dir = "./.logs/rag_agent"
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"{file_name}.log")
        with open(log_file, "a") as f:
            f.write(f"Timestamp: {datetime.now().isoformat()}\n")
            f.write(f"State: {state}\n")
            f.write("-" * 40 + "\n")

    @staticmethod
    def _history_to_messages(
        history_messages: Optional[Sequence[RAGChatMessage]] = None,
    ) -> List[BaseMessage]:
        messages: List[BaseMessage] = []
        for item in list(history_messages or [])[-20:]:
            content = (item.content or "")[:4000]
            if not content.strip():
                continue
            if item.role == "assistant":
                messages.append(AIMessage(content=content))
            else:
                messages.append(HumanMessage(content=content))
        return messages

    @staticmethod
    def _git_output(repo_path: str, args: Sequence[str]) -> str:
        if not repo_path or not os.path.isdir(repo_path):
            return ""
        try:
            return subprocess.run(
                ["git", "-C", repo_path, *args],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
        except Exception:
            return ""

    @classmethod
    def _source_repo_revision(cls, source_repo_path: Optional[str]) -> Tuple[str, str]:
        if not source_repo_path:
            return "", ""
        branch = cls._git_output(
            source_repo_path, ["rev-parse", "--abbrev-ref", "HEAD"]
        )
        if branch == "HEAD":
            branch = ""
        commit = cls._git_output(source_repo_path, ["rev-parse", "HEAD"])
        return branch, commit

    def _build_initial_state(
        self,
        question: str,
        repo_name: str,
        repo_dir: str,
        source_repo_path: Optional[str] = None,
        source_candidate_cache_key: Optional[SourceCandidateCacheKey] = None,
        source_repo_branch: str = "",
        source_repo_commit: str = "",
        history_messages: Optional[Sequence[RAGChatMessage]] = None,
    ) -> RAGState:
        """Build initial RAGState for a query."""
        resolved_cache_key = (
            self._coerce_source_candidate_cache_key(source_candidate_cache_key)
            if source_candidate_cache_key is not None
            else None
        ) or self._source_candidate_cache_key(repo_dir, source_repo_path)
        resolved_branch = str(source_repo_branch or "")
        resolved_commit = str(source_repo_commit or "")
        if source_repo_path and (not resolved_branch or not resolved_commit):
            detected_branch, detected_commit = self._source_repo_revision(
                source_repo_path
            )
            resolved_branch = resolved_branch or detected_branch
            resolved_commit = resolved_commit or detected_commit
        return {
            "messages": self._history_to_messages(history_messages),
            "question": question,
            "original_question": question,
            "documents": [],
            "accumulated_docs": [],
            "answer": "",
            "thinking": "",
            "is_sufficient": False,
            "retrieval_count": 0,
            "is_repo_related": False,
            "repo_name": repo_name,
            "repo_dir": repo_dir,
            "source_repo_path": source_repo_path,
            "source_candidate_cache_key": resolved_cache_key,
            "source_repo_branch": resolved_branch,
            "source_repo_commit": resolved_commit,
            "source_search_needed": False,
            "source_search_context": "",
            "source_search_status": "not_run",
            "query_analysis_status": "not_run",
            "query_analysis_reason": "",
            "query_analysis_source_search_terms": [],
            "clarification_needed": False,
            "clarification_question": "",
            "clarification_reason": "",
            "intent_type": "doc",
            "doc_budget": "high",
            "source_budget": "none",
            "intent_gate_status": "not_run",
            "intent_gate_reason": "",
            "wiki_max_rounds": self.max_retrieval_attempts,
            "wiki_retrieval_k": self.retrieval_k,
            "wiki_rerank_top_n": self.rerank_top_n,
            "wiki_judge_max_calls": self.max_retrieval_attempts,
            "wiki_dense_candidate_cap": self.retrieval_k
            * max(1, self.max_retrieval_attempts),
            "wiki_bm25_candidate_cap": self.retrieval_k
            * max(1, self.max_retrieval_attempts),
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

    # =========================================================================
    # Public API methods
    # =========================================================================

    def init_repo(
        self,
        repo_dir: str,
        wiki_path: Optional[str] = None,
        wiki_url: str = "",
        doc_mode: str = "legacy",
        wiki_fingerprint: str = "legacy",
        source_files: Optional[List[Dict[str, str]]] = None,
        wiki_fingerprint_is_effective: bool = False,
    ) -> None:
        """Initialize vectorstore for a repository.

        Args:
            repo_dir: Repository directory name (e.g., "owner_repo")
        """
        if not wiki_fingerprint_is_effective:
            wiki_fingerprint = self.effective_wiki_fingerprint(wiki_fingerprint)
        if repo_dir in self.vectorstores:
            meta = self.repo_wiki_meta.get(repo_dir) or {}
            if (
                meta.get("wiki_path") == wiki_path
                and meta.get("doc_mode") == doc_mode
                and meta.get("wiki_fingerprint") == wiki_fingerprint
            ):
                return
        self.vectorstores = self._load_vectorstores(
            repo_dir,
            wiki_path=wiki_path,
            wiki_url=wiki_url,
            doc_mode=doc_mode,
            wiki_fingerprint=wiki_fingerprint,
            source_files=source_files,
        )

    def ask(
        self,
        question: str,
        repo_name: str,
        repo_dir: str,
        source_repo_path: Optional[str] = None,
        source_candidate_cache_key: Optional[SourceCandidateCacheKey] = None,
        source_repo_branch: str = "",
        source_repo_commit: str = "",
        history_messages: Optional[Sequence[RAGChatMessage]] = None,
        thread_id: Optional[str] = None,
    ) -> RAGAnswerData:
        """Synchronously answer a question about a repository.

        Args:
            question: User's question
            repo_name: Repository name for display (e.g., "github:owner/repo")
            repo_dir: Repository directory key for vectorstore lookup (e.g., "owner_repo")

        Returns:
            RAGAnswerData with answer and sources
        """
        state = self._build_initial_state(
            question,
            repo_name,
            repo_dir,
            source_repo_path=source_repo_path,
            source_candidate_cache_key=source_candidate_cache_key,
            source_repo_branch=source_repo_branch,
            source_repo_commit=source_repo_commit,
            history_messages=history_messages,
        )
        thread_id = thread_id or f"{repo_dir}-api-{uuid.uuid4().hex}"

        final_state = self.app.invoke(
            state,
            config={
                "configurable": {"thread_id": thread_id},
                "recursion_limit": 100,
            },
        )

        answer = final_state.get("answer", "") or ""
        thinking = final_state.get("thinking", "") or ""
        documents = final_state.get("documents") or []
        sources = self._extract_sources_from_docs(documents)
        references = self._extract_references_from_docs(documents)
        code_references = final_state.get("code_references") or []
        return RAGAnswerData(
            answer=answer,
            thinking=thinking,
            sources=sources,
            references=references,
            code_references=code_references,
        )

    def stream(
        self,
        question: str,
        repo_name: str,
        repo_dir: str,
        source_repo_path: Optional[str] = None,
        source_candidate_cache_key: Optional[SourceCandidateCacheKey] = None,
        source_repo_branch: str = "",
        source_repo_commit: str = "",
        history_messages: Optional[Sequence[RAGChatMessage]] = None,
        thread_id: Optional[str] = None,
    ):
        """Stream the RAG answering process step by step with true token streaming.

        For the Generate phase, uses LLM streaming to yield tokens incrementally,
        providing a typewriter effect for the answer.

        Args:
            question: User's question
            repo_name: Repository name for display (e.g., "github:owner/repo")
            repo_dir: Repository directory key for vectorstore lookup (e.g., "owner_repo")

        Yields:
            RAGStreamStepData for each step in the process.
            During Generate phase, yields incremental tokens via the `delta` field.
        """
        state = self._build_initial_state(
            question,
            repo_name,
            repo_dir,
            source_repo_path=source_repo_path,
            source_candidate_cache_key=source_candidate_cache_key,
            source_repo_branch=source_repo_branch,
            source_repo_commit=source_repo_commit,
            history_messages=history_messages,
        )
        state["defer_generation"] = True
        thread_id = thread_id or f"{repo_dir}-api-{uuid.uuid4().hex}"

        # Track state for streaming generation
        last_state = None
        should_stream_generate = False

        for s in self.app.stream(
            state,
            stream_mode="values",
            config={
                "configurable": {"thread_id": thread_id},
                "recursion_limit": 100,
            },
        ):
            node = self._extract_node_name_from_state(s)

            # For Generate node, we'll handle streaming separately
            if node == "Generate":
                last_state = s
                should_stream_generate = True
                # Don't yield the pre-computed answer, we'll stream it below
                continue

            # For non-Generate nodes, yield state without sources
            # (sources are only finalized after RRF+reranking in Generate phase)
            answer = s.get("answer", "") or ""
            thinking = s.get("thinking", "") or ""
            yield RAGStreamStepData(
                answer=answer,
                delta=None,
                thinking=thinking,
                thinking_delta=None,
                node=node,
                sources=[],
                references=[],
                code_references=[],
            )
            last_state = s

        # Now handle the Generate phase with true token streaming
        if should_stream_generate and last_state is not None:
            yield from self._stream_generation(last_state)

    def _stream_generation(self, state: RAGState):
        """Stream the answer generation token by token.

        Args:
            state: The final state from the graph containing all needed context

        Yields:
            RAGStreamStepData with delta field for each token
        """
        is_repo_related = state.get("is_repo_related", False)
        original_question = state.get("original_question", state.get("question", ""))
        accumulated_docs: List[AccumulatedDoc] = state.get("accumulated_docs") or []
        history = self._get_history(state)

        llm = CONFIG.get_llm()
        system_prompt = self._get_answer_system_prompt()

        if is_repo_related:
            # RAG-based generation with context
            final_docs = list(state.get("documents") or [])
            if not final_docs and accumulated_docs:
                final_docs = self._select_final_documents(
                    original_question,
                    accumulated_docs,
                    state.get("repo_dir", ""),
                    state,
                )
            merged_evidence = state.get(
                "merged_evidence"
            ) or self._build_merged_evidence(state, final_docs=final_docs)
            context = str(merged_evidence.get("context") or "")
            user_prompt = self._create_rag_generation_prompt(
                history, context, original_question, cite_mode=self.mode == "cite"
            )
            sources = self._extract_sources_from_docs(final_docs)
            references = self._extract_references_from_docs(final_docs)
            source_evidence = merged_evidence.get("source") or {}
            code_references = list(
                source_evidence.get("code_references")
                or state.get("code_references")
                or []
            )
        else:
            # Direct generation without RAG context
            user_prompt = self._create_direct_generation_prompt(
                history, original_question
            )
            sources = []
            references = []
            code_references = []
            final_docs = []

        # Stream the LLM response token by token
        accumulated_answer = ""
        accumulated_thinking = ""
        for chunk in llm.stream([system_prompt, user_prompt]):
            token = self._extract_answer_text(chunk)
            thinking_token = self._extract_thinking_text(chunk)
            if token or thinking_token:
                accumulated_answer += token
                accumulated_thinking += thinking_token
                yield RAGStreamStepData(
                    answer=accumulated_answer,
                    delta=token or None,
                    thinking=accumulated_thinking,
                    thinking_delta=thinking_token or None,
                    node="Generate",
                    sources=sources,
                    references=references,
                    code_references=code_references,
                )

        final_answer, suffix = self._ensure_citation_markers(
            accumulated_answer, references, code_references
        )
        if suffix:
            accumulated_answer = final_answer
            yield RAGStreamStepData(
                answer=accumulated_answer,
                delta=suffix,
                thinking=accumulated_thinking,
                thinking_delta=None,
                node="Generate",
                sources=sources,
                references=references,
                code_references=code_references,
            )

        # Final yield with complete answer (no delta, indicates completion)
        if accumulated_answer or accumulated_thinking:
            yield RAGStreamStepData(
                answer=accumulated_answer,
                delta=None,
                thinking=accumulated_thinking,
                thinking_delta=None,
                node="Generate",
                sources=sources,
                references=references,
                code_references=code_references,
            )

    @staticmethod
    def _extract_node_name_from_state(state: dict) -> str | None:
        """Extract current node name from the latest system message like '[Judge]: ...'."""
        messages = state.get("messages") or []
        for msg in reversed(messages):
            content = getattr(msg, "content", None)
            if not isinstance(content, str):
                continue
            if content.startswith("[") and "]" in content:
                return content[1 : content.index("]")]
        return None

    def run(self) -> str:
        """Interactive CLI for querying repositories."""
        repo_input = input('Repository name (e.g., "owner/repo"): ')
        repo_dir = repo_input.replace("/", "_")
        self.init_repo(repo_dir)

        thread_id = f"{repo_dir}-chat"
        app_state = {
            "messages": [],
            "question": "",
            "original_question": "",
            "documents": [],
            "accumulated_docs": [],
            "answer": "",
            "thinking": "",
            "is_sufficient": False,
            "retrieval_count": 0,
            "is_repo_related": False,
            "repo_name": repo_input,
            "repo_dir": repo_dir,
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
            "defer_generation": False,
        }
        file_name = f"{thread_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self._log_state(app_state, file_name)

        while True:
            user_input = input("\nQuery (or 'exit'): ")
            if user_input.lower() == "exit":
                break

            # Reset query state
            app_state["messages"] = app_state.get("messages", []) + [
                HumanMessage(content=user_input)
            ]
            app_state["question"] = user_input
            app_state["original_question"] = user_input
            app_state["is_sufficient"] = False
            app_state["retrieval_count"] = 0
            app_state["accumulated_docs"] = []  # Reset accumulated docs for new query
            app_state["query_analysis_status"] = "not_run"
            app_state["query_analysis_reason"] = ""
            app_state["query_analysis_source_search_terms"] = []
            app_state["clarification_needed"] = False
            app_state["clarification_question"] = ""
            app_state["clarification_reason"] = ""
            app_state["defer_generation"] = False
            app_state = self._stream_and_print(
                self.app.stream(
                    app_state,
                    stream_mode="values",
                    config={
                        "configurable": {"thread_id": thread_id},
                        "recursion_limit": 100,
                    },
                )
            )
            self._log_state(app_state, file_name)
        return "Session ended."


if __name__ == "__main__":
    mode = "fast"

    rag_agent = RAGAgent(mode=mode)
    rag_agent.run()
