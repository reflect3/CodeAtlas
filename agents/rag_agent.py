import logging
import os
import json
import re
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
from sentence_transformers import CrossEncoder

from config import CONFIG
from agents.embeddings import create_embeddings
from agents.rag_bm25 import WikiBM25Index, WikiBM25IndexMiss
from agents.rag_source_search import SourceCodeSearcher, should_search_source
from app.models.rag import RAGAnswerData, RAGChatMessage, RAGSource, RAGStreamStepData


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
    source_search_needed: bool
    source_search_context: str
    source_search_status: str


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
    WIKI_CHUNK_STRATEGY_VERSION = "wiki-parent-child-v1"
    WIKI_PARENT_MAX_CHARS = 6000
    WIKI_CHILD_MAX_CHARS = 1200
    WIKI_CHILD_OVERLAP_CHARS = 160
    WIKI_MAX_PARENT_CONTEXT_CHARS = 18000
    WIKI_FAST_NEIGHBOR_PARENT_MAX_CHARS = 800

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
        self.repo_bm25_indexes: Dict[str, WikiBM25Index] = {}
        self.repo_bm25_status: Dict[str, str] = {}
        self.source_searcher = SourceCodeSearcher()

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

                Reply with ONLY:
                - "yes" if the documents are sufficient
                - "no" if more information is needed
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

                Answer "yes" if the question is about:
                - This repository in general (introduction, overview, what it does, etc.)
                - This repository's codebase, architecture, or design
                - Specific files, modules, classes, or functions in this repo
                - How to use, configure, or extend this repo
                - Understanding or learning about this repository

                Answer "no" only if the question is:
                - About general programming concepts unrelated to this repo
                - About other projects or repositories
                - Pure chit-chat with no connection to this repository

                Reply with ONLY "yes" or "no".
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
    def _create_source_search_rewrite_prompt(
        question: str, repo_name: str, history: str
    ) -> HumanMessage:
        """Create a bounded source-search-only rewrite prompt."""
        return HumanMessage(
            content=dedent(
                f"""
                Extract concise source-code search terms for repository "{repo_name}".

                Conversation history:
                {history or "(no prior conversation)"}

                Current question:
                {question}

                Return ONLY valid JSON with this shape:
                {{"query": "concise code search query", "terms": ["term1", "term2"]}}

                Rules:
                - Only the "terms" array is used for retrieval; "query" is optional
                  diagnostic text and is not used for source-code search.
                - Include only concrete file names, paths, class/function/API identifiers,
                  or business/domain object terms that can plausibly appear in source code.
                - Use recent conversation history only to resolve vague references in the
                  current question.
                - If the current question plus history does not identify a concrete code or
                  business object, return {{"query": "", "terms": []}}.
                - Keep terms short and bounded. Do not include generic words like module,
                  implementation, where, service, function, class, 模块, 实现, 哪里.
                """
            ).strip(),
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
            "\n                - Cite source labels inline using [S1], [S2], etc. for repository facts"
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
        graph.add_node("check_intent", self._check_intent_node)
        graph.add_node("rewrite", self._rewrite_node)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("judge", self._judge_node)
        graph.add_node("source_search", self._source_search_node)
        graph.add_node("generate_rag", self._generate_rag_node)
        graph.add_node("generate_direct", self._generate_direct_node)

        # Add edges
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
            "retrieve",
            lambda _s: "source_search" if self.mode == "fast" else "judge",
            {"judge": "judge", "source_search": "source_search"},
        )
        graph.add_conditional_edges(
            "judge",
            lambda s: "source_search" if s.get("is_sufficient", False) else "retrieve",
            {"retrieve": "retrieve", "source_search": "source_search"},
        )
        graph.add_edge("source_search", "generate_rag")
        graph.add_edge("generate_rag", END)
        graph.add_edge("generate_direct", END)

        return graph.compile(checkpointer=self.memory)

    def _invoke_llm(self, prompt: HumanMessage) -> str:
        """Invoke LLM with prompt and return response."""
        llm = CONFIG.get_llm()
        return llm.invoke([prompt]).content.strip()

    def _check_intent_node(self, state: RAGState) -> RAGState:
        """Determine if question is repository-related."""
        question = state["question"]
        repo_name = state["repo_name"]

        prompt = self._create_intent_check_prompt(question, repo_name)
        judgment = self._invoke_llm(prompt)
        is_repo_related = "yes" in judgment.lower()

        return {
            "is_repo_related": is_repo_related,
            "original_question": question,  # Preserve original question
            "messages": state["messages"]
            + [
                SystemMessage(
                    content=f"[Intent]: {'Repository' if is_repo_related else 'General'} question"
                )
            ],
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

        if retrieval_count >= self.max_retrieval_attempts:
            return {
                "is_sufficient": True,
                "retrieval_count": retrieval_count + 1,
                "messages": state["messages"]
                + [
                    SystemMessage(
                        content=f"[Judge]: Max attempts ({retrieval_count + 1}) reached, "
                        f"using {len(accumulated_docs)} accumulated docs"
                    )
                ],
            }

        if not accumulated_docs:
            # No documents found, retry with larger k
            return {
                "is_sufficient": False,
                "retrieval_count": retrieval_count + 1,
                "messages": state["messages"]
                + [
                    SystemMessage(
                        content=f"[Judge]: No documents found, retrying with larger k"
                    )
                ],
            }

        # Judge against the same parent-backed context used for generation.
        selected_docs = self._select_final_documents(
            original_question, accumulated_docs, state.get("repo_dir", "")
        )
        context = self._build_context_from_docs(selected_docs)

        prompt = self._create_judge_prompt(original_question, context)
        judgment = self._invoke_llm(prompt)
        is_sufficient = any(
            word in judgment.lower() for word in ["yes", "sufficient", "enough"]
        )

        if not is_sufficient:
            # Documents insufficient, retry with larger k
            return {
                "is_sufficient": False,
                "retrieval_count": retrieval_count + 1,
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

        # Scale k based on retrieval round: k, 2k, 3k, ...
        current_k = self.retrieval_k * (retrieval_count + 1)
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
        fused_count = len(self._rrf_fusion(new_accumulated_docs))

        logger.info(
            "rag_retrieve round=%s dense_k=%s bm25_k=%s dense_count=%s bm25_count=%s "
            "candidate_count=%s unique_child_count=%s hybrid_enabled=%s "
            "bm25_available=%s bm25_skipped_reason=%s fused_count=%s",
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
            fused_count,
        )

        return {
            "documents": current_docs,
            "accumulated_docs": new_accumulated_docs,
            "messages": state["messages"]
            + [
                SystemMessage(
                    content=(
                        f"[Retrieve]: round={retrieval_count} dense={len(docs_with_scores)} "
                        f"bm25={len(bm25_results)} candidates={candidate_count} "
                        f"unique_children={unique_child_count} fused={fused_count}"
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

    def _fallback_search_with_score(
        self, question: str, k: int = 3
    ) -> List[Tuple[Document, float]]:
        """Deprecated: API requests must never fall back across repositories."""
        return []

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
        candidates: List[RetrievalCandidate] = []
        legacy_rounds: Dict[int, List[Tuple[Document, float]]] = defaultdict(list)
        for item in accumulated_docs:
            if isinstance(item, RetrievalCandidate):
                candidates.append(item)
            else:
                doc, score, round_num = item
                legacy_rounds[int(round_num)].append((doc, float(score)))

        for round_num, docs_with_scores in legacy_rounds.items():
            docs_with_scores.sort(key=lambda value: value[1], reverse=True)
            for rank, (doc, score) in enumerate(docs_with_scores, start=1):
                candidates.append(
                    RetrievalCandidate(
                        document=doc,
                        raw_score=score,
                        retriever="dense",
                        round_num=round_num,
                        rank=rank,
                        identity=self._get_doc_source(doc),
                    )
                )
        return candidates

    def _get_cross_encoder(self) -> CrossEncoder:
        """Lazy-load the CrossEncoder model."""
        if self._cross_encoder is None:
            print(f"Loading CrossEncoder model: {self.cross_encoder_model}")
            self._cross_encoder = CrossEncoder(self.cross_encoder_model)
        return self._cross_encoder

    def _rerank_with_cross_encoder(
        self, question: str, docs_with_scores: List[Tuple[Document, float]]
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
        candidates = docs_with_scores[: self.rerank_top_n]
        fallback_candidates = docs_with_scores[self.rerank_top_n :]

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

    def _neighbor_parent_ids(
        self, repo_dir: str, parent: Dict[str, Any]
    ) -> Tuple[str, str]:
        parent_store = self.repo_parent_stores.get(repo_dir) or {}
        source_path = parent.get("source_path")
        try:
            parent_index = int(parent.get("parent_index"))
        except (TypeError, ValueError):
            return "", ""

        previous_id = ""
        next_id = ""
        for candidate_id, candidate in parent_store.items():
            if candidate.get("source_path") != source_path:
                continue
            try:
                candidate_index = int(candidate.get("parent_index"))
            except (TypeError, ValueError):
                continue
            if candidate_index == parent_index - 1:
                previous_id = candidate_id
            elif candidate_index == parent_index + 1:
                next_id = candidate_id

        return previous_id, next_id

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
        self, repo_dir: str, docs_with_scores: List[Tuple[Document, float]]
    ) -> List[Document]:
        parent_store = self.repo_parent_stores.get(repo_dir) or {}
        if not parent_store:
            return [doc for doc, _ in docs_with_scores[: self.final_top_k]]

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
            if len(selected) >= self.final_top_k:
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
        reranked_results = self._rerank_with_cross_encoder(question, rrf_results)
        return self._backfill_parent_documents(repo_dir, reranked_results)

    def _source_search_node(self, state: RAGState) -> RAGState:
        original_question = state.get("original_question", state["question"])
        rewritten_question = state.get("question", "")
        original_has_source_intent = should_search_source(original_question)
        rewrite_query = ""
        rewrite_terms: List[str] = []
        rewrite_status = "not_attempted"
        rewrite_reason = ""

        if original_has_source_intent:
            local_terms = self.source_searcher.analyze_query_terms(
                original_question, rewritten_question
            )
            if local_terms.term_strength in {"empty", "weak"}:
                rewrite_status = "attempted"
                rewrite_query, rewrite_terms, rewrite_error = (
                    self._rewrite_source_search_query(state)
                )
                if rewrite_error:
                    rewrite_reason = rewrite_error
                rewrite_term_info = self.source_searcher.analyze_query_terms(
                    "", "", rewrite_terms=rewrite_terms
                )
                if rewrite_term_info.term_strength in {"effective", "strong"}:
                    rewrite_status = "used"
                    rewrite_reason = rewrite_term_info.term_strength
                else:
                    rewrite_terms = []
                    rewrite_status = "failed" if rewrite_error else "empty"
                    if not rewrite_reason:
                        rewrite_reason = rewrite_term_info.term_strength
                logger.info(
                    "rag_source_rewrite status=%s reason=%s mode=%s repo_dir=%s "
                    "query_chars=%s terms=%s accepted_terms=%s",
                    rewrite_status,
                    rewrite_reason,
                    self.mode,
                    state.get("repo_dir", ""),
                    len(rewrite_query),
                    len(rewrite_terms),
                    len(rewrite_term_info.search_terms),
                )
            else:
                rewrite_reason = f"local_terms_{local_terms.term_strength}"
                rewrite_status = "skipped"
                logger.info(
                    "rag_source_rewrite status=skipped reason=%s mode=%s repo_dir=%s "
                    "question_chars=%s rewritten_chars=%s",
                    rewrite_reason,
                    self.mode,
                    state.get("repo_dir", ""),
                    len(original_question),
                    len(rewritten_question),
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
                len(rewritten_question),
            )

        result = self.source_searcher.search(
            original_question,
            state.get("source_repo_path"),
            rewritten_question=rewritten_question if original_has_source_intent else "",
            rewrite_terms=rewrite_terms,
            rewrite_status=rewrite_status,
            repo_dir=state.get("repo_dir", ""),
        )
        reason = f" reason={result.reason}" if result.reason else ""
        return {
            "source_search_needed": result.needed,
            "source_search_context": result.context,
            "source_search_status": result.status,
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
    ) -> Tuple[str, List[str], str]:
        original_question = state.get("original_question", state["question"])
        repo_name = state.get("repo_name", "")
        repo_dir = state.get("repo_dir", "")
        started = time.perf_counter()
        try:
            prompt = self._create_source_search_rewrite_prompt(
                original_question,
                repo_name,
                self._get_history(state),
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
            return "", [], reason
        query = payload.get("query", "")
        terms = payload.get("terms", [])
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(
            "rag_source_rewrite status=attempted mode=%s repo_dir=%s repo_name=%s "
            "question_chars=%s query_chars=%s terms=%s elapsed_ms=%s",
            self.mode,
            repo_dir,
            repo_name,
            len(original_question),
            len(query),
            len(terms),
            elapsed_ms,
        )
        return query, terms, ""

    @classmethod
    def _parse_source_search_rewrite(cls, content: str) -> Dict[str, Any]:
        parsed = json.loads(cls._strip_json_fences(content))
        if not isinstance(parsed, dict):
            return {"query": "", "terms": []}

        query = str(parsed.get("query") or "").strip()[:300]
        terms: List[str] = []
        seen_terms = set()
        raw_terms = parsed.get("terms")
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
                if len(terms) >= cls.SOURCE_SEARCH_REWRITE_MAX_TERMS:
                    break
        return {"query": query, "terms": terms}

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
    def _has_citation_marker(answer: str, references: List[RAGSource]) -> bool:
        if not answer or not references:
            return False
        return any(re.search(rf"\[{re.escape(ref.id)}\]", answer) for ref in references)

    @staticmethod
    def _citation_suffix(references: List[RAGSource]) -> str:
        if not references:
            return ""
        lines = ["", "", "引用来源："]
        for ref in references:
            display = ref.title or ref.path
            lines.append(f"- [{ref.id}] {display} ({ref.path})")
        return "\n".join(lines)

    def _ensure_citation_markers(
        self, answer: str, references: List[RAGSource]
    ) -> tuple[str, str]:
        if self.mode != "cite" or not references:
            return answer, ""
        if self._has_citation_marker(answer, references):
            return answer, ""
        suffix = self._citation_suffix(references)
        return answer + suffix, suffix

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
        final_docs = self._select_final_documents(
            original_question, accumulated_docs, state.get("repo_dir", "")
        )

        references = self._extract_references_from_docs(final_docs)
        context = self._with_source_search_context(
            self._build_context_from_docs(final_docs),
            state.get("source_search_context", ""),
        )

        system_prompt = self._get_answer_system_prompt()
        user_prompt = self._create_rag_generation_prompt(
            history, context, original_question, cite_mode=self.mode == "cite"
        )
        llm = CONFIG.get_llm()
        response = llm.invoke([system_prompt, user_prompt])
        answer = self._extract_answer_text(response)
        thinking = self._extract_thinking_text(response)
        answer, _ = self._ensure_citation_markers(answer, references)

        return {
            "answer": answer,
            "thinking": thinking,
            "documents": final_docs,  # Update documents with final selection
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

    def _build_initial_state(
        self,
        question: str,
        repo_name: str,
        repo_dir: str,
        source_repo_path: Optional[str] = None,
        history_messages: Optional[Sequence[RAGChatMessage]] = None,
    ) -> RAGState:
        """Build initial RAGState for a query."""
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
            "source_search_needed": False,
            "source_search_context": "",
            "source_search_status": "not_run",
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
        return RAGAnswerData(
            answer=answer,
            thinking=thinking,
            sources=sources,
            references=references,
        )

    def stream(
        self,
        question: str,
        repo_name: str,
        repo_dir: str,
        source_repo_path: Optional[str] = None,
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
            history_messages=history_messages,
        )
        thread_id = thread_id or f"{repo_dir}-api-{uuid.uuid4().hex}"

        # Track state for streaming generation
        last_state = None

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
            )
            last_state = s

        # Now handle the Generate phase with true token streaming
        if last_state is not None:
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
            final_docs = self._select_final_documents(
                original_question, accumulated_docs, state.get("repo_dir", "")
            )
            context = self._with_source_search_context(
                self._build_context_from_docs(final_docs),
                state.get("source_search_context", ""),
            )
            user_prompt = self._create_rag_generation_prompt(
                history, context, original_question, cite_mode=self.mode == "cite"
            )
            sources = self._extract_sources_from_docs(final_docs)
            references = self._extract_references_from_docs(final_docs)
        else:
            # Direct generation without RAG context
            user_prompt = self._create_direct_generation_prompt(
                history, original_question
            )
            sources = []
            references = []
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
                )

        final_answer, suffix = self._ensure_citation_markers(
            accumulated_answer, references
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
