from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence

from agents.rag_agent import RAGAgent, RAGAgentError, SourceCandidateCacheKey
from app.models.agents import FileInfo
from app.models.rag import (
    RAGAnswerData,
    RAGChatMessage,
    RAGErrorData,
    RAGQueryRequest,
    RAGStreamStepData,
)
from app.services.agent_service import AgentService
from config import CONFIG


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RAGPreparedRepo:
    agent: RAGAgent
    repo_artifact_dir: str
    repo_name: str
    source_repo_path: Optional[str]
    source_candidate_cache_key: SourceCandidateCacheKey
    source_repo_branch: str
    source_repo_commit: str
    history_messages: List[RAGChatMessage]
    thread_id: str


class RAGBusinessError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        http_status: int,
        suggestion: str = "",
        retryable: bool = False,
    ):
        super().__init__(message)
        self.http_status = http_status
        self.error = RAGErrorData(
            code=code,
            message=message,
            suggestion=suggestion,
            retryable=retryable,
        )


class RAGService:
    """Service layer for repository RAG question answering."""

    def __init__(
        self,
        agent_factory: Callable[..., RAGAgent] = RAGAgent,
        agent_service: AgentService | None = None,
    ):
        self.agent_factory = agent_factory
        self.agent_service = agent_service or AgentService()
        self._agents: dict[tuple[str, ...], RAGAgent] = {}
        self._locks: dict[tuple[str, ...], threading.Lock] = {}
        self._cache_guard = threading.Lock()

    @staticmethod
    def _as_value(value) -> str:
        return value.value if hasattr(value, "value") else str(value)

    @staticmethod
    def _get_repo_name(request: RAGQueryRequest) -> str:
        return f"{request.platform}:{request.owner}/{request.repo}"

    @staticmethod
    def _sanitize_thread_id_part(value: str) -> str:
        allowed = set(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-"
        )
        sanitized = "".join(char if char in allowed else "-" for char in str(value))
        return sanitized.strip(".-_") or "unknown"

    @classmethod
    def _build_thread_id(
        cls, platform: str, doc_mode: str, repo_artifact_dir: str
    ) -> str:
        parts = [
            "rag",
            cls._sanitize_thread_id_part(platform),
            cls._sanitize_thread_id_part(doc_mode),
            cls._sanitize_thread_id_part(repo_artifact_dir),
            uuid.uuid4().hex,
        ]
        return "-".join(parts)

    @staticmethod
    def _normalize_history(
        history: Sequence[RAGChatMessage] | None,
    ) -> List[RAGChatMessage]:
        normalized: List[RAGChatMessage] = []
        for message in list(history or [])[-20:]:
            content = (message.content or "")[:4000]
            if not content.strip():
                continue
            normalized.append(RAGChatMessage(role=message.role, content=content))
        return normalized

    def _business_error(self, code: str) -> RAGBusinessError:
        if code == "VALIDATION_ERROR":
            return RAGBusinessError(
                code,
                "Invalid repository query parameters.",
                http_status=422,
                suggestion="Check the repository platform, owner, repo, and document mode.",
                retryable=False,
            )
        if code == "WIKI_NOT_FOUND":
            return RAGBusinessError(
                code,
                "No published wiki exists for this repository and document mode.",
                http_status=404,
                suggestion="Generate documentation first, or choose an existing document from history.",
                retryable=False,
            )
        if code == "WIKI_EMPTY":
            return RAGBusinessError(
                code,
                "The published wiki contains no non-empty markdown files.",
                http_status=422,
                suggestion="Regenerate the documentation and retry.",
                retryable=False,
            )
        if code == "INDEX_UNAVAILABLE":
            return RAGBusinessError(
                code,
                "The RAG index is unavailable.",
                http_status=503,
                suggestion="Check the embedding and Chroma configuration, then retry.",
                retryable=True,
            )
        return RAGBusinessError(
            "RAG_FAILED",
            "The RAG request failed unexpectedly.",
            http_status=500,
            suggestion="Retry the request. If it keeps failing, inspect backend logs.",
            retryable=True,
        )

    def _map_agent_error(self, exc: RAGAgentError) -> RAGBusinessError:
        if exc.code == "INDEX_UNAVAILABLE":
            return self._business_error("INDEX_UNAVAILABLE")
        return self._business_error("RAG_FAILED")

    def _repo_cache_prefix(
        self, platform: str, owner: str, repo: str, doc_mode: str
    ) -> tuple[str, str, str, str]:
        return platform, owner, repo, doc_mode

    def _evict_repo_cache(
        self,
        platform: str,
        owner: str,
        repo: str,
        doc_mode: str,
        keep_key: tuple[str, ...] | None = None,
        keep_artifact_dir: str | None = None,
        keep_fingerprint: str | None = None,
    ) -> None:
        prefix = self._repo_cache_prefix(platform, owner, repo, doc_mode)
        with self._cache_guard:
            stale_keys = []
            for key in self._agents:
                if key[:4] != prefix:
                    continue
                if keep_key is not None and key == keep_key:
                    continue
                if keep_artifact_dir is not None and keep_fingerprint is not None:
                    if key[6] == keep_artifact_dir and key[7] == keep_fingerprint:
                        continue
                stale_keys.append(key)
            for key in stale_keys:
                self._agents.pop(key, None)
                self._locks.pop(key, None)
        if stale_keys:
            logger.info(
                "RAG 缓存清理：platform=%s owner=%s repo=%s doc_mode=%s stale_keys=%s",
                platform,
                owner,
                repo,
                doc_mode,
                len(stale_keys),
            )

    def _assert_published_wiki_path(self, wiki_path: str, doc_mode: str) -> str:
        mode_root = os.path.abspath(
            os.path.join(self.agent_service.wiki_root, doc_mode)
        )
        resolved = os.path.abspath(wiki_path)
        if os.path.dirname(resolved) != mode_root:
            raise self._business_error("WIKI_NOT_FOUND")
        repo_artifact_dir = os.path.basename(resolved)
        if not repo_artifact_dir or repo_artifact_dir.startswith("."):
            raise self._business_error("WIKI_NOT_FOUND")
        return repo_artifact_dir

    @staticmethod
    def _is_publishable_markdown(root: str, filename: str) -> bool:
        if filename == AgentService.WIKI_METADATA_FILENAME:
            return False
        if not filename.lower().endswith(".md"):
            return False
        parts = set(os.path.normpath(root).split(os.sep))
        return not ({".staging", ".backup"} & parts)

    @staticmethod
    def _normalize_rel_path(path: str) -> str:
        return path.replace("\\", "/").strip("/")

    @staticmethod
    def _title_from_markdown(rel_path: str, content: str) -> str:
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                title = stripped[2:].strip()
                if title:
                    return title
        filename = os.path.basename(rel_path).replace(".md", "")
        return filename or rel_path

    def _file_url_map(self, files: Sequence[FileInfo]) -> dict[str, FileInfo]:
        result: dict[str, FileInfo] = {}
        for file_info in files or []:
            rel_path = self._normalize_rel_path(file_info.path)
            if rel_path:
                result[rel_path] = file_info
        return result

    def _fingerprint_wiki(
        self, wiki_path: str, doc_mode: str, files: Sequence[FileInfo]
    ) -> tuple[str, list[dict[str, str]]]:
        file_map = self._file_url_map(files)
        md_files: list[tuple[str, str, str, os.stat_result]] = []

        for root, dirs, filenames in os.walk(wiki_path):
            dirs[:] = [
                name
                for name in dirs
                if name not in {".staging", ".backup"} and not name.startswith(".")
            ]
            for filename in filenames:
                if not self._is_publishable_markdown(root, filename):
                    continue
                abs_path = os.path.join(root, filename)
                rel_path = self._normalize_rel_path(
                    os.path.relpath(abs_path, wiki_path)
                )
                try:
                    stat_result = os.stat(abs_path)
                    with open(abs_path, "r", encoding="utf-8") as fh:
                        content = fh.read()
                except OSError:
                    continue
                if not content.strip():
                    continue
                md_files.append((rel_path, abs_path, content, stat_result))

        if not md_files:
            raise self._business_error("WIKI_EMPTY")

        hasher = hashlib.sha256()
        source_files: list[dict[str, str]] = []
        for rel_path, abs_path, content, stat_result in sorted(md_files):
            hasher.update(rel_path.encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(str(stat_result.st_mtime_ns).encode("ascii"))
            hasher.update(b"\0")
            hasher.update(str(stat_result.st_size).encode("ascii"))
            hasher.update(b"\0")
            content_digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            hasher.update(content_digest.encode("ascii"))
            hasher.update(b"\n")

            file_info = file_map.get(rel_path)
            source_files.append(
                {
                    "path": rel_path,
                    "abs_path": os.path.abspath(abs_path),
                    "url": file_info.url if file_info else "",
                    "title": self._title_from_markdown(rel_path, content),
                    "doc_mode": doc_mode,
                }
            )

        return hasher.hexdigest(), source_files

    def _build_agent(self, mode: str, wiki_root: str) -> RAGAgent:
        try:
            return self.agent_factory(mode=mode, wikis_dir=wiki_root)
        except TypeError:
            return self.agent_factory(mode=mode)

    def _resolve_source_repo_path(
        self, platform: str, owner: str, repo: str
    ) -> Optional[str]:
        repo_root = os.path.abspath(self.agent_service.repo_root)
        artifact_dirs = [AgentService.artifact_dir_name(platform, owner, repo)]
        if platform == AgentService.DEFAULT_PLATFORM:
            legacy_dir = AgentService.legacy_artifact_dir_name(owner, repo)
            if legacy_dir not in artifact_dirs:
                artifact_dirs.append(legacy_dir)

        for artifact_dir in artifact_dirs:
            candidate = os.path.abspath(os.path.join(repo_root, artifact_dir))
            try:
                if os.path.commonpath([repo_root, candidate]) != repo_root:
                    continue
            except ValueError:
                continue
            if os.path.isdir(candidate):
                return candidate
        return None

    def _prepare_repo(self, request: RAGQueryRequest) -> RAGPreparedRepo:
        started_at = time.monotonic()
        platform = str(request.platform or AgentService.DEFAULT_PLATFORM).lower()
        doc_mode = self._as_value(request.doc_mode)
        rag_mode = self._as_value(request.mode)
        embedding_model = CONFIG.EMBEDDING_MODEL
        context = {
            "platform": platform,
            "owner": request.owner,
            "repo": request.repo,
            "doc_mode": doc_mode,
            "rag_mode": rag_mode,
            "question_len": len(request.question or ""),
            "history_count": len(request.history or []),
        }
        logger.info("RAG 仓库准备开始：%s", context)

        try:
            wiki_info = self.agent_service.get_wiki_info(
                request.owner,
                request.repo,
                doc_mode,
                platform=platform,
            )
        except ValueError as exc:
            logger.warning("RAG 仓库参数校验失败：context=%s", context)
            raise self._business_error("VALIDATION_ERROR") from exc
        if not wiki_info:
            self._evict_repo_cache(platform, request.owner, request.repo, doc_mode)
            logger.warning("RAG wiki 不存在：context=%s", context)
            raise self._business_error("WIKI_NOT_FOUND")

        repo_artifact_dir = self._assert_published_wiki_path(
            wiki_info.wiki_path, doc_mode
        )

        try:
            wiki_fingerprint, source_files = self._fingerprint_wiki(
                wiki_info.wiki_path, doc_mode, wiki_info.files
            )
            index_fingerprint = RAGAgent.effective_wiki_fingerprint(wiki_fingerprint)
        except RAGBusinessError:
            self._evict_repo_cache(platform, request.owner, request.repo, doc_mode)
            logger.warning("RAG wiki 为空或不可用：context=%s", context)
            raise
        logger.info(
            "RAG wiki 指纹完成：context=%s repo_artifact_dir=%s wiki_files=%s source_files=%s fingerprint=%s",
            context,
            repo_artifact_dir,
            len(wiki_info.files or []),
            len(source_files),
            index_fingerprint[:12],
        )

        cache_key = (
            platform,
            request.owner,
            request.repo,
            doc_mode,
            rag_mode,
            embedding_model,
            repo_artifact_dir,
            index_fingerprint,
        )

        self._evict_repo_cache(
            platform,
            request.owner,
            request.repo,
            doc_mode,
            keep_key=cache_key,
            keep_artifact_dir=repo_artifact_dir,
            keep_fingerprint=index_fingerprint,
        )
        source_repo_path = self._resolve_source_repo_path(
            platform, request.owner, request.repo
        )

        with self._cache_guard:
            cached = self._agents.get(cache_key)
            if cached is not None:
                agent = cached
                logger.info(
                    "RAG agent 缓存命中：context=%s repo_artifact_dir=%s fingerprint=%s",
                    context,
                    repo_artifact_dir,
                    index_fingerprint[:12],
                )
            else:
                lock = self._locks.setdefault(cache_key, threading.Lock())
                agent = None

        if agent is None:
            with lock:
                with self._cache_guard:
                    cached = self._agents.get(cache_key)
                if cached is None:
                    init_started_at = time.monotonic()
                    logger.info(
                        "RAG agent 缓存未命中，开始初始化索引：context=%s repo_artifact_dir=%s fingerprint=%s",
                        context,
                        repo_artifact_dir,
                        index_fingerprint[:12],
                    )
                    try:
                        cached = self._build_agent(
                            rag_mode, self.agent_service.wiki_root
                        )
                        cached.init_repo(
                            repo_artifact_dir,
                            wiki_path=wiki_info.wiki_path,
                            wiki_url=wiki_info.wiki_url,
                            doc_mode=doc_mode,
                            wiki_fingerprint=index_fingerprint,
                            source_files=source_files,
                            wiki_fingerprint_is_effective=True,
                        )
                    except RAGBusinessError:
                        raise
                    except Exception as exc:
                        logger.exception(
                            "RAG 索引初始化失败：context=%s repo_artifact_dir=%s duration_ms=%s",
                            context,
                            repo_artifact_dir,
                            int((time.monotonic() - init_started_at) * 1000),
                        )
                        raise self._business_error("INDEX_UNAVAILABLE") from exc
                    with self._cache_guard:
                        self._agents[cache_key] = cached
                    logger.info(
                        "RAG 索引初始化完成：context=%s repo_artifact_dir=%s duration_ms=%s",
                        context,
                        repo_artifact_dir,
                        int((time.monotonic() - init_started_at) * 1000),
                    )
                else:
                    logger.info(
                        "RAG agent 等待后命中缓存：context=%s repo_artifact_dir=%s",
                        context,
                        repo_artifact_dir,
                    )
                agent = cached

        source_candidate_cache_key: SourceCandidateCacheKey = ("", "", "")
        if hasattr(agent, "prepare_source_candidate_terms_with_key"):
            source_candidate_cache_key, _ = (
                agent.prepare_source_candidate_terms_with_key(
                    repo_artifact_dir, source_repo_path
                )
            )
        elif hasattr(agent, "prepare_source_candidate_terms"):
            agent.prepare_source_candidate_terms(repo_artifact_dir, source_repo_path)

        source_repo_branch = ""
        source_repo_commit = ""
        if hasattr(agent, "_source_repo_revision"):
            source_repo_branch, source_repo_commit = agent._source_repo_revision(
                source_repo_path
            )

        thread_id = self._build_thread_id(platform, doc_mode, repo_artifact_dir)
        logger.info(
            "RAG 仓库准备完成：context=%s repo_artifact_dir=%s source_repo_exists=%s branch=%s commit=%s thread_id=%s duration_ms=%s",
            context,
            repo_artifact_dir,
            bool(source_repo_path),
            source_repo_branch,
            source_repo_commit[:12] if source_repo_commit else "",
            thread_id,
            int((time.monotonic() - started_at) * 1000),
        )
        return RAGPreparedRepo(
            agent=agent,
            repo_artifact_dir=repo_artifact_dir,
            repo_name=self._get_repo_name(request),
            source_repo_path=source_repo_path,
            source_candidate_cache_key=source_candidate_cache_key,
            source_repo_branch=source_repo_branch,
            source_repo_commit=source_repo_commit,
            history_messages=self._normalize_history(request.history),
            thread_id=thread_id,
        )

    def ask(self, request: RAGQueryRequest) -> RAGAnswerData:
        started_at = time.monotonic()
        prepared = self._prepare_repo(request)
        try:
            result = prepared.agent.ask(
                request.question,
                prepared.repo_name,
                prepared.repo_artifact_dir,
                source_repo_path=prepared.source_repo_path,
                source_candidate_cache_key=prepared.source_candidate_cache_key,
                source_repo_branch=prepared.source_repo_branch,
                source_repo_commit=prepared.source_repo_commit,
                history_messages=prepared.history_messages,
                thread_id=prepared.thread_id,
            )
            logger.info(
                "RAG service ask 完成：repo=%s repo_artifact_dir=%s thread_id=%s answer_len=%s sources=%s references=%s duration_ms=%s",
                prepared.repo_name,
                prepared.repo_artifact_dir,
                prepared.thread_id,
                len(result.answer or ""),
                len(result.sources or []),
                len(result.references or []),
                int((time.monotonic() - started_at) * 1000),
            )
            return result
        except RAGBusinessError:
            raise
        except RAGAgentError as exc:
            logger.warning(
                "RAG agent 业务错误：repo=%s repo_artifact_dir=%s thread_id=%s code=%s duration_ms=%s",
                prepared.repo_name,
                prepared.repo_artifact_dir,
                prepared.thread_id,
                exc.code,
                int((time.monotonic() - started_at) * 1000),
            )
            raise self._map_agent_error(exc) from exc
        except Exception as exc:
            logger.exception(
                "RAG service ask 异常：repo=%s repo_artifact_dir=%s thread_id=%s duration_ms=%s",
                prepared.repo_name,
                prepared.repo_artifact_dir,
                prepared.thread_id,
                int((time.monotonic() - started_at) * 1000),
            )
            raise self._business_error("RAG_FAILED") from exc

    def stream(self, request: RAGQueryRequest) -> Iterable[RAGStreamStepData]:
        started_at = time.monotonic()
        prepared = self._prepare_repo(request)
        emitted = 0
        try:
            for item in prepared.agent.stream(
                request.question,
                prepared.repo_name,
                prepared.repo_artifact_dir,
                source_repo_path=prepared.source_repo_path,
                source_candidate_cache_key=prepared.source_candidate_cache_key,
                source_repo_branch=prepared.source_repo_branch,
                source_repo_commit=prepared.source_repo_commit,
                history_messages=prepared.history_messages,
                thread_id=prepared.thread_id,
            ):
                emitted += 1
                yield item
            logger.info(
                "RAG service stream 完成：repo=%s repo_artifact_dir=%s thread_id=%s emitted=%s duration_ms=%s",
                prepared.repo_name,
                prepared.repo_artifact_dir,
                prepared.thread_id,
                emitted,
                int((time.monotonic() - started_at) * 1000),
            )
        except RAGBusinessError:
            raise
        except RAGAgentError as exc:
            logger.warning(
                "RAG stream agent 业务错误：repo=%s repo_artifact_dir=%s thread_id=%s code=%s emitted=%s duration_ms=%s",
                prepared.repo_name,
                prepared.repo_artifact_dir,
                prepared.thread_id,
                exc.code,
                emitted,
                int((time.monotonic() - started_at) * 1000),
            )
            raise self._map_agent_error(exc) from exc
        except Exception as exc:
            logger.exception(
                "RAG service stream 异常：repo=%s repo_artifact_dir=%s thread_id=%s emitted=%s duration_ms=%s",
                prepared.repo_name,
                prepared.repo_artifact_dir,
                prepared.thread_id,
                emitted,
                int((time.monotonic() - started_at) * 1000),
            )
            raise self._business_error("RAG_FAILED") from exc
