from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Optional, Sequence

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from config import CONFIG


GEMINI_EMBEDDING_2_MODEL = "gemini-embedding-2"
GEMINI_EMBEDDING_2_DEFAULT_BATCH_SIZE = 16
GEMINI_EMBEDDING_2_DEFAULT_BATCH_DELAY_SECONDS = 0.5
GEMINI_EMBEDDING_2_DEFAULT_MAX_RETRIES = 5
GEMINI_EMBEDDING_2_DEFAULT_RETRY_INITIAL_DELAY_SECONDS = 2.0
GEMINI_EMBEDDING_2_DEFAULT_RETRY_MAX_DELAY_SECONDS = 30.0
_GOOGLE_API_KEY_PLACEHOLDER = "your_google_api_key_here"
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass
class _ProjectQuotaClient:
    client: Any
    cooldown_until: float = 0.0


def is_gemini_embedding_2(model_name: str) -> bool:
    """Return whether the configured embedding model is Gemini Embedding 2."""
    return model_name.strip().lower() == GEMINI_EMBEDDING_2_MODEL


def _validate_google_api_key(api_key: Optional[str]) -> str:
    key = (api_key or "").strip()
    if not key or key == _GOOGLE_API_KEY_PLACEHOLDER:
        raise ValueError(
            "GOOGLE_API_KEY or GOOGLE_API_KEYS is required when "
            "EMBEDDING_MODEL=gemini-embedding-2."
        )
    return key


def _split_google_api_keys(api_keys: Optional[Sequence[str] | str]) -> list[str]:
    if api_keys is None:
        return []
    raw_keys = api_keys.split(",") if isinstance(api_keys, str) else api_keys
    keys: list[str] = []
    for raw_key in raw_keys:
        key = (raw_key or "").strip()
        if key and key != _GOOGLE_API_KEY_PLACEHOLDER:
            keys.append(key)
    return keys


def _resolve_project_quota_keys(
    api_keys: Optional[Sequence[str] | str], fallback_api_key: Optional[str]
) -> list[str]:
    project_keys = _split_google_api_keys(api_keys)
    if project_keys:
        return project_keys
    return [_validate_google_api_key(fallback_api_key)]


class GeminiEmbedding2Embeddings(Embeddings):
    """LangChain-compatible adapter for Gemini API gemini-embedding-2."""

    def __init__(
        self,
        model: str = GEMINI_EMBEDDING_2_MODEL,
        api_key: Optional[str] = None,
        api_keys: Optional[Sequence[str] | str] = None,
        batch_size: int = GEMINI_EMBEDDING_2_DEFAULT_BATCH_SIZE,
        batch_delay_seconds: float = GEMINI_EMBEDDING_2_DEFAULT_BATCH_DELAY_SECONDS,
        max_retries: int = GEMINI_EMBEDDING_2_DEFAULT_MAX_RETRIES,
        retry_initial_delay_seconds: float = (
            GEMINI_EMBEDDING_2_DEFAULT_RETRY_INITIAL_DELAY_SECONDS
        ),
        retry_max_delay_seconds: float = (
            GEMINI_EMBEDDING_2_DEFAULT_RETRY_MAX_DELAY_SECONDS
        ),
        sleep_func: Callable[[float], None] = time.sleep,
        time_func: Callable[[], float] = time.monotonic,
        client_factory: Optional[Callable[[str], Any]] = None,
        client: Any = None,
        types_module: Any = None,
    ):
        self.model = model
        self.batch_size = self._resolve_int(
            batch_size, GEMINI_EMBEDDING_2_DEFAULT_BATCH_SIZE, 1
        )
        self.batch_delay_seconds = self._resolve_float(
            batch_delay_seconds,
            GEMINI_EMBEDDING_2_DEFAULT_BATCH_DELAY_SECONDS,
            0.0,
        )
        self.max_retries = self._resolve_int(
            max_retries, GEMINI_EMBEDDING_2_DEFAULT_MAX_RETRIES, 0
        )
        self.retry_initial_delay_seconds = self._resolve_float(
            retry_initial_delay_seconds,
            GEMINI_EMBEDDING_2_DEFAULT_RETRY_INITIAL_DELAY_SECONDS,
            0.0,
        )
        self.retry_max_delay_seconds = self._resolve_float(
            retry_max_delay_seconds,
            GEMINI_EMBEDDING_2_DEFAULT_RETRY_MAX_DELAY_SECONDS,
            0.0,
        )
        self._sleep = sleep_func
        self._time = time_func
        self._next_project_index = 0
        self._last_project_quota_error: Optional[Exception] = None

        if client is None:
            project_keys = _resolve_project_quota_keys(api_keys, api_key)

            if client_factory is None:
                from google import genai

                client_factory = lambda key: genai.Client(api_key=key)
            self._project_quota_clients = [
                _ProjectQuotaClient(client_factory(key)) for key in project_keys
            ]
            if types_module is None:
                from google.genai import types

                self._types = types
            else:
                self._types = types_module
        else:
            self._project_quota_clients = [_ProjectQuotaClient(client)]
            if types_module is None:
                from google.genai import types

                self._types = types
            else:
                self._types = types_module

    @staticmethod
    def _resolve_int(value: int, default: int, minimum: int) -> int:
        try:
            resolved = int(value)
        except (TypeError, ValueError):
            resolved = default
        return max(minimum, resolved)

    @staticmethod
    def _resolve_float(value: float, default: float, minimum: float) -> float:
        try:
            resolved = float(value)
        except (TypeError, ValueError):
            resolved = default
        return max(minimum, resolved)

    def _content_from_text(self, text: str) -> Any:
        return self._types.Content(parts=[self._types.Part.from_text(text=text)])

    @staticmethod
    def _status_code_from_exception(exc: Exception) -> Optional[int]:
        for candidate in (
            getattr(exc, "code", None),
            getattr(exc, "status_code", None),
            getattr(getattr(exc, "response", None), "status_code", None),
            getattr(getattr(exc, "response", None), "status", None),
        ):
            try:
                return int(candidate)
            except (TypeError, ValueError):
                continue
        return None

    @staticmethod
    def _retry_after_seconds(exc: Exception) -> Optional[float]:
        headers = getattr(getattr(exc, "response", None), "headers", None)
        if not headers:
            return None
        retry_after = None
        if hasattr(headers, "get"):
            retry_after = headers.get("retry-after") or headers.get("Retry-After")
        if retry_after is None:
            return None
        try:
            return max(0.0, float(retry_after))
        except (TypeError, ValueError):
            return None

    @classmethod
    def _is_retryable_embedding_error(cls, exc: Exception) -> bool:
        status_code = cls._status_code_from_exception(exc)
        if status_code is not None and 400 <= status_code < 500 and status_code != 429:
            return False
        if status_code in _RETRYABLE_STATUS_CODES:
            return True
        status = str(getattr(exc, "status", "") or "").lower()
        message = str(exc).lower()
        return any(
            token in status or token in message
            for token in (
                "resource_exhausted",
                "too many requests",
                "rate limit",
                "temporarily unavailable",
                "internal server error",
            )
        )

    @classmethod
    def _is_project_quota_error(cls, exc: Exception) -> bool:
        status_code = cls._status_code_from_exception(exc)
        if status_code is not None and 400 <= status_code < 500 and status_code != 429:
            return False
        status = str(getattr(exc, "status", "") or "").lower()
        message = str(exc).lower()
        return (
            status_code == 429
            or "resource_exhausted" in status
            or "resource_exhausted" in message
            or "too many requests" in message
            or "rate limit" in message
        )

    def _retry_delay_seconds(self, exc: Exception, retry_index: int) -> float:
        retry_after = self._retry_after_seconds(exc)
        if retry_after is not None:
            return retry_after
        delay = self.retry_initial_delay_seconds * (2**retry_index)
        if self.retry_max_delay_seconds > 0:
            delay = min(delay, self.retry_max_delay_seconds)
        return delay

    def _next_available_project_index(
        self, excluded_project_indices: Optional[set[int]] = None
    ) -> Optional[int]:
        excluded_project_indices = excluded_project_indices or set()
        now = self._time()
        project_count = len(self._project_quota_clients)
        for offset in range(project_count):
            index = (self._next_project_index + offset) % project_count
            if index in excluded_project_indices:
                continue
            project = self._project_quota_clients[index]
            if project.cooldown_until <= now:
                self._next_project_index = (index + 1) % project_count
                return index
        return None

    def _enter_project_cooldown(
        self, project_index: int, exc: Exception, retry_index: int
    ) -> None:
        delay = self._retry_delay_seconds(exc, retry_index)
        self._project_quota_clients[project_index].cooldown_until = self._time() + delay
        self._last_project_quota_error = exc

    def _sleep_for_retry(self, delay: float) -> None:
        if delay <= 0:
            return
        sleep_started_at = self._time()
        self._sleep(delay)
        slept_until = sleep_started_at + delay
        now = self._time()
        for project in self._project_quota_clients:
            if project.cooldown_until <= slept_until:
                project.cooldown_until = now

    def _embed_content_batch(
        self, contents: list[Any], start: int, end: int, total: int
    ) -> Any:
        attempt = 0
        last_quota_error: Optional[Exception] = None
        quota_limited_project_indices: set[int] = set()
        while True:
            project_index = self._next_available_project_index(
                quota_limited_project_indices
            )
            if project_index is None:
                quota_error = last_quota_error or self._last_project_quota_error
                if quota_error is None:
                    self._sleep_for_retry(self.retry_initial_delay_seconds)
                    continue
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        "Gemini embedding request failed "
                        f"for batch {start}:{end} of {total} documents "
                        f"after {attempt + 1} attempt(s)."
                    ) from quota_error
                delay = self._retry_delay_seconds(quota_error, attempt)
                self._sleep_for_retry(delay)
                attempt += 1
                quota_limited_project_indices.clear()
                continue

            project_client = self._project_quota_clients[project_index].client
            try:
                return project_client.models.embed_content(
                    model=self.model,
                    contents=contents,
                )
            except Exception as exc:
                if self._is_project_quota_error(exc):
                    self._enter_project_cooldown(project_index, exc, attempt)
                    last_quota_error = exc
                    quota_limited_project_indices.add(project_index)
                    continue
                if (
                    attempt >= self.max_retries
                    or not self._is_retryable_embedding_error(exc)
                ):
                    raise RuntimeError(
                        "Gemini embedding request failed "
                        f"for batch {start}:{end} of {total} documents "
                        f"after {attempt + 1} attempt(s)."
                    ) from exc
                delay = self._retry_delay_seconds(exc, attempt)
                self._sleep_for_retry(delay)
                attempt += 1

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        total = len(texts)
        for start in range(0, total, self.batch_size):
            batch_texts = texts[start : start + self.batch_size]
            contents = [self._content_from_text(text) for text in batch_texts]
            end = start + len(batch_texts)
            result = self._embed_content_batch(contents, start, end, total)
            embeddings = [list(embedding.values) for embedding in result.embeddings]

            if len(embeddings) != len(batch_texts):
                raise RuntimeError(
                    "Gemini embedding response count did not match input text count "
                    f"for batch {start}:{end} of {total} documents."
                )
            all_embeddings.extend(embeddings)
            if end < total and self.batch_delay_seconds > 0:
                self._sleep(self.batch_delay_seconds)
        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def create_embeddings(model_name: Optional[str] = None) -> Embeddings:
    """Create the embedding implementation configured for RAG."""
    resolved_model = model_name or CONFIG.EMBEDDING_MODEL
    if is_gemini_embedding_2(resolved_model):
        return GeminiEmbedding2Embeddings(
            model=resolved_model,
            api_key=CONFIG.GOOGLE_API_KEY,
            api_keys=CONFIG.GOOGLE_API_KEYS,
            batch_size=CONFIG.GEMINI_EMBEDDING_2_BATCH_SIZE,
            batch_delay_seconds=CONFIG.GEMINI_EMBEDDING_2_BATCH_DELAY_SECONDS,
            max_retries=CONFIG.GEMINI_EMBEDDING_2_MAX_RETRIES,
            retry_initial_delay_seconds=CONFIG.GEMINI_EMBEDDING_2_RETRY_INITIAL_DELAY_SECONDS,
            retry_max_delay_seconds=CONFIG.GEMINI_EMBEDDING_2_RETRY_MAX_DELAY_SECONDS,
        )

    return HuggingFaceEmbeddings(model_name=resolved_model)
