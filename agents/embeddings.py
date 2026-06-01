from __future__ import annotations

import time
from typing import Any, Callable, Optional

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


def is_gemini_embedding_2(model_name: str) -> bool:
    """Return whether the configured embedding model is Gemini Embedding 2."""
    return model_name.strip().lower() == GEMINI_EMBEDDING_2_MODEL


def _validate_google_api_key(api_key: Optional[str]) -> str:
    key = (api_key or "").strip()
    if not key or key == _GOOGLE_API_KEY_PLACEHOLDER:
        raise ValueError(
            "GOOGLE_API_KEY is required when EMBEDDING_MODEL=gemini-embedding-2."
        )
    return key


class GeminiEmbedding2Embeddings(Embeddings):
    """LangChain-compatible adapter for Gemini API gemini-embedding-2."""

    def __init__(
        self,
        model: str = GEMINI_EMBEDDING_2_MODEL,
        api_key: Optional[str] = None,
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

        if client is None:
            key = _validate_google_api_key(api_key)
            from google import genai
            from google.genai import types

            self._client = genai.Client(api_key=key)
            self._types = types
        else:
            self._client = client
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

    def _retry_delay_seconds(self, exc: Exception, retry_index: int) -> float:
        retry_after = self._retry_after_seconds(exc)
        if retry_after is not None:
            return retry_after
        delay = self.retry_initial_delay_seconds * (2**retry_index)
        if self.retry_max_delay_seconds > 0:
            delay = min(delay, self.retry_max_delay_seconds)
        return delay

    def _embed_content_batch(
        self, contents: list[Any], start: int, end: int, total: int
    ) -> Any:
        attempt = 0
        while True:
            try:
                return self._client.models.embed_content(
                    model=self.model,
                    contents=contents,
                )
            except Exception as exc:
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
                if delay > 0:
                    self._sleep(delay)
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
            batch_size=CONFIG.GEMINI_EMBEDDING_2_BATCH_SIZE,
            batch_delay_seconds=CONFIG.GEMINI_EMBEDDING_2_BATCH_DELAY_SECONDS,
            max_retries=CONFIG.GEMINI_EMBEDDING_2_MAX_RETRIES,
            retry_initial_delay_seconds=CONFIG.GEMINI_EMBEDDING_2_RETRY_INITIAL_DELAY_SECONDS,
            retry_max_delay_seconds=CONFIG.GEMINI_EMBEDDING_2_RETRY_MAX_DELAY_SECONDS,
        )

    return HuggingFaceEmbeddings(model_name=resolved_model)
