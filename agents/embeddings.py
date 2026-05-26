from __future__ import annotations

from typing import Any, Optional

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from config import CONFIG


GEMINI_EMBEDDING_2_MODEL = "gemini-embedding-2"
_GOOGLE_API_KEY_PLACEHOLDER = "your_google_api_key_here"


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
        client: Any = None,
        types_module: Any = None,
    ):
        self.model = model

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

    def _content_from_text(self, text: str) -> Any:
        return self._types.Content(parts=[self._types.Part.from_text(text=text)])

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        contents = [self._content_from_text(text) for text in texts]
        result = self._client.models.embed_content(
            model=self.model,
            contents=contents,
        )
        embeddings = [list(embedding.values) for embedding in result.embeddings]

        if len(embeddings) != len(texts):
            raise RuntimeError(
                "Gemini embedding response count did not match input text count."
            )
        return embeddings

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def create_embeddings(model_name: Optional[str] = None) -> Embeddings:
    """Create the embedding implementation configured for RAG."""
    resolved_model = model_name or CONFIG.EMBEDDING_MODEL
    if is_gemini_embedding_2(resolved_model):
        return GeminiEmbedding2Embeddings(
            model=resolved_model,
            api_key=CONFIG.GOOGLE_API_KEY,
        )

    return HuggingFaceEmbeddings(model_name=resolved_model)
