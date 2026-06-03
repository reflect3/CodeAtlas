import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage
from typing import Any, Dict, Optional

load_dotenv()


class ChatDeepSeekWithReasoning(ChatDeepSeek):
    """Preserve DeepSeek thinking metadata during tool-call conversations."""

    def _get_request_payload(
        self,
        input_: Any,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        payload_messages = payload.get("messages")
        if not isinstance(payload_messages, list):
            return payload

        source_messages = self._convert_input(input_).to_messages()
        for source_message, payload_message in zip(source_messages, payload_messages):
            if not isinstance(source_message, AIMessage):
                continue

            reasoning_content = source_message.additional_kwargs.get(
                "reasoning_content"
            )
            if reasoning_content is not None:
                payload_message["reasoning_content"] = reasoning_content

        return payload


class GlobalConfig:
    TOKEN: Dict[str, str]
    GIT_PLATFORM: str
    LLM_PLATFORM: str
    LLM_SUPPORTS_STRUCTURED_OUTPUT: bool
    LLM_MODEL: str
    EMBEDDING_MODEL: str
    RERANK_MODEL: str
    GOOGLE_API_KEY: Optional[str] = None
    GOOGLE_API_KEYS: list[str]
    DEEPSEEK_API_KEY: Optional[str] = None
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_BASE_URL: Optional[str] = None
    OPENAI_DEFAULT_HEADERS: Dict[str, str]
    GLM_API_KEY: Optional[str] = None
    MINIMAX_API_KEY: Optional[str] = None
    LANGSMITH_TRACING: bool = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    LANGSMITH_API_KEY: Optional[str] = os.getenv("LANGSMITH_API_KEY", None)
    LANGSMITH_PROJECT: Optional[str] = os.getenv("LANGSMITH_PROJECT", None)
    RAG_SOURCE_SEARCH_ENABLED: bool
    RAG_SOURCE_SEARCH_MAX_SCANNED_FILES: int
    RAG_SOURCE_SEARCH_MAX_CANDIDATE_FILES: int
    RAG_SOURCE_SEARCH_MAX_SNIPPETS: int
    RAG_SOURCE_SEARCH_MAX_FILE_BYTES: int
    RAG_SOURCE_SEARCH_SNIPPET_CONTEXT_LINES: int
    RAG_SOURCE_SEARCH_MAX_CONTEXT_CHARS: int
    RAG_HYBRID_RETRIEVAL_ENABLED: bool
    RAG_BM25_TOP_K_MULTIPLIER: int
    RAG_BM25_PATH_WEIGHT: int
    RAG_BM25_TITLE_WEIGHT: int
    RAG_RRF_DENSE_WEIGHT: float
    RAG_RRF_BM25_WEIGHT: float

    @staticmethod
    def _env_bool(name: str, default: bool) -> bool:
        value = os.getenv(name)
        if value is None:
            return default
        return value.strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _env_int(name: str, default: int) -> int:
        value = os.getenv(name)
        if value is None:
            return default
        try:
            return int(value)
        except ValueError:
            return default

    @staticmethod
    def _env_float(name: str, default: float) -> float:
        value = os.getenv(name)
        if value is None:
            return default
        try:
            return float(value)
        except ValueError:
            return default

    @staticmethod
    def _env_csv(name: str) -> list[str]:
        value = os.getenv(name)
        if value is None:
            return []
        return [part.strip() for part in value.split(",") if part.strip()]

    def __init__(self):
        self.TOKEN = {
            "github": os.getenv("GITHUB_TOKEN"),
            "gitee": os.getenv("GITEE_TOKEN"),
        }
        self.GIT_PLATFORM = os.getenv("GIT_PLATFORM", "github").lower()
        self.LLM_PLATFORM = os.getenv("LLM_PLATFORM", "ollama").lower()
        self.LLM_SUPPORTS_STRUCTURED_OUTPUT = self._env_bool(
            "LLM_SUPPORTS_STRUCTURED_OUTPUT",
            self.LLM_PLATFORM in {"ollama", "google", "openai"},
        )
        self.EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-2")
        self.GEMINI_EMBEDDING_2_BATCH_SIZE = self._env_int(
            "GEMINI_EMBEDDING_2_BATCH_SIZE", 16
        )
        self.GEMINI_EMBEDDING_2_BATCH_DELAY_SECONDS = self._env_float(
            "GEMINI_EMBEDDING_2_BATCH_DELAY_SECONDS", 0.5
        )
        self.GEMINI_EMBEDDING_2_MAX_RETRIES = self._env_int(
            "GEMINI_EMBEDDING_2_MAX_RETRIES", 5
        )
        self.GEMINI_EMBEDDING_2_RETRY_INITIAL_DELAY_SECONDS = self._env_float(
            "GEMINI_EMBEDDING_2_RETRY_INITIAL_DELAY_SECONDS", 2.0
        )
        self.GEMINI_EMBEDDING_2_RETRY_MAX_DELAY_SECONDS = self._env_float(
            "GEMINI_EMBEDDING_2_RETRY_MAX_DELAY_SECONDS", 30.0
        )
        self.RERANK_MODEL = os.getenv(
            "RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
        self.GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
        self.GOOGLE_API_KEYS = self._env_csv("GOOGLE_API_KEYS")
        self.DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
        self.OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
        self.OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.OPENAI_DEFAULT_HEADERS = {
            "User-Agent": os.getenv("OPENAI_USER_AGENT", "python-requests/2.32.5")
        }
        self.GLM_API_KEY = os.getenv("GLM_API_KEY", "")
        self.MINIMAX_API_KEY = os.getenv("MINIMAX_API_KEY", "")
        self.RAG_SOURCE_SEARCH_ENABLED = self._env_bool(
            "RAG_SOURCE_SEARCH_ENABLED", True
        )
        self.RAG_SOURCE_SEARCH_MAX_SCANNED_FILES = self._env_int(
            "RAG_SOURCE_SEARCH_MAX_SCANNED_FILES", 3000
        )
        self.RAG_SOURCE_SEARCH_MAX_CANDIDATE_FILES = self._env_int(
            "RAG_SOURCE_SEARCH_MAX_CANDIDATE_FILES", 20
        )
        self.RAG_SOURCE_SEARCH_MAX_SNIPPETS = self._env_int(
            "RAG_SOURCE_SEARCH_MAX_SNIPPETS", 5
        )
        self.RAG_SOURCE_SEARCH_MAX_FILE_BYTES = self._env_int(
            "RAG_SOURCE_SEARCH_MAX_FILE_BYTES", 200000
        )
        self.RAG_SOURCE_SEARCH_SNIPPET_CONTEXT_LINES = self._env_int(
            "RAG_SOURCE_SEARCH_SNIPPET_CONTEXT_LINES", 8
        )
        self.RAG_SOURCE_SEARCH_MAX_CONTEXT_CHARS = self._env_int(
            "RAG_SOURCE_SEARCH_MAX_CONTEXT_CHARS", 12000
        )
        self.RAG_HYBRID_RETRIEVAL_ENABLED = self._env_bool(
            "RAG_HYBRID_RETRIEVAL_ENABLED", True
        )
        self.RAG_BM25_TOP_K_MULTIPLIER = self._env_int("RAG_BM25_TOP_K_MULTIPLIER", 1)
        self.RAG_BM25_PATH_WEIGHT = self._env_int("RAG_BM25_PATH_WEIGHT", 3)
        self.RAG_BM25_TITLE_WEIGHT = self._env_int("RAG_BM25_TITLE_WEIGHT", 2)
        self.RAG_RRF_DENSE_WEIGHT = self._env_float("RAG_RRF_DENSE_WEIGHT", 1.0)
        self.RAG_RRF_BM25_WEIGHT = self._env_float("RAG_RRF_BM25_WEIGHT", 1.0)

        match self.LLM_PLATFORM:
            case "ollama":
                self.LLM_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
            case "google":
                self.LLM_MODEL = os.getenv("GOOGLE_MODEL", "gemini-pro")
            case "deepseek":
                self.LLM_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
            case "openai":
                self.LLM_MODEL = os.getenv("OPENAI_MODEL", "gpt-4")
            case "glm":
                self.LLM_MODEL = os.getenv("GLM_MODEL", "GLM-4.5")
            case "minimax":
                self.LLM_MODEL = os.getenv("MINIMAX_MODEL", "MiniMax-M2")
            case _:
                raise ValueError(f"Unsupported LLM_PLATFORM: {self.LLM_PLATFORM}")

    def display(self) -> None:
        print("Current Configuration:")
        print(f"GIT_PLATFORM: {self.GIT_PLATFORM}")
        print(f"LLM_PLATFORM: {self.LLM_PLATFORM}")
        print(f"LLM_MODEL: {self.LLM_MODEL}")
        print(f"LLM_SUPPORTS_STRUCTURED_OUTPUT: {self.LLM_SUPPORTS_STRUCTURED_OUTPUT}")
        print(f"EMBEDDING_MODEL: {self.EMBEDDING_MODEL}")
        print(f"RERANK_MODEL: {self.RERANK_MODEL}")
        print(f"GITHUB_TOKEN: {'Set' if self.TOKEN['github'] else 'Not Set'}")
        print(f"GITEE_TOKEN: {'Set' if self.TOKEN['gitee'] else 'Not Set'}")
        print(f"LANGSMITH_TRACING: {self.LANGSMITH_TRACING}")
        print(f"LANGSMITH_API_KEY: {'Set' if self.LANGSMITH_API_KEY else 'Not Set'}")
        print(
            f"LANGSMITH_PROJECT: {self.LANGSMITH_PROJECT if self.LANGSMITH_PROJECT else 'Not Set'}"
        )
        print(f"RAG_SOURCE_SEARCH_ENABLED: {self.RAG_SOURCE_SEARCH_ENABLED}")

    def get_token(self, platform: str) -> Optional[str]:
        return self.TOKEN.get(platform.lower(), None)

    def get_llm(self):
        match self.LLM_PLATFORM:
            case "ollama":
                return ChatOllama(model=self.LLM_MODEL)
            case "google":
                return ChatGoogleGenerativeAI(
                    model=self.LLM_MODEL, api_key=self.GOOGLE_API_KEY
                )
            case "deepseek":
                return ChatDeepSeekWithReasoning(
                    model=self.LLM_MODEL,
                    api_key=self.DEEPSEEK_API_KEY,
                )
            case "openai":
                return ChatOpenAI(
                    model=self.LLM_MODEL,
                    openai_api_key=self.OPENAI_API_KEY,
                    openai_api_base=self.OPENAI_BASE_URL,
                    default_headers=self.OPENAI_DEFAULT_HEADERS,
                )
            case "glm":
                return ChatOpenAI(
                    model=self.LLM_MODEL,
                    openai_api_key=self.GLM_API_KEY,
                    openai_api_base="https://open.bigmodel.cn/api/paas/v4/",
                )
            case "minimax":
                return ChatOpenAI(
                    model=self.LLM_MODEL,
                    openai_api_key=self.MINIMAX_API_KEY,
                    openai_api_base="https://api.minimaxi.com/v1",
                )
            case _:
                raise ValueError(f"Unsupported LLM_PLATFORM: {self.LLM_PLATFORM}")


CONFIG = GlobalConfig()
