import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from config import CONFIG
from utils.code_analyzer import LANGUAGES, analyze_file_with_tree_sitter
from utils.file import get_ignore_dirs, get_ignore_extensions

logger = logging.getLogger(__name__)


SUPPORTED_SOURCE_EXTENSIONS = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".vue",
    ".go",
    ".cpp",
    ".c",
    ".h",
    ".hpp",
    ".java",
    ".rs",
}
TREE_SITTER_EXTENSIONS = set(LANGUAGES.keys())
SOURCE_SEARCH_IGNORE_DIRS = {
    ".git",
    ".github",
    ".cache",
    ".chroma_dbs",
    ".wikis",
    ".tasks",
    ".logs",
    ".venv",
    "venv",
    "node_modules",
    "vendor",
    "dist",
    "build",
    "target",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
}

STOPWORDS = {
    "about",
    "and",
    "are",
    "can",
    "code",
    "does",
    "file",
    "for",
    "from",
    "how",
    "implemented",
    "implementation",
    "in",
    "is",
    "it",
    "module",
    "of",
    "repo",
    "repository",
    "source",
    "the",
    "this",
    "what",
    "where",
    "which",
    "why",
    "业务",
    "仓库",
    "代码",
    "位置",
    "入口",
    "函数",
    "功能",
    "关于",
    "哪个地方",
    "哪里",
    "哪儿",
    "在哪",
    "在哪里",
    "在哪儿",
    "哪个",
    "哪个文件",
    "如何",
    "怎么",
    "为什么",
    "什么",
    "实现",
    "定义",
    "接口",
    "文件",
    "方法",
    "是什么",
    "服务",
    "模块",
    "源码",
    "相关",
    "类",
    "组件",
    "调用链",
    "路由",
    "逻辑",
    "项目",
    "页面",
    "查看",
    "查找",
    "寻找",
    "说明",
    "介绍",
    "这个",
    "那个",
}

SOURCE_SEARCH_REJECTED_TERMS = {
    "above",
    "and",
    "based",
    "below",
    "eg",
    "e.g",
    "following",
    "how",
    "i.e",
    "ie",
    "include",
    "output",
    "please",
    "query",
    "question",
    "relevant",
    "return",
    "specify",
    "terms",
    "the",
}

CHINESE_GENERIC_TERMS = {
    term for term in STOPWORDS if re.search(r"[\u4e00-\u9fff]", term)
}
CHINESE_CONNECTOR_TERMS = {"的", "了", "和", "与", "在", "是", "有", "到"}
CHINESE_BUSINESS_TERM_EXPANSIONS: Dict[str, Tuple[str, ...]] = {
    "用户": ("user", "account"),
    "登录": ("login", "signin", "sign_in"),
    "登陆": ("login", "signin", "sign_in"),
    "注册": ("register", "signup", "sign_up"),
    "退出": ("logout", "signout", "sign_out"),
    "认证": ("auth", "authentication"),
    "授权": ("authorization",),
    "权限": ("permission", "permissions", "auth"),
    "角色": ("role", "roles"),
    "菜单": ("menu", "menus"),
    "部门": ("dept", "department"),
    "岗位": ("post", "position"),
    "字典": ("dict", "dictionary"),
    "参数": ("param", "params"),
    "配置": ("config", "configuration"),
    "环境": ("env", "environment"),
    "密钥": ("key", "secret"),
    "令牌": ("token",),
    "通知": ("notice", "notification"),
    "公告": ("notice", "announcement"),
    "消息": ("message",),
    "日志": ("log", "logging"),
    "错误": ("error", "errors"),
    "异常": ("exception", "error"),
    "重试": ("retry",),
    "取消": ("cancel", "abort"),
    "订单": ("order",),
    "支付": ("pay", "payment"),
    "商品": ("product", "goods"),
    "库存": ("stock", "inventory"),
    "客户": ("customer",),
    "仓库": ("repo", "repository"),
    "克隆": ("clone", "cloning"),
    "拉取": ("pull", "fetch"),
    "提交": ("commit",),
    "分支": ("branch",),
    "标签": ("tag",),
    "发布": ("publish", "release"),
    "文档": ("doc", "docs", "document"),
    "维基": ("wiki",),
    "知识库": ("wiki", "knowledge", "kb"),
    "搜索": ("search",),
    "检索": ("search", "retrieval", "retrieve"),
    "召回": ("recall", "retrieval", "retrieve"),
    "引用": ("reference", "references"),
    "来源": ("source", "sources"),
    "问答": ("qa", "answer"),
    "聊天": ("chat",),
    "对话": ("conversation", "chat"),
    "会话": ("session", "conversation"),
    "历史": ("history",),
    "模型": ("model",),
    "大模型": ("llm", "model"),
    "嵌入": ("embedding", "embeddings"),
    "向量": ("vector", "embedding"),
    "向量库": ("vectorstore", "chroma"),
    "重排": ("rerank", "reranker", "cross_encoder"),
    "任务": ("task", "job"),
    "队列": ("queue",),
    "并发": ("concurrency", "concurrent"),
    "进度": ("progress",),
    "产物": ("artifact", "artifacts"),
    "增量": ("incremental",),
    "更新": ("update",),
    "刷新": ("refresh",),
    "全量": ("full",),
    "变更": ("change", "changes"),
    "差异": ("diff", "changes"),
    "基线": ("baseline",),
    "分析": ("analysis", "analyze"),
    "生成": ("generation", "generate"),
    "摘要": ("summary", "summarization"),
    "总结": ("summary", "summarization"),
    "思考": ("thinking", "reasoning"),
    "推理": ("reasoning",),
    "折叠": ("collapse", "collapsible"),
    "展开": ("expand",),
    "智能体": ("agent", "agents"),
    "代理": ("agent", "agents"),
    "工作流": ("workflow",),
    "子图": ("subgraph", "graph"),
    "节点": ("node",),
    "状态": ("state", "status"),
    "流式": ("stream", "streaming"),
    "事件": ("event", "events"),
    "缓存": ("cache",),
    "索引": ("index",),
    "存储": ("storage", "store"),
    "持久化": ("persistence", "persist"),
    "数据库": ("database", "db"),
    "前端": ("frontend", "web"),
    "后端": ("backend", "api"),
    "构建": ("build",),
    "测试": ("test", "tests"),
    "格式化": ("format", "black"),
    "追踪": ("trace", "tracing"),
    "跨域": ("cors",),
}

CODE_INTENT_PHRASES = (
    "where is",
    "where does",
    "where are",
    "which file",
    "which module",
    "implemented",
    "implementation",
    "defined",
    "definition",
    "source code",
    "code path",
    "call chain",
    "entry point",
    "find the code",
    "show the code",
    "在哪",
    "哪里",
    "哪个文件",
    "实现",
    "定义",
    "源码",
    "代码",
    "调用链",
    "入口",
)
CODE_TYPE_KEYWORDS = (
    "api",
    "class",
    "component",
    "endpoint",
    "function",
    "handler",
    "method",
    "module",
    "route",
    "service",
    "函数",
    "类",
    "方法",
    "模块",
    "组件",
    "接口",
    "服务",
    "路由",
)

PATH_RE = re.compile(
    r"(?i)(?:[\w.-]+[/\\][\w./\\-]+|\b[\w.-]+\.(?:py|js|jsx|ts|tsx|vue|go|cpp|c|h|hpp|java|rs)\b)"
)
BACKTICK_RE = re.compile(r"`([^`]+)`")
CALL_SYMBOL_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\s*\(")
DOTTED_SYMBOL_RE = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b"
)
IDENTIFIER_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")
CAMEL_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*[a-z][A-Za-z0-9]*\b")
CHINESE_SPAN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
TERM_STRIP_CHARS = "_-. \t\r\n`'\"“”‘’。、，！？：；（）()[]{}<>《》"
MAX_QUERY_TERMS = 40
MAX_TERM_CHARS = 80


@dataclass(frozen=True)
class SourceSearchLimits:
    enabled: bool = True
    max_scanned_files: int = 3000
    max_candidate_files: int = 20
    max_snippets: int = 5
    max_file_bytes: int = 200000
    snippet_context_lines: int = 8
    max_context_chars: int = 12000

    @classmethod
    def from_config(cls) -> "SourceSearchLimits":
        return cls(
            enabled=bool(getattr(CONFIG, "RAG_SOURCE_SEARCH_ENABLED", True)),
            max_scanned_files=max(
                1, int(getattr(CONFIG, "RAG_SOURCE_SEARCH_MAX_SCANNED_FILES", 3000))
            ),
            max_candidate_files=max(
                1, int(getattr(CONFIG, "RAG_SOURCE_SEARCH_MAX_CANDIDATE_FILES", 20))
            ),
            max_snippets=max(
                1, int(getattr(CONFIG, "RAG_SOURCE_SEARCH_MAX_SNIPPETS", 5))
            ),
            max_file_bytes=max(
                1, int(getattr(CONFIG, "RAG_SOURCE_SEARCH_MAX_FILE_BYTES", 200000))
            ),
            snippet_context_lines=max(
                0, int(getattr(CONFIG, "RAG_SOURCE_SEARCH_SNIPPET_CONTEXT_LINES", 8))
            ),
            max_context_chars=max(
                100, int(getattr(CONFIG, "RAG_SOURCE_SEARCH_MAX_CONTEXT_CHARS", 12000))
            ),
        )


@dataclass(frozen=True)
class SourceQueryTerms:
    raw_terms: Tuple[str, ...] = ()
    rejected_terms: Tuple[str, ...] = ()
    expanded_terms: Tuple[str, ...] = ()
    effective_terms: Tuple[str, ...] = ()
    weak_terms: Tuple[str, ...] = ()
    strong_terms: Tuple[str, ...] = ()
    search_terms: Tuple[str, ...] = ()
    term_strength: str = "empty"


@dataclass(frozen=True)
class SourceSnippet:
    path: str
    start_line: int
    end_line: int
    text: str
    kind: str = "lexical"
    symbol: str = ""

    def context_block(self) -> str:
        header = f"{self.path}:{self.start_line}-{self.end_line}"
        if self.symbol:
            header += f" ({self.kind} {self.symbol})"
        return f"File: {header}\n```text\n{self.text.rstrip()}\n```"


@dataclass
class SourceSearchResult:
    needed: bool
    status: str
    context: str = ""
    snippets: List[SourceSnippet] = field(default_factory=list)
    reason: str = ""
    diagnostics: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CandidateFile:
    path: str
    rel_path: str
    score: float
    text: str
    matched_terms: Tuple[str, ...]


@dataclass(frozen=True)
class SymbolRange:
    name: str
    kind: str
    start_line: int
    end_line: int


def should_search_source(question: str, rewritten_question: str = "") -> bool:
    text = " ".join(part for part in [question, rewritten_question] if part).strip()
    if not text:
        return False

    lowered = text.lower()
    if PATH_RE.search(text):
        return True
    if any(phrase in lowered for phrase in CODE_INTENT_PHRASES):
        return True
    if (
        BACKTICK_RE.search(text)
        or CALL_SYMBOL_RE.search(text)
        or DOTTED_SYMBOL_RE.search(text)
    ):
        return True
    if any(keyword in lowered for keyword in CODE_TYPE_KEYWORDS) and (
        CAMEL_RE.search(text) or "_" in text
    ):
        return True
    return False


class SourceCodeSearcher:
    def __init__(self, limits: Optional[SourceSearchLimits] = None):
        self.limits = limits or SourceSearchLimits.from_config()
        self._analysis_cache: Dict[str, Optional[Dict[str, Any]]] = {}

    def search(
        self,
        question: str,
        source_repo_path: Optional[str],
        *,
        rewritten_question: str = "",
        rewrite_terms: Optional[Sequence[str]] = None,
        rewrite_status: str = "not_attempted",
        repo_dir: str = "",
    ) -> SourceSearchResult:
        total_started = time.perf_counter()
        intent_started = time.perf_counter()
        needed = should_search_source(question, rewritten_question)
        diagnostics: Dict[str, Any] = {
            "needed": needed,
            "enabled": self.limits.enabled,
            "repo_dir": repo_dir,
            "raw_terms": [],
            "rejected_terms": [],
            "expanded_terms": [],
            "effective_terms": [],
            "weak_terms": [],
            "strong_terms": [],
            "search_terms": [],
            "term_strength": "empty",
            "rewrite_status": rewrite_status,
            "rewrite_terms": [],
            "query_terms": 0,
            "max_scanned_files": self.limits.max_scanned_files,
            "max_candidate_files": self.limits.max_candidate_files,
            "max_snippets": self.limits.max_snippets,
            "max_file_bytes": self.limits.max_file_bytes,
            "intent_ms": self._elapsed_ms(intent_started),
        }

        if not needed:
            self._record_total_ms(diagnostics, total_started)
            self._log_summary("skipped", "", diagnostics)
            return SourceSearchResult(False, "skipped", diagnostics=diagnostics)

        query_term_info = self._query_terms(
            question, rewritten_question, rewrite_terms=rewrite_terms
        )
        query_terms = list(query_term_info.search_terms)
        self._add_query_term_diagnostics(diagnostics, query_term_info)
        diagnostics["rewrite_terms"] = self._sorted_terms(rewrite_terms or ())

        if not self.limits.enabled:
            diagnostics["downgrade_reason"] = "disabled"
            self._record_total_ms(diagnostics, total_started)
            self._log_summary("disabled", "disabled", diagnostics)
            return SourceSearchResult(True, "disabled", diagnostics=diagnostics)
        if not query_terms:
            reason = (
                "weak_query_terms"
                if query_term_info.effective_terms
                else "no_query_terms"
            )
            diagnostics["downgrade_reason"] = reason
            context = (
                "Direct source-code search was requested, but no specific searchable "
                "code, path, symbol, or business terms remained after filtering "
                "generic query words. Use the wiki context only."
            )
            self._record_total_ms(diagnostics, total_started)
            self._log_summary("no_query_terms", reason, diagnostics)
            return SourceSearchResult(
                True,
                "no_query_terms",
                context=context,
                reason=reason,
                diagnostics=diagnostics,
            )
        if not source_repo_path or not os.path.isdir(source_repo_path):
            reason = "local_clone_missing"
            diagnostics["downgrade_reason"] = reason
            context = (
                "Direct source-code search was requested, but the local cloned "
                "repository is unavailable. Use the wiki context only and tell the "
                "user to regenerate documentation or pull the repository source, "
                "then retry for source-level file and line details."
            )
            self._record_total_ms(diagnostics, total_started)
            self._log_summary("unavailable", reason, diagnostics)
            return SourceSearchResult(
                True,
                "unavailable",
                context=context,
                reason=reason,
                diagnostics=diagnostics,
            )

        repo_path = os.path.abspath(source_repo_path)

        try:
            candidates, scan_stats = self._collect_candidates(repo_path, query_terms)
            diagnostics.update(scan_stats)
            snippets, snippet_stats = self._build_snippets(
                candidates, repo_path, query_terms
            )
            diagnostics.update(snippet_stats)
        except Exception as exc:
            reason = f"source_search_error:{type(exc).__name__}"
            diagnostics["downgrade_reason"] = reason
            self._record_total_ms(diagnostics, total_started)
            self._log_summary("error", reason, diagnostics)
            return SourceSearchResult(
                True, "error", reason=reason, diagnostics=diagnostics
            )

        if not snippets:
            reason = "no_source_matches"
            diagnostics["downgrade_reason"] = reason
            context = (
                "Direct source-code search ran for this code-specific question, "
                "but no matching local source snippets were found. Use the wiki "
                "context only and say that the local code search found no direct match."
            )
            self._record_total_ms(diagnostics, total_started)
            self._log_summary("no_matches", reason, diagnostics)
            return SourceSearchResult(
                True,
                "no_matches",
                context=context,
                reason=reason,
                diagnostics=diagnostics,
            )

        format_started = time.perf_counter()
        context = self._format_context(snippets)
        diagnostics["format_ms"] = self._elapsed_ms(format_started)
        diagnostics["context_chars"] = len(context)
        self._record_total_ms(diagnostics, total_started)
        self._log_summary("ok", "", diagnostics)
        return SourceSearchResult(
            True, "ok", context=context, snippets=snippets, diagnostics=diagnostics
        )

    @staticmethod
    def _elapsed_ms(started_at: float) -> float:
        return round((time.perf_counter() - started_at) * 1000, 2)

    def _record_total_ms(self, diagnostics: Dict[str, Any], started_at: float) -> None:
        diagnostics["total_ms"] = self._elapsed_ms(started_at)

    def _log_summary(
        self, status: str, reason: str, diagnostics: Dict[str, Any]
    ) -> None:
        diagnostics["status"] = status
        message = (
            "rag_source_search status=%s needed=%s repo_dir=%s rewrite_status=%s "
            "rewrite_terms=%s raw_terms=%s rejected_terms=%s "
            "expanded_terms=%s effective_terms=%s weak_terms=%s strong_terms=%s "
            "search_terms=%s term_strength=%s scanned=%s candidates=%s "
            "parsed=%s fallbacks=%s snippets=%s limits=%s/%s/%s/%s "
            "timing_ms=total:%s intent:%s walk:%s stat:%s read:%s score:%s "
            "parse:%s symbol:%s lexical:%s format:%s"
        )
        args = (
            status,
            diagnostics.get("needed"),
            diagnostics.get("repo_dir") or "",
            diagnostics.get("rewrite_status", "not_attempted"),
            self._loggable_terms(diagnostics.get("rewrite_terms", [])),
            self._loggable_terms(diagnostics.get("raw_terms", [])),
            self._loggable_terms(diagnostics.get("rejected_terms", [])),
            self._loggable_terms(diagnostics.get("expanded_terms", [])),
            self._loggable_terms(diagnostics.get("effective_terms", [])),
            self._loggable_terms(diagnostics.get("weak_terms", [])),
            self._loggable_terms(diagnostics.get("strong_terms", [])),
            self._loggable_terms(diagnostics.get("search_terms", [])),
            diagnostics.get("term_strength", "empty"),
            diagnostics.get("scanned_files", 0),
            diagnostics.get("candidate_files", 0),
            diagnostics.get("parsed_files", 0),
            diagnostics.get("fallback_snippets", 0),
            diagnostics.get("snippets", 0),
            diagnostics.get("max_scanned_files"),
            diagnostics.get("max_candidate_files"),
            diagnostics.get("max_snippets"),
            diagnostics.get("max_file_bytes"),
            diagnostics.get("total_ms", 0),
            diagnostics.get("intent_ms", 0),
            diagnostics.get("walk_ms", 0),
            diagnostics.get("stat_ms", 0),
            diagnostics.get("read_ms", 0),
            diagnostics.get("score_ms", 0),
            diagnostics.get("parse_ms", 0),
            diagnostics.get("symbol_ms", 0),
            diagnostics.get("lexical_ms", 0),
            diagnostics.get("format_ms", 0),
        )
        if reason:
            logger.warning(message + " downgrade_reason=%s", *args, reason)
        else:
            logger.info(message, *args)

    def _add_query_term_diagnostics(
        self, diagnostics: Dict[str, Any], terms: SourceQueryTerms
    ) -> None:
        diagnostics["raw_terms"] = list(terms.raw_terms)
        diagnostics["rejected_terms"] = list(terms.rejected_terms)
        diagnostics["expanded_terms"] = list(terms.expanded_terms)
        diagnostics["effective_terms"] = list(terms.effective_terms)
        diagnostics["weak_terms"] = list(terms.weak_terms)
        diagnostics["strong_terms"] = list(terms.strong_terms)
        diagnostics["search_terms"] = list(terms.search_terms)
        diagnostics["term_strength"] = terms.term_strength
        diagnostics["query_terms"] = len(terms.search_terms)

    def analyze_query_terms(
        self,
        question: str,
        rewritten_question: str = "",
        *,
        rewrite_terms: Optional[Sequence[str]] = None,
    ) -> SourceQueryTerms:
        return self._query_terms(
            question, rewritten_question, rewrite_terms=rewrite_terms
        )

    def _query_terms(
        self,
        question: str,
        rewritten_question: str,
        *,
        rewrite_terms: Optional[Sequence[str]] = None,
    ) -> SourceQueryTerms:
        text = " ".join(part for part in [question, rewritten_question] if part)
        raw_terms: set[str] = set()
        rejected_terms: set[str] = set()
        strong_raw_terms: set[str] = set()

        def add_raw(term: str, *, strong: bool = False) -> None:
            cleaned = term.strip()
            if not cleaned:
                return
            if self._is_rejected_query_term(cleaned):
                rejected_terms.add(cleaned)
                return
            raw_terms.add(cleaned)
            if strong:
                strong_raw_terms.add(cleaned)

        for match in BACKTICK_RE.findall(text):
            add_raw(match, strong=True)
        for match in PATH_RE.findall(text):
            add_raw(match, strong=True)
            for part in re.split(r"[/\\.\s]+", match):
                add_raw(part, strong=True)
        for regex in (DOTTED_SYMBOL_RE, CAMEL_RE):
            for match in regex.findall(text):
                add_raw(match, strong=True)
        for match in IDENTIFIER_RE.findall(text):
            add_raw(match, strong=self._is_explicit_code_term(match))
        for match in CALL_SYMBOL_RE.findall(text):
            add_raw(match.rstrip("(").strip(), strong=True)
        for match in CHINESE_SPAN_RE.findall(text):
            add_raw(match)
        for term in rewrite_terms or ():
            add_raw(str(term), strong=self._is_explicit_code_term(str(term)))

        expanded: set[str] = set()
        for term in raw_terms:
            expanded.update(
                expanded_term
                for expanded_term in self._expand_term(term)
                if not self._is_rejected_query_term(expanded_term)
            )

        effective = {
            self._normalize_term(term) for term in expanded if self._usable_term(term)
        }
        effective.discard("")
        strong = {
            self._normalize_term(term)
            for raw_term in strong_raw_terms
            for term in self._expand_term(raw_term)
            if not self._is_rejected_query_term(term) and self._usable_term(term)
        }
        strong.intersection_update(effective)
        strong = {term for term in strong if not self._is_weak_query_term(term)}
        weak = {term for term in effective if self._is_weak_query_term(term)}
        if strong:
            term_strength = "strong"
        elif effective - weak:
            term_strength = "effective"
        elif effective:
            term_strength = "weak"
        else:
            term_strength = "empty"
        search_terms = (
            set(strong).union(effective - weak) - weak
            if term_strength in {"strong", "effective"}
            else set()
        )

        return SourceQueryTerms(
            raw_terms=tuple(self._sorted_terms(raw_terms)),
            rejected_terms=tuple(self._sorted_terms(rejected_terms)),
            expanded_terms=tuple(self._sorted_terms(expanded)),
            effective_terms=tuple(self._sorted_terms(effective)),
            weak_terms=tuple(self._sorted_terms(weak)),
            strong_terms=tuple(self._sorted_terms(strong)),
            search_terms=tuple(self._sorted_terms(search_terms)),
            term_strength=term_strength,
        )

    def _expand_term(self, term: str) -> Iterable[str]:
        normalized = self._normalize_term(term)
        if normalized:
            yield normalized
        for part in self._split_identifier(term):
            normalized_part = self._normalize_term(part)
            if normalized_part:
                yield normalized_part
        if CHINESE_SPAN_RE.search(term):
            yield from self._expand_chinese_term(term)

    def _expand_chinese_term(self, term: str) -> Iterable[str]:
        for span in CHINESE_SPAN_RE.findall(term):
            yield span
            split_pattern = "|".join(
                re.escape(value)
                for value in sorted(CHINESE_GENERIC_TERMS, key=len, reverse=True)
            )
            for part in re.split(split_pattern, span):
                cleaned = self._normalize_term(part)
                if cleaned:
                    yield cleaned
            for chinese_term, aliases in CHINESE_BUSINESS_TERM_EXPANSIONS.items():
                if chinese_term in span:
                    yield chinese_term
                    yield from aliases

    @staticmethod
    def _split_identifier(term: str) -> Iterable[str]:
        normalized = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff]+", "_", term)
        for part in normalized.split("_"):
            if not part:
                continue
            camel_parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", part).split()
            yield from camel_parts or [part]

    @classmethod
    def _usable_term(cls, term: str) -> bool:
        cleaned = cls._normalize_term(term)
        if len(cleaned) < 2:
            return False
        if cleaned in STOPWORDS:
            return False
        if CHINESE_SPAN_RE.search(cleaned):
            return cls._has_chinese_business_signal(cleaned)
        return bool(re.search(r"[a-zA-Z0-9]", cleaned))

    @staticmethod
    def _is_explicit_code_term(term: str) -> bool:
        cleaned = term.strip(TERM_STRIP_CHARS)
        if not cleaned or CHINESE_SPAN_RE.search(cleaned):
            return False
        if PATH_RE.fullmatch(cleaned):
            return True
        if DOTTED_SYMBOL_RE.fullmatch(cleaned):
            return True
        if CALL_SYMBOL_RE.fullmatch(cleaned):
            return True
        if "_" in cleaned:
            return True
        return bool(CAMEL_RE.fullmatch(cleaned))

    @staticmethod
    def _is_weak_query_term(term: str) -> bool:
        return term in {
            "api",
            "apis",
            "class",
            "classes",
            "component",
            "components",
            "controller",
            "controllers",
            "endpoint",
            "endpoints",
            "files",
            "function",
            "functions",
            "handler",
            "handlers",
            "helper",
            "helpers",
            "method",
            "methods",
            "model",
            "models",
            "module",
            "modules",
            "route",
            "routes",
            "server",
            "service",
            "services",
            "util",
            "utils",
            "view",
            "views",
        }

    @classmethod
    def _is_rejected_query_term(cls, term: str) -> bool:
        return cls._normalize_term(term) in SOURCE_SEARCH_REJECTED_TERMS

    @staticmethod
    def _normalize_term(term: str) -> str:
        return term.strip(TERM_STRIP_CHARS).lower()

    @staticmethod
    def _has_chinese_business_signal(term: str) -> bool:
        reduced = term
        for generic in sorted(CHINESE_GENERIC_TERMS, key=len, reverse=True):
            reduced = reduced.replace(generic, "")
        for connector in CHINESE_CONNECTOR_TERMS:
            reduced = reduced.replace(connector, "")
        reduced = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", "", reduced)
        if re.search(r"[A-Za-z0-9]", reduced):
            return True
        return len(reduced) >= 2

    @classmethod
    def _sorted_terms(cls, terms: Iterable[str]) -> List[str]:
        normalized = {
            cls._normalize_term(term) for term in terms if cls._normalize_term(term)
        }
        return sorted(normalized, key=lambda value: (-len(value), value))[
            :MAX_QUERY_TERMS
        ]

    @classmethod
    def _loggable_terms(cls, terms: Any) -> List[str]:
        if not isinstance(terms, (list, tuple)):
            return []
        return [cls._truncate_term(str(term)) for term in terms[:MAX_QUERY_TERMS]]

    @staticmethod
    def _truncate_term(term: str) -> str:
        if len(term) <= MAX_TERM_CHARS:
            return term
        return term[:MAX_TERM_CHARS] + "..."

    def _collect_candidates(
        self, repo_path: str, query_terms: Sequence[str]
    ) -> Tuple[List[CandidateFile], Dict[str, Any]]:
        collect_started = time.perf_counter()
        ignored_dirs = self._ignored_dirs(repo_path)
        ignored_extensions = set(get_ignore_extensions())
        candidates: List[CandidateFile] = []
        scanned_files = 0
        skipped_oversized = 0
        skipped_unsafe = 0
        read_failures = 0
        stat_seconds = 0.0
        read_seconds = 0.0
        score_seconds = 0.0

        for root, dirs, filenames in os.walk(repo_path):
            dirs[:] = [
                dirname
                for dirname in sorted(dirs)
                if dirname not in ignored_dirs
                and not dirname.startswith(".#")
                and self._is_safe_source_dir(repo_path, os.path.join(root, dirname))
            ]
            for filename in sorted(filenames):
                ext = os.path.splitext(filename)[1].lower()
                if ext not in SUPPORTED_SOURCE_EXTENSIONS or ext in ignored_extensions:
                    continue
                if scanned_files >= self.limits.max_scanned_files:
                    break

                path = os.path.join(root, filename)
                scanned_files += 1

                if not self._is_safe_source_file(repo_path, path):
                    skipped_unsafe += 1
                    continue

                rel_path = self._rel_path(repo_path, path)
                stat_started = time.perf_counter()
                try:
                    file_size = os.path.getsize(path)
                except OSError:
                    stat_seconds += time.perf_counter() - stat_started
                    read_failures += 1
                    continue
                stat_seconds += time.perf_counter() - stat_started
                if file_size > self.limits.max_file_bytes:
                    skipped_oversized += 1
                    continue

                read_started = time.perf_counter()
                text = self._read_text(path)
                read_seconds += time.perf_counter() - read_started
                if text is None:
                    read_failures += 1
                    continue

                score_started = time.perf_counter()
                score, matched_terms = self._score_file(rel_path, text, query_terms)
                score_seconds += time.perf_counter() - score_started
                if score <= 0:
                    continue
                candidates.append(
                    CandidateFile(path, rel_path, score, text, tuple(matched_terms))
                )
            if scanned_files >= self.limits.max_scanned_files:
                break

        candidates.sort(key=lambda item: (-item.score, item.rel_path))
        selected = candidates[: self.limits.max_candidate_files]
        collect_seconds = time.perf_counter() - collect_started
        walk_seconds = max(
            0.0, collect_seconds - stat_seconds - read_seconds - score_seconds
        )
        return selected, {
            "scanned_files": scanned_files,
            "candidate_files": len(selected),
            "candidate_files_total": len(candidates),
            "skipped_oversized_files": skipped_oversized,
            "skipped_unsafe_files": skipped_unsafe,
            "read_failures": read_failures,
            "collect_ms": round(collect_seconds * 1000, 2),
            "walk_ms": round(walk_seconds * 1000, 2),
            "stat_ms": round(stat_seconds * 1000, 2),
            "read_ms": round(read_seconds * 1000, 2),
            "score_ms": round(score_seconds * 1000, 2),
        }

    def _ignored_dirs(self, repo_path: str) -> set[str]:
        ignored = set(SOURCE_SEARCH_IGNORE_DIRS)
        for value in get_ignore_dirs(repo_path):
            normalized = value.strip().strip("/\\")
            if normalized and "*" not in normalized:
                ignored.add(os.path.basename(normalized))
        return ignored

    @staticmethod
    def _rel_path(repo_path: str, path: str) -> str:
        return os.path.relpath(path, repo_path).replace("\\", "/")

    @classmethod
    def _is_safe_source_file(cls, repo_path: str, path: str) -> bool:
        if os.path.islink(path):
            return False
        return cls._path_is_under(repo_path, path)

    @classmethod
    def _is_safe_source_dir(cls, repo_path: str, path: str) -> bool:
        if os.path.islink(path):
            return False
        return cls._path_is_under(repo_path, path)

    @staticmethod
    def _path_is_under(parent: str, path: str) -> bool:
        parent_real = os.path.normcase(os.path.realpath(parent))
        path_real = os.path.normcase(os.path.realpath(path))
        try:
            return os.path.commonpath([parent_real, path_real]) == parent_real
        except ValueError:
            return False

    @staticmethod
    def _read_text(path: str) -> Optional[str]:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                text = handle.read()
        except (OSError, UnicodeDecodeError):
            return None
        if "\x00" in text:
            return None
        return text

    @staticmethod
    def _score_file(
        rel_path: str, text: str, query_terms: Sequence[str]
    ) -> Tuple[float, List[str]]:
        rel_lower = rel_path.lower()
        text_lower = text.lower()
        score = 0.0
        matched_terms: List[str] = []

        for term in query_terms:
            if not term:
                continue
            term_lower = term.lower()
            matched = False
            if term_lower in rel_lower:
                score += 8.0
                matched = True
            count = text_lower.count(term_lower)
            if count:
                score += min(8.0, count * 1.5)
                matched = True
            if matched:
                matched_terms.append(term_lower)

        return score, matched_terms

    def _build_snippets(
        self,
        candidates: Sequence[CandidateFile],
        repo_path: str,
        query_terms: Sequence[str],
    ) -> Tuple[List[SourceSnippet], Dict[str, Any]]:
        snippet_started = time.perf_counter()
        snippets: List[SourceSnippet] = []
        seen_ranges = set()
        parsed_files = 0
        fallback_snippets = 0
        parse_seconds = 0.0
        symbol_seconds = 0.0
        lexical_seconds = 0.0

        for candidate in candidates:
            if len(snippets) >= self.limits.max_snippets:
                break
            snippet = None
            ext = os.path.splitext(candidate.path)[1].lower()
            if ext in TREE_SITTER_EXTENSIONS:
                parse_started = time.perf_counter()
                analysis = self._analyze(candidate.path)
                parse_seconds += time.perf_counter() - parse_started
                if analysis:
                    parsed_files += 1
                    symbol_started = time.perf_counter()
                    symbol = self._best_symbol(analysis, query_terms)
                    if symbol:
                        snippet = self._snippet_for_range(candidate, symbol)
                    symbol_seconds += time.perf_counter() - symbol_started

            if snippet is None:
                lexical_started = time.perf_counter()
                snippet = self._lexical_snippet(candidate, query_terms)
                lexical_seconds += time.perf_counter() - lexical_started
                if snippet:
                    fallback_snippets += 1

            if snippet is None:
                continue
            key = (snippet.path, snippet.start_line, snippet.end_line)
            if key in seen_ranges:
                continue
            seen_ranges.add(key)
            snippets.append(snippet)

        return snippets, {
            "parsed_files": parsed_files,
            "fallback_snippets": fallback_snippets,
            "snippets": len(snippets),
            "snippet_ms": self._elapsed_ms(snippet_started),
            "parse_ms": round(parse_seconds * 1000, 2),
            "symbol_ms": round(symbol_seconds * 1000, 2),
            "lexical_ms": round(lexical_seconds * 1000, 2),
        }

    def _analyze(self, path: str) -> Optional[Dict[str, Any]]:
        abs_path = os.path.abspath(path)
        if abs_path not in self._analysis_cache:
            self._analysis_cache[abs_path] = analyze_file_with_tree_sitter(abs_path)
        return self._analysis_cache[abs_path]

    def _best_symbol(
        self, analysis: Dict[str, Any], query_terms: Sequence[str]
    ) -> Optional[SymbolRange]:
        symbols = self._flatten_symbols(analysis)
        if not symbols:
            return None
        query_set = {term.lower() for term in query_terms}

        best_symbol = None
        best_score = 0.0
        for symbol in symbols:
            name_lower = symbol.name.lower()
            symbol_parts = {
                part.lower() for part in self._split_identifier(symbol.name)
            }
            score = 0.0
            for term in query_set:
                if not term:
                    continue
                if term == name_lower:
                    score += 12.0
                elif term in name_lower:
                    score += 6.0
                elif term in symbol_parts:
                    score += 3.0
            if score > best_score:
                best_score = score
                best_symbol = symbol

        return best_symbol if best_score > 0 else None

    def _flatten_symbols(self, analysis: Dict[str, Any]) -> List[SymbolRange]:
        symbols: List[SymbolRange] = []
        for kind, key in (
            ("class", "classes"),
            ("struct", "structs"),
            ("interface", "interfaces"),
            ("function", "functions"),
        ):
            for item in analysis.get(key, []) or []:
                symbols.extend(self._symbol_ranges_from_item(item, kind))
        return symbols

    def _symbol_ranges_from_item(
        self, item: Dict[str, Any], kind: str, parent: str = ""
    ) -> List[SymbolRange]:
        name = str(item.get("name") or "").strip()
        qualified = f"{parent}.{name}" if parent and name else name
        result: List[SymbolRange] = []
        start_line = self._as_line(item.get("start_line"))
        end_line = self._as_line(item.get("end_line"))
        if qualified and start_line and end_line:
            result.append(SymbolRange(qualified, kind, start_line, end_line))
        for method in item.get("methods", []) or []:
            result.extend(self._symbol_ranges_from_item(method, "method", qualified))
        return result

    @staticmethod
    def _as_line(value: Any) -> int:
        try:
            return max(1, int(value))
        except (TypeError, ValueError):
            return 0

    def _snippet_for_range(
        self, candidate: CandidateFile, symbol: SymbolRange
    ) -> SourceSnippet:
        lines = candidate.text.splitlines()
        start = max(1, symbol.start_line - self.limits.snippet_context_lines)
        end = min(len(lines), symbol.end_line + self.limits.snippet_context_lines)
        text = self._numbered_lines(lines, start, end)
        return SourceSnippet(
            path=candidate.rel_path,
            start_line=start,
            end_line=end,
            text=text,
            kind=symbol.kind,
            symbol=symbol.name,
        )

    def _lexical_snippet(
        self, candidate: CandidateFile, query_terms: Sequence[str]
    ) -> Optional[SourceSnippet]:
        lines = candidate.text.splitlines()
        if not lines:
            return None

        best_index = -1
        best_score = 0
        for index, line in enumerate(lines):
            line_lower = line.lower()
            score = sum(
                1 for term in query_terms if term and term.lower() in line_lower
            )
            if score > best_score:
                best_score = score
                best_index = index
        if best_index < 0:
            return None

        start = max(1, best_index + 1 - self.limits.snippet_context_lines)
        end = min(len(lines), best_index + 1 + self.limits.snippet_context_lines)
        return SourceSnippet(
            path=candidate.rel_path,
            start_line=start,
            end_line=end,
            text=self._numbered_lines(lines, start, end),
        )

    @staticmethod
    def _numbered_lines(lines: Sequence[str], start_line: int, end_line: int) -> str:
        width = len(str(end_line))
        selected = []
        for line_no in range(start_line, end_line + 1):
            selected.append(f"{line_no:>{width}}: {lines[line_no - 1]}")
        return "\n".join(selected)

    def _format_context(self, snippets: Sequence[SourceSnippet]) -> str:
        header = (
            "Direct source-code evidence from the local cloned repository. "
            "Use these path and line references when answering code-specific questions. "
            "Do not treat these snippets as wiki citation labels."
        )
        blocks = [header]
        total = len(header)
        for snippet in snippets:
            block = snippet.context_block()
            if total + len(block) + 2 > self.limits.max_context_chars:
                break
            blocks.append(block)
            total += len(block) + 2
        return "\n\n".join(blocks)
