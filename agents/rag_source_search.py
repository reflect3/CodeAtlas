import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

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
    ".env",
    ".ini",
    ".properties",
    ".toml",
    ".yaml",
    ".yml",
}
TREE_SITTER_EXTENSIONS = set(LANGUAGES.keys())
# Path-only matches (a query term hits the file path but never its body) cannot
# produce a symbol or lexical snippet; fall back to this many leading lines so the
# file is still surfaced as evidence instead of being silently dropped.
HEAD_SNIPPET_LINES = 20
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
    "找一下",
    "查一下",
    "看一下",
    "搜一下",
    "搜索一下",
    "一下",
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
    "商家": ("business", "merchant"),
    "商户": ("business", "merchant"),
    "店铺": ("shop", "store"),
    "登录": ("login", "signin", "sign_in"),
    "登陆": ("login", "signin", "sign_in"),
    "注册": ("register", "signup", "sign_up"),
    "退出": ("logout", "signout", "sign_out"),
    "鉴权": ("auth", "authentication"),
    "认证": ("auth", "authentication"),
    "授权": ("authorization",),
    "权限": ("permission", "permissions", "auth"),
    "访问控制": ("access", "access_control", "permission", "auth"),
    "越权": ("permission", "permissions", "authorization", "access"),
    "防止越权": ("permission", "permissions", "authorization", "access"),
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
    "过期": ("expire", "expires", "expiration", "expiry", "expire_time", "expiretime"),
    "过期时间": (
        "expire",
        "expires",
        "expiration",
        "expiry",
        "expire_time",
        "expiretime",
    ),
    "有效期": ("expire", "expires", "expiration", "expiry", "ttl"),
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
    "回调": ("callback", "notify"),
    "优惠券": ("coupon",),
    "房源": ("house", "homestay"),
    "民宿": ("homestay", "house"),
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
    "数据隔离": ("data_scope", "datascope", "scope", "tenant"),
    "隔离": ("isolation", "scope", "tenant"),
}
CHINESE_ISOLATION_CONTEXT_TERMS = (
    "商家",
    "商户",
    "店铺",
    "用户",
    "数据",
    "权限",
    "角色",
    "租户",
)
SOURCE_TERM_EXPANSIONS: Dict[str, Tuple[str, ...]] = {
    "jwt": ("token",),
}
CONFIG_VALUE_TERMS = {
    "expire",
    "expires",
    "expiration",
    "expiry",
    "expire_time",
    "expiretime",
    "ttl",
}
CONFIG_VALUE_INTENT_TERMS = (
    "过期",
    "过期时间",
    "有效期",
    "配置",
    "参数",
    "expire",
    "expires",
    "expiration",
    "expiry",
    "timeout",
    "ttl",
)
CONFIG_SOURCE_EXTENSIONS = {".env", ".ini", ".properties", ".toml", ".yaml", ".yml"}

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
    "哪个文件",
    "实现",
    "定义",
    "源码",
    "代码",
    "调用链",
    "入口",
)
CHINESE_LOCATION_TERMS = (
    "哪里",
    "哪儿",
    "在哪",
    "在哪里",
    "在哪儿",
)
CHINESE_CODE_SIGNAL_TERMS = (
    "哪个文件",
    "实现",
    "定义",
    "源码",
    "源代码",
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
SOURCE_LOCATION_ENGLISH_TERMS = (
    "call chain",
    "code",
    "entry point",
    "find",
    "implemented",
    "implementation",
    "show",
    "source",
    "where",
    "which file",
)
SOURCE_LOCATION_CHINESE_TERMS = (
    "哪里",
    "哪儿",
    "在哪",
    "在哪里",
    "在哪儿",
    "实现",
    "源码",
    "源代码",
    "代码",
    "核心逻辑",
    "调用链",
    "入口",
    "找一下",
    "看一下",
    "查一下",
    "搜一下",
)
SOURCE_DETAIL_CHINESE_TERMS = (
    "怎么实现",
    "如何实现",
    "怎么做",
    "如何做",
    "逻辑",
    "核心逻辑",
    "流程",
    "处理",
    "做了什么",
    "做哪些处理",
    "有哪些处理",
    "调用链",
    "调用关系",
    "谁调用",
    "被谁调用",
    "校验",
    "验证",
    "越权",
    "防止越权",
    "鉴权",
    "认证",
    "授权",
    "权限",
    "访问控制",
    "拦截",
    "过滤",
    "隔离",
    "数据隔离",
    "能不能看到",
    "能否访问",
    "查看别人的",
    "字段",
    "表",
    "数据库",
    "查询",
    "保存",
    "更新",
    "删除",
    "新增",
    "插入",
    "条件",
    "回调",
    "导出",
    "导入",
    "上传",
    "下载",
    "报错",
    "异常",
    "bug",
    "问题",
    "为什么失败",
    "为什么不生效",
    "排查",
    "定位",
)
SOURCE_DETAIL_ENGLISH_TERMS = (
    "implemented",
    "implementation",
    "how is",
    "how does",
    "how do",
    "logic",
    "flow",
    "workflow",
    "process",
    "handle",
    "handling",
    "what happens",
    "validate",
    "validation",
    "auth",
    "authentication",
    "authorization",
    "permission",
    "access control",
    "interceptor",
    "filter",
    "query",
    "save",
    "update",
    "delete",
    "insert",
    "condition",
    "debug",
    "error",
    "exception",
    "why does it fail",
)
ACCESS_CONTROL_CHINESE_TERMS = (
    "越权",
    "防止越权",
    "权限",
    "鉴权",
    "授权",
    "认证",
    "数据隔离",
    "隔离",
    "访问控制",
    "能不能看到",
    "能否访问",
    "查看别人的",
)
BUSINESS_CODE_ENGLISH_TERMS = (
    "auth",
    "authentication",
    "authorization",
    "jwt",
    "login",
    "logout",
    "order",
    "pay",
    "payment",
    "permission",
    "register",
    "token",
)
DOC_ONLY_CHINESE_TERMS = (
    "介绍",
    "概述",
    "总结",
    "优点",
    "缺点",
    "亮点",
    "价值",
    "适合什么",
    "技术栈",
    "项目背景",
    "文档",
    "说明",
)
DOC_ONLY_ENGLISH_TERMS = (
    "overview",
    "summary",
    "advantages",
    "disadvantages",
    "pros",
    "cons",
    "highlights",
    "readme",
)

PATH_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:[A-Za-z0-9_.-]+[/\\][A-Za-z0-9_./\\-]+|[A-Za-z0-9_.-]+\.(?:py|js|jsx|ts|tsx|vue|go|cpp|c|h|hpp|java|rs|env|ini|properties|toml|yaml|yml))(?![A-Za-z0-9_])"
)
BACKTICK_RE = re.compile(r"`([^`]+)`")
CALL_SYMBOL_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*\s*\(")
DOTTED_SYMBOL_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+(?![A-Za-z0-9_])"
)
IDENTIFIER_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]{2,}(?![A-Za-z0-9_])"
)
CAMEL_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Z][A-Za-z0-9]*[a-z][A-Za-z0-9]*(?![A-Za-z0-9_])"
)
CHINESE_SPAN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
CONFIG_KEY_RE = re.compile(r"(?m)^\s*([A-Za-z_][A-Za-z0-9_.-]{1,})\s*(?::|=)")
SNIPPET_NUMBERED_LINE_RE = re.compile(r"^(?P<prefix>\s*\d+\s*:\s*)(?P<body>.*)$")
CONFIG_ASSIGNMENT_RE = re.compile(
    r"^(?P<indent>\s*)(?P<export>export\s+)?(?P<quote>['\"]?)"
    r"(?P<key>[A-Za-z_][A-Za-z0-9_.-]*)(?P=quote)"
    r"\s*(?P<sep>[:=]\s*)(?P<value>.*)$",
    re.IGNORECASE,
)
CREDENTIAL_URL_RE = re.compile(r"(https?://)([^/@\s:]+):([^/@\s]+)@", re.IGNORECASE)
TERM_STRIP_CHARS = "_-. \t\r\n`'\"“”‘’。、，！？：；（）()[]{}<>《》"
MAX_QUERY_TERMS = 40
MAX_TERM_CHARS = 80
MAX_CANDIDATE_TERMS = 5000
MAX_CANDIDATE_PATHS = 3
MAX_PROMPT_CANDIDATE_TERMS = 80
REDACTED_SOURCE_VALUE = "[REDACTED]"
SENSITIVE_CONFIG_KEYWORDS = {
    "apikey",
    "api_key",
    "auth_token",
    "authorization",
    "cookie",
    "credentials",
    "client_secret",
    "password",
    "passwd",
    "private_key",
    "refresh_token",
    "secret",
    "session_secret",
    "signing_key",
    "token",
}


def _is_sensitive_config_key(key: str) -> bool:
    key_lower = key.strip().lower()
    if not key_lower:
        return False
    compact = re.sub(r"[^a-z0-9]+", "_", key_lower).strip("_")
    collapsed = compact.replace("_", "")
    parts = {part for part in compact.split("_") if part}
    for keyword in SENSITIVE_CONFIG_KEYWORDS:
        keyword_compact = keyword.replace("_", "")
        if keyword in parts or compact == keyword or collapsed == keyword_compact:
            return True
        if compact.endswith(f"_{keyword}") or compact.startswith(f"{keyword}_"):
            return True
        if keyword_compact and collapsed.endswith(keyword_compact):
            return True
    return False


def _is_config_source_path(path: str = "") -> bool:
    lowered = os.path.basename(path or "").lower()
    if lowered == ".env":
        return True
    return os.path.splitext(lowered)[1] in CONFIG_SOURCE_EXTENSIONS


def _looks_like_literal_secret_value(value: str) -> bool:
    value = value.strip()
    if not value:
        return False
    if value[0] in {"'", '"'}:
        return True
    if re.fullmatch(r"[A-Za-z0-9_./+=:@-]{8,}", value):
        return True
    return bool(CREDENTIAL_URL_RE.search(value))


def _redact_source_snippet_body(body: str, path: str = "") -> str:
    body = CREDENTIAL_URL_RE.sub(r"\1***:***@", body)
    match = CONFIG_ASSIGNMENT_RE.match(body)
    if not match or not _is_sensitive_config_key(match.group("key")):
        return body
    value = match.group("value").strip()
    if not value:
        return body
    if not _is_config_source_path(path) and not _looks_like_literal_secret_value(value):
        return body
    return (
        f"{match.group('indent')}{match.group('export') or ''}"
        f"{match.group('quote')}{match.group('key')}{match.group('quote')}"
        f"{match.group('sep')}{REDACTED_SOURCE_VALUE}"
    )


def redact_source_snippet_text(text: str, path: str = "") -> str:
    lines = []
    for line in str(text or "").splitlines():
        numbered = SNIPPET_NUMBERED_LINE_RE.match(line)
        if numbered:
            lines.append(
                f"{numbered.group('prefix')}"
                f"{_redact_source_snippet_body(numbered.group('body'), path)}"
            )
        else:
            lines.append(_redact_source_snippet_body(line, path))
    return "\n".join(lines)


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
    structured_terms: Tuple[str, ...] = ()
    opaque_chinese_terms: Tuple[str, ...] = ()
    search_terms: Tuple[str, ...] = ()
    term_strength: str = "empty"
    term_quality: str = "empty"


@dataclass(frozen=True)
class SourceSearchQueryGroup:
    name: str
    terms: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceCandidateTerm:
    term: str
    normalized: str
    score: float = 0.0
    frequency: int = 0
    sources: Tuple[str, ...] = ()
    paths: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceCandidateTerms:
    status: str = "not_built"
    repo_path: str = ""
    snapshot_key: str = ""
    terms: Tuple[SourceCandidateTerm, ...] = ()
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return self.status == "ok" and bool(self.terms)

    @property
    def normalized_terms(self) -> set[str]:
        return {term.normalized for term in self.terms}

    @classmethod
    def empty(
        cls,
        status: str,
        *,
        repo_path: str = "",
        snapshot_key: str = "",
        diagnostics: Optional[Dict[str, Any]] = None,
    ) -> "SourceCandidateTerms":
        return cls(
            status=status,
            repo_path=repo_path,
            snapshot_key=snapshot_key,
            terms=(),
            diagnostics=diagnostics or {},
        )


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
        text = redact_source_snippet_text(self.text, self.path).rstrip()
        return f"File: {header}\n```text\n{text}\n```"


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


def _has_document_only_wording(text: str, lowered: str) -> bool:
    return any(term in text for term in DOC_ONLY_CHINESE_TERMS) or any(
        term in lowered for term in DOC_ONLY_ENGLISH_TERMS
    )


def _has_chinese_source_detail_wording(text: str) -> bool:
    return any(term in text for term in SOURCE_DETAIL_CHINESE_TERMS)


def _has_english_source_detail_wording(lowered: str) -> bool:
    return any(term in lowered for term in SOURCE_DETAIL_ENGLISH_TERMS)


def _has_access_control_wording(text: str) -> bool:
    return any(term in text for term in ACCESS_CONTROL_CHINESE_TERMS)


def _has_business_code_concept(text: str, lowered: str) -> bool:
    return any(term in text for term in CHINESE_BUSINESS_TERM_EXPANSIONS) or any(
        term in lowered for term in BUSINESS_CODE_ENGLISH_TERMS
    )


def should_search_source(question: str, rewritten_question: str = "") -> bool:
    text = " ".join(part for part in [question, rewritten_question] if part).strip()
    if not text:
        return False

    lowered = text.lower()
    if PATH_RE.search(text):
        return True
    if (
        BACKTICK_RE.search(text)
        or CALL_SYMBOL_RE.search(text)
        or DOTTED_SYMBOL_RE.search(text)
    ):
        return True
    if any(phrase in lowered for phrase in CODE_INTENT_PHRASES):
        return True
    has_chinese_location = any(term in text for term in CHINESE_LOCATION_TERMS)
    has_chinese_code_signal = any(term in text for term in CHINESE_CODE_SIGNAL_TERMS)
    has_code_type = any(keyword in lowered for keyword in CODE_TYPE_KEYWORDS)
    has_identifier = bool(CAMEL_RE.search(text) or IDENTIFIER_RE.search(text))
    has_source_detail = has_source_detail_wording(text)
    has_business_concept = _has_business_code_concept(text, lowered)
    has_access_control = _has_access_control_wording(text)
    has_config_value_signal = any(
        term in lowered if re.search(r"[A-Za-z]", term) else term in text
        for term in CONFIG_VALUE_INTENT_TERMS
    )
    has_explicit_code_identifier = any(
        self_match.group(0)
        for self_match in IDENTIFIER_RE.finditer(text)
        if SourceCodeSearcher._is_explicit_code_term(self_match.group(0))
    )
    if has_config_value_signal and has_explicit_code_identifier:
        return True
    if has_chinese_location and (has_chinese_code_signal or has_code_type):
        return True
    if has_source_detail and (
        has_access_control
        or has_business_concept
        or has_chinese_code_signal
        or has_code_type
        or has_identifier
    ):
        return True
    if any(keyword in lowered for keyword in CODE_TYPE_KEYWORDS) and (
        CAMEL_RE.search(text) or IDENTIFIER_RE.search(text) or "_" in text
    ):
        return True
    if has_chinese_location and has_identifier:
        return True
    return False


def has_source_location_wording(question: str) -> bool:
    """Return whether a question asks for code/source location details."""
    text = (question or "").strip()
    if not text:
        return False
    lowered = text.lower()
    if any(term in lowered for term in SOURCE_LOCATION_ENGLISH_TERMS):
        return True
    if any(term in text for term in CHINESE_CODE_SIGNAL_TERMS):
        return True
    if "核心逻辑" in text:
        return True
    has_location = any(term in text for term in CHINESE_LOCATION_TERMS)
    has_code_type = any(keyword in lowered for keyword in CODE_TYPE_KEYWORDS)
    return has_location and has_code_type


def has_source_detail_wording(question: str) -> bool:
    """Return whether a question asks for source-backed implementation details."""
    text = (question or "").strip()
    if not text:
        return False

    lowered = text.lower()
    has_chinese_detail = _has_chinese_source_detail_wording(text)
    has_english_detail = _has_english_source_detail_wording(lowered)
    has_location_detail = has_source_location_wording(text)
    if not (has_chinese_detail or has_english_detail or has_location_detail):
        return False

    if _has_document_only_wording(text, lowered) and not (
        has_chinese_detail
        or has_english_detail
        or any(term in text for term in CHINESE_CODE_SIGNAL_TERMS)
    ):
        return False

    return True


class SourceCodeSearcher:
    def __init__(self, limits: Optional[SourceSearchLimits] = None):
        self.limits = limits or SourceSearchLimits.from_config()
        self._analysis_cache: Dict[str, Optional[Dict[str, Any]]] = {}

    def build_candidate_terms(
        self, source_repo_path: Optional[str]
    ) -> SourceCandidateTerms:
        """Build backend-only repository vocabulary from a local source clone."""
        started = time.perf_counter()
        if not self.limits.enabled:
            return SourceCandidateTerms.empty(
                "disabled", diagnostics={"enabled": False}
            )
        if not source_repo_path or not os.path.isdir(source_repo_path):
            return SourceCandidateTerms.empty(
                "unavailable", repo_path=str(source_repo_path or "")
            )

        repo_path = os.path.abspath(source_repo_path)
        snapshot_key = self.candidate_snapshot_key(repo_path)
        ignored_dirs = self._ignored_dirs(repo_path)
        ignored_extensions = set(get_ignore_extensions())
        accumulator: Dict[str, Dict[str, Any]] = {}
        scanned_files = 0
        skipped_oversized = 0
        skipped_unsafe = 0
        read_failures = 0
        parsed_files = 0

        for root, dirs, filenames in os.walk(repo_path):
            dirs[:] = [
                dirname
                for dirname in sorted(dirs)
                if dirname not in ignored_dirs
                and not dirname.startswith(".#")
                and self._is_safe_source_dir(repo_path, os.path.join(root, dirname))
            ]
            for filename in sorted(filenames):
                ext = self._source_file_extension(filename)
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
                try:
                    file_size = os.path.getsize(path)
                except OSError:
                    read_failures += 1
                    continue
                if file_size > self.limits.max_file_bytes:
                    skipped_oversized += 1
                    continue

                text = self._read_text(path)
                if text is None:
                    read_failures += 1
                    continue

                self._add_path_candidate_terms(accumulator, rel_path)
                self._add_text_candidate_terms(accumulator, text, rel_path)
                if ext in TREE_SITTER_EXTENSIONS:
                    analysis = self._analyze(path)
                    if analysis:
                        parsed_files += 1
                        self._add_symbol_candidate_terms(
                            accumulator, analysis, rel_path
                        )
            if scanned_files >= self.limits.max_scanned_files:
                break

        terms = self._candidate_terms_from_accumulator(accumulator)
        diagnostics = {
            "enabled": True,
            "status": "ok" if terms else "empty",
            "repo_path": repo_path,
            "snapshot_key": snapshot_key,
            "scanned_files": scanned_files,
            "skipped_oversized_files": skipped_oversized,
            "skipped_unsafe_files": skipped_unsafe,
            "read_failures": read_failures,
            "parsed_files": parsed_files,
            "candidate_terms": len(terms),
            "build_ms": self._elapsed_ms(started),
        }
        result = SourceCandidateTerms(
            status="ok" if terms else "empty",
            repo_path=repo_path,
            snapshot_key=snapshot_key,
            terms=tuple(terms),
            diagnostics=diagnostics,
        )
        logger.info(
            "rag_source_candidates status=%s repo_path=%s snapshot=%s "
            "scanned_files=%s skipped_unsafe=%s skipped_oversized=%s "
            "read_failures=%s parsed_files=%s candidate_terms=%s build_ms=%s",
            result.status,
            repo_path,
            snapshot_key,
            scanned_files,
            skipped_unsafe,
            skipped_oversized,
            read_failures,
            parsed_files,
            len(terms),
            diagnostics["build_ms"],
        )
        return result

    def candidate_snapshot_key(self, repo_path: str) -> str:
        repo_path = os.path.abspath(repo_path)
        head = self._git_head_snapshot(repo_path)
        try:
            root_mtime = os.path.getmtime(repo_path)
        except OSError:
            root_mtime = 0.0
        return f"{head}:{root_mtime:.6f}"

    def select_candidate_terms(
        self,
        candidates: SourceCandidateTerms,
        query: str,
        history: str = "",
        *,
        limit: int = MAX_PROMPT_CANDIDATE_TERMS,
    ) -> List[str]:
        if not candidates.available:
            return []
        query_info = self._query_terms(query, history)
        query_terms = set(query_info.search_terms).union(query_info.effective_terms)
        query_text = f"{query} {history}".lower()

        def relevance(term: SourceCandidateTerm) -> Tuple[float, str]:
            score = term.score
            if term.normalized in query_terms or term.normalized in query_text:
                score += 100.0
            elif any(
                query_term
                and len(query_term) >= 3
                and (query_term in term.normalized or term.normalized in query_term)
                for query_term in query_terms
            ):
                score += 40.0
            if "symbol" in term.sources:
                score += 20.0
            if "path" in term.sources or "filename" in term.sources:
                score += 10.0
            return score, term.normalized

        ranked = sorted(
            candidates.terms, key=lambda item: (-relevance(item)[0], item.term)
        )
        return [term.term for term in ranked[: max(0, limit)]]

    @staticmethod
    def _git_head_snapshot(repo_path: str) -> str:
        git_dir = os.path.join(repo_path, ".git")
        head_path = os.path.join(git_dir, "HEAD")
        try:
            with open(head_path, "r", encoding="utf-8") as handle:
                head = handle.read().strip()
            if head.startswith("ref:"):
                ref = head.split(":", 1)[1].strip().replace("/", os.sep)
                ref_path = os.path.join(git_dir, ref)
                try:
                    with open(ref_path, "r", encoding="utf-8") as ref_handle:
                        return ref_handle.read().strip() or head
                except OSError:
                    return head
            return head or "nogit"
        except OSError:
            return "nogit"

    def _add_path_candidate_terms(
        self, accumulator: Dict[str, Dict[str, Any]], rel_path: str
    ) -> None:
        rel_path = rel_path.replace("\\", "/")
        filename = os.path.basename(rel_path)
        stem = os.path.splitext(filename)[0]
        self._add_candidate_term(accumulator, rel_path, "path", rel_path, 12.0)
        self._add_candidate_term(accumulator, filename, "filename", rel_path, 10.0)
        self._add_candidate_variants(accumulator, stem, "filename", rel_path, 8.0)
        for part in re.split(r"[/\\._\-\s]+", rel_path):
            self._add_candidate_term(accumulator, part, "path", rel_path, 3.0)

    def _add_text_candidate_terms(
        self, accumulator: Dict[str, Dict[str, Any]], text: str, rel_path: str
    ) -> None:
        for match in CONFIG_KEY_RE.findall(text):
            self._add_candidate_variants(accumulator, match, "config", rel_path, 8.0)
        candidate_text = redact_source_snippet_text(text, rel_path)
        for match in PATH_RE.findall(candidate_text):
            self._add_candidate_variants(accumulator, match, "path", rel_path, 6.0)
        for match in CALL_SYMBOL_RE.findall(candidate_text):
            self._add_candidate_variants(
                accumulator, match.rstrip("(").strip(), "identifier", rel_path, 5.0
            )
        for regex in (DOTTED_SYMBOL_RE, CAMEL_RE, IDENTIFIER_RE):
            for match in regex.findall(candidate_text):
                self._add_candidate_variants(
                    accumulator, match, "identifier", rel_path, 4.0
                )

    def _add_symbol_candidate_terms(
        self,
        accumulator: Dict[str, Dict[str, Any]],
        analysis: Dict[str, Any],
        rel_path: str,
    ) -> None:
        for symbol in self._flatten_symbols(analysis):
            self._add_candidate_variants(
                accumulator, symbol.name, "symbol", rel_path, 20.0
            )

    def _add_candidate_variants(
        self,
        accumulator: Dict[str, Dict[str, Any]],
        term: str,
        source: str,
        rel_path: str,
        weight: float,
    ) -> None:
        self._add_candidate_term(accumulator, term, source, rel_path, weight)
        for part in self._split_identifier(term):
            self._add_candidate_term(accumulator, part, source, rel_path, weight / 2)

    def _add_candidate_term(
        self,
        accumulator: Dict[str, Dict[str, Any]],
        term: str,
        source: str,
        rel_path: str,
        weight: float,
    ) -> None:
        display = self._candidate_display_term(term)
        normalized = self._normalize_term(display)
        if not self._usable_candidate_term(display):
            return
        entry = accumulator.setdefault(
            normalized,
            {
                "term": display,
                "display_weight": weight,
                "score": 0.0,
                "frequency": 0,
                "sources": set(),
                "paths": [],
            },
        )
        if weight > float(entry.get("display_weight", 0.0)):
            entry["term"] = display
            entry["display_weight"] = weight
        entry["score"] = float(entry.get("score", 0.0)) + weight
        entry["frequency"] = int(entry.get("frequency", 0)) + 1
        entry["sources"].add(source)
        paths = entry["paths"]
        if rel_path not in paths and len(paths) < MAX_CANDIDATE_PATHS:
            paths.append(rel_path)

    @classmethod
    def _usable_candidate_term(cls, term: str) -> bool:
        normalized = cls._normalize_term(term)
        if len(normalized) < 2 or len(normalized) > MAX_TERM_CHARS:
            return False
        if cls._is_rejected_query_term(normalized) or cls._is_weak_query_term(
            normalized
        ):
            return False
        return cls._usable_term(normalized)

    @staticmethod
    def _candidate_display_term(term: str) -> str:
        return str(term or "").strip().rstrip("(").strip(TERM_STRIP_CHARS)

    @staticmethod
    def _candidate_terms_from_accumulator(
        accumulator: Dict[str, Dict[str, Any]],
    ) -> List[SourceCandidateTerm]:
        terms = [
            SourceCandidateTerm(
                term=str(entry["term"]),
                normalized=normalized,
                score=float(entry["score"]),
                frequency=int(entry["frequency"]),
                sources=tuple(sorted(entry["sources"])),
                paths=tuple(entry["paths"]),
            )
            for normalized, entry in accumulator.items()
        ]
        terms.sort(
            key=lambda item: (
                -item.score,
                -item.frequency,
                "symbol" not in item.sources,
                "path" not in item.sources and "filename" not in item.sources,
                item.term.lower(),
            )
        )
        return terms[:MAX_CANDIDATE_TERMS]

    def search(
        self,
        question: str,
        source_repo_path: Optional[str],
        *,
        rewritten_question: str = "",
        rewrite_terms: Optional[Sequence[str]] = None,
        rewrite_status: str = "not_attempted",
        repo_dir: str = "",
        limits: Optional[SourceSearchLimits] = None,
        source_search_requested: bool = False,
    ) -> SourceSearchResult:
        if limits is not None and limits != self.limits:
            scoped = SourceCodeSearcher(limits)
            scoped._analysis_cache = self._analysis_cache
            return scoped.search(
                question,
                source_repo_path,
                rewritten_question=rewritten_question,
                rewrite_terms=rewrite_terms,
                rewrite_status=rewrite_status,
                repo_dir=repo_dir,
                source_search_requested=source_search_requested,
            )

        total_started = time.perf_counter()
        intent_started = time.perf_counter()
        base_needed = should_search_source(question, rewritten_question)
        diagnostics = self._base_search_diagnostics(
            base_needed=base_needed,
            source_search_requested=source_search_requested,
            repo_dir=repo_dir,
            rewrite_status=rewrite_status,
            intent_started=intent_started,
        )
        query_term_info = self._query_terms(
            question, rewritten_question, rewrite_terms=rewrite_terms
        )
        query_terms = list(query_term_info.search_terms)
        self._add_query_term_diagnostics(diagnostics, query_term_info)
        diagnostics["rewrite_terms"] = self._sorted_terms(rewrite_terms or ())

        needed_by_terms = (
            bool(query_terms)
            and bool(rewrite_terms)
            and has_source_detail_wording(question)
        )

        def collect(repo_path: str) -> Tuple[List[SourceSnippet], Dict[str, Any]]:
            candidates, scan_stats = self._collect_candidates(repo_path, query_terms)
            snippets, snippet_stats = self._build_snippets(
                candidates, repo_path, query_terms
            )
            return snippets, {**scan_stats, **snippet_stats}

        return self._run_search(
            source_repo_path=source_repo_path,
            diagnostics=diagnostics,
            total_started=total_started,
            needed_by_terms=needed_by_terms,
            has_search_terms=bool(query_terms),
            has_effective_terms=bool(query_term_info.effective_terms),
            collect_snippets=collect,
        )

    def search_many(
        self,
        question: str,
        source_repo_path: Optional[str],
        query_groups: Sequence[SourceSearchQueryGroup],
        *,
        rewritten_question: str = "",
        rewrite_status: str = "not_attempted",
        repo_dir: str = "",
        limits: Optional[SourceSearchLimits] = None,
        source_search_requested: bool = False,
    ) -> SourceSearchResult:
        if limits is not None and limits != self.limits:
            scoped = SourceCodeSearcher(limits)
            scoped._analysis_cache = self._analysis_cache
            return scoped.search_many(
                question,
                source_repo_path,
                query_groups,
                rewritten_question=rewritten_question,
                rewrite_status=rewrite_status,
                repo_dir=repo_dir,
                source_search_requested=source_search_requested,
            )

        total_started = time.perf_counter()
        intent_started = time.perf_counter()
        base_needed = should_search_source(question, rewritten_question)
        diagnostics = self._base_search_diagnostics(
            base_needed=base_needed,
            source_search_requested=source_search_requested,
            repo_dir=repo_dir,
            rewrite_status=rewrite_status,
            intent_started=intent_started,
            include_groups=True,
        )

        groups = [
            group
            for group in query_groups or ()
            if isinstance(group, SourceSearchQueryGroup)
        ]
        group_specs: List[Tuple[int, str, SourceQueryTerms, List[str]]] = []
        all_term_infos: List[SourceQueryTerms] = []
        rewrite_terms: List[str] = []
        query_group_diagnostics: List[Dict[str, Any]] = []

        for index, group in enumerate(groups):
            terms = [term for term in group.terms if str(term or "").strip()]
            rewrite_terms.extend(terms)
            term_info = self._query_terms("", "", rewrite_terms=terms)
            all_term_infos.append(term_info)
            group_diag = self._query_group_diagnostics(group, term_info)
            if term_info.search_terms:
                group_diag["status"] = "used"
                group_specs.append(
                    (index, group.name, term_info, list(term_info.search_terms))
                )
            else:
                group_diag["status"] = "ignored"
            query_group_diagnostics.append(group_diag)

        self._add_combined_query_term_diagnostics(diagnostics, all_term_infos)
        diagnostics["rewrite_terms"] = self._sorted_terms(rewrite_terms)
        diagnostics["query_groups"] = query_group_diagnostics
        diagnostics["query_group_count"] = len(groups)
        diagnostics["query_groups_used"] = len(group_specs)

        needed_by_terms = bool(group_specs) and has_source_detail_wording(question)

        def collect(repo_path: str) -> Tuple[List[SourceSnippet], Dict[str, Any]]:
            grouped_candidates, scan_stats = self._collect_group_candidates(
                repo_path, group_specs
            )
            snippets, snippet_stats = self._build_group_snippets(
                grouped_candidates, repo_path, group_specs
            )
            return snippets, {**scan_stats, **snippet_stats}

        return self._run_search(
            source_repo_path=source_repo_path,
            diagnostics=diagnostics,
            total_started=total_started,
            needed_by_terms=needed_by_terms,
            has_search_terms=bool(group_specs),
            has_effective_terms=bool(diagnostics.get("effective_terms")),
            collect_snippets=collect,
        )

    def _base_search_diagnostics(
        self,
        *,
        base_needed: bool,
        source_search_requested: bool,
        repo_dir: str,
        rewrite_status: str,
        intent_started: float,
        include_groups: bool = False,
    ) -> Dict[str, Any]:
        diagnostics: Dict[str, Any] = {
            "needed": base_needed,
            "base_needed": base_needed,
            "source_search_requested": bool(source_search_requested),
            "enabled": self.limits.enabled,
            "repo_dir": repo_dir,
            "raw_terms": [],
            "rejected_terms": [],
            "expanded_terms": [],
            "effective_terms": [],
            "weak_terms": [],
            "strong_terms": [],
            "structured_terms": [],
            "opaque_chinese_terms": [],
            "search_terms": [],
            "term_strength": "empty",
            "term_quality": "empty",
            "rewrite_status": rewrite_status,
            "rewrite_terms": [],
            "query_terms": 0,
            "max_scanned_files": self.limits.max_scanned_files,
            "max_candidate_files": self.limits.max_candidate_files,
            "max_snippets": self.limits.max_snippets,
            "max_file_bytes": self.limits.max_file_bytes,
            "intent_ms": self._elapsed_ms(intent_started),
        }
        if include_groups:
            diagnostics.update(
                {
                    "query_groups": [],
                    "query_group_count": 0,
                    "query_groups_used": 0,
                }
            )
        return diagnostics

    def _run_search(
        self,
        *,
        source_repo_path: Optional[str],
        diagnostics: Dict[str, Any],
        total_started: float,
        needed_by_terms: bool,
        has_search_terms: bool,
        has_effective_terms: bool,
        collect_snippets: Callable[[str], Tuple[List[SourceSnippet], Dict[str, Any]]],
    ) -> SourceSearchResult:
        needed = bool(diagnostics.get("base_needed")) or needed_by_terms
        needed = bool(diagnostics.get("source_search_requested")) or needed
        diagnostics["needed"] = needed
        diagnostics["needed_by_terms"] = needed_by_terms

        if not needed:
            return self._finish_search_result(
                needed=False,
                status="skipped",
                log_status="skipped",
                diagnostics=diagnostics,
                total_started=total_started,
            )

        if not self.limits.enabled:
            return self._finish_search_result(
                needed=True,
                status="disabled",
                log_status="disabled",
                reason="disabled",
                result_reason="",
                diagnostics=diagnostics,
                total_started=total_started,
            )

        if not has_search_terms:
            reason = "weak_query_terms" if has_effective_terms else "no_query_terms"
            context = (
                "Direct source-code search was requested, but no specific searchable "
                "code, path, symbol, or business terms remained after filtering "
                "generic query words. Use the wiki context only."
            )
            return self._finish_search_result(
                needed=True,
                status="no_query_terms",
                log_status="no_query_terms",
                reason=reason,
                context=context,
                diagnostics=diagnostics,
                total_started=total_started,
            )

        if not source_repo_path or not os.path.isdir(source_repo_path):
            context = (
                "Direct source-code search was requested, but the local cloned "
                "repository is unavailable. Use the wiki context only and tell the "
                "user to regenerate documentation or pull the repository source, "
                "then retry for source-level file and line details."
            )
            return self._finish_search_result(
                needed=True,
                status="unavailable",
                log_status="unavailable",
                reason="local_clone_missing",
                context=context,
                diagnostics=diagnostics,
                total_started=total_started,
            )

        try:
            snippets, stats = collect_snippets(os.path.abspath(source_repo_path))
            diagnostics.update(stats)
        except Exception as exc:
            return self._finish_search_result(
                needed=True,
                status="error",
                log_status="error",
                reason=f"source_search_error:{type(exc).__name__}",
                diagnostics=diagnostics,
                total_started=total_started,
            )

        if not snippets:
            context = (
                "Direct source-code search ran for this code-specific question, "
                "but no matching local source snippets were found. Use the wiki "
                "context only and say that the local code search found no direct match."
            )
            return self._finish_search_result(
                needed=True,
                status="no_matches",
                log_status="no_matches",
                reason="no_source_matches",
                context=context,
                diagnostics=diagnostics,
                total_started=total_started,
            )

        format_started = time.perf_counter()
        context = self._format_context(snippets)
        diagnostics["format_ms"] = self._elapsed_ms(format_started)
        diagnostics["context_chars"] = len(context)
        return self._finish_search_result(
            needed=True,
            status="ok",
            log_status="ok",
            context=context,
            snippets=snippets,
            diagnostics=diagnostics,
            total_started=total_started,
        )

    def _finish_search_result(
        self,
        *,
        needed: bool,
        status: str,
        log_status: str,
        diagnostics: Dict[str, Any],
        total_started: float,
        reason: str = "",
        result_reason: Optional[str] = None,
        context: str = "",
        snippets: Optional[List[SourceSnippet]] = None,
    ) -> SourceSearchResult:
        if reason:
            diagnostics["downgrade_reason"] = reason
        self._record_total_ms(diagnostics, total_started)
        self._log_summary(log_status, reason, diagnostics)
        return SourceSearchResult(
            needed,
            status,
            context=context,
            snippets=snippets or [],
            reason=reason if result_reason is None else result_reason,
            diagnostics=diagnostics,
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
            "structured_terms=%s opaque_chinese_terms=%s search_terms=%s "
            "term_strength=%s term_quality=%s query_groups=%s "
            "used_query_groups=%s query_group_names=%s scanned=%s candidates=%s "
            "parsed=%s fallbacks=%s heads=%s snippets=%s limits=%s/%s/%s/%s "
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
            self._loggable_terms(diagnostics.get("structured_terms", [])),
            self._loggable_terms(diagnostics.get("opaque_chinese_terms", [])),
            self._loggable_terms(diagnostics.get("search_terms", [])),
            diagnostics.get("term_strength", "empty"),
            diagnostics.get("term_quality", "empty"),
            diagnostics.get("query_group_count", 0),
            diagnostics.get("query_groups_used", 0),
            self._loggable_terms(
                [
                    group.get("name", "")
                    for group in diagnostics.get("query_groups", [])
                    if isinstance(group, dict)
                ]
            ),
            diagnostics.get("scanned_files", 0),
            diagnostics.get("candidate_files", 0),
            diagnostics.get("parsed_files", 0),
            diagnostics.get("fallback_snippets", 0),
            diagnostics.get("head_snippets", 0),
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
        diagnostics["structured_terms"] = list(terms.structured_terms)
        diagnostics["opaque_chinese_terms"] = list(terms.opaque_chinese_terms)
        diagnostics["search_terms"] = list(terms.search_terms)
        diagnostics["term_strength"] = terms.term_strength
        diagnostics["term_quality"] = terms.term_quality
        diagnostics["query_terms"] = len(terms.search_terms)

    def _add_combined_query_term_diagnostics(
        self, diagnostics: Dict[str, Any], term_infos: Sequence[SourceQueryTerms]
    ) -> None:
        fields = (
            "raw_terms",
            "rejected_terms",
            "expanded_terms",
            "effective_terms",
            "weak_terms",
            "strong_terms",
            "structured_terms",
            "opaque_chinese_terms",
            "search_terms",
        )
        for field_name in fields:
            values = {
                term
                for term_info in term_infos
                for term in getattr(term_info, field_name, ())
            }
            diagnostics[field_name] = self._sorted_terms(values)

        diagnostics["term_strength"] = self._highest_term_strength(term_infos)
        diagnostics["term_quality"] = self._highest_term_quality(term_infos)
        diagnostics["query_terms"] = len(diagnostics["search_terms"])

    @staticmethod
    def _highest_term_strength(term_infos: Sequence[SourceQueryTerms]) -> str:
        rank = {"empty": 0, "weak": 1, "effective": 2, "strong": 3}
        best = "empty"
        for term_info in term_infos:
            value = term_info.term_strength
            if rank.get(value, 0) > rank.get(best, 0):
                best = value
        return best

    @staticmethod
    def _highest_term_quality(term_infos: Sequence[SourceQueryTerms]) -> str:
        rank = {
            "empty": 0,
            "weak": 1,
            "effective_opaque_chinese": 2,
            "effective_structured": 3,
            "strong": 4,
        }
        best = "empty"
        for term_info in term_infos:
            value = term_info.term_quality
            if rank.get(value, 0) > rank.get(best, 0):
                best = value
        return best

    def _query_group_diagnostics(
        self, group: SourceSearchQueryGroup, terms: SourceQueryTerms
    ) -> Dict[str, Any]:
        return {
            "name": self._truncate_term(group.name),
            "raw_terms": list(terms.raw_terms),
            "rejected_terms": list(terms.rejected_terms),
            "effective_terms": list(terms.effective_terms),
            "search_terms": list(terms.search_terms),
            "term_quality": terms.term_quality,
            "query_terms": len(terms.search_terms),
        }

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
        opaque_chinese = {
            self._normalize_term(term)
            for term in expanded
            if self._is_opaque_chinese_query_term(term)
        }
        opaque_chinese.discard("")
        structured = {
            term
            for term in effective
            if not self._is_weak_query_term(term)
            and self._is_structured_query_term(term)
        }
        structured.update(strong)
        if strong:
            term_strength = "strong"
            term_quality = "strong"
        elif structured:
            term_strength = "effective"
            term_quality = "effective_structured"
        elif opaque_chinese:
            term_strength = "weak"
            term_quality = "effective_opaque_chinese"
        elif effective:
            term_strength = "weak"
            term_quality = "weak"
        else:
            term_strength = "empty"
            term_quality = "empty"
        search_terms = set(strong).union(structured) - weak

        return SourceQueryTerms(
            raw_terms=tuple(self._sorted_terms(raw_terms)),
            rejected_terms=tuple(self._sorted_terms(rejected_terms)),
            expanded_terms=tuple(self._sorted_terms(expanded)),
            effective_terms=tuple(self._sorted_terms(effective)),
            weak_terms=tuple(self._sorted_terms(weak)),
            strong_terms=tuple(self._sorted_terms(strong)),
            structured_terms=tuple(self._sorted_terms(structured)),
            opaque_chinese_terms=tuple(self._sorted_terms(opaque_chinese)),
            search_terms=tuple(self._sorted_terms(search_terms)),
            term_strength=term_strength,
            term_quality=term_quality,
        )

    def _expand_term(self, term: str) -> Iterable[str]:
        normalized = self._normalize_term(term)
        if normalized:
            yield normalized
            yield from SOURCE_TERM_EXPANSIONS.get(normalized, ())
        for part in self._split_identifier(term):
            normalized_part = self._normalize_term(part)
            if normalized_part:
                yield normalized_part
                yield from SOURCE_TERM_EXPANSIONS.get(normalized_part, ())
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
                    if chinese_term == "隔离" and not self._should_expand_isolation(
                        span
                    ):
                        continue
                    yield chinese_term
                    yield from aliases

    @staticmethod
    def _should_expand_isolation(span: str) -> bool:
        return "数据隔离" in span or any(
            term in span for term in CHINESE_ISOLATION_CONTEXT_TERMS
        )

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
            return cleaned in CHINESE_BUSINESS_TERM_EXPANSIONS
        return bool(re.search(r"[a-zA-Z0-9]", cleaned))

    @classmethod
    def _is_structured_query_term(cls, term: str) -> bool:
        cleaned = cls._normalize_term(term)
        if not cleaned or cls._is_weak_query_term(cleaned):
            return False
        if CHINESE_SPAN_RE.search(cleaned):
            return False
        return bool(re.search(r"[a-zA-Z0-9]", cleaned))

    @classmethod
    def _is_opaque_chinese_query_term(cls, term: str) -> bool:
        cleaned = cls._normalize_term(term)
        if not cleaned or not CHINESE_SPAN_RE.search(cleaned):
            return False
        return cleaned not in CHINESE_BUSINESS_TERM_EXPANSIONS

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
        if re.fullmatch(r"[A-Z][A-Z0-9]{1,}", cleaned):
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
                ext = self._source_file_extension(filename)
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

    def _collect_group_candidates(
        self,
        repo_path: str,
        group_specs: Sequence[Tuple[int, str, SourceQueryTerms, Sequence[str]]],
    ) -> Tuple[Dict[int, List[CandidateFile]], Dict[str, Any]]:
        collect_started = time.perf_counter()
        ignored_dirs = self._ignored_dirs(repo_path)
        ignored_extensions = set(get_ignore_extensions())
        candidates_by_group: Dict[int, List[CandidateFile]] = {
            group_index: [] for group_index, _, _, _ in group_specs
        }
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
                ext = self._source_file_extension(filename)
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

                rel_lower = rel_path.lower()
                text_lower = text.lower()
                for group_index, _, _, query_terms in group_specs:
                    score_started = time.perf_counter()
                    score, matched_terms = self._score_file(
                        rel_path,
                        text,
                        query_terms,
                        rel_lower=rel_lower,
                        text_lower=text_lower,
                    )
                    score_seconds += time.perf_counter() - score_started
                    if score <= 0:
                        continue
                    candidates_by_group[group_index].append(
                        CandidateFile(path, rel_path, score, text, tuple(matched_terms))
                    )
            if scanned_files >= self.limits.max_scanned_files:
                break

        selected_by_group: Dict[int, List[CandidateFile]] = {}
        for group_index, candidates in candidates_by_group.items():
            candidates.sort(key=lambda item: (-item.score, item.rel_path))
            selected_by_group[group_index] = candidates[
                : self.limits.max_candidate_files
            ]

        collect_seconds = time.perf_counter() - collect_started
        walk_seconds = max(
            0.0, collect_seconds - stat_seconds - read_seconds - score_seconds
        )
        return selected_by_group, {
            "scanned_files": scanned_files,
            "candidate_files": sum(
                len(candidates) for candidates in selected_by_group.values()
            ),
            "candidate_files_total": sum(
                len(candidates) for candidates in candidates_by_group.values()
            ),
            "candidate_files_by_group": {
                str(group_index): len(candidates)
                for group_index, candidates in selected_by_group.items()
            },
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
    def _source_file_extension(filename: str) -> str:
        lowered = filename.lower()
        if lowered == ".env":
            return ".env"
        return os.path.splitext(filename)[1].lower()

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
        rel_path: str,
        text: str,
        query_terms: Sequence[str],
        *,
        rel_lower: Optional[str] = None,
        text_lower: Optional[str] = None,
    ) -> Tuple[float, List[str]]:
        rel_lower = rel_lower if rel_lower is not None else rel_path.lower()
        text_lower = text_lower if text_lower is not None else text.lower()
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
                if term_lower in CONFIG_VALUE_TERMS:
                    score += 6.0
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
        head_snippets = 0
        parse_seconds = 0.0
        symbol_seconds = 0.0
        lexical_seconds = 0.0
        head_candidates: List[CandidateFile] = []

        # Pass 1: real evidence wins slots first — tree-sitter symbol, then lexical.
        # A candidate that yields nothing here scored purely on a file-path hit, so
        # defer it to the second pass and let genuine body matches keep slot priority.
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
                head_candidates.append(candidate)
                continue
            key = (snippet.path, snippet.start_line, snippet.end_line)
            if key in seen_ranges:
                continue
            seen_ranges.add(key)
            snippets.append(snippet)

        # Pass 2: fill any leftover slots with file-head snippets for path-only
        # matches, so a relevant file is surfaced instead of dropped as no match.
        for candidate in head_candidates:
            if len(snippets) >= self.limits.max_snippets:
                break
            snippet = self._head_snippet(candidate)
            if snippet is None:
                continue
            key = (snippet.path, snippet.start_line, snippet.end_line)
            if key in seen_ranges:
                continue
            seen_ranges.add(key)
            snippets.append(snippet)
            head_snippets += 1

        return snippets, {
            "parsed_files": parsed_files,
            "fallback_snippets": fallback_snippets,
            "head_snippets": head_snippets,
            "snippets": len(snippets),
            "snippet_ms": self._elapsed_ms(snippet_started),
            "parse_ms": round(parse_seconds * 1000, 2),
            "symbol_ms": round(symbol_seconds * 1000, 2),
            "lexical_ms": round(lexical_seconds * 1000, 2),
        }

    def _build_group_snippets(
        self,
        candidates_by_group: Dict[int, List[CandidateFile]],
        repo_path: str,
        group_specs: Sequence[Tuple[int, str, SourceQueryTerms, Sequence[str]]],
    ) -> Tuple[List[SourceSnippet], Dict[str, Any]]:
        snippet_started = time.perf_counter()
        parsed_files = 0
        fallback_snippets = 0
        head_snippets = 0
        parse_ms = 0.0
        symbol_ms = 0.0
        lexical_ms = 0.0
        group_snippets: List[Tuple[int, str, List[SourceSnippet]]] = []
        group_results: List[Dict[str, Any]] = []

        for group_index, group_name, _, query_terms in group_specs:
            candidates = candidates_by_group.get(group_index, [])
            snippets, snippet_stats = self._build_snippets(
                candidates, repo_path, query_terms
            )
            parsed_files += int(snippet_stats.get("parsed_files", 0))
            fallback_snippets += int(snippet_stats.get("fallback_snippets", 0))
            head_snippets += int(snippet_stats.get("head_snippets", 0))
            parse_ms += float(snippet_stats.get("parse_ms", 0.0))
            symbol_ms += float(snippet_stats.get("symbol_ms", 0.0))
            lexical_ms += float(snippet_stats.get("lexical_ms", 0.0))
            group_snippets.append((group_index, group_name, snippets))
            group_results.append(
                {
                    "index": group_index,
                    "name": self._truncate_term(group_name),
                    "candidate_files": len(candidates),
                    "snippets": len(snippets),
                }
            )

        merged: List[SourceSnippet] = []
        seen_ranges = set()
        max_group_snippets = max(
            (len(snippets) for _, _, snippets in group_snippets), default=0
        )
        for snippet_index in range(max_group_snippets):
            for _, _, snippets in group_snippets:
                if len(merged) >= self.limits.max_snippets:
                    break
                if snippet_index >= len(snippets):
                    continue
                snippet = snippets[snippet_index]
                key = (snippet.path, snippet.start_line, snippet.end_line)
                if key in seen_ranges:
                    continue
                seen_ranges.add(key)
                merged.append(snippet)
            if len(merged) >= self.limits.max_snippets:
                break

        return merged, {
            "parsed_files": parsed_files,
            "fallback_snippets": fallback_snippets,
            "head_snippets": head_snippets,
            "snippets": len(merged),
            "query_group_results": group_results,
            "snippet_ms": self._elapsed_ms(snippet_started),
            "parse_ms": round(parse_ms, 2),
            "symbol_ms": round(symbol_ms, 2),
            "lexical_ms": round(lexical_ms, 2),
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

    def _head_snippet(self, candidate: CandidateFile) -> Optional[SourceSnippet]:
        """Fallback snippet for a path-only match: the file's leading lines.

        Used when neither a symbol nor a lexical match yields a snippet, which
        happens exactly when the candidate scored purely on a file-path hit and
        no query term appears in the body.
        """
        lines = candidate.text.splitlines()
        if not lines:
            return None
        end = min(len(lines), HEAD_SNIPPET_LINES)
        return SourceSnippet(
            path=candidate.rel_path,
            start_line=1,
            end_line=end,
            text=self._numbered_lines(lines, 1, end),
            kind="file_head",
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
