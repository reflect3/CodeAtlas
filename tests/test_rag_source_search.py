import logging
import os
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from agents.rag_agent import RAGAgent, RetrievalCandidate
from agents.rag_source_search import (
    CandidateFile,
    SourceCandidateTerm,
    SourceCandidateTerms,
    SourceCodeSearcher,
    SourceSearchQueryGroup,
    SourceSearchResult,
    SourceSearchLimits,
    should_search_source,
)


def test_source_search_trigger_is_code_specific():
    true_questions = [
        "Where is RAGService implemented?",
        "找一下这个项目的JWT相关的代码",
        "JWT的过期时间是多少",
        "app/services/rag_service.py",
        "登录的时候有做哪些处理吗",
        "登录做了哪些处理",
        "登录逻辑是什么",
        "权限在哪里校验",
        "防止越权是怎么做的",
        "怎么防止越权",
        "访问控制在哪里做",
        "用户能不能看到别人的订单",
        "能否访问别人的数据",
        "查看别人的房源会不会被拦",
        "订单导出流程",
        "支付回调在哪里",
        "代码结构怎么样",
    ]
    false_questions = [
        "What does this repository do?",
        "这个项目的亮点在哪里",
        "这个项目有什么优点",
        "README 讲了什么",
        "架构设计怎么样",
    ]

    for question in true_questions:
        assert should_search_source(question), question
    for question in false_questions:
        assert not should_search_source(question), question


def test_source_search_prefers_tree_sitter_symbol_snippet(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "app" / "services" / "rag_service.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "class RAGService:",
                "    def ask(self, question):",
                "        return question",
                "",
                "def unrelated():",
                "    return None",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search(
        "Where is RAGService implemented?",
        str(repo),
        repo_dir="github_owner_repo",
    )

    assert result.status == "ok"
    assert result.snippets[0].path == "app/services/rag_service.py"
    assert result.snippets[0].kind == "class"
    assert result.snippets[0].symbol == "RAGService"
    assert "class RAGService" in result.context


def test_source_search_uses_lexical_fallback_for_vue(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "web" / "src" / "Widget.vue"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "<script setup>",
                "function useWidget() {",
                "  return 'widget'",
                "}",
                "</script>",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search("Where is useWidget implemented?", str(repo))

    assert result.status == "ok"
    assert result.snippets[0].path == "web/src/Widget.vue"
    assert result.snippets[0].kind == "lexical"
    assert "function useWidget" in result.context


def test_source_search_uses_head_fallback_for_path_only_match(tmp_path):
    # The query term hits the file *path* (composable filename) but never the body;
    # without a head fallback this high-scoring candidate yields no snippet and the
    # search wrongly reports no_source_matches.
    repo = tmp_path / "repo"
    source = repo / "web" / "src" / "composables" / "useWidgetRegistry.ts"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "import { reactive } from 'vue'",
                "",
                "const store = reactive({})",
                "",
                "export function provide() {",
                "  return store",
                "}",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search("Where is useWidgetRegistry implemented?", str(repo))

    assert result.status == "ok"
    assert result.snippets[0].path == "web/src/composables/useWidgetRegistry.ts"
    assert result.snippets[0].kind == "file_head"
    assert result.snippets[0].start_line == 1
    assert "import { reactive }" in result.context
    assert result.diagnostics["head_snippets"] == 1
    assert result.diagnostics["fallback_snippets"] == 0


def test_build_snippets_prefers_real_match_over_head_fallback(tmp_path):
    # Path-only match scores higher and is processed first, but with a single slot
    # the genuine body (lexical) match must win it; the head fallback is suppressed.
    searcher = SourceCodeSearcher(
        SourceSearchLimits(max_snippets=1, snippet_context_lines=0)
    )
    path_only = CandidateFile(
        path=str(tmp_path / "config" / "application.yml"),
        rel_path="config/application.yml",
        score=8.0,
        text="server:\n  port: 8080\n  host: localhost\n",
        matched_terms=("application",),
    )
    body_match = CandidateFile(
        path=str(tmp_path / "web" / "app.ts"),
        rel_path="web/app.ts",
        score=1.5,
        text="export function application() {\n  return true\n}\n",
        matched_terms=("application",),
    )

    snippets, stats = searcher._build_snippets(
        [path_only, body_match], str(tmp_path), ["application"]
    )

    assert [s.path for s in snippets] == ["web/app.ts"]
    assert snippets[0].kind == "lexical"
    assert stats["head_snippets"] == 0
    assert stats["fallback_snippets"] == 1


def test_build_snippets_fills_leftover_slots_with_head_fallback(tmp_path):
    # With spare slots the head fallback surfaces the path-only file after the real
    # match, and is counted separately from the lexical fallback.
    searcher = SourceCodeSearcher(
        SourceSearchLimits(max_snippets=3, snippet_context_lines=0)
    )
    path_only = CandidateFile(
        path=str(tmp_path / "config" / "application.yml"),
        rel_path="config/application.yml",
        score=8.0,
        text="server:\n  port: 8080\n  host: localhost\n",
        matched_terms=("application",),
    )
    body_match = CandidateFile(
        path=str(tmp_path / "web" / "app.ts"),
        rel_path="web/app.ts",
        score=1.5,
        text="export function application() {\n  return true\n}\n",
        matched_terms=("application",),
    )

    snippets, stats = searcher._build_snippets(
        [path_only, body_match], str(tmp_path), ["application"]
    )

    kinds = {s.path: s.kind for s in snippets}
    assert kinds["web/app.ts"] == "lexical"
    assert kinds["config/application.yml"] == "file_head"
    assert snippets[-1].start_line == 1
    assert stats["head_snippets"] == 1
    assert stats["fallback_snippets"] == 1


def test_build_snippets_skips_head_fallback_for_empty_file(tmp_path):
    # An empty path-only candidate cannot produce a head snippet and is dropped.
    searcher = SourceCodeSearcher(
        SourceSearchLimits(max_snippets=3, snippet_context_lines=0)
    )
    empty = CandidateFile(
        path=str(tmp_path / "config" / "empty.yml"),
        rel_path="config/empty.yml",
        score=8.0,
        text="",
        matched_terms=("empty",),
    )

    snippets, stats = searcher._build_snippets([empty], str(tmp_path), ["empty"])

    assert snippets == []
    assert stats["head_snippets"] == 0


def test_source_search_skips_symlinked_source_files_outside_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside_secret.py"
    outside.write_text("class SecretLeak:\n    pass\n", encoding="utf-8")
    link = repo / "leak.py"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")

    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search("Where is SecretLeak implemented?", str(repo))

    assert result.status == "no_matches"
    assert "SecretLeak" not in result.context
    assert result.diagnostics["skipped_unsafe_files"] == 1


def test_source_search_missing_clone_downgrades_to_context_note():
    searcher = SourceCodeSearcher(SourceSearchLimits())

    result = searcher.search("Where is RAGService implemented?", None)

    assert result.status == "unavailable"
    assert result.needed is True
    assert "local cloned repository is unavailable" in result.context
    assert result.diagnostics["downgrade_reason"] == "local_clone_missing"


def test_source_candidate_terms_are_built_from_repository_source(tmp_path):
    repo = tmp_path / "repo"
    service = repo / "app" / "services" / "payment_service.py"
    config = repo / "config" / "application.yml"
    env_file = repo / ".env"
    service.parent.mkdir(parents=True)
    config.parent.mkdir(parents=True)
    service.write_text(
        "\n".join(
            [
                "class PaymentProcessor:",
                "    def process_refund(self, refund_id):",
                "        return refund_id",
            ]
        ),
        encoding="utf-8",
    )
    config.write_text("token:\n  expireTime: 30\n", encoding="utf-8")
    env_file.write_text("API_SECRET=super-secret-value\n", encoding="utf-8")
    searcher = SourceCodeSearcher(
        SourceSearchLimits(max_scanned_files=20, max_file_bytes=200000)
    )

    candidates = searcher.build_candidate_terms(str(repo))
    normalized = {term.normalized for term in candidates.terms}

    assert candidates.available
    assert candidates.diagnostics["scanned_files"] == 3
    assert "paymentprocessor" in normalized
    assert "process_refund" in normalized
    assert "expiretime" in normalized
    assert "api_secret" in normalized
    assert "super" not in normalized
    assert "secret_value" not in normalized
    assert "service" not in normalized


def test_source_candidate_terms_reuse_source_walk_safety(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    unsafe_target = tmp_path / "SecretService.py"
    unsafe_target.write_text("class SecretService:\n    pass\n", encoding="utf-8")
    symlink = repo / "SecretService.py"
    try:
        os.symlink(unsafe_target, symlink)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")

    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))
    candidates = searcher.build_candidate_terms(str(repo))

    assert not candidates.available
    assert candidates.diagnostics["skipped_unsafe_files"] == 1


def test_source_search_generic_only_query_returns_no_query_terms_without_scan(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))

    def fail_collect(*_args, **_kwargs):
        raise AssertionError("generic-only queries must not scan source files")

    monkeypatch.setattr(searcher, "_collect_candidates", fail_collect)

    result = searcher.search("模块实现在哪里", str(repo))

    assert result.status == "no_query_terms"
    assert result.reason == "no_query_terms"
    assert result.diagnostics["raw_terms"] == ["模块实现在哪里"]
    assert result.diagnostics["effective_terms"] == []
    assert result.diagnostics["query_terms"] == 0
    assert result.diagnostics["status"] == "no_query_terms"


def test_source_search_english_generic_only_query_returns_no_query_terms(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))

    def fail_collect(*_args, **_kwargs):
        raise AssertionError("generic-only queries must not scan source files")

    monkeypatch.setattr(searcher, "_collect_candidates", fail_collect)

    result = searcher.search("Where is the module implementation?", str(repo))

    assert result.status == "no_query_terms"
    assert result.diagnostics["effective_terms"] == []
    assert result.diagnostics["query_terms"] == 0


def test_source_search_chinese_general_location_question_skips_scan(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))

    def fail_collect(*_args, **_kwargs):
        raise AssertionError("general location questions must not scan source files")

    monkeypatch.setattr(searcher, "_collect_candidates", fail_collect)

    result = searcher.search(
        "这个项目的亮点在哪里",
        str(repo),
        rewrite_terms=["RAGService"],
        rewrite_status="used",
    )

    assert result.status == "skipped"
    assert result.needed is False


def test_source_search_weak_only_query_terms_do_not_scan_without_rewrite(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))

    def fail_collect(*_args, **_kwargs):
        raise AssertionError("weak-only queries must not scan source files")

    monkeypatch.setattr(searcher, "_collect_candidates", fail_collect)

    result = searcher.search("Where is the service implemented?", str(repo))

    assert result.status == "no_query_terms"
    assert result.reason == "weak_query_terms"
    assert result.diagnostics["term_strength"] == "weak"
    assert result.diagnostics["term_quality"] == "weak"
    assert result.diagnostics["effective_terms"] == ["service"]
    assert result.diagnostics["opaque_chinese_terms"] == []
    assert result.diagnostics["search_terms"] == []


def test_source_search_many_weak_only_groups_do_not_scan(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))

    def fail_collect(*_args, **_kwargs):
        raise AssertionError("weak-only query groups must not scan source files")

    monkeypatch.setattr(searcher, "_collect_group_candidates", fail_collect)

    result = searcher.search_many(
        "Where is the service implemented?",
        str(repo),
        [SourceSearchQueryGroup("weak", ("service",))],
    )

    assert result.status == "no_query_terms"
    assert result.reason == "weak_query_terms"
    assert result.diagnostics["query_groups_used"] == 0
    assert result.diagnostics["query_groups"][0]["status"] == "ignored"
    assert result.diagnostics["term_quality"] == "weak"
    assert result.diagnostics["effective_terms"] == ["service"]
    assert result.diagnostics["search_terms"] == []


def test_source_search_opaque_chinese_isolation_terms_do_not_scan(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))

    def fail_collect(*_args, **_kwargs):
        raise AssertionError("opaque Chinese terms must not scan source files")

    monkeypatch.setattr(searcher, "_collect_candidates", fail_collect)

    result = searcher.search("相关的隔离是怎么实现的", str(repo))

    assert result.status == "no_query_terms"
    assert result.diagnostics["term_quality"] == "effective_opaque_chinese"
    assert "相关的隔离是怎么实现的" in result.diagnostics["opaque_chinese_terms"]
    assert result.diagnostics["effective_terms"] == []
    assert result.diagnostics["structured_terms"] == []
    assert result.diagnostics["search_terms"] == []


def test_source_search_merchant_isolation_uses_aliases_not_opaque_phrase(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "framework" / "aspectj" / "DataScopeAspect.java"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "public class DataScopeAspect {",
                "    // Business merchant users are limited by data scope.",
                '    private static final String ROLE_KEY_MERCHANT = "merchant";',
                "}",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search("商家隔离的源码找一下", str(repo))

    assert result.status == "ok"
    assert result.diagnostics["term_quality"] == "effective_structured"
    assert "商家隔离的源码找一下" in result.diagnostics["opaque_chinese_terms"]
    assert "商家隔离的源码找一下" not in result.diagnostics["search_terms"]
    assert {"business", "merchant"}.issubset(result.diagnostics["search_terms"])
    assert any(
        term in result.diagnostics["search_terms"]
        for term in ["scope", "tenant", "isolation"]
    )
    assert result.snippets[0].path == "framework/aspectj/DataScopeAspect.java"


def test_source_search_expands_chinese_business_terms(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "auth" / "login.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "def login_user(username, password):",
                "    return username, password",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search("登录模块在哪里实现", str(repo))

    assert result.status == "ok"
    assert result.snippets[0].path == "auth/login.py"
    assert "login" in result.diagnostics["effective_terms"]
    assert "登录" in result.diagnostics["effective_terms"]
    assert "模块" not in result.diagnostics["effective_terms"]
    assert "def login_user" in result.context


def test_source_search_login_processing_detail_uses_planner_terms(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "auth" / "LoginController.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "class LoginController:",
                "    def login(self, user, password):",
                "        token = self.auth(user, password)",
                "        return token",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search(
        "登录的时候有做哪些处理吗",
        str(repo),
        rewrite_terms=["LoginController", "login", "auth", "user", "token"],
        rewrite_status="used",
    )

    assert result.status == "ok"
    assert result.needed is True
    assert result.diagnostics["needed"] is True
    assert result.snippets[0].path == "auth/LoginController.py"
    assert "LoginController" in result.context


def test_source_search_many_login_processing_detail_uses_groups(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "auth" / "LoginController.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "class LoginController:",
                "    def login(self, user, password):",
                "        token = self.auth(user, password)",
                "        return token",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search_many(
        "登录的时候有做哪些处理吗",
        str(repo),
        [SourceSearchQueryGroup("login_flow", ("LoginController", "token"))],
        rewrite_status="used",
    )

    assert result.status == "ok"
    assert result.needed is True
    assert result.diagnostics["needed"] is True
    assert result.diagnostics["query_groups_used"] == 1
    assert result.snippets[0].path == "auth/LoginController.py"


def test_source_search_extracts_cjk_adjacent_ascii_acronym(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "homestay" / "framework" / "TokenService.java"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "public class TokenService {",
                "    public String createJWT(String subject) {",
                "        return subject;",
                "    }",
                "}",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search("找一下这个项目的JWT相关的代码", str(repo))

    assert result.status == "ok"
    assert result.snippets[0].path == "homestay/framework/TokenService.java"
    assert "jwt" in result.diagnostics["effective_terms"]
    assert "jwt" in result.diagnostics["strong_terms"]
    assert "jwt" in result.diagnostics["search_terms"]
    assert "找一下" not in result.diagnostics["effective_terms"]
    assert "createJWT" in result.context


def test_source_search_finds_jwt_expiration_in_config_source(tmp_path):
    repo = tmp_path / "repo"
    token_service = repo / "homestay" / "framework" / "TokenService.java"
    app_config = repo / "src" / "main" / "resources" / "application.yml"
    token_service.parent.mkdir(parents=True)
    app_config.parent.mkdir(parents=True)
    token_service.write_text(
        "\n".join(
            [
                "public class TokenService {",
                "    public String createJWT(String subject) {",
                "        return subject;",
                "    }",
                "}",
            ]
        ),
        encoding="utf-8",
    )
    app_config.write_text(
        "\n".join(
            [
                "token:",
                "  header: Authorization",
                "  secret: abcdefghijklmnopqrstuvwxyz",
                "  expireTime: 30",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search("JWT的过期时间是多少，找一下源码", str(repo))

    assert result.status == "ok"
    assert result.snippets[0].path == "src/main/resources/application.yml"
    assert "expireTime: 30" in result.context
    assert "jwt" in result.diagnostics["strong_terms"]
    assert "token" in result.diagnostics["search_terms"]
    assert "expiretime" in result.diagnostics["search_terms"]

    plain_result = searcher.search("JWT的过期时间是多少", str(repo))

    assert plain_result.status == "ok"
    assert plain_result.snippets[0].path == "src/main/resources/application.yml"
    assert "expireTime: 30" in plain_result.context


def test_source_search_redacts_neighbor_secrets_in_default_config_context(tmp_path):
    repo = tmp_path / "repo"
    app_config = repo / "src" / "main" / "resources" / "application.yml"
    app_config.parent.mkdir(parents=True)
    app_config.write_text(
        "\n".join(
            [
                "token:",
                "  header: Authorization",
                "  secret: abcdefghijklmnopqrstuvwxyz",
                "  expireTime: 30",
                "  issuer: local-dev",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
        )
    )

    result = searcher.search("JWT的过期时间是多少", str(repo))

    assert result.status == "ok"
    assert result.snippets[0].path == "src/main/resources/application.yml"
    assert "expireTime: 30" in result.context
    assert "secret: [REDACTED]" in result.context
    assert "abcdefghijklmnopqrstuvwxyz" not in result.context


def test_source_search_redacts_env_values_and_credential_urls(tmp_path):
    repo = tmp_path / "repo"
    env_file = repo / ".env"
    repo.mkdir()
    env_file.write_text(
        "\n".join(
            [
                "JWT_SECRET=env-secret-value",
                "DATABASE_URL=https://db_user:db_password@example.com/main",
                "JWT_EXPIRE_TIME=30",
                "PUBLIC_HOST=example.com",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
        )
    )

    result = searcher.search("JWT的过期时间是多少", str(repo))

    assert result.status == "ok"
    assert result.snippets[0].path == ".env"
    assert "JWT_EXPIRE_TIME=30" in result.context
    assert "JWT_SECRET=[REDACTED]" in result.context
    assert "https://***:***@example.com/main" in result.context
    assert "env-secret-value" not in result.context
    assert "db_user" not in result.context
    assert "db_password" not in result.context


def test_source_search_expands_repo_task_domain_terms(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "app" / "services" / "repo_clone.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "def clone_repository_task(repo_url):",
                "    return repo_url",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search("仓库克隆任务在哪里实现", str(repo))

    assert result.status == "ok"
    assert result.snippets[0].path == "app/services/repo_clone.py"
    assert "clone" in result.diagnostics["effective_terms"]
    assert "task" in result.diagnostics["effective_terms"]
    assert "仓库" not in result.diagnostics["effective_terms"]
    assert "def clone_repository_task" in result.context


def test_source_search_rewrite_terms_are_filtered_before_scanning(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))

    def fail_collect(*_args, **_kwargs):
        raise AssertionError("generic rewrite terms must not scan source files")

    monkeypatch.setattr(searcher, "_collect_candidates", fail_collect)

    result = searcher.search(
        "Where is the module implementation?",
        str(repo),
        rewrite_terms=["module", "implementation", "where"],
    )

    assert result.status == "no_query_terms"
    assert result.diagnostics["effective_terms"] == []
    assert result.diagnostics["search_terms"] == []


def test_source_search_rejected_rewrite_terms_are_diagnostics_only_without_scan(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))

    def fail_collect(*_args, **_kwargs):
        raise AssertionError("rejected rewrite terms must not scan source files")

    monkeypatch.setattr(searcher, "_collect_candidates", fail_collect)

    result = searcher.search(
        "Where is the module implementation?",
        str(repo),
        rewrite_terms=["please", "relevant", "the", "and", "query"],
    )

    assert result.status == "no_query_terms"
    assert result.diagnostics["rejected_terms"] == [
        "relevant",
        "please",
        "query",
        "and",
        "the",
    ]
    for rejected in result.diagnostics["rejected_terms"]:
        assert rejected not in result.diagnostics["raw_terms"]
    assert result.diagnostics["effective_terms"] == []
    assert result.diagnostics["search_terms"] == []


def test_source_search_rewrite_terms_participate_in_normal_search(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "billing" / "refund_service.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "def process_refund(order_id):",
                "    return order_id",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search(
        "Where is the module implementation?",
        str(repo),
        rewrite_terms=["refund"],
    )

    assert result.status == "ok"
    assert result.snippets[0].path == "billing/refund_service.py"
    assert "refund" in result.diagnostics["effective_terms"]
    assert "refund" in result.diagnostics["search_terms"]
    assert "def process_refund" in result.context


def test_source_search_many_keeps_query_groups_separate_and_merges(tmp_path):
    repo = tmp_path / "repo"
    business_source = repo / "domain" / "BusinessAccount.java"
    permission_source = repo / "framework" / "DataScopeAspect.java"
    business_source.parent.mkdir(parents=True)
    permission_source.parent.mkdir(parents=True)
    business_source.write_text(
        "\n".join(
            [
                "public class BusinessAccount {",
                "    private String merchantId;",
                "}",
            ]
        ),
        encoding="utf-8",
    )
    permission_source.write_text(
        "\n".join(
            [
                "public class DataScopeAspect {",
                "    private SecurityUtils securityUtils;",
                "}",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=5,
            snippet_context_lines=0,
        )
    )

    result = searcher.search_many(
        "商家隔离的源码找一下",
        str(repo),
        [
            SourceSearchQueryGroup("business_entity", ("business", "merchant", "商家")),
            SourceSearchQueryGroup(
                "permission_framework", ("DataScopeAspect", "SecurityUtils")
            ),
        ],
        rewrite_status="used",
    )

    assert result.status == "ok"
    assert result.diagnostics["query_group_count"] == 2
    assert result.diagnostics["query_groups_used"] == 2
    assert [group["name"] for group in result.diagnostics["query_groups"]] == [
        "business_entity",
        "permission_framework",
    ]
    assert {snippet.path for snippet in result.snippets} == {
        "domain/BusinessAccount.java",
        "framework/DataScopeAspect.java",
    }


def test_collect_group_candidates_lowercases_each_file_once_for_groups(
    tmp_path, monkeypatch
):
    class LowerCountingText(str):
        def __new__(cls, value):
            instance = super().__new__(cls, value)
            instance.lower_calls = 0
            return instance

        def lower(self):
            self.lower_calls += 1
            return super().lower()

    repo = tmp_path / "repo"
    source = repo / "app.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "class UserService:",
                "    token_type = 'JWT'",
            ]
        ),
        encoding="utf-8",
    )
    counted_text = LowerCountingText(source.read_text(encoding="utf-8"))
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=5,
            snippet_context_lines=0,
        )
    )
    service_terms = searcher.analyze_query_terms("", "", rewrite_terms=["UserService"])
    jwt_terms = searcher.analyze_query_terms("", "", rewrite_terms=["JWT"])

    monkeypatch.setattr(searcher, "_read_text", lambda _path: counted_text)

    candidates_by_group, _ = searcher._collect_group_candidates(
        str(repo),
        [
            (0, "service", service_terms, service_terms.search_terms),
            (1, "jwt", jwt_terms, jwt_terms.search_terms),
        ],
    )

    assert counted_text.lower_calls == 1
    assert len(candidates_by_group[0]) == 1
    assert len(candidates_by_group[1]) == 1


def test_source_search_weak_terms_do_not_participate_in_scoring(tmp_path):
    repo = tmp_path / "repo"
    weak_only = repo / "billing" / "service.py"
    strong_match = repo / "billing" / "refund.py"
    weak_only.parent.mkdir(parents=True)
    weak_only.write_text(
        "\n".join(
            [
                "class BillingService:",
                "    def process(self):",
                "        return 'service'",
            ]
        ),
        encoding="utf-8",
    )
    strong_match.write_text(
        "\n".join(
            [
                "def process_refund(order_id):",
                "    return order_id",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    result = searcher.search(
        "Where is the service implemented?",
        str(repo),
        rewrite_terms=["refund"],
        rewrite_status="used",
    )

    assert result.status == "ok"
    assert set(result.diagnostics["effective_terms"]) == {"refund", "service"}
    assert result.diagnostics["weak_terms"] == ["service"]
    assert result.diagnostics["search_terms"] == ["refund"]
    assert result.snippets[0].path == "billing/refund.py"


def test_source_search_logs_timing_breakdown_without_raw_snippets(tmp_path, caplog):
    repo = tmp_path / "repo"
    source = repo / "app" / "services" / "rag_service.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "class RAGService:",
                "    def ask(self, question):",
                "        return question",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    with caplog.at_level(logging.INFO, logger="agents.rag_source_search"):
        result = searcher.search("Where is RAGService implemented?", str(repo))

    for key in [
        "total_ms",
        "intent_ms",
        "walk_ms",
        "stat_ms",
        "read_ms",
        "score_ms",
        "parse_ms",
        "symbol_ms",
        "lexical_ms",
        "format_ms",
    ]:
        assert key in result.diagnostics
    assert "timing_ms=total:" in caplog.text
    assert "read:" in caplog.text
    assert "parse:" in caplog.text
    assert "rewrite_status=not_attempted" in caplog.text
    assert "rewrite_terms=" in caplog.text
    assert "raw_terms=" in caplog.text
    assert "rejected_terms=" in caplog.text
    assert "expanded_terms=" in caplog.text
    assert "effective_terms=" in caplog.text
    assert "structured_terms=" in caplog.text
    assert "opaque_chinese_terms=" in caplog.text
    assert "term_quality=" in caplog.text
    assert result.diagnostics["status"] == "ok"
    assert "ragservice" in result.diagnostics["effective_terms"]
    assert "structured_terms" in result.diagnostics
    assert "term_quality" in result.diagnostics
    assert "class RAGService" not in caplog.text


def test_source_search_summary_logs_rewrite_status_and_terms(tmp_path, caplog):
    repo = tmp_path / "repo"
    source = repo / "billing" / "refund_service.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "\n".join(
            [
                "class RefundService:",
                "    def process_refund(self):",
                "        return 'ok'",
            ]
        ),
        encoding="utf-8",
    )
    searcher = SourceCodeSearcher(
        SourceSearchLimits(
            max_scanned_files=20,
            max_candidate_files=5,
            max_snippets=3,
            snippet_context_lines=0,
        )
    )

    with caplog.at_level(logging.INFO, logger="agents.rag_source_search"):
        result = searcher.search(
            "Where is the service implemented?",
            str(repo),
            rewrite_terms=["refund"],
            rewrite_status="used",
        )

    assert result.status == "ok"
    assert result.diagnostics["rewrite_status"] == "used"
    assert result.diagnostics["rewrite_terms"] == ["refund"]
    assert "rejected_terms" in result.diagnostics
    assert "rewrite_status=used" in caplog.text
    assert "rewrite_terms=['refund']" in caplog.text
    assert "class RefundService" not in caplog.text


def test_rag_rewrite_node_logs_status_and_timing(monkeypatch, caplog):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    monkeypatch.setattr(agent, "_invoke_llm", lambda _prompt: "Where is RAGService?")

    with caplog.at_level(logging.INFO, logger="agents.rag_agent"):
        output = agent._rewrite_node(_source_search_state("Where is it?"))

    assert output["question"] == "Where is RAGService?"
    assert "rag_rewrite status=ok" in caplog.text
    assert "changed=True" in caplog.text
    assert "elapsed_ms=" in caplog.text


def test_rag_generation_uses_source_context_without_exposing_code_references(
    monkeypatch,
):
    class FakeLLM:
        def __init__(self):
            self.messages = []

        def invoke(self, messages):
            self.messages = messages
            return SimpleNamespace(content="answer")

    fake_llm = FakeLLM()
    monkeypatch.setattr("agents.rag_agent.CONFIG.get_llm", lambda: fake_llm)
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    doc = Document(
        page_content="wiki context",
        metadata={
            "source_path": "README.md",
            "source_title": "Readme",
            "doc_mode": "sub",
        },
    )

    output = agent._generate_rag_node(
        {
            "messages": [],
            "question": "Where is it implemented?",
            "original_question": "Where is it implemented?",
            "documents": [doc],
            "accumulated_docs": [
                RetrievalCandidate(
                    doc, 0.9, "dense", 0, 1, RAGAgent._get_doc_source(doc)
                )
            ],
            "answer": "",
            "is_sufficient": True,
            "retrieval_count": 1,
            "is_repo_related": True,
            "repo_name": "github:owner/repo",
            "repo_dir": "github_owner_repo",
            "source_repo_path": None,
            "source_search_needed": True,
            "source_search_context": "File: app/main.py:1-3\n```text\n1: def main():\n```",
            "source_search_status": "ok",
        }
    )

    assert output["documents"] == [doc]
    assert "Direct source-code context" in fake_llm.messages[1].content
    assert "app/main.py:1-3" in fake_llm.messages[1].content
    assert "README.md" in [
        ref.path for ref in agent._extract_references_from_docs([doc])
    ]


def _source_search_state(question, *, messages=None):
    return {
        "messages": messages or [],
        "question": question,
        "original_question": question,
        "documents": [],
        "accumulated_docs": [],
        "answer": "",
        "thinking": "",
        "is_sufficient": True,
        "retrieval_count": 1,
        "is_repo_related": True,
        "repo_name": "github:owner/repo",
        "repo_dir": "github_owner_repo",
        "source_repo_path": None,
        "source_candidate_cache_key": ("github_owner_repo", "", ""),
        "source_repo_branch": "",
        "source_repo_commit": "",
        "source_search_needed": False,
        "source_search_context": "",
        "source_search_status": "not_run",
        "query_analysis_status": "not_run",
        "query_analysis_reason": "",
        "query_analysis_source_search_terms": [],
    }


def _install_source_candidates(
    agent,
    terms,
    *,
    repo_dir="github_owner_repo",
    repo_path="/repo",
    snapshot_key="head",
):
    cache_key = (repo_dir, repo_path, snapshot_key)
    agent.repo_source_candidate_terms[cache_key] = SourceCandidateTerms(
        status="ok",
        repo_path=repo_path,
        snapshot_key=snapshot_key,
        terms=terms,
    )
    return cache_key


class CapturingSourceSearcher:
    def __init__(self, status="ok"):
        self.statuses = list(status) if isinstance(status, (list, tuple)) else [status]
        self.real = SourceCodeSearcher(SourceSearchLimits())
        self.calls = []

    def analyze_query_terms(self, *args, **kwargs):
        return self.real.analyze_query_terms(*args, **kwargs)

    def select_candidate_terms(self, *args, **kwargs):
        return self.real.select_candidate_terms(*args, **kwargs)

    def search(self, *args, **kwargs):
        self.calls.append({"args": args, "kwargs": kwargs})
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return SourceSearchResult(
            True,
            status,
            context="source context",
            diagnostics={"status": status},
        )

    def search_many(self, *args, **kwargs):
        self.calls.append({"args": args, "kwargs": kwargs, "many": True})
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return SourceSearchResult(
            True,
            status,
            context="source context",
            diagnostics={"status": status},
        )


def test_source_search_node_does_not_rewrite_strong_identifier_question(
    monkeypatch, caplog
):
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    searcher = CapturingSourceSearcher()
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )

    with caplog.at_level(logging.INFO, logger="agents.rag_agent"):
        output = agent._source_search_node(
            _source_search_state("Where is RAGService implemented?")
        )

    assert output["source_search_status"] == "ok"
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == []
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "skipped"
    assert "rewrite=skipped" in output["messages"][-1].content
    assert "rag_source_rewrite status=skipped reason=local_terms_strong" in caplog.text


def test_source_search_node_keeps_rag_rewrite_for_source_intent_question(
    monkeypatch,
):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    searcher = CapturingSourceSearcher()
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )
    state = _source_search_state("Where is RepositoryMap implemented?")
    state["original_question"] = "Where is RAGService implemented?"

    output = agent._source_search_node(state)

    assert output["source_search_status"] == "ok"
    assert searcher.calls[0]["kwargs"]["rewritten_question"] == (
        "Where is RepositoryMap implemented?"
    )
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == []
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "skipped"
    assert "rewrite=skipped" in output["messages"][-1].content


def test_source_search_node_does_not_rewrite_effective_chinese_business_terms(
    monkeypatch,
):
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    searcher = CapturingSourceSearcher()
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )

    output = agent._source_search_node(_source_search_state("登录模块在哪里实现"))

    assert output["source_search_status"] == "ok"
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == []
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "skipped"
    assert "rewrite=skipped" in output["messages"][-1].content


def test_source_search_node_rewrites_weak_terms_after_source_intent(
    monkeypatch, caplog
):
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    searcher = CapturingSourceSearcher()
    agent.source_searcher = searcher
    prompts = []

    def fake_invoke(prompt):
        prompts.append(prompt.content)
        return '{"query": "refund payment", "terms": ["refund", "payment"]}'

    monkeypatch.setattr(agent, "_invoke_llm", fake_invoke)

    with caplog.at_level(logging.INFO, logger="agents.rag_agent"):
        output = agent._source_search_node(
            _source_search_state(
                "Where is the service implemented?",
                messages=[
                    HumanMessage(content="How does refund work?"),
                    AIMessage(content="It is handled by the payment flow."),
                ],
            )
        )

    assert prompts
    assert "How does refund work?" in prompts[0]
    assert "Do not put unrelated business entities" in prompts[0]
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == ["refund", "payment"]
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "used"
    assert searcher.calls[0]["kwargs"]["rewritten_question"] == (
        "Where is the service implemented?"
    )
    assert "rewrite=used" in output["messages"][-1].content
    assert "rag_source_rewrite status=attempted" in caplog.text
    assert "rag_source_rewrite status=used" in caplog.text


def test_source_search_node_uses_multi_query_rewrite_groups(monkeypatch):
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    searcher = CapturingSourceSearcher()
    agent.source_searcher = searcher

    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (
            """
            {
              "query": "merchant isolation",
              "queries": [
                {
                  "name": "business_entity",
                  "terms": ["business", "merchant", "商家"]
                },
                {
                  "name": "permission_framework",
                  "terms": ["DataScopeAspect", "SecurityUtils"]
                }
              ]
            }
            """
        ),
    )

    output = agent._source_search_node(
        _source_search_state("Where is the service implemented?")
    )

    assert output["source_search_status"] == "ok"
    assert searcher.calls[0]["many"] is True
    query_groups = searcher.calls[0]["args"][2]
    assert [group.name for group in query_groups] == [
        "business_entity",
        "permission_framework",
    ]
    assert [list(group.terms) for group in query_groups] == [
        ["business", "merchant", "商家"],
        ["DataScopeAspect", "SecurityUtils"],
    ]
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "used"


def test_source_search_node_filters_rewrite_terms_by_repo_candidates(monkeypatch):
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    searcher = CapturingSourceSearcher()
    agent.source_searcher = searcher
    cache_key = _install_source_candidates(
        agent,
        (
            SourceCandidateTerm("RefundService", "refundservice"),
            SourceCandidateTerm("refund", "refund"),
        ),
    )
    prompts = []
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda prompt: prompts.append(prompt.content)
        or """
        {
          "query": "refund flow",
          "queries": [
            {
              "name": "refund_flow",
              "terms": ["RefundService", "InventedManager", "service"]
            }
          ]
        }
        """,
    )

    state = _source_search_state("Where is the service implemented?")
    state["source_candidate_cache_key"] = cache_key

    output = agent._source_search_node(state)

    assert output["source_search_status"] == "ok"
    assert "Repository candidate terms:" in prompts[0]
    assert "- RefundService" in prompts[0]
    assert searcher.calls[0]["many"] is True
    query_groups = searcher.calls[0]["args"][2]
    assert [group.name for group in query_groups] == ["refund_flow"]
    assert [list(group.terms) for group in query_groups] == [["RefundService"]]


def test_source_search_node_filters_planner_terms_by_repo_candidates(monkeypatch):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    searcher = CapturingSourceSearcher()
    agent.source_searcher = searcher
    cache_key = _install_source_candidates(
        agent,
        (SourceCandidateTerm("RefundService", "refundservice"),),
    )
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )
    state = _source_search_state("refund architecture")
    state["source_candidate_cache_key"] = cache_key
    state["original_question"] = "Where is the service implemented?"
    state["query_analysis_status"] = "ok"
    state["query_analysis_source_search_terms"] = [
        "RefundService",
        "InventedManager",
    ]

    output = agent._source_search_node(state)

    assert output["source_search_status"] == "ok"
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == ["RefundService"]
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "used"


def test_source_candidate_filter_preserves_user_strong_terms():
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    cache_key = _install_source_candidates(
        agent,
        (SourceCandidateTerm("RefundService", "refundservice"),),
    )
    state = _source_search_state("Where is MissingSymbol implemented?")
    state["source_candidate_cache_key"] = cache_key

    filtered = agent._filter_source_terms_by_candidates(
        state, ["MissingSymbol", "InventedManager"]
    )

    assert filtered == ["MissingSymbol"]


def test_source_candidate_cache_uses_request_exact_key():
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    correct_key = _install_source_candidates(
        agent,
        (SourceCandidateTerm("RefundService", "refundservice"),),
        repo_path="/repo-a",
        snapshot_key="head-a",
    )
    _install_source_candidates(
        agent,
        (SourceCandidateTerm("PaymentService", "paymentservice"),),
        repo_path="/repo-b",
        snapshot_key="head-b",
    )
    state = _source_search_state("Where is the service implemented?")
    state["source_repo_path"] = "/repo-b"
    state["source_candidate_cache_key"] = correct_key

    filtered = agent._filter_source_terms_by_candidates(
        state, ["RefundService", "PaymentService"]
    )

    assert filtered == ["RefundService"]


def test_source_search_node_does_not_rewrite_general_repository_question(
    monkeypatch, caplog
):
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    searcher = CapturingSourceSearcher(status="skipped")
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )

    with caplog.at_level(logging.INFO, logger="agents.rag_agent"):
        output = agent._source_search_node(
            _source_search_state("What does this repository do?")
        )

    assert output["source_search_status"] == "skipped"
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == []
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "skipped"
    assert "rewrite=skipped" in output["messages"][-1].content
    assert (
        "rag_source_rewrite status=skipped reason=source_search_not_requested"
        in caplog.text
    )


def test_source_search_node_ignores_rag_rewrite_for_general_original_question(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))
    agent.source_searcher = searcher
    captured_search_kwargs = []
    real_search = searcher.search

    def guarded_search(question, source_repo_path, **kwargs):
        captured_search_kwargs.append(kwargs)
        return real_search(question, source_repo_path, **kwargs)

    monkeypatch.setattr(searcher, "search", guarded_search)
    monkeypatch.setattr(
        searcher,
        "_collect_candidates",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("general original question must not scan source files")
        ),
    )
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )
    state = _source_search_state("Where is RAGService implemented?")
    state["original_question"] = "What does this repository do?"
    state["source_repo_path"] = str(repo)

    output = agent._source_search_node(state)

    assert output["source_search_needed"] is False
    assert output["source_search_status"] == "skipped"
    assert captured_search_kwargs[0]["rewritten_question"] == ""
    assert captured_search_kwargs[0]["rewrite_status"] == "skipped"
    assert "rewrite=skipped" in output["messages"][-1].content


def test_source_search_node_rewrite_failure_downgrades_without_scanning(
    tmp_path, monkeypatch, caplog
):
    repo = tmp_path / "repo"
    repo.mkdir()
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))
    agent.source_searcher = searcher
    monkeypatch.setattr(
        searcher,
        "_collect_candidates",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("rewrite failure must not scan weak source queries")
        ),
    )
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(ValueError("bad rewrite")),
    )
    state = _source_search_state("Where is the service implemented?")
    state["source_repo_path"] = str(repo)

    with caplog.at_level(logging.INFO, logger="agents.rag_agent"):
        output = agent._source_search_node(state)

    assert output["source_search_status"] == "no_query_terms"
    assert "rewrite=failed" in output["messages"][-1].content
    assert "reason=weak_query_terms" in output["messages"][-1].content
    assert "rag_source_rewrite status=failed reason=ValueError" in caplog.text


def test_source_search_node_ignores_rewrite_query_without_effective_terms(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))
    agent.source_searcher = searcher
    monkeypatch.setattr(
        searcher,
        "_collect_candidates",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("rewrite query without effective terms must not scan")
        ),
    )
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: '{"query": "service implementation", "terms": ["service"]}',
    )
    state = _source_search_state("Where is the service implemented?")
    state["source_repo_path"] = str(repo)

    output = agent._source_search_node(state)

    assert output["source_search_status"] == "no_query_terms"
    assert "rewrite=empty" in output["messages"][-1].content
    assert "reason=weak_query_terms" in output["messages"][-1].content


def test_source_search_node_uses_planner_terms_for_weak_source_intent(monkeypatch):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    searcher = CapturingSourceSearcher()
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )
    state = _source_search_state("RAGService implementation")
    state["original_question"] = "Where is the service implemented?"
    state["query_analysis_status"] = "ok"
    state["query_analysis_source_search_terms"] = ["RAGService"]

    output = agent._source_search_node(state)

    assert output["source_search_status"] == "ok"
    assert searcher.calls[0]["kwargs"]["rewritten_question"] == ""
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == ["RAGService"]
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "used"


def test_source_search_node_uses_planner_terms_for_opaque_chinese_source_intent(
    monkeypatch,
):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    searcher = CapturingSourceSearcher()
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )
    state = _source_search_state("相关的隔离是怎么实现的")
    state["query_analysis_status"] = "ok"
    state["query_analysis_source_search_terms"] = [
        "DataScopeAspect",
        "SecurityUtils",
    ]

    output = agent._source_search_node(state)

    assert output["source_search_status"] == "ok"
    assert searcher.calls[0]["kwargs"]["rewritten_question"] == ""
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == [
        "DataScopeAspect",
        "SecurityUtils",
    ]
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "used"


def test_source_search_node_uses_planner_terms_for_login_processing_detail(
    monkeypatch, caplog
):
    agent = RAGAgent(mode="cite", use_cross_encoder=False)
    searcher = CapturingSourceSearcher()
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )
    state = _source_search_state("登录的时候有做哪些处理吗")
    state["query_analysis_status"] = "ok"
    state["query_analysis_source_search_terms"] = [
        "LoginController",
        "login",
        "auth",
        "user",
        "token",
    ]

    with caplog.at_level(logging.INFO, logger="agents.rag_agent"):
        output = agent._source_search_node(state)

    assert output["source_search_status"] == "ok"
    assert searcher.calls[0]["kwargs"]["rewritten_question"] == ""
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == [
        "LoginController",
        "login",
        "auth",
        "user",
        "token",
    ]
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "used"
    assert "source_intent=True" in caplog.text
    assert "planner_term_quality=strong" in caplog.text
    assert "local_term_quality=effective_structured" in caplog.text
    assert "source_search_not_requested" not in caplog.text


def test_source_search_node_merges_planner_terms_with_effective_structured_local_terms(
    monkeypatch,
):
    agent = RAGAgent(mode="cite", use_cross_encoder=False)
    searcher = CapturingSourceSearcher()
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )
    state = _source_search_state("登录模块在哪里实现")
    state["query_analysis_status"] = "ok"
    state["query_analysis_source_search_terms"] = ["SysLoginService", "LoginController"]

    output = agent._source_search_node(state)

    assert output["source_search_status"] == "ok"
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == [
        "SysLoginService",
        "LoginController",
    ]
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "used"


def test_source_search_node_planner_terms_upgrade_core_logic_source_intent(
    monkeypatch,
):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    searcher = CapturingSourceSearcher()
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )
    state = _source_search_state("RAGService architecture")
    state["original_question"] = "这个项目的核心逻辑在哪里"
    state["query_analysis_status"] = "ok"
    state["query_analysis_source_search_terms"] = ["RAGService"]

    output = agent._source_search_node(state)

    assert output["source_search_status"] == "ok"
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == ["RAGService"]
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "used"


def test_source_search_node_planner_terms_do_not_upgrade_general_location_question(
    monkeypatch,
):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    searcher = CapturingSourceSearcher(status="skipped")
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )
    state = _source_search_state("RAGService architecture")
    state["original_question"] = "这个项目的亮点在哪里"
    state["query_analysis_status"] = "ok"
    state["query_analysis_source_search_terms"] = ["RAGService"]

    output = agent._source_search_node(state)

    assert output["source_search_status"] == "skipped"
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == []
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "skipped"


def test_source_search_node_filters_weak_planner_terms_before_rewrite_scan(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    searcher = SourceCodeSearcher(SourceSearchLimits(max_scanned_files=20))
    agent.source_searcher = searcher
    monkeypatch.setattr(
        searcher,
        "_collect_candidates",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("weak planner terms must not scan")
        ),
    )
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: '{"query": "service implementation", "terms": ["service"]}',
    )
    state = _source_search_state("RAGService implementation")
    state["original_question"] = "Where is the service implemented?"
    state["source_repo_path"] = str(repo)
    state["query_analysis_status"] = "ok"
    state["query_analysis_source_search_terms"] = ["service"]

    output = agent._source_search_node(state)

    assert output["source_search_status"] == "no_query_terms"
    assert "rewrite=empty" in output["messages"][-1].content
    assert "reason=weak_query_terms" in output["messages"][-1].content


def test_source_search_node_salvages_no_matches_with_rewrite(monkeypatch, caplog):
    agent = RAGAgent(mode="fast", use_cross_encoder=False)
    searcher = CapturingSourceSearcher(status=["no_matches", "ok"])
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (
            '{"query": "merchant data scope", '
            '"terms": ["DataScopeAspect", "SecurityUtils"]}'
        ),
    )

    with caplog.at_level(logging.INFO, logger="agents.rag_agent"):
        output = agent._source_search_node(_source_search_state("商家隔离的源码找一下"))

    assert output["source_search_status"] == "ok"
    assert len(searcher.calls) == 2
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "skipped"
    assert searcher.calls[1]["kwargs"]["rewrite_status"] == "salvaged_rewrite"
    assert searcher.calls[1]["kwargs"]["rewrite_terms"] == [
        "DataScopeAspect",
        "SecurityUtils",
    ]
    assert "rag_source_salvage attempted=True strategy=rewrite status=ok" in caplog.text


def test_source_search_node_does_not_salvage_after_used_planner_terms(monkeypatch):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    searcher = CapturingSourceSearcher(status="no_matches")
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )
    state = _source_search_state("RAGService implementation")
    state["original_question"] = "Where is the service implemented?"
    state["query_analysis_status"] = "ok"
    state["query_analysis_source_search_terms"] = ["RAGService"]

    output = agent._source_search_node(state)

    assert output["source_search_status"] == "no_matches"
    assert len(searcher.calls) == 1
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "used"


def test_source_search_node_ignores_planner_terms_for_general_original_question(
    monkeypatch,
):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    searcher = CapturingSourceSearcher(status="skipped")
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )
    state = _source_search_state("RAGService architecture")
    state["original_question"] = "What does this repository do?"
    state["query_analysis_status"] = "ok"
    state["query_analysis_source_search_terms"] = ["RAGService"]

    output = agent._source_search_node(state)

    assert output["source_search_status"] == "skipped"
    assert searcher.calls[0]["kwargs"]["rewritten_question"] == ""
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == []
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "skipped"


def test_source_search_node_ignores_planner_terms_when_local_terms_are_strong(
    monkeypatch,
):
    agent = RAGAgent(mode="smart", use_cross_encoder=False)
    searcher = CapturingSourceSearcher()
    agent.source_searcher = searcher
    monkeypatch.setattr(
        agent,
        "_invoke_llm",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("rewrite not expected")),
    )
    state = _source_search_state("RAGService implementation")
    state["original_question"] = "Where is RAGService implemented?"
    state["query_analysis_status"] = "ok"
    state["query_analysis_source_search_terms"] = ["RepositoryMap"]

    output = agent._source_search_node(state)

    assert output["source_search_status"] == "ok"
    assert searcher.calls[0]["kwargs"]["rewritten_question"] == ""
    assert searcher.calls[0]["kwargs"]["rewrite_terms"] == []
    assert searcher.calls[0]["kwargs"]["rewrite_status"] == "skipped"


def test_source_search_rewrite_parser_deduplicates_and_truncates_terms():
    payload = RAGAgent._parse_source_search_rewrite(
        """
        ```json
        {
          "query": "refund payment service",
          "terms": [
            " refund ",
            "refund",
            "",
            123,
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "payment",
            "extra1",
            "extra2",
            "extra3",
            "extra4",
            "extra5",
            "extra6",
            "extra7",
            "extra8",
            "extra9",
            "extra10"
          ]
        }
        ```
        """
    )

    assert payload["query"] == "refund payment service"
    assert payload["terms"] == [
        "refund",
        "123",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "payment",
        "extra1",
        "extra2",
        "extra3",
        "extra4",
        "extra5",
        "extra6",
        "extra7",
        "extra8",
    ]
    assert payload["queries"] == []


def test_source_search_rewrite_parser_accepts_multi_query_groups():
    payload = RAGAgent._parse_source_search_rewrite(
        """
        {
          "query": "merchant isolation",
          "queries": [
            {
              "name": "business entity",
              "terms": ["business", "merchant", "business"]
            },
            {
              "name": "permission_framework",
              "terms": ["DataScopeAspect", "SecurityUtils"]
            },
            {
              "name": "empty",
              "terms": []
            }
          ]
        }
        """
    )

    assert payload["query"] == "merchant isolation"
    assert payload["terms"] == [
        "business",
        "merchant",
        "DataScopeAspect",
        "SecurityUtils",
    ]
    assert payload["queries"] == [
        {"name": "business_entity", "terms": ["business", "merchant"]},
        {
            "name": "permission_framework",
            "terms": ["DataScopeAspect", "SecurityUtils"],
        },
    ]
