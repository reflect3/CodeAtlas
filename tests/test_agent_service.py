import os
import stat
import sys
import types

import pytest

from app.models.agents import AgentMode, GenerateRequest
from app.services.agent_service import AgentService


def configure_local_roots(service: AgentService, tmp_path):
    service.wiki_root = str(tmp_path / ".wikis")
    service.repo_root = str(tmp_path / ".repos")
    service.chroma_root = str(tmp_path / ".chroma_dbs")
    service.cache_root = str(tmp_path / ".cache")


def test_check_existing_wiki_ignores_empty_directory(tmp_path):
    service = AgentService()
    configure_local_roots(service, tmp_path)

    wiki_path = tmp_path / ".wikis" / "sub" / "mcp-router_mcp-router"
    wiki_path.mkdir(parents=True)

    request = GenerateRequest(owner="mcp-router", repo="mcp-router")

    assert service.check_existing_wiki(request, AgentMode.SUB) is None


def test_check_existing_wiki_returns_existing_files(tmp_path):
    service = AgentService()
    configure_local_roots(service, tmp_path)

    wiki_path = tmp_path / ".wikis" / "sub" / "mcp-router_mcp-router"
    wiki_path.mkdir(parents=True)
    (wiki_path / "README.md").write_text("# mcp-router\n", encoding="utf-8")

    request = GenerateRequest(owner="mcp-router", repo="mcp-router")

    wiki_info = service.check_existing_wiki(request, AgentMode.SUB)

    assert wiki_info is not None
    assert wiki_info.total_files == 1


def test_check_existing_wiki_prefers_platform_directory(tmp_path):
    service = AgentService()
    configure_local_roots(service, tmp_path)

    legacy_path = tmp_path / ".wikis" / "sub" / "mcp-router_mcp-router"
    platform_path = tmp_path / ".wikis" / "sub" / "github_mcp-router_mcp-router"
    legacy_path.mkdir(parents=True)
    platform_path.mkdir(parents=True)
    (legacy_path / "README.md").write_text("# legacy\n", encoding="utf-8")
    (platform_path / "README.md").write_text("# platform\n", encoding="utf-8")

    request = GenerateRequest(owner="mcp-router", repo="mcp-router")

    wiki_info = service.check_existing_wiki(request, AgentMode.SUB)

    assert wiki_info is not None
    assert wiki_info.wiki_path == str(platform_path)


def test_gitee_wiki_does_not_use_github_legacy_directory(tmp_path):
    service = AgentService()
    configure_local_roots(service, tmp_path)

    wiki_path = tmp_path / ".wikis" / "sub" / "owner_repo"
    wiki_path.mkdir(parents=True)
    (wiki_path / "README.md").write_text("# github legacy\n", encoding="utf-8")

    request = GenerateRequest(owner="owner", repo="repo", platform="gitee")

    assert service.check_existing_wiki(request, AgentMode.SUB) is None


def test_list_wikis_ignores_empty_directories(tmp_path):
    service = AgentService()
    configure_local_roots(service, tmp_path)

    empty_wiki_path = tmp_path / ".wikis" / "sub" / "stale_repo"
    empty_wiki_path.mkdir(parents=True)

    assert service.list_wikis().total_wikis == 0


def test_delete_repository_files_removes_all_local_paths(tmp_path):
    service = AgentService()
    configure_local_roots(service, tmp_path)

    repo_dir = "owner_repo"
    paths = [
        tmp_path / ".wikis" / "sub" / repo_dir,
        tmp_path / ".wikis" / "moe" / repo_dir,
        tmp_path / ".repos" / repo_dir,
        tmp_path / ".chroma_dbs" / repo_dir,
        tmp_path / ".cache" / repo_dir,
    ]
    for path in paths:
        path.mkdir(parents=True)
        (path / "README.md").write_text("# doc\n", encoding="utf-8")

    result = service.delete_repository_files("owner", "repo")

    assert sorted(result.deleted_paths) == sorted(
        os.path.abspath(path) for path in paths
    )
    assert result.missing_paths == []
    assert result.failed_paths == []
    assert all(not path.exists() for path in paths)


def test_delete_repository_files_removes_readonly_git_pack_files(tmp_path):
    service = AgentService()
    configure_local_roots(service, tmp_path)

    repo_path = tmp_path / ".repos" / "owner_repo"
    pack_path = repo_path / ".git" / "objects" / "pack" / "pack-test.pack"
    pack_path.parent.mkdir(parents=True)
    pack_path.write_text("pack", encoding="utf-8")
    pack_path.chmod(stat.S_IREAD)

    result = service.delete_repository_files("owner", "repo")

    assert os.path.abspath(repo_path) in result.deleted_paths
    assert result.failed_paths == []
    assert not repo_path.exists()


def test_delete_repository_files_for_gitee_leaves_github_legacy_paths(tmp_path):
    service = AgentService()
    configure_local_roots(service, tmp_path)

    legacy_path = tmp_path / ".wikis" / "sub" / "owner_repo"
    gitee_path = tmp_path / ".wikis" / "sub" / "gitee_owner_repo"
    legacy_path.mkdir(parents=True)
    gitee_path.mkdir(parents=True)
    (legacy_path / "README.md").write_text("# github legacy\n", encoding="utf-8")
    (gitee_path / "README.md").write_text("# gitee docs\n", encoding="utf-8")

    result = service.delete_repository_files("owner", "repo", platform="gitee")

    assert os.path.abspath(gitee_path) in result.deleted_paths
    assert legacy_path.exists()
    assert not gitee_path.exists()


def test_delete_repository_files_is_idempotent_when_paths_are_missing(tmp_path):
    service = AgentService()
    configure_local_roots(service, tmp_path)

    result = service.delete_repository_files("owner", "repo")

    assert result.deleted_paths == []
    assert result.failed_paths == []
    assert len(result.missing_paths) == 5


@pytest.mark.parametrize(
    ("owner", "repo"),
    [
        ("", "repo"),
        ("owner", ""),
        ("..", "repo"),
        ("owner", "../repo"),
        ("owner/name", "repo"),
        ("owner", "repo\\name"),
        ("owner name", "repo"),
    ],
)
def test_delete_repository_files_rejects_invalid_repo_parts(tmp_path, owner, repo):
    service = AgentService()
    configure_local_roots(service, tmp_path)

    with pytest.raises(ValueError):
        service.delete_repository_files(owner, repo)


def test_safe_join_rejects_paths_outside_allowed_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()

    with pytest.raises(ValueError):
        AgentService._safe_join(str(root), "..", "outside")


def test_delete_repository_files_reports_failed_paths(tmp_path, monkeypatch):
    service = AgentService()
    configure_local_roots(service, tmp_path)

    target = tmp_path / ".wikis" / "sub" / "owner_repo"
    target.mkdir(parents=True)
    (target / "README.md").write_text("# doc\n", encoding="utf-8")

    def fail_rmtree(path, *args, **kwargs):
        if path == os.path.abspath(target):
            raise OSError("locked")

    monkeypatch.setattr("app.services.agent_service.shutil.rmtree", fail_rmtree)

    result = service.delete_repository_files("owner", "repo")

    assert result.deleted_paths == []
    assert result.failed_paths == [os.path.abspath(target)]
    assert len(result.missing_paths) == 4
    assert target.exists()


def test_moe_cached_generation_populates_staging_from_published_wiki(
    tmp_path, monkeypatch
):
    class FakeMoeAgent:
        calls = []

        def __init__(self, **kwargs):
            self.wiki_path = kwargs["wiki_path"]

        def generate(self, allow_incremental=True, mode="fast"):
            self.calls.append(
                {
                    "wiki_path": self.wiki_path,
                    "allow_incremental": allow_incremental,
                    "mode": mode,
                }
            )
            return {"status": "cached"}

    service = AgentService()
    configure_local_roots(service, tmp_path)
    published = tmp_path / ".wikis" / "moe" / "github_owner_repo"
    published.mkdir(parents=True)
    (published / "README.md").write_text("# published\n", encoding="utf-8")
    (published / ".codeatlas_wiki.json").write_text("{}", encoding="utf-8")
    (published / ".backup").mkdir()
    (published / ".backup" / "old.md").write_text("# old\n", encoding="utf-8")
    staging = tmp_path / ".wikis" / "moe" / ".staging" / "task" / "github_owner_repo"

    fake_module = types.ModuleType("agents.moe_agent.moe_agent")
    fake_module.MoeAgent = FakeMoeAgent
    monkeypatch.setitem(sys.modules, "agents.moe_agent.moe_agent", fake_module)

    service._generate_with_moe(
        GenerateRequest(
            owner="owner",
            repo="repo",
            platform="github",
            need_update=False,
            mode="smart",
        ),
        wiki_path_override=str(staging),
    )

    assert (staging / "README.md").read_text(encoding="utf-8") == "# published\n"
    assert not (staging / ".codeatlas_wiki.json").exists()
    assert not (staging / ".backup").exists()
    assert FakeMoeAgent.calls == [
        {
            "wiki_path": str(staging),
            "allow_incremental": True,
            "mode": "smart",
        }
    ]


def test_moe_full_strategy_disables_incremental_and_skips_cache_copy(
    tmp_path, monkeypatch
):
    class FakeMoeAgent:
        calls = []

        def __init__(self, **kwargs):
            self.wiki_path = kwargs["wiki_path"]

        def generate(self, allow_incremental=True, mode="fast"):
            self.calls.append(
                {
                    "wiki_path": self.wiki_path,
                    "allow_incremental": allow_incremental,
                    "mode": mode,
                }
            )
            return {"status": "done"}

    service = AgentService()
    configure_local_roots(service, tmp_path)
    published = tmp_path / ".wikis" / "moe" / "github_owner_repo"
    published.mkdir(parents=True)
    (published / "README.md").write_text("# published\n", encoding="utf-8")
    staging = tmp_path / ".wikis" / "moe" / ".staging" / "task" / "github_owner_repo"

    fake_module = types.ModuleType("agents.moe_agent.moe_agent")
    fake_module.MoeAgent = FakeMoeAgent
    monkeypatch.setitem(sys.modules, "agents.moe_agent.moe_agent", fake_module)

    service._generate_with_moe(
        GenerateRequest(
            owner="owner",
            repo="repo",
            platform="github",
            need_update=False,
            update_strategy="full",
            mode="smart",
        ),
        wiki_path_override=str(staging),
    )

    assert not (staging / "README.md").exists()
    assert FakeMoeAgent.calls == [
        {
            "wiki_path": str(staging),
            "allow_incremental": False,
            "mode": "smart",
        }
    ]


def test_moe_incremental_passes_baseline_overrides_to_agent(tmp_path, monkeypatch):
    class FakeMoeAgent:
        calls = []

        def __init__(self, **kwargs):
            self.wiki_path = kwargs["wiki_path"]

        def generate(
            self,
            allow_incremental=True,
            mode="fast",
            incremental_baseline_sha=None,
            incremental_head_sha=None,
        ):
            self.calls.append(
                {
                    "wiki_path": self.wiki_path,
                    "allow_incremental": allow_incremental,
                    "mode": mode,
                    "incremental_baseline_sha": incremental_baseline_sha,
                    "incremental_head_sha": incremental_head_sha,
                }
            )
            return {"status": "done"}

    service = AgentService()
    configure_local_roots(service, tmp_path)
    staging = tmp_path / ".wikis" / "moe" / ".staging" / "task" / "github_owner_repo"

    fake_module = types.ModuleType("agents.moe_agent.moe_agent")
    fake_module.MoeAgent = FakeMoeAgent
    monkeypatch.setitem(sys.modules, "agents.moe_agent.moe_agent", fake_module)

    request = GenerateRequest(
        owner="owner",
        repo="repo",
        platform="github",
        need_update=False,
        update_strategy="incremental",
        mode="smart",
    )
    request._incremental_baseline_sha = "wiki-baseline"
    request._incremental_head_sha = "wiki-head"

    service._generate_with_moe(request, wiki_path_override=str(staging))

    assert FakeMoeAgent.calls == [
        {
            "wiki_path": str(staging),
            "allow_incremental": True,
            "mode": "smart",
            "incremental_baseline_sha": "wiki-baseline",
            "incremental_head_sha": "wiki-head",
        }
    ]


def test_moe_need_update_true_keeps_legacy_full_generation_behavior(
    tmp_path, monkeypatch
):
    class FakeMoeAgent:
        calls = []

        def __init__(self, **kwargs):
            self.wiki_path = kwargs["wiki_path"]

        def generate(self, allow_incremental=True, mode="fast"):
            self.calls.append({"allow_incremental": allow_incremental, "mode": mode})
            return {"status": "done"}

    service = AgentService()
    configure_local_roots(service, tmp_path)
    fake_module = types.ModuleType("agents.moe_agent.moe_agent")
    fake_module.MoeAgent = FakeMoeAgent
    monkeypatch.setitem(sys.modules, "agents.moe_agent.moe_agent", fake_module)

    service._generate_with_moe(
        GenerateRequest(
            owner="owner",
            repo="repo",
            platform="github",
            need_update=True,
            mode="fast",
        ),
        wiki_path_override=str(tmp_path / ".wikis" / "moe" / ".staging" / "task"),
    )

    assert FakeMoeAgent.calls == [{"allow_incremental": False, "mode": "fast"}]
