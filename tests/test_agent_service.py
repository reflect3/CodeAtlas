import os

import pytest

from app.models.agents import AgentMode, GenerateRequest
from app.services.agent_service import AgentService


def configure_local_roots(service: AgentService, tmp_path):
    service.wiki_root = str(tmp_path / ".wikis")
    service.repo_root = str(tmp_path / ".repos")
    service.chroma_root = str(tmp_path / ".chroma_dbs")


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
    ]
    for path in paths:
        path.mkdir(parents=True)
        (path / "README.md").write_text("# doc\n", encoding="utf-8")

    result = service.delete_repository_files("owner", "repo")

    assert sorted(result.deleted_paths) == sorted(os.path.abspath(path) for path in paths)
    assert result.missing_paths == []
    assert result.failed_paths == []
    assert all(not path.exists() for path in paths)


def test_delete_repository_files_is_idempotent_when_paths_are_missing(tmp_path):
    service = AgentService()
    configure_local_roots(service, tmp_path)

    result = service.delete_repository_files("owner", "repo")

    assert result.deleted_paths == []
    assert result.failed_paths == []
    assert len(result.missing_paths) == 4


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

    def fail_rmtree(path):
        if path == os.path.abspath(target):
            raise OSError("locked")

    monkeypatch.setattr("app.services.agent_service.shutil.rmtree", fail_rmtree)

    result = service.delete_repository_files("owner", "repo")

    assert result.deleted_paths == []
    assert result.failed_paths == [os.path.abspath(target)]
    assert len(result.missing_paths) == 3
    assert target.exists()
