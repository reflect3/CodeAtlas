import os
import shutil

os.environ["DEBUG"] = "false"

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.agents import (
    get_agent_service,
    get_generation_task_service,
    router as agents_router,
)
from app.services.agent_service import AgentService
from app.services.generation_task_service import TaskServiceError


class FakeTaskService:
    def __init__(self, repo_deleted_task_ids=None):
        self.deleted_task_ids = []
        self.deleted_repository_calls = []
        self.repo_deleted_task_ids = list(repo_deleted_task_ids or [])

    def _sanitize_enum(self, value, choices, field_name):
        normalized = str(value).lower()
        if normalized not in choices:
            raise TaskServiceError(
                "VALIDATION_ERROR",
                f"Invalid {field_name}.",
                http_status=422,
                retryable=False,
            )
        return normalized

    def get_active_conflict(self, owner, repo, doc_mode, platform=None):
        return None

    def delete_task_history(self, task_id):
        self.deleted_task_ids.append(task_id)
        return {
            "task_id": task_id,
            "request_snapshot": {},
            "runtime_snapshot": {},
            "recent_logs": [],
            "logs_truncated": False,
        }

    def delete_repository_task_history(self, owner, repo, platform=None):
        self.deleted_repository_calls.append((owner, repo, platform))
        return list(self.repo_deleted_task_ids)


def configure_local_roots(service: AgentService, tmp_path):
    service.wiki_root = str(tmp_path / ".wikis")
    service.repo_root = str(tmp_path / ".repos")
    service.chroma_root = str(tmp_path / ".chroma_dbs")
    service.cache_root = str(tmp_path / ".cache")


def make_client(agent_service: AgentService, task_service=None) -> TestClient:
    task_service = task_service or FakeTaskService()
    app = FastAPI()
    app.include_router(agents_router, prefix="/agents")
    app.dependency_overrides[get_agent_service] = lambda: agent_service
    app.dependency_overrides[get_generation_task_service] = lambda: task_service
    return TestClient(app)


def test_delete_repository_endpoint_removes_docs_clone_and_indexes(tmp_path):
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

    response = make_client(service).delete("/agents/wikis/owner/repo?mode=sub")

    assert response.status_code == 200
    payload = response.json()
    assert payload["code"] == 200
    assert sorted(payload["data"]["deleted_paths"]) == sorted(
        os.path.abspath(path) for path in paths
    )
    assert payload["data"]["failed_paths"] == []
    assert payload["data"]["deleted_task_ids"] == []
    assert all(not path.exists() for path in paths)


def test_delete_repository_endpoint_removes_terminal_task_history(tmp_path):
    service = AgentService()
    configure_local_roots(service, tmp_path)
    task_service = FakeTaskService(repo_deleted_task_ids=["task-old", "task-failed"])

    repo_dir = "owner_repo"
    wiki_path = tmp_path / ".wikis" / "sub" / repo_dir
    wiki_path.mkdir(parents=True)
    (wiki_path / "README.md").write_text("# doc\n", encoding="utf-8")

    response = make_client(service, task_service).delete("/agents/wikis/owner/repo")

    assert response.status_code == 200
    payload = response.json()
    assert payload["data"]["deleted_task_ids"] == ["task-old", "task-failed"]
    assert task_service.deleted_repository_calls == [("owner", "repo", "github")]


def test_delete_task_history_endpoint_delegates_to_task_service(tmp_path):
    service = AgentService()
    configure_local_roots(service, tmp_path)
    task_service = FakeTaskService()

    response = make_client(service, task_service).delete("/agents/tasks/task-123")

    assert response.status_code == 200
    payload = response.json()
    assert payload["code"] == 200
    assert payload["data"]["task_id"] == "task-123"
    assert task_service.deleted_task_ids == ["task-123"]


def test_get_wiki_endpoint_uses_platform_directory(tmp_path):
    service = AgentService()
    configure_local_roots(service, tmp_path)

    legacy_path = tmp_path / ".wikis" / "sub" / "owner_repo"
    gitee_path = tmp_path / ".wikis" / "sub" / "gitee_owner_repo"
    legacy_path.mkdir(parents=True)
    gitee_path.mkdir(parents=True)
    (legacy_path / "README.md").write_text("# github legacy\n", encoding="utf-8")
    (gitee_path / "README.md").write_text("# gitee docs\n", encoding="utf-8")

    response = make_client(service).get(
        "/agents/wikis/owner/repo?mode=sub&platform=gitee"
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["code"] == 200
    assert payload["data"]["total_files"] == 1
    assert "/wikis/sub/gitee_owner_repo/README.md" in payload["data"]["files"][0]["url"]


def test_delete_repository_endpoint_for_gitee_leaves_github_legacy_docs(tmp_path):
    service = AgentService()
    configure_local_roots(service, tmp_path)

    legacy_path = tmp_path / ".wikis" / "sub" / "owner_repo"
    gitee_path = tmp_path / ".wikis" / "sub" / "gitee_owner_repo"
    legacy_path.mkdir(parents=True)
    gitee_path.mkdir(parents=True)
    (legacy_path / "README.md").write_text("# github legacy\n", encoding="utf-8")
    (gitee_path / "README.md").write_text("# gitee docs\n", encoding="utf-8")

    response = make_client(service).delete(
        "/agents/wikis/owner/repo?mode=sub&platform=gitee"
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["code"] == 200
    assert os.path.abspath(gitee_path) in payload["data"]["deleted_paths"]
    assert legacy_path.exists()
    assert not gitee_path.exists()


def test_delete_repository_endpoint_succeeds_when_cache_cleanup_fails(
    tmp_path, monkeypatch
):
    service = AgentService()
    configure_local_roots(service, tmp_path)

    repo_dir = "owner_repo"
    wiki_path = tmp_path / ".wikis" / "sub" / repo_dir
    cache_path = tmp_path / ".cache" / repo_dir
    for path in [wiki_path, cache_path]:
        path.mkdir(parents=True)
        (path / "README.md").write_text("# doc\n", encoding="utf-8")

    real_rmtree = shutil.rmtree

    def fail_cache_rmtree(path, *args, **kwargs):
        if os.path.abspath(path) == os.path.abspath(cache_path):
            raise OSError("locked")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr("app.services.agent_service.shutil.rmtree", fail_cache_rmtree)

    response = make_client(service).delete("/agents/wikis/owner/repo?mode=sub")

    assert response.status_code == 200
    payload = response.json()
    assert payload["code"] == 200
    assert os.path.abspath(wiki_path) in payload["data"]["deleted_paths"]
    assert payload["data"]["failed_paths"] == [os.path.abspath(cache_path)]
    assert not wiki_path.exists()
    assert cache_path.exists()


def test_delete_repository_endpoint_fails_when_repo_cleanup_fails(
    tmp_path, monkeypatch
):
    service = AgentService()
    configure_local_roots(service, tmp_path)

    repo_dir = "owner_repo"
    repo_path = tmp_path / ".repos" / repo_dir
    repo_path.mkdir(parents=True)
    (repo_path / "README.md").write_text("# clone\n", encoding="utf-8")

    real_rmtree = shutil.rmtree

    def fail_repo_rmtree(path, *args, **kwargs):
        if os.path.abspath(path) == os.path.abspath(repo_path):
            raise OSError("locked")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr("app.services.agent_service.shutil.rmtree", fail_repo_rmtree)

    response = make_client(service).delete("/agents/wikis/owner/repo?mode=sub")

    assert response.status_code == 500
    payload = response.json()
    assert payload["code"] == 500
    assert payload["message"] == "Failed to delete required repository artifacts."
    assert payload["data"]["failed_paths"] == [os.path.abspath(repo_path)]
    assert repo_path.exists()


def test_delete_repository_endpoint_fails_when_wiki_cleanup_fails(
    tmp_path, monkeypatch
):
    service = AgentService()
    configure_local_roots(service, tmp_path)

    repo_dir = "owner_repo"
    wiki_path = tmp_path / ".wikis" / "sub" / repo_dir
    wiki_path.mkdir(parents=True)
    (wiki_path / "README.md").write_text("# doc\n", encoding="utf-8")

    def fail_wiki_rmtree(path, *args, **kwargs):
        if os.path.abspath(path) == os.path.abspath(wiki_path):
            raise OSError("locked")

    monkeypatch.setattr("app.services.agent_service.shutil.rmtree", fail_wiki_rmtree)

    response = make_client(service).delete("/agents/wikis/owner/repo?mode=sub")

    assert response.status_code == 500
    payload = response.json()
    assert payload["code"] == 500
    assert payload["data"]["failed_paths"] == [os.path.abspath(wiki_path)]
    assert wiki_path.exists()


def test_legacy_generate_endpoint_runs_blocking_work_in_threadpool(
    tmp_path, monkeypatch
):
    service = AgentService()
    configure_local_roots(service, tmp_path)
    task_service = FakeTaskService()
    wrapper_seen = []

    def fake_run_legacy_generate(wrapper):
        wrapper_seen.append(wrapper)
        return {
            "owner": wrapper.request.owner,
            "repo": wrapper.request.repo,
            "wiki_path": "wiki",
            "wiki_url": "/wikis/sub/github_owner_repo",
            "files": [],
            "total_files": 0,
        }

    async def fake_run_in_threadpool(func, *args, **kwargs):
        assert func is fake_run_legacy_generate
        return func(*args, **kwargs)

    task_service.run_legacy_generate = fake_run_legacy_generate
    monkeypatch.setattr(
        "app.api.agents.run_in_threadpool",
        fake_run_in_threadpool,
    )

    response = make_client(service, task_service).post(
        "/agents/generate",
        json={"mode": "sub", "request": {"owner": "owner", "repo": "repo"}},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["code"] == 200
    assert payload["data"]["owner"] == "owner"
    assert len(wrapper_seen) == 1
