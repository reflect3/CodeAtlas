import json
import os
import time

import pytest

from app.models.agents import GenerateRequestWrapper
from app.models.generation_tasks import (
    RetryGenerationTaskRequest,
    TaskStage,
    TaskStatus,
)
from app.services.agent_service import AgentService
from app.services.generation_task_service import GenerationTaskService, TaskServiceError


class FakeAgentService(AgentService):
    def __init__(self, tmp_path, *, sleep_seconds: float = 0.0):
        super().__init__()
        self.wiki_root = str(tmp_path / ".wikis")
        self.repo_root = str(tmp_path / ".repos")
        self.chroma_root = str(tmp_path / ".chroma_dbs")
        self.cache_root = str(tmp_path / ".cache")
        self.sleep_seconds = sleep_seconds
        os.makedirs(os.path.join(self.wiki_root, "sub"), exist_ok=True)
        os.makedirs(os.path.join(self.wiki_root, "moe"), exist_ok=True)
        os.makedirs(self.repo_root, exist_ok=True)

    def preprocess_repo(self, request):
        repo_dir = self.artifact_dir_name(request.platform, request.owner, request.repo)
        repo_path = os.path.join(self.repo_root, repo_dir)
        os.makedirs(repo_path, exist_ok=True)
        return True

    def generate_documentation(
        self,
        mode,
        request,
        progress_callback=None,
        wiki_path_override=None,
        url_base=None,
    ):
        if progress_callback:
            progress_callback(
                {
                    "stage": "generate_documentation",
                    "message": "token=secret should be redacted",
                    "progress": 40,
                }
            )
        if self.sleep_seconds:
            time.sleep(self.sleep_seconds)
        repo_dir = self.artifact_dir_name(request.platform, request.owner, request.repo)
        wiki_path = wiki_path_override or os.path.join(
            self.wiki_root,
            mode.value if hasattr(mode, "value") else str(mode),
            repo_dir,
        )
        os.makedirs(wiki_path, exist_ok=True)
        readme_path = os.path.join(wiki_path, "README.md")
        self.preexisting_readme_before_generate = None
        if os.path.exists(readme_path):
            with open(readme_path, encoding="utf-8") as fh:
                self.preexisting_readme_before_generate = fh.read()
        self.last_generate_request = request
        with open(os.path.join(wiki_path, "README.md"), "w", encoding="utf-8") as fh:
            fh.write(f"# {request.owner}/{request.repo}\n")
        return self.get_wiki_info(
            request.owner,
            request.repo,
            mode,
            wiki_path=wiki_path,
            url_base=url_base,
            platform=request.platform,
        )


def make_service(
    tmp_path,
    *,
    max_concurrent_tasks=1,
    queue_size=1,
    sleep_seconds=0.0,
    event_limit=None,
):
    return GenerationTaskService(
        FakeAgentService(tmp_path, sleep_seconds=sleep_seconds),
        max_concurrent_tasks=max_concurrent_tasks,
        queue_size=queue_size,
        event_limit=event_limit,
        persistence_path=str(tmp_path / ".tasks" / "generation_tasks.json"),
    )


def make_wrapper(**overrides):
    request = {
        "owner": "Owner",
        "repo": "Repo",
        "platform": "GitHub",
        "mode": "SMART",
        "branch_mode": "Code",
        "need_update": False,
    }
    request.update(overrides.pop("request", {}))
    return GenerateRequestWrapper(mode=overrides.pop("mode", "SUB"), request=request)


def wait_for_terminal(service: GenerationTaskService, task_id: str, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        detail = service.get_task(task_id)
        if detail.runtime_snapshot.status in {
            TaskStatus.SUCCEEDED,
            TaskStatus.FAILED,
            TaskStatus.CANCELED,
        }:
            return detail
        time.sleep(0.02)
    raise AssertionError("task did not reach a terminal state")


def test_persisted_active_tasks_fail_on_restart(tmp_path):
    service = make_service(tmp_path)
    queued_snapshot = service._build_request_snapshot(
        make_wrapper(request={"repo": "Queued"}),
        source="task_api",
        operation_id="task-queued",
    )
    running_snapshot = service._build_request_snapshot(
        make_wrapper(request={"repo": "Running"}),
        source="task_api",
        operation_id="task-running",
    )
    queued_record = service._new_record(
        "task-queued",
        queued_snapshot,
        status=TaskStatus.QUEUED,
        stage=TaskStage.QUEUED,
        progress=0,
        message="Queued.",
    )
    running_record = service._new_record(
        "task-running",
        running_snapshot,
        status=TaskStatus.RUNNING,
        stage=TaskStage.GENERATE_DOCUMENTATION,
        progress=40,
        message="Running.",
    )
    with service._lock:
        service._store_record_locked(queued_record)
        service._store_record_locked(running_record)
        service._flush_locked(force=True)

    restarted = make_service(tmp_path)

    for task_id in ["task-queued", "task-running"]:
        detail = restarted.get_task(task_id)
        assert detail.runtime_snapshot.status == TaskStatus.FAILED
        assert detail.runtime_snapshot.stage == TaskStage.FAILED
        assert detail.runtime_snapshot.error is not None
        assert detail.runtime_snapshot.error.code == "SERVER_RESTARTED"
        assert detail.runtime_snapshot.error.retryable is True
        events = restarted._tasks[task_id].events
        assert [event.event for event in events[-2:]] == [
            "task_error",
            "task_done",
        ]


def test_corrupt_persistence_file_is_moved_aside(tmp_path):
    tasks_dir = tmp_path / ".tasks"
    tasks_dir.mkdir()
    persistence_path = tasks_dir / "generation_tasks.json"
    persistence_path.write_text("{not json", encoding="utf-8")

    service = make_service(tmp_path)

    assert service.list_tasks().total_tasks == 0
    assert not persistence_path.exists()
    corrupt_files = list(tasks_dir.glob("generation_tasks.corrupt.*.json"))
    assert len(corrupt_files) == 1
    assert corrupt_files[0].read_text(encoding="utf-8") == "{not json"


def test_normalizes_request_keys_and_rejects_invalid_values(tmp_path):
    service = make_service(tmp_path)

    snapshot = service._build_request_snapshot(
        make_wrapper(),
        source="task_api",
        operation_id="task-test",
    )

    assert snapshot.normalized_request.platform == "github"
    assert snapshot.normalized_request.doc_mode == "sub"
    assert snapshot.normalized_request.quality_mode == "smart"
    assert snapshot.normalized_request.analysis_scope == "code"
    assert snapshot.normalized_request.update_strategy == "auto"
    assert snapshot.artifact_key == "github:Owner/Repo:sub"
    assert snapshot.request_key == "github:Owner/Repo:sub:smart:code"

    incremental_snapshot = service._build_request_snapshot(
        make_wrapper(request={"update_strategy": "incremental"}),
        source="task_api",
        operation_id="task-incremental",
    )
    assert incremental_snapshot.normalized_request.update_strategy == "incremental"
    assert (
        incremental_snapshot.request_key
        == "github:Owner/Repo:sub:smart:code:incremental"
    )

    with pytest.raises(TaskServiceError) as exc:
        service._build_request_snapshot(
            make_wrapper(request={"owner": "../bad"}),
            source="task_api",
            operation_id="task-test",
        )
    assert exc.value.error.code == "VALIDATION_ERROR"

    with pytest.raises(TaskServiceError) as exc:
        service._build_request_snapshot(
            make_wrapper(request={"update_strategy": "sometimes"}),
            source="task_api",
            operation_id="task-test",
        )
    assert exc.value.error.code == "VALIDATION_ERROR"
    assert exc.value.error.details["field"] == "update_strategy"


def test_legacy_generate_publishes_from_staging_and_writes_metadata(tmp_path):
    service = make_service(tmp_path)

    data = service.run_legacy_generate(make_wrapper())

    assert data.total_files == 1
    final_path = tmp_path / ".wikis" / "sub" / "github_Owner_Repo"
    metadata_path = final_path / ".codeatlas_wiki.json"
    assert (
        (final_path / "README.md")
        .read_text(encoding="utf-8")
        .startswith("# Owner/Repo")
    )
    assert metadata_path.exists()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["artifact_key"] == "github:Owner/Repo:sub"
    assert metadata["request_key"] == "github:Owner/Repo:sub:smart:code"
    assert metadata["platform"] == "github"
    assert metadata["status"] == "succeeded"
    assert metadata["update_strategy"] == "auto"
    assert metadata["generation_baseline_sha"] is None
    assert metadata["generation_head_sha"] is None
    assert metadata["baseline_advanced"] is True
    assert not (tmp_path / ".wikis" / "sub" / "Owner_Repo").exists()
    assert not (tmp_path / ".wikis" / "sub" / ".backup").exists()


def test_create_task_reuses_legacy_wiki_without_metadata(tmp_path):
    service = make_service(tmp_path)
    legacy_path = tmp_path / ".wikis" / "sub" / "Owner_Repo"
    legacy_path.mkdir(parents=True)
    (legacy_path / "README.md").write_text("# legacy docs\n", encoding="utf-8")

    cached = service.create_task(make_wrapper())

    assert cached.cache_hit is True
    assert cached.task.runtime_snapshot.status == TaskStatus.SUCCEEDED
    wiki_info = cached.task.runtime_snapshot.wiki_info
    assert wiki_info is not None
    assert wiki_info.wiki_path == str(legacy_path)
    assert wiki_info.total_files == 1


def test_gitee_does_not_reuse_github_legacy_cache(tmp_path):
    service = make_service(tmp_path)
    legacy_path = tmp_path / ".wikis" / "sub" / "Owner_Repo"
    legacy_path.mkdir(parents=True)
    (legacy_path / "README.md").write_text("# legacy github docs\n", encoding="utf-8")

    created = service.create_task(
        make_wrapper(request={"platform": "gitee", "need_update": False})
    )
    detail = wait_for_terminal(service, created.task_id)

    assert created.cache_hit is False
    assert detail.runtime_snapshot.status == TaskStatus.SUCCEEDED
    gitee_path = tmp_path / ".wikis" / "sub" / "gitee_Owner_Repo"
    assert gitee_path.exists()
    assert (gitee_path / "README.md").read_text(encoding="utf-8") == "# Owner/Repo\n"
    assert (legacy_path / "README.md").read_text(
        encoding="utf-8"
    ) == "# legacy github docs\n"


def test_cross_platform_artifacts_use_distinct_directories(tmp_path):
    service = make_service(tmp_path)

    service.run_legacy_generate(make_wrapper(request={"need_update": True}))
    service.run_legacy_generate(
        make_wrapper(request={"platform": "gitee", "need_update": True})
    )

    github_wiki = tmp_path / ".wikis" / "sub" / "github_Owner_Repo"
    gitee_wiki = tmp_path / ".wikis" / "sub" / "gitee_Owner_Repo"
    github_repo = tmp_path / ".repos" / "github_Owner_Repo"
    gitee_repo = tmp_path / ".repos" / "gitee_Owner_Repo"

    assert github_wiki.exists()
    assert gitee_wiki.exists()
    assert github_repo.exists()
    assert gitee_repo.exists()
    github_metadata = json.loads(
        (github_wiki / ".codeatlas_wiki.json").read_text(encoding="utf-8")
    )
    gitee_metadata = json.loads(
        (gitee_wiki / ".codeatlas_wiki.json").read_text(encoding="utf-8")
    )
    assert github_metadata["platform"] == "github"
    assert gitee_metadata["platform"] == "gitee"
    assert github_metadata["artifact_key"] == "github:Owner/Repo:sub"
    assert gitee_metadata["artifact_key"] == "gitee:Owner/Repo:sub"


def test_create_task_runs_to_success_and_partial_is_confined(tmp_path):
    service = make_service(tmp_path)

    created = service.create_task(make_wrapper(request={"need_update": True}))
    detail = wait_for_terminal(service, created.task_id)

    assert detail.runtime_snapshot.status == TaskStatus.SUCCEEDED
    assert detail.runtime_snapshot.progress == 100
    assert any("token=***" in log for log in detail.runtime_snapshot.logs)

    partial = service.get_partial_wiki(created.task_id)
    assert partial.total_files == 0

    with pytest.raises(TaskServiceError) as exc:
        service.resolve_partial_file(created.task_id, "../README.md")
    assert exc.value.error.code == "VALIDATION_ERROR"


def test_partial_file_rejects_symlink_outside_staging(tmp_path):
    service = make_service(tmp_path)
    snapshot = service._build_request_snapshot(
        make_wrapper(request={"need_update": True}),
        source="task_api",
        operation_id="task-symlink",
    )
    record = service._new_record(
        "task-symlink",
        snapshot,
        status=TaskStatus.RUNNING,
        stage=TaskStage.GENERATE_DOCUMENTATION,
        progress=50,
        message="Synthetic running task.",
    )
    staging_path = service._staging_path(snapshot)
    os.makedirs(staging_path, exist_ok=True)
    outside = tmp_path / "outside.md"
    outside.write_text("# outside\n", encoding="utf-8")
    symlink_path = os.path.join(staging_path, "leak.md")
    try:
        os.symlink(outside, symlink_path)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")

    with service._lock:
        service._store_record_locked(record)

    with pytest.raises(TaskServiceError) as exc:
        service.resolve_partial_file(record.task_id, "leak.md")
    assert exc.value.error.code == "TASK_NOT_FOUND"


def test_path_inside_rejects_commonpath_value_error(monkeypatch):
    def raise_cross_drive(_paths):
        raise ValueError("Paths don't have the same drive")

    monkeypatch.setattr(os.path, "commonpath", raise_cross_drive)

    assert GenerationTaskService._is_path_inside("C:\\wiki", "D:\\outside") is False


def test_cache_hit_requires_matching_request_key(tmp_path):
    service = make_service(tmp_path)
    service.run_legacy_generate(make_wrapper())

    cached = service.create_task(make_wrapper())
    assert cached.cache_hit is True
    assert cached.task.runtime_snapshot.status == TaskStatus.SUCCEEDED

    not_cached = service.create_task(
        make_wrapper(request={"mode": "fast", "need_update": False})
    )
    detail = wait_for_terminal(service, not_cached.task_id)
    assert not_cached.cache_hit is False
    assert detail.runtime_snapshot.status == TaskStatus.SUCCEEDED


def test_non_auto_update_strategy_bypasses_final_cache(tmp_path):
    service = make_service(tmp_path)
    service.run_legacy_generate(make_wrapper())
    final_readme = tmp_path / ".wikis" / "sub" / "github_Owner_Repo" / "README.md"
    final_readme.write_text("# cached\n", encoding="utf-8")

    created = service.create_task(make_wrapper(request={"update_strategy": "full"}))
    detail = wait_for_terminal(service, created.task_id)

    assert created.cache_hit is False
    assert detail.runtime_snapshot.status == TaskStatus.SUCCEEDED
    assert final_readme.read_text(encoding="utf-8") == "# Owner/Repo\n"
    metadata = json.loads(
        (final_readme.parent / ".codeatlas_wiki.json").read_text(encoding="utf-8")
    )
    assert metadata["update_strategy"] == "full"
    assert metadata["request_key"] == "github:Owner/Repo:sub:smart:code:full"


def test_incremental_update_seeds_staging_from_published_wiki(tmp_path):
    service = make_service(tmp_path)
    service.run_legacy_generate(make_wrapper())
    final_readme = tmp_path / ".wikis" / "sub" / "github_Owner_Repo" / "README.md"
    final_readme.write_text("# published\n", encoding="utf-8")

    created = service.create_task(
        make_wrapper(request={"update_strategy": "incremental"})
    )
    detail = wait_for_terminal(service, created.task_id)

    assert detail.runtime_snapshot.status == TaskStatus.SUCCEEDED
    assert service.agent_service.preexisting_readme_before_generate == "# published\n"
    assert service.agent_service.last_generate_request.update_strategy == "incremental"
    metadata = json.loads(
        (final_readme.parent / ".codeatlas_wiki.json").read_text(encoding="utf-8")
    )
    assert metadata["update_strategy"] == "incremental"
    assert metadata["baseline_advanced"] is True
    assert (final_readme.parent / "changes" / "CHANGE_SUMMARY.md").exists()


def test_moe_incremental_falls_back_to_full_when_prerequisites_are_missing(tmp_path):
    service = make_service(tmp_path)
    service.run_legacy_generate(make_wrapper(mode="MOE"))

    created = service.create_task(
        make_wrapper(mode="MOE", request={"update_strategy": "incremental"})
    )
    detail = wait_for_terminal(service, created.task_id)

    assert detail.runtime_snapshot.status == TaskStatus.SUCCEEDED
    assert service.agent_service.last_generate_request.update_strategy == "full"


def test_moe_incremental_prepare_passes_snapshot_baseline_to_agent_request(
    tmp_path, monkeypatch
):
    service = make_service(tmp_path)
    snapshot = service._build_request_snapshot(
        make_wrapper(mode="MOE", request={"update_strategy": "incremental"}),
        source="task_api",
        operation_id="task-moe-incremental",
    )

    monkeypatch.setattr(
        service,
        "_build_change_snapshot",
        lambda request_snapshot: {
            "can_diff": True,
            "baseline_sha": "wiki-baseline",
            "head_sha": "wiki-head",
        },
    )
    monkeypatch.setattr(
        service,
        "_moe_incremental_ready",
        lambda request_snapshot, change_snapshot: True,
    )
    monkeypatch.setattr(
        service,
        "_seed_staging_from_published_wiki",
        lambda request_snapshot, staging_path: None,
    )

    request = service._prepare_generation_request(snapshot, str(tmp_path / "staging"))

    assert request.update_strategy == "incremental"
    assert request._incremental_baseline_sha == "wiki-baseline"
    assert request._incremental_head_sha == "wiki-head"


def test_analyze_changes_publishes_docs_without_advancing_baseline(tmp_path):
    service = make_service(tmp_path)
    service.run_legacy_generate(make_wrapper(mode="MOE"))
    final_path = tmp_path / ".wikis" / "moe" / "github_Owner_Repo"
    metadata_path = final_path / ".codeatlas_wiki.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["generation_head_sha"] = "baseline-sha"
    metadata["commit_sha"] = "audit-sha"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    (final_path / "README.md").write_text("# existing\n", encoding="utf-8")

    data = service.run_legacy_generate(
        make_wrapper(mode="MOE", request={"update_strategy": "analyze_changes"})
    )

    assert data.total_files >= 4
    assert (final_path / "README.md").read_text(encoding="utf-8") == "# existing\n"
    assert (final_path / "changes" / "CHANGE_SUMMARY.md").exists()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["update_strategy"] == "analyze_changes"
    assert metadata["generation_baseline_sha"] == "baseline-sha"
    assert metadata["generation_head_sha"] == "baseline-sha"
    assert metadata["baseline_advanced"] is False


def test_flat_repo_update_log_feeds_pr_and_release_change_docs(tmp_path):
    service = make_service(tmp_path)
    wiki_path = tmp_path / "wiki"
    wiki_path.mkdir()
    (wiki_path / "repo_update_log.json").write_text(
        json.dumps(
            {
                "pr_number": "123",
                "pr_created_at_date": "2026-05-01T00:00:00Z",
                "pr_merged_at_date": "2026-05-02T00:00:00Z",
                "release_tag_name": "v1.2.3",
                "release_note_created_at_date": "2026-05-03T00:00:00Z",
                "release_note_published_at_date": "2026-05-04T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    update_log = service._read_repo_update_log(str(wiki_path))
    service._write_change_documents(
        str(wiki_path),
        {
            "platform": "github",
            "owner": "Owner",
            "repo": "Repo",
            "doc_mode": "sub",
            "baseline_sha": "base",
            "head_sha": "head",
            "can_diff": True,
            "changed_files": [],
            "commits": [],
            "prs": update_log["prs"],
            "releases": update_log["releases"],
        },
    )

    pr_doc = (wiki_path / "changes" / "PR_IMPACT.md").read_text(encoding="utf-8")
    release_doc = (wiki_path / "changes" / "RELEASE_NOTES.md").read_text(
        encoding="utf-8"
    )
    assert "#123" in pr_doc
    assert "merged: 2026-05-02T00:00:00Z" in pr_doc
    assert "`v1.2.3`" in release_doc
    assert "2026-05-04T00:00:00Z" in release_doc


def test_active_conflict_and_queue_full(tmp_path):
    service = make_service(
        tmp_path, max_concurrent_tasks=1, queue_size=1, sleep_seconds=0.2
    )

    first = service.create_task(make_wrapper(request={"need_update": True}))
    with pytest.raises(TaskServiceError) as exc:
        service.create_task(make_wrapper(request={"need_update": True}))
    assert exc.value.error.code == "TASK_CONFLICT"
    assert exc.value.error.details["existing_task_id"] == first.task_id
    service.create_task(
        make_wrapper(request={"owner": "Owner", "repo": "Other", "need_update": True})
    )

    with pytest.raises(TaskServiceError) as exc:
        service.create_task(
            make_wrapper(
                request={"owner": "Owner", "repo": "Third", "need_update": True}
            )
        )
    assert exc.value.error.code == "TASK_QUEUE_FULL"

    detail = service.cancel_task(first.task_id)[0]
    assert detail.runtime_snapshot.cancel_requested is True
    wait_for_terminal(service, first.task_id)


def test_active_conflict_wins_over_existing_final_cache(tmp_path):
    service = make_service(tmp_path, sleep_seconds=0.4)
    service.run_legacy_generate(make_wrapper())

    active = service.create_task(make_wrapper(request={"need_update": True}))

    with pytest.raises(TaskServiceError) as exc:
        service.create_task(make_wrapper())
    assert exc.value.error.code == "TASK_CONFLICT"
    assert exc.value.error.details["existing_task_id"] == active.task_id

    with pytest.raises(TaskServiceError) as exc:
        service.run_legacy_generate(make_wrapper())
    assert exc.value.error.code == "TASK_CONFLICT"
    assert exc.value.error.details["existing_task_id"] == active.task_id

    service.cancel_task(active.task_id)
    wait_for_terminal(service, active.task_id)


def test_queue_position_updates_are_consistent_and_evented(tmp_path):
    service = make_service(
        tmp_path, max_concurrent_tasks=1, queue_size=3, sleep_seconds=0.4
    )

    running = service.create_task(make_wrapper(request={"need_update": True}))
    second = service.create_task(
        make_wrapper(request={"owner": "Owner", "repo": "Second", "need_update": True})
    )
    third = service.create_task(
        make_wrapper(request={"owner": "Owner", "repo": "Third", "need_update": True})
    )

    assert service.get_task(running.task_id).runtime_snapshot.queue_position is None
    assert service.get_task(second.task_id).runtime_snapshot.queue_position == 1
    assert service.get_task(third.task_id).runtime_snapshot.queue_position == 2
    listed = {task.task_id: task for task in service.list_tasks(limit=10).tasks}
    assert listed[second.task_id].runtime_snapshot.queue_position == 1
    assert listed[third.task_id].runtime_snapshot.queue_position == 2

    canceled, status_code = service.cancel_task(second.task_id)

    assert status_code == 200
    assert canceled.runtime_snapshot.status == TaskStatus.CANCELED
    assert service.get_task(third.task_id).runtime_snapshot.queue_position == 1
    _, third_events, _, _, _ = service.get_events_since(third.task_id, 0)
    queue_updates = [event for event in third_events if event.event == "task_update"]
    assert queue_updates
    assert queue_updates[-1].data["queue_position"] == 1
    assert queue_updates[-1].data["status"] == TaskStatus.QUEUED.value

    service.cancel_task(running.task_id)
    wait_for_terminal(service, running.task_id)
    wait_for_terminal(service, third.task_id)


def test_running_cancel_is_accepted_once_and_terminal_cancel_is_idempotent(tmp_path):
    service = make_service(tmp_path, sleep_seconds=0.4)
    created = service.create_task(make_wrapper(request={"need_update": True}))

    detail, status_code = service.cancel_task(created.task_id)
    repeated, repeated_status_code = service.cancel_task(created.task_id)

    assert status_code == 202
    assert detail.runtime_snapshot.status == TaskStatus.RUNNING
    assert repeated_status_code in {200, 202}
    if repeated_status_code == 202:
        assert repeated.runtime_snapshot.cancel_requested is True
    else:
        assert repeated.runtime_snapshot.status == TaskStatus.CANCELED

    terminal = wait_for_terminal(service, created.task_id)
    assert terminal.runtime_snapshot.status == TaskStatus.CANCELED
    canceled_again, canceled_again_status = service.cancel_task(created.task_id)
    assert canceled_again_status == 200
    assert canceled_again.runtime_snapshot.status == TaskStatus.CANCELED


def test_succeeded_and_failed_tasks_do_not_allow_cancel(tmp_path):
    service = make_service(tmp_path)
    succeeded = service.create_task(make_wrapper(request={"need_update": True}))
    wait_for_terminal(service, succeeded.task_id)

    with pytest.raises(TaskServiceError) as exc:
        service.cancel_task(succeeded.task_id)
    assert exc.value.error.code == "TASK_ALREADY_TERMINAL"

    failed_snapshot = service._build_request_snapshot(
        make_wrapper(request={"owner": "Owner", "repo": "Bad", "need_update": True}),
        source="task_api",
        operation_id="task-failed",
    )
    failed_record = service._new_record(
        "task-failed",
        failed_snapshot,
        status=TaskStatus.FAILED,
        stage=TaskStage.FAILED,
        progress=35,
        message="Synthetic failure.",
    )
    with service._lock:
        service._store_record_locked(failed_record)

    with pytest.raises(TaskServiceError) as exc:
        service.cancel_task(failed_record.task_id)
    assert exc.value.error.code == "TASK_ALREADY_TERMINAL"


def test_delete_task_history_removes_terminal_record_and_persists(tmp_path):
    service = make_service(tmp_path)
    snapshot = service._build_request_snapshot(
        make_wrapper(request={"owner": "Owner", "repo": "Failed", "need_update": True}),
        source="task_api",
        operation_id="task-delete",
    )
    failed_record = service._new_record(
        "task-delete",
        snapshot,
        status=TaskStatus.FAILED,
        stage=TaskStage.FAILED,
        progress=20,
        message="Synthetic failure.",
    )
    with service._lock:
        service._store_record_locked(failed_record)
        service._flush_locked(force=True)

    deleted = service.delete_task_history(failed_record.task_id)

    assert deleted.task_id == failed_record.task_id
    assert service.list_tasks(limit=10).total_tasks == 0
    with pytest.raises(TaskServiceError) as exc:
        service.get_task(failed_record.task_id)
    assert exc.value.error.code == "TASK_NOT_FOUND"

    payload = json.loads(
        (tmp_path / ".tasks" / "generation_tasks.json").read_text(encoding="utf-8")
    )
    assert payload["tasks"] == []


def test_delete_task_history_removes_orphaned_repo_clone_paths(tmp_path):
    service = make_service(tmp_path)
    snapshot = service._build_request_snapshot(
        make_wrapper(request={"owner": "Owner", "repo": "Failed", "need_update": True}),
        source="task_api",
        operation_id="task-delete",
    )
    failed_record = service._new_record(
        "task-delete",
        snapshot,
        status=TaskStatus.FAILED,
        stage=TaskStage.FAILED,
        progress=20,
        message="Synthetic failure.",
    )
    cleanup_paths = [
        tmp_path / ".repos" / "github_Owner_Failed",
        tmp_path / ".repos" / "Owner_Failed",
        tmp_path / ".chroma_dbs" / "github_Owner_Failed",
        tmp_path / ".chroma_dbs" / "Owner_Failed",
        tmp_path / ".cache" / "github_Owner_Failed",
        tmp_path / ".cache" / "Owner_Failed",
    ]
    for path in cleanup_paths:
        path.mkdir(parents=True)
        (path / "README.md").write_text("# clone\n", encoding="utf-8")

    with service._lock:
        service._store_record_locked(failed_record)
        service._flush_locked(force=True)

    service.delete_task_history(failed_record.task_id)

    assert all(not path.exists() for path in cleanup_paths)


def test_delete_task_history_keeps_repo_clone_when_published_wiki_exists(tmp_path):
    service = make_service(tmp_path)
    created = service.create_task(make_wrapper(request={"need_update": True}))
    wait_for_terminal(service, created.task_id)
    repo_path = tmp_path / ".repos" / "github_Owner_Repo"

    service.delete_task_history(created.task_id)

    assert repo_path.exists()
    assert (tmp_path / ".wikis" / "sub" / "github_Owner_Repo").exists()


def test_delete_task_history_keeps_repo_clone_when_other_task_references_repo(tmp_path):
    service = make_service(tmp_path)
    first_snapshot = service._build_request_snapshot(
        make_wrapper(request={"owner": "Owner", "repo": "Shared", "need_update": True}),
        source="task_api",
        operation_id="task-delete",
    )
    second_snapshot = service._build_request_snapshot(
        make_wrapper(
            mode="MOE",
            request={"owner": "Owner", "repo": "Shared", "need_update": True},
        ),
        source="task_api",
        operation_id="task-keep",
    )
    first_record = service._new_record(
        "task-delete",
        first_snapshot,
        status=TaskStatus.FAILED,
        stage=TaskStage.FAILED,
        progress=20,
        message="Synthetic failure.",
    )
    second_record = service._new_record(
        "task-keep",
        second_snapshot,
        status=TaskStatus.CANCELED,
        stage=TaskStage.CANCELED,
        progress=0,
        message="Synthetic cancel.",
    )
    repo_path = tmp_path / ".repos" / "github_Owner_Shared"
    repo_path.mkdir(parents=True)
    (repo_path / "README.md").write_text("# clone\n", encoding="utf-8")

    with service._lock:
        service._store_record_locked(first_record)
        service._store_record_locked(second_record)
        service._flush_locked(force=True)

    service.delete_task_history(first_record.task_id)

    assert repo_path.exists()


def test_delete_repository_task_history_removes_all_terminal_repo_records(tmp_path):
    service = make_service(tmp_path)
    failed_snapshot = service._build_request_snapshot(
        make_wrapper(request={"owner": "Owner", "repo": "Repo", "need_update": True}),
        source="task_api",
        operation_id="task-failed",
    )
    succeeded_snapshot = service._build_request_snapshot(
        make_wrapper(
            mode="MOE",
            request={"owner": "Owner", "repo": "Repo", "need_update": True},
        ),
        source="task_api",
        operation_id="task-succeeded",
    )
    other_snapshot = service._build_request_snapshot(
        make_wrapper(request={"owner": "Owner", "repo": "Other", "need_update": True}),
        source="task_api",
        operation_id="task-other",
    )
    failed_record = service._new_record(
        "task-failed",
        failed_snapshot,
        status=TaskStatus.FAILED,
        stage=TaskStage.FAILED,
        progress=20,
        message="Synthetic failure.",
    )
    succeeded_record = service._new_record(
        "task-succeeded",
        succeeded_snapshot,
        status=TaskStatus.SUCCEEDED,
        stage=TaskStage.SUCCEEDED,
        progress=100,
        message="Synthetic success.",
    )
    other_record = service._new_record(
        "task-other",
        other_snapshot,
        status=TaskStatus.CANCELED,
        stage=TaskStage.CANCELED,
        progress=0,
        message="Synthetic cancel.",
    )
    with service._lock:
        service._store_record_locked(failed_record)
        service._store_record_locked(succeeded_record)
        service._store_record_locked(other_record)
        service._flush_locked(force=True)

    deleted_ids = service.delete_repository_task_history(
        "Owner", "Repo", platform="github"
    )

    assert deleted_ids == ["task-failed", "task-succeeded"]
    listed_ids = [task.task_id for task in service.list_tasks(limit=10).tasks]
    assert listed_ids == ["task-other"]
    payload = json.loads(
        (tmp_path / ".tasks" / "generation_tasks.json").read_text(encoding="utf-8")
    )
    assert [task["task_id"] for task in payload["tasks"]] == ["task-other"]


def test_delete_repository_task_history_rejects_active_repo_records(tmp_path):
    service = make_service(tmp_path, sleep_seconds=0.4)
    active = service.create_task(make_wrapper(request={"need_update": True}))

    with pytest.raises(TaskServiceError) as exc:
        service.delete_repository_task_history("Owner", "Repo", platform="github")

    assert exc.value.error.code == "TASK_DELETE_NOT_ALLOWED"
    assert exc.value.error.details["active_task_ids"] == [active.task_id]

    service.cancel_task(active.task_id)
    wait_for_terminal(service, active.task_id)


def test_delete_task_history_rejects_active_records(tmp_path):
    service = make_service(tmp_path, sleep_seconds=0.4)
    active = service.create_task(make_wrapper(request={"need_update": True}))

    with pytest.raises(TaskServiceError) as exc:
        service.delete_task_history(active.task_id)
    assert exc.value.error.code == "TASK_DELETE_NOT_ALLOWED"

    service.cancel_task(active.task_id)
    wait_for_terminal(service, active.task_id)


def test_retry_only_failed_or_canceled_and_preserves_artifact_identity(tmp_path):
    service = make_service(
        tmp_path, max_concurrent_tasks=1, queue_size=2, sleep_seconds=0.4
    )

    blocker = service.create_task(
        make_wrapper(request={"owner": "Owner", "repo": "Blocker", "need_update": True})
    )
    queued = service.create_task(
        make_wrapper(request={"owner": "Owner", "repo": "Queued", "need_update": True})
    )
    canceled, _ = service.cancel_task(queued.task_id)
    assert canceled.runtime_snapshot.status == TaskStatus.CANCELED

    retried = service.retry_task(
        queued.task_id,
        RetryGenerationTaskRequest(
            need_update=True,
            quality_mode="fast",
            analysis_scope="repo",
            agent_max_workers=7,
            log=True,
        ),
    )
    new_req = retried.task.request_snapshot.normalized_request
    old_req = canceled.request_snapshot.normalized_request

    assert retried.task_id != queued.task_id
    assert retried.task.request_snapshot.retry_of_task_id == queued.task_id
    assert (new_req.platform, new_req.owner, new_req.repo, new_req.doc_mode) == (
        old_req.platform,
        old_req.owner,
        old_req.repo,
        old_req.doc_mode,
    )
    assert new_req.quality_mode == "fast"
    assert new_req.analysis_scope == "repo"
    assert new_req.update_strategy == "auto"
    assert new_req.agent_max_workers == 7
    assert new_req.log is True
    assert (
        retried.task.request_snapshot.artifact_key
        == canceled.request_snapshot.artifact_key
    )
    assert (
        retried.task.request_snapshot.request_key == "github:Owner/Queued:sub:fast:repo"
    )

    service.cancel_task(blocker.task_id)
    wait_for_terminal(service, blocker.task_id)
    wait_for_terminal(service, retried.task_id)

    succeeded = service.create_task(
        make_wrapper(
            request={"owner": "Owner", "repo": "Succeeded", "need_update": True}
        )
    )
    wait_for_terminal(service, succeeded.task_id)
    with pytest.raises(TaskServiceError) as exc:
        service.retry_task(succeeded.task_id)
    assert exc.value.error.code == "TASK_RETRY_NOT_ALLOWED"


def test_retry_can_override_update_strategy(tmp_path):
    service = make_service(tmp_path)
    failed_snapshot = service._build_request_snapshot(
        make_wrapper(request={"owner": "Owner", "repo": "Retry", "need_update": True}),
        source="task_api",
        operation_id="task-failed",
    )
    failed_record = service._new_record(
        "task-failed",
        failed_snapshot,
        status=TaskStatus.FAILED,
        stage=TaskStage.FAILED,
        progress=20,
        message="Synthetic failure.",
    )
    with service._lock:
        service._store_record_locked(failed_record)

    retried = service.retry_task(
        "task-failed",
        RetryGenerationTaskRequest(update_strategy="analyze_changes"),
    )

    assert (
        retried.task.request_snapshot.normalized_request.update_strategy
        == "analyze_changes"
    )
    assert (
        retried.task.request_snapshot.request_key
        == "github:Owner/Retry:sub:smart:code:analyze_changes"
    )
    wait_for_terminal(service, retried.task_id)


def test_recent_logs_are_truncated_and_replay_gap_sends_snapshot(tmp_path):
    service = make_service(tmp_path, event_limit=3)
    snapshot = service._build_request_snapshot(
        make_wrapper(request={"owner": "Owner", "repo": "Logs", "need_update": True}),
        source="task_api",
        operation_id="task-logs",
    )
    record = service._new_record(
        "task-logs",
        snapshot,
        status=TaskStatus.RUNNING,
        stage=TaskStage.WAITING,
        progress=1,
        message="Task started.",
    )
    with service._lock:
        service._store_record_locked(record)

    for index in range(60):
        service._update_progress(
            record,
            stage=service._map_agent_stage("generate_documentation"),
            progress=20,
            message=f"log line {index}",
        )

    detail = service.get_task(record.task_id)
    assert detail.logs_truncated is True
    assert len(detail.recent_logs) == 50
    assert detail.recent_logs[0] == "log line 10"

    snapshot, events, replay_gap, min_retained_seq, latest_seq = (
        service.get_events_since(record.task_id, 1)
    )
    assert snapshot.queue_position is None
    assert replay_gap is True
    assert min_retained_seq > 1
    assert latest_seq == record.runtime_snapshot.seq
    assert len(events) == 3
