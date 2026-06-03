import logging
import subprocess

import pytest

from utils import repo as repo_utils


def test_clone_repo_uses_size_preflight_shallow_clone_and_timeout(
    tmp_path, monkeypatch
):
    calls = []

    def fake_size(platform, owner, repo, timeout_seconds):
        assert (platform, owner, repo, timeout_seconds) == (
            "github",
            "owner",
            "repo",
            9,
        )
        return 512

    def fake_run(command, *, check, timeout):
        calls.append((command, check, timeout))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(repo_utils, "_get_remote_repo_size_kb", fake_size)
    monkeypatch.setattr(subprocess, "run", fake_run)

    dest = tmp_path / "repo"
    assert repo_utils.clone_repo(
        "github",
        "owner",
        "repo",
        str(dest),
        depth=1,
        timeout_seconds=9,
        max_size_mb=1,
        low_speed_limit_bps=512,
        low_speed_time_seconds=5,
    )

    assert calls == [
        (
            [
                "git",
                "-c",
                "http.lowSpeedLimit=512",
                "-c",
                "http.lowSpeedTime=5",
                "clone",
                "--depth",
                "1",
                "--single-branch",
                "https://github.com/owner/repo.git",
                str(dest),
            ],
            True,
            9,
        )
    ]


def test_clone_repo_rejects_repositories_over_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(
        repo_utils,
        "_get_remote_repo_size_kb",
        lambda platform, owner, repo, timeout_seconds: 2048,
    )

    def fail_run(*args, **kwargs):
        raise AssertionError("git clone should not run when size preflight fails")

    monkeypatch.setattr(subprocess, "run", fail_run)

    with pytest.raises(ValueError, match="exceeding the configured limit"):
        repo_utils.clone_repo(
            "github",
            "owner",
            "large",
            str(tmp_path / "large"),
            timeout_seconds=9,
            max_size_mb=1,
        )


def test_clone_repo_allows_unavailable_remote_size_with_warning(
    tmp_path, monkeypatch, caplog
):
    calls = []

    monkeypatch.setattr(
        repo_utils,
        "_get_remote_repo_size_kb",
        lambda platform, owner, repo, timeout_seconds: None,
    )

    def fake_run(command, *, check, timeout):
        calls.append((command, check, timeout))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    dest = tmp_path / "repo"
    with caplog.at_level(logging.WARNING, logger="utils.repo"):
        assert repo_utils.clone_repo(
            "gitee",
            "owner",
            "repo",
            str(dest),
            timeout_seconds=9,
            max_size_mb=1,
        )

    assert calls == [
        (
            [
                "git",
                "-c",
                "http.lowSpeedLimit=1024",
                "-c",
                "http.lowSpeedTime=30",
                "clone",
                "--depth",
                "1",
                "--single-branch",
                "https://gitee.com/owner/repo.git",
                str(dest),
            ],
            True,
            9,
        )
    ]
    assert "Repository size is unavailable for gitee:owner/repo" in caplog.text


def test_clone_repo_allows_api_response_without_size_with_warning(
    tmp_path, monkeypatch, caplog
):
    request_calls = []
    run_calls = []

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"full_name": "owner/repo"}

    def fake_get(url, *, headers, timeout):
        request_calls.append((url, headers, timeout))
        return FakeResponse()

    def fake_run(command, *, check, timeout):
        run_calls.append((command, check, timeout))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(repo_utils.CONFIG, "get_token", lambda platform: None)
    monkeypatch.setattr(repo_utils.requests, "get", fake_get)
    monkeypatch.setattr(subprocess, "run", fake_run)

    dest = tmp_path / "repo"
    with caplog.at_level(logging.WARNING, logger="utils.repo"):
        assert repo_utils.clone_repo(
            "gitee",
            "owner",
            "repo",
            str(dest),
            timeout_seconds=9,
            max_size_mb=1,
        )

    assert request_calls == [("https://gitee.com/api/v5/repos/owner/repo", {}, 9)]
    assert run_calls
    assert run_calls[0][0][-2:] == ["https://gitee.com/owner/repo.git", str(dest)]
    assert "Repository size is unavailable for gitee:owner/repo" in caplog.text


@pytest.mark.parametrize(
    ("owner", "repo"),
    [
        ("../owner", "repo"),
        ("owner", "repo/../../metadata"),
        ("owner", "repo.git?url=http://127.0.0.1"),
        ("owner", ""),
    ],
)
def test_clone_repo_rejects_unsafe_repository_parts_before_network(
    tmp_path, monkeypatch, owner, repo
):
    def fail_size(*args, **kwargs):
        raise AssertionError("repository size preflight should not run")

    def fail_run(*args, **kwargs):
        raise AssertionError("git clone should not run")

    monkeypatch.setattr(repo_utils, "_get_remote_repo_size_kb", fail_size)
    monkeypatch.setattr(subprocess, "run", fail_run)

    with pytest.raises(ValueError, match="Invalid repository"):
        repo_utils.clone_repo(
            "github",
            owner,
            repo,
            str(tmp_path / "repo"),
            timeout_seconds=9,
            max_size_mb=1,
        )


def test_pull_repo_uses_timeout_and_network_options(tmp_path, monkeypatch):
    calls = []

    def fake_run(command, *, check, timeout):
        calls.append((command, check, timeout))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    dest = tmp_path / "repo"
    dest.mkdir()
    assert repo_utils.pull_repo(
        "github",
        "owner",
        "repo",
        str(dest),
        timeout_seconds=7,
        low_speed_limit_bps=256,
        low_speed_time_seconds=3,
    )

    assert calls == [
        (
            [
                "git",
                "-c",
                "http.lowSpeedLimit=256",
                "-c",
                "http.lowSpeedTime=3",
                "-C",
                str(dest),
                "pull",
            ],
            True,
            7,
        )
    ]
