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
