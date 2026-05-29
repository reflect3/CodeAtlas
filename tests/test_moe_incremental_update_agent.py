import json
from pathlib import Path

from agents.moe_agent import incremental_update_agent as incremental_module
from agents.moe_agent.incremental_update_agent import IncrementalUpdateAgent


def make_incremental_agent(tmp_path):
    agent = IncrementalUpdateAgent.__new__(IncrementalUpdateAgent)
    agent.owner = "owner"
    agent.repo_name = "repo"
    agent.platform = "github"
    agent.repo_path = tmp_path / "repo"
    agent.cache_path = tmp_path / "cache"
    agent.cache_path.mkdir(parents=True)
    agent.baseline_sha_override = None
    agent.head_sha_override = None
    agent.incremental_change_threshold = 600
    return agent


def test_baseline_override_comes_from_wiki_metadata_snapshot(tmp_path):
    agent = make_incremental_agent(tmp_path)
    agent.baseline_sha_override = "wiki-baseline"
    agent.head_sha_override = "wiki-head"
    (agent.cache_path / "repo_info.json").write_text(
        json.dumps({"commits": [{"sha": "cache-baseline", "date": "old"}]}),
        encoding="utf-8",
    )

    baseline = agent._load_baseline()
    can_update, info = agent.can_update_incrementally()

    assert baseline["sha"] == "wiki-baseline"
    assert can_update is True
    assert info["old_sha"] == "wiki-baseline"
    assert info["new_sha"] == "wiki-head"


def test_get_changed_files_keeps_added_and_renamed_changes_for_mapping(
    tmp_path, monkeypatch
):
    agent = make_incremental_agent(tmp_path)
    (agent.cache_path / "selected_files.json").write_text(
        json.dumps({"files": ["src/api/old.py", "src/core/main.py"]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        incremental_module,
        "git_diff_name_status",
        lambda repo_path, baseline_sha: [
            {"status": "A", "filename": "src/api/new.py"},
            {
                "status": "R",
                "filename": "src/api/router.py",
                "old_filename": "src/api/old.py",
            },
            {"status": "D", "filename": "src/core/main.py"},
            {"status": "M", "filename": "src/other/outside.py"},
        ],
    )
    monkeypatch.setattr(
        incremental_module,
        "git_diff_multiple_files",
        lambda repo_path, baseline_sha, filepaths: {
            filepath: {"changes": 3, "diff": f"diff {filepath}"}
            for filepath in filepaths
        },
    )

    changes = agent._get_changed_files("base")

    assert [item["status"] for item in changes["changed_files"]] == ["A", "R", "D"]
    assert {item["filename"] for item in changes["changed_files"]} == {
        "src/api/new.py",
        "src/api/router.py",
        "src/core/main.py",
    }
    assert changes["stats"]["added"] == 1
    assert changes["stats"]["renamed"] == 1
    assert changes["stats"]["deleted"] == 1


def test_structural_changes_update_effective_module_files(tmp_path):
    agent = make_incremental_agent(tmp_path)
    module_structure = {
        "modules": [
            {
                "name": "api",
                "files": ["src/api/old.py", "src/api/view.py"],
                "is_core": False,
            },
            {"name": "core", "files": ["src/core/main.py"], "is_core": False},
        ]
    }
    (agent.cache_path / "module_structure.json").write_text(
        json.dumps(module_structure), encoding="utf-8"
    )

    affected = agent._analyze_affected_modules(
        {
            "changed_files": [
                {"status": "A", "filename": "src/api/new.py"},
                {
                    "status": "R",
                    "filename": "src/api/router.py",
                    "old_filename": "src/api/view.py",
                },
                {"status": "D", "filename": "src/core/main.py"},
            ],
            "file_diffs": {
                "src/api/new.py": {"changes": 8, "diff": "new"},
                "src/api/router.py": {"changes": 4, "diff": "rename"},
            },
        }
    )

    dirty_by_name = {
        module_info["module_name"]: module_info
        for module_info in affected["dirty_modules"]
    }

    assert dirty_by_name["api"]["force_full_regeneration"] is True
    assert dirty_by_name["api"]["module_files"] == [
        "src/api/new.py",
        "src/api/old.py",
        "src/api/router.py",
    ]
    assert "src/api/view.py" not in dirty_by_name["api"]["module_files"]
    assert dirty_by_name["core"]["force_full_regeneration"] is True
    assert dirty_by_name["core"]["module_files"] == []


def test_update_module_docs_uses_effective_files_and_forces_full_regeneration(
    tmp_path,
):
    class DummyModuleDocAgent:
        def __init__(self):
            self.refreshed = []
            self.generated = []

        def refresh_module_analysis(self, module_name, files, force=False):
            self.refreshed.append((module_name, files, force))

        def get_module_doc_path(self, module_name):
            path = Path(tmp_path) / f"{module_name}.md"
            path.write_text("# existing\n", encoding="utf-8")
            return path

        def update_module_doc_incremental(self, module, changed_details):
            raise AssertionError("structural changes must not use incremental edit")

        def generate_module_doc(self, module):
            self.generated.append(module)
            return {"module_name": module["name"], "status": "success"}

    agent = make_incremental_agent(tmp_path)
    agent.module_doc_agent = DummyModuleDocAgent()
    dirty_module = {
        "module_name": "api",
        "module": {"name": "api", "files": ["src/api/old.py"]},
        "module_files": ["src/api/new.py"],
        "changed_details": [{"filename": "src/api/new.py", "status": "A"}],
        "total_changes": 1,
        "force_full_regeneration": True,
    }

    results = agent._update_module_docs([dirty_module], max_workers=1)

    assert results == [{"module_name": "api", "status": "success"}]
    assert agent.module_doc_agent.refreshed == [("api", ["src/api/new.py"], True)]
    assert agent.module_doc_agent.generated == [
        {"name": "api", "files": ["src/api/new.py"]}
    ]


def test_refresh_selected_files_tracks_structural_changes(tmp_path):
    agent = make_incremental_agent(tmp_path)
    selected_files_path = agent.cache_path / "selected_files.json"
    selected_files_path.write_text(
        json.dumps({"files": ["src/api/old.py", "src/core/main.py"]}),
        encoding="utf-8",
    )

    agent._refresh_selected_files_for_changes(
        {
            "changed_files": [
                {"status": "A", "filename": "src/api/new.py"},
                {
                    "status": "R",
                    "filename": "src/api/router.py",
                    "old_filename": "src/api/old.py",
                },
                {"status": "D", "filename": "src/core/main.py"},
            ]
        }
    )

    selected_data = json.loads(selected_files_path.read_text(encoding="utf-8"))
    assert selected_data["files"] == ["src/api/new.py", "src/api/router.py"]
