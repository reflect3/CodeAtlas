from typing import List, Optional
from datetime import datetime, timezone
import json
import logging
import os
import re
import shutil
import stat
import time
from urllib.parse import quote

from app.models.agents import (
    GenerateRequest,
    GenerateResponseData,
    FileInfo,
    WikiItem,
    ListWikisResponseData,
    AgentMode,
    DeleteRepoResponseData,
)


logger = logging.getLogger(__name__)


def _elapsed_ms(started_at: float) -> int:
    return max(0, int((time.monotonic() - started_at) * 1000))


class AgentService:
    _SAFE_REPO_PART = re.compile(r"^[A-Za-z0-9_.-]+$")
    WIKI_METADATA_FILENAME = ".codeatlas_wiki.json"
    DEFAULT_PLATFORM = "github"
    SUPPORTED_PLATFORMS = {"github", "gitee"}

    def __init__(self):
        self.wiki_root = "./.wikis"
        self.repo_root = "./.repos"
        self.chroma_root = "./.chroma_dbs"
        self.cache_root = "./.cache"
        # Create subdirectories for different modes
        os.makedirs(os.path.join(self.wiki_root, "sub"), exist_ok=True)
        os.makedirs(os.path.join(self.wiki_root, "moe"), exist_ok=True)

    def check_existing_wiki(
        self, request: GenerateRequest, mode: AgentMode | str
    ) -> Optional[GenerateResponseData]:
        # Check for existing wiki documentation based on request and mode
        if request.need_update:
            return None
        wiki_info = self.get_wiki_info(
            request.owner, request.repo, mode, platform=request.platform
        )
        if wiki_info and wiki_info.total_files > 0:
            return wiki_info
        return None

    def get_wiki_info(
        self,
        owner: str,
        repo: str,
        mode: AgentMode | str,
        wiki_path: Optional[str] = None,
        url_base: Optional[str] = None,
        platform: Optional[str] = None,
    ) -> Optional[GenerateResponseData]:
        # Get existing wiki information if available, based on mode
        self._validate_repo_part(owner, "owner")
        self._validate_repo_part(repo, "repo")
        platform = self._normalize_platform(platform)
        mode_str = mode.value if isinstance(mode, AgentMode) else str(mode)
        if mode_str not in {"sub", "moe"}:
            raise ValueError("Invalid documentation mode.")
        wiki_dir = self.artifact_dir_name(platform, owner, repo)
        legacy_wiki_dir = self.legacy_artifact_dir_name(owner, repo)
        if not wiki_path:
            wiki_path = os.path.join(self.wiki_root, mode_str, wiki_dir)
            if platform == self.DEFAULT_PLATFORM and not os.path.exists(wiki_path):
                legacy_path = os.path.join(self.wiki_root, mode_str, legacy_wiki_dir)
                if os.path.exists(legacy_path):
                    wiki_path = legacy_path

        if not os.path.exists(wiki_path):
            return None

        resolved_wiki_dir = os.path.basename(os.path.abspath(wiki_path))
        wiki_url = url_base or f"/wikis/{mode_str}/{resolved_wiki_dir}"
        files = self.get_wiki_files(wiki_path, owner, repo, mode_str, url_base=wiki_url)

        return GenerateResponseData(
            owner=owner,
            repo=repo,
            wiki_path=wiki_path,
            wiki_url=wiki_url,
            files=files,
            total_files=len(files),
        )

    def get_wiki_files(
        self,
        wiki_path: str,
        owner: str,
        repo: str,
        mode_str: str = "",
        url_base: Optional[str] = None,
    ) -> List[FileInfo]:
        # Retrieve list of files in the wiki directory
        files = []
        if not os.path.exists(wiki_path):
            return files

        for root, dirs, filenames in os.walk(wiki_path):
            for filename in filenames:
                if filename == self.WIKI_METADATA_FILENAME:
                    continue
                file_path = os.path.join(root, filename)
                rel_path = os.path.relpath(file_path, wiki_path)
                rel_url_path = rel_path.replace(os.sep, "/")
                file_size = os.path.getsize(file_path)

                # Generate URL path with mode prefix
                if url_base:
                    url_path = f"{url_base.rstrip('/')}/{quote(rel_url_path)}"
                elif mode_str:
                    url_path = f"/wikis/{mode_str}/{owner}_{repo}/{quote(rel_url_path)}"
                else:
                    url_path = f"/wikis/{owner}_{repo}/{quote(rel_url_path)}"

                files.append(
                    FileInfo(name=filename, path=rel_path, url=url_path, size=file_size)
                )

        return files

    def preprocess_repo(self, request: GenerateRequest) -> bool:
        # Preprocess the repository for documentation generation
        started_at = time.monotonic()
        repo_dir = self.artifact_dir_name(request.platform, request.owner, request.repo)
        repo_path = os.path.join(self.repo_root, repo_dir)
        logger.info(
            "仓库预处理开始：platform=%s owner=%s repo=%s repo_dir=%s",
            request.platform,
            request.owner,
            request.repo,
            repo_dir,
        )

        try:
            from utils.repo import clone_repo, pull_repo

            cloned = clone_repo(
                platform=request.platform,
                owner=request.owner,
                repo=request.repo,
                dest=repo_path,
            )
            if cloned:
                logger.info(
                    "仓库克隆完成：platform=%s owner=%s repo=%s duration_ms=%s",
                    request.platform,
                    request.owner,
                    request.repo,
                    _elapsed_ms(started_at),
                )
                print(
                    f"[AgentService] Cloned repository {request.platform}:{request.owner}/{request.repo} to {repo_path}."
                )
            else:
                logger.info(
                    "仓库已存在，准备拉取更新：platform=%s owner=%s repo=%s",
                    request.platform,
                    request.owner,
                    request.repo,
                )
                print(
                    f"[AgentService] Repository already exists at {repo_path}. Pulling latest changes..."
                )
                pulled = pull_repo(
                    platform=request.platform,
                    owner=request.owner,
                    repo=request.repo,
                    dest=repo_path,
                )
                if pulled:
                    logger.info(
                        "仓库拉取完成：platform=%s owner=%s repo=%s duration_ms=%s",
                        request.platform,
                        request.owner,
                        request.repo,
                        _elapsed_ms(started_at),
                    )
                    print(
                        f"[AgentService] Pulled latest changes for {request.platform}:{request.owner}/{request.repo}."
                    )
        except Exception as e:
            logger.exception(
                "仓库预处理失败：platform=%s owner=%s repo=%s duration_ms=%s",
                request.platform,
                request.owner,
                request.repo,
                _elapsed_ms(started_at),
            )
            # throw exception to upper layer
            raise RuntimeError(
                f"Failed to preprocess repository for {request.platform}:{request.owner}/{request.repo}: {e}"
            ) from e

        return True

    def delete_repository_files(
        self, owner: str, repo: str, platform: Optional[str] = None
    ) -> DeleteRepoResponseData:
        """Delete generated docs, cloned repo, and RAG indexes for a repository.

        The operation is idempotent: paths that are already gone are reported as
        missing instead of raising an error.
        """
        self._validate_repo_part(owner, "owner")
        self._validate_repo_part(repo, "repo")
        platform = self._normalize_platform(platform)

        repo_dir = self.artifact_dir_name(platform, owner, repo)
        legacy_repo_dir = self.legacy_artifact_dir_name(owner, repo)
        platform_targets = [
            self._safe_join(self.wiki_root, "sub", repo_dir),
            self._safe_join(self.wiki_root, "moe", repo_dir),
            self._safe_join(self.repo_root, repo_dir),
            self._safe_join(self.chroma_root, repo_dir),
            self._safe_join(self.cache_root, repo_dir),
        ]
        targets = platform_targets
        if platform == self.DEFAULT_PLATFORM and legacy_repo_dir != repo_dir:
            legacy_targets = [
                self._safe_join(self.wiki_root, "sub", legacy_repo_dir),
                self._safe_join(self.wiki_root, "moe", legacy_repo_dir),
                self._safe_join(self.repo_root, legacy_repo_dir),
                self._safe_join(self.chroma_root, legacy_repo_dir),
                self._safe_join(self.cache_root, legacy_repo_dir),
            ]
            if not any(os.path.lexists(path) for path in platform_targets):
                targets = legacy_targets
            else:
                targets = platform_targets + [
                    path for path in legacy_targets if os.path.lexists(path)
                ]

        deleted_paths: List[str] = []
        missing_paths: List[str] = []
        failed_paths: List[str] = []

        for path in targets:
            if not os.path.lexists(path):
                missing_paths.append(path)
                continue

            try:
                self._remove_path(path)
                deleted_paths.append(path)
            except OSError:
                failed_paths.append(path)

        return DeleteRepoResponseData(
            owner=owner,
            repo=repo,
            deleted_paths=deleted_paths,
            missing_paths=missing_paths,
            failed_paths=failed_paths,
        )

    def _validate_repo_part(self, value: str, field_name: str) -> None:
        if not value or value in {".", ".."} or ".." in value:
            raise ValueError(f"Invalid repository {field_name}.")
        if "/" in value or "\\" in value:
            raise ValueError(f"Invalid repository {field_name}.")
        if not self._SAFE_REPO_PART.fullmatch(value):
            raise ValueError(f"Invalid repository {field_name}.")

    @classmethod
    def _normalize_platform(cls, platform: Optional[str]) -> str:
        normalized = str(platform or cls.DEFAULT_PLATFORM).lower()
        if normalized not in cls.SUPPORTED_PLATFORMS:
            raise ValueError("Invalid repository platform.")
        return normalized

    @staticmethod
    def legacy_artifact_dir_name(owner: str, repo: str) -> str:
        return f"{owner}_{repo}"

    @staticmethod
    def _remove_readonly_and_retry(func, path: str, exc_info) -> None:
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
        except OSError:
            raise

    @classmethod
    def _remove_path(cls, path: str) -> None:
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path, onerror=cls._remove_readonly_and_retry)
            return
        try:
            os.chmod(path, stat.S_IWRITE)
        except OSError:
            pass
        os.remove(path)

    @classmethod
    def artifact_dir_name(cls, platform: Optional[str], owner: str, repo: str) -> str:
        platform = cls._normalize_platform(platform)
        return f"{platform}_{owner}_{repo}"

    def _parse_wiki_dir_name(self, name: str) -> tuple[str, str, str] | None:
        parts = name.split("_", 2)
        if len(parts) == 3 and parts[0] in self.SUPPORTED_PLATFORMS:
            return parts[0], parts[1], parts[2]

        legacy_parts = name.split("_", 1)
        if len(legacy_parts) == 2:
            return self.DEFAULT_PLATFORM, legacy_parts[0], legacy_parts[1]
        return None

    def _read_wiki_metadata_if_valid(self, wiki_path: str) -> dict:
        metadata_path = os.path.join(wiki_path, self.WIKI_METADATA_FILENAME)
        if not os.path.isfile(metadata_path):
            return {}
        try:
            with open(metadata_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _safe_join(root: str, *parts: str) -> str:
        root_abs = os.path.abspath(root)
        target = os.path.abspath(os.path.join(root_abs, *parts))

        try:
            common = os.path.commonpath([root_abs, target])
        except ValueError as exc:
            raise ValueError("Resolved delete path is outside allowed roots.") from exc

        if common != root_abs or target == root_abs:
            raise ValueError("Resolved delete path is outside allowed roots.")

        return target

    def generate_documentation(
        self,
        mode: AgentMode | str,
        request: GenerateRequest,
        progress_callback=None,
        wiki_path_override: Optional[str] = None,
        url_base: Optional[str] = None,
    ) -> GenerateResponseData:
        """Generate documentation using the specified agent mode."""
        from config import CONFIG

        started_at = time.monotonic()
        CONFIG.display()

        # Dispatch to specific agent method based on mode
        mode_str = mode.value if isinstance(mode, AgentMode) else str(mode)
        logger.info(
            "文档生成开始：mode=%s platform=%s owner=%s repo=%s update_strategy=%s need_update=%s wiki_override=%s",
            mode_str,
            request.platform,
            request.owner,
            request.repo,
            request.update_strategy,
            request.need_update,
            bool(wiki_path_override),
        )
        if mode_str == AgentMode.SUB.value:
            self._generate_with_sub(request, progress_callback, wiki_path_override)
        elif mode_str == AgentMode.MOE.value:
            self._generate_with_moe(request, progress_callback, wiki_path_override)
        else:
            logger.warning("文档生成模式无效：mode=%s", mode)
            raise ValueError(f"Unknown agent mode: {mode}")

        # Unified response generation
        repo_dir = self.artifact_dir_name(request.platform, request.owner, request.repo)
        wiki_path = wiki_path_override or os.path.join(
            self.wiki_root, mode_str, repo_dir
        )
        wiki_url = url_base or f"/wikis/{mode_str}/{repo_dir}"
        files = self.get_wiki_files(
            wiki_path, request.owner, request.repo, mode_str, url_base=wiki_url
        )
        logger.info(
            "文档生成完成：mode=%s platform=%s owner=%s repo=%s total_files=%s duration_ms=%s",
            mode_str,
            request.platform,
            request.owner,
            request.repo,
            len(files),
            _elapsed_ms(started_at),
        )

        return GenerateResponseData(
            owner=request.owner,
            repo=request.repo,
            wiki_path=wiki_path,
            wiki_url=wiki_url,
            files=files,
            total_files=len(files),
        )

    def _generate_with_sub(
        self,
        request: GenerateRequest,
        progress_callback=None,
        wiki_path_override: Optional[str] = None,
    ) -> None:
        """Generate documentation using ParentGraphBuilder (sub_graph)."""
        started_at = time.monotonic()
        date = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        # Set wiki_root_path to include mode subdirectory
        wiki_root_path = (
            os.path.dirname(wiki_path_override)
            if wiki_path_override
            else os.path.join(self.wiki_root, "sub")
        )
        repo_dir = self.artifact_dir_name(request.platform, request.owner, request.repo)

        inputs = {
            "owner": request.owner,
            "repo": request.repo,
            "platform": request.platform,
            "mode": request.mode,
            "max_workers": request.max_workers,
            "date": date,
            "log": request.log,
            "repo_root_path": self.repo_root,
            "wiki_root_path": wiki_root_path,
            "repo_dirname": repo_dir,
        }
        config = {"configurable": {"thread_id": f"wiki-generation-{date}"}}

        from agents.sub_graph.parent import ParentGraphBuilder

        parent_graph_builder = ParentGraphBuilder(branch_mode=request.branch_mode)
        logger.info(
            "SUB 文档生成开始：platform=%s owner=%s repo=%s branch_mode=%s mode=%s max_workers=%s streaming=%s",
            request.platform,
            request.owner,
            request.repo,
            (
                request.branch_mode.value
                if hasattr(request.branch_mode, "value")
                else request.branch_mode
            ),
            request.mode,
            request.max_workers,
            bool(progress_callback),
        )

        if progress_callback:
            parent_graph_builder.stream(
                inputs=inputs,
                progress_callback=progress_callback,
                config=config,
                count_time=True,
            )
        else:
            parent_graph_builder.run(inputs=inputs, config=config, count_time=True)
        logger.info(
            "SUB 文档生成完成：platform=%s owner=%s repo=%s duration_ms=%s",
            request.platform,
            request.owner,
            request.repo,
            _elapsed_ms(started_at),
        )

    def _generate_with_moe(
        self,
        request: GenerateRequest,
        progress_callback=None,
        wiki_path_override: Optional[str] = None,
    ) -> None:
        """Generate documentation using MoeAgent."""
        started_at = time.monotonic()
        # Set wiki_path to include mode subdirectory
        repo_dir = self.artifact_dir_name(request.platform, request.owner, request.repo)
        wiki_path = wiki_path_override or os.path.join(self.wiki_root, "moe", repo_dir)

        from agents.moe_agent.moe_agent import MoeAgent

        moe_agent = MoeAgent(
            owner=request.owner,
            repo_name=request.repo,
            platform=request.platform,
            repo_identifier=repo_dir,
            repo_path=os.path.join(self.repo_root, repo_dir),
            wiki_path=wiki_path,
        )

        allow_incremental = self._allow_moe_incremental(request)
        incremental_kwargs = {}
        baseline_sha = getattr(request, "_incremental_baseline_sha", None)
        head_sha = getattr(request, "_incremental_head_sha", None)
        if baseline_sha:
            incremental_kwargs["incremental_baseline_sha"] = baseline_sha
        if head_sha:
            incremental_kwargs["incremental_head_sha"] = head_sha
        logger.info(
            "MOE 文档生成开始：platform=%s owner=%s repo=%s allow_incremental=%s update_strategy=%s mode=%s baseline=%s head=%s streaming=%s",
            request.platform,
            request.owner,
            request.repo,
            allow_incremental,
            request.update_strategy,
            request.mode,
            baseline_sha[:12] if isinstance(baseline_sha, str) else None,
            head_sha[:12] if isinstance(head_sha, str) else None,
            bool(progress_callback),
        )
        if progress_callback:
            moe_agent.stream(
                allow_incremental=allow_incremental,
                progress_callback=progress_callback,
                mode=request.mode,
                **incremental_kwargs,
            )
        else:
            moe_agent.generate(
                allow_incremental=allow_incremental,
                mode=request.mode,
                **incremental_kwargs,
            )

        if not wiki_path_override or self._has_non_empty_markdown(wiki_path):
            logger.info(
                "MOE 文档生成完成：platform=%s owner=%s repo=%s duration_ms=%s",
                request.platform,
                request.owner,
                request.repo,
                _elapsed_ms(started_at),
            )
            return
        if request.need_update or request.update_strategy != "auto":
            logger.warning(
                "MOE staging 为空且不允许自动复用/回退：platform=%s owner=%s repo=%s update_strategy=%s need_update=%s",
                request.platform,
                request.owner,
                request.repo,
                request.update_strategy,
                request.need_update,
            )
            return

        for published_path in self._candidate_published_wiki_paths(request, "moe"):
            if os.path.abspath(published_path) == os.path.abspath(wiki_path):
                continue
            if self._has_non_empty_markdown(published_path):
                self._copy_wiki_contents(published_path, wiki_path)
                logger.info(
                    "MOE staging 为空，已复用已发布 wiki：platform=%s owner=%s repo=%s duration_ms=%s",
                    request.platform,
                    request.owner,
                    request.repo,
                    _elapsed_ms(started_at),
                )
                return

        logger.warning(
            "MOE staging 为空且无可复用 wiki，回退全量生成：platform=%s owner=%s repo=%s",
            request.platform,
            request.owner,
            request.repo,
        )
        if progress_callback:
            moe_agent.stream(
                allow_incremental=False,
                progress_callback=progress_callback,
                mode=request.mode,
            )
        else:
            moe_agent.generate(
                allow_incremental=False,
                mode=request.mode,
            )
        logger.info(
            "MOE 回退全量生成完成：platform=%s owner=%s repo=%s duration_ms=%s",
            request.platform,
            request.owner,
            request.repo,
            _elapsed_ms(started_at),
        )

    def _allow_moe_incremental(self, request: GenerateRequest) -> bool:
        if request.update_strategy == "incremental":
            return True
        if request.update_strategy in {"full", "analyze_changes"}:
            return False
        return not request.need_update

    def _candidate_published_wiki_paths(
        self, request: GenerateRequest, mode_str: str
    ) -> List[str]:
        repo_dir = self.artifact_dir_name(request.platform, request.owner, request.repo)
        paths = [os.path.join(self.wiki_root, mode_str, repo_dir)]
        if self._normalize_platform(request.platform) == self.DEFAULT_PLATFORM:
            legacy_repo_dir = self.legacy_artifact_dir_name(request.owner, request.repo)
            if legacy_repo_dir != repo_dir:
                paths.append(os.path.join(self.wiki_root, mode_str, legacy_repo_dir))
        return paths

    def _has_non_empty_markdown(self, wiki_path: str) -> bool:
        if not os.path.isdir(wiki_path):
            return False
        for root, dirs, filenames in os.walk(wiki_path):
            dirs[:] = [
                name
                for name in dirs
                if name not in {".staging", ".backup"} and not name.startswith(".")
            ]
            for filename in filenames:
                if filename == self.WIKI_METADATA_FILENAME:
                    continue
                if not filename.lower().endswith(".md"):
                    continue
                path = os.path.join(root, filename)
                if os.path.getsize(path) > 0:
                    return True
        return False

    def _copy_wiki_contents(self, source_path: str, target_path: str) -> None:
        os.makedirs(target_path, exist_ok=True)
        for root, dirs, filenames in os.walk(source_path):
            dirs[:] = [
                name
                for name in dirs
                if name not in {".staging", ".backup"} and not name.startswith(".")
            ]
            rel_dir = os.path.relpath(root, source_path)
            dest_dir = (
                target_path if rel_dir == "." else os.path.join(target_path, rel_dir)
            )
            os.makedirs(dest_dir, exist_ok=True)
            for filename in filenames:
                if filename == self.WIKI_METADATA_FILENAME:
                    continue
                shutil.copy2(
                    os.path.join(root, filename),
                    os.path.join(dest_dir, filename),
                )

    def list_wikis(self) -> ListWikisResponseData:
        # List all generated wikis from both sub and moe directories
        wikis = []

        if not os.path.exists(self.wiki_root):
            return ListWikisResponseData(wikis=[], total_wikis=0)

        # Scan both mode subdirectories
        for mode_str in ["sub", "moe"]:
            mode_path = os.path.join(self.wiki_root, mode_str)
            if not os.path.exists(mode_path):
                continue

            # Scan wiki mode directory for owner_repo folders
            for item in os.listdir(mode_path):
                if item.startswith("."):
                    continue
                item_path = os.path.join(mode_path, item)

                # Skip files, only process directories
                if not os.path.isdir(item_path):
                    continue

                metadata = self._read_wiki_metadata_if_valid(item_path)
                parsed = self._parse_wiki_dir_name(item)
                platform = metadata.get("platform")
                owner = metadata.get("owner")
                repo = metadata.get("repo")
                if not (
                    isinstance(platform, str)
                    and isinstance(owner, str)
                    and isinstance(repo, str)
                ):
                    if not parsed:
                        continue
                    platform, owner, repo = parsed

                try:
                    platform = self._normalize_platform(platform)
                    self._validate_repo_part(owner, "owner")
                    self._validate_repo_part(repo, "repo")
                except ValueError:
                    continue

                mtime = os.path.getmtime(item_path)
                fs_updated_at = (
                    datetime.fromtimestamp(mtime, timezone.utc)
                    .isoformat()
                    .replace("+00:00", "Z")
                )
                metadata_updated_at = metadata.get("updated_at")
                updated_at = (
                    metadata_updated_at
                    if isinstance(metadata_updated_at, str) and metadata_updated_at
                    else fs_updated_at
                )
                artifact_key = metadata.get("artifact_key")
                request_key = metadata.get("request_key")

                # Count files in the directory
                total_files = sum(
                    len(
                        [
                            filename
                            for filename in files
                            if filename != self.WIKI_METADATA_FILENAME
                        ]
                    )
                    for _, _, files in os.walk(item_path)
                )
                if total_files <= 0:
                    continue

                wiki_url = f"/wikis/{mode_str}/{item}"

                wikis.append(
                    WikiItem(
                        owner=owner,
                        repo=repo,
                        platform=platform,
                        wiki_path=item_path,
                        wiki_url=wiki_url,
                        total_files=total_files,
                        generated_at=updated_at,
                        updated_at=updated_at,
                        mode=mode_str,
                        artifact_key=(
                            artifact_key if isinstance(artifact_key, str) else None
                        ),
                        request_key=(
                            request_key if isinstance(request_key, str) else None
                        ),
                    )
                )

        # Sort by generated_at (most recent first)
        wikis.sort(key=lambda x: x.generated_at, reverse=True)

        return ListWikisResponseData(wikis=wikis, total_wikis=len(wikis))
