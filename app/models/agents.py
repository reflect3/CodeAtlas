from pydantic import BaseModel, Field, PrivateAttr
from typing import List, Optional
from enum import Enum


class BranchMode(str, Enum):
    ALL = "all"
    CODE = "code"
    REPO = "repo"
    CHECK = "check"


class AgentMode(str, Enum):
    SUB = "sub"
    MOE = "moe"


class GenerateRequest(BaseModel):
    _incremental_baseline_sha: Optional[str] = PrivateAttr(default=None)
    _incremental_head_sha: Optional[str] = PrivateAttr(default=None)

    owner: str = Field(..., description="Repository owner")
    repo: str = Field(..., description="Repository name")
    platform: str = Field("github", description="Platform (github, gitlab, etc.)")
    need_update: bool = Field(
        False, description="Whether to update existing documentation"
    )
    branch_mode: str = Field(
        BranchMode.ALL.value,
        description="Branch mode: all (repo+code), code only, repo only, or check",
    )
    update_strategy: str = Field(
        "auto",
        description="Update strategy: auto, full, incremental, or analyze_changes",
    )
    mode: str = Field("fast", description="Generation mode (fast or smart)")
    max_workers: int = Field(50, ge=1, le=50, description="Maximum number of workers")
    log: bool = Field(False, description="Enable logging")


class GenerateRequestWrapper(BaseModel):
    mode: str = Field(AgentMode.SUB.value, description="Agent mode: sub or moe")
    request: GenerateRequest = Field(..., description="Generation request parameters")


class FileInfo(BaseModel):
    name: str = Field(..., description="File name")
    path: str = Field(..., description="Relative file path")
    url: str = Field(..., description="URL to access the file")
    size: int = Field(..., description="File size in bytes")


class GenerateResponseData(BaseModel):
    owner: str = Field(..., description="Repository owner")
    repo: str = Field(..., description="Repository name")
    wiki_path: str = Field(..., description="Local wiki directory path")
    wiki_url: str = Field(..., description="Base URL to access wiki files")
    files: List[FileInfo] = Field(..., description="List of generated files")
    total_files: int = Field(0, description="Total number of files generated")


class WikiItem(BaseModel):
    owner: str = Field(..., description="Repository owner")
    repo: str = Field(..., description="Repository name")
    platform: str = Field("github", description="Repository platform")
    wiki_path: str = Field(..., description="Local wiki directory path")
    wiki_url: str = Field(..., description="URL to access wiki files")
    total_files: int = Field(0, description="Total number of files")
    generated_at: str = Field(..., description="Last modification time")
    updated_at: Optional[str] = Field(None, description="UTC update time")
    mode: str = Field(..., description="Generation mode: sub or moe")
    artifact_key: Optional[str] = Field(None, description="Published artifact key")
    request_key: Optional[str] = Field(None, description="Published request key")


class ListWikisResponseData(BaseModel):
    wikis: List[WikiItem] = Field(..., description="List of wikis")
    total_wikis: int = Field(0, description="Total number of wikis")


class DeleteRepoResponseData(BaseModel):
    owner: str = Field(..., description="Repository owner")
    repo: str = Field(..., description="Repository name")
    deleted_paths: List[str] = Field(
        default_factory=list, description="Local paths deleted by the request"
    )
    missing_paths: List[str] = Field(
        default_factory=list, description="Local paths that were already absent"
    )
    failed_paths: List[str] = Field(
        default_factory=list, description="Local paths that failed to delete"
    )
    deleted_task_ids: List[str] = Field(
        default_factory=list,
        description="Terminal generation task history records deleted by the request",
    )


class WikiFilesResponse(BaseModel):
    """Response model for querying currently generated wiki files"""

    files: List[FileInfo] = Field(..., description="Currently generated files")
    total_files: int = Field(0, description="Total number of files")
