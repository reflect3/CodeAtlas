from typing import List
from pydantic_settings import BaseSettings
from pydantic import ConfigDict
import os


class Settings(BaseSettings):
    """Application settings."""

    model_config = ConfigDict(
        env_file=os.path.join(os.path.dirname(__file__), ".env"),
        case_sensitive=True,
        extra="ignore",  # Ignore extra environment variables
    )

    APP_NAME: str = "CodeAtlas API"
    VERSION: str = "0.1.0"
    DEBUG: bool = False

    # CORS settings
    CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://localhost:5173"]

    # API settings
    API_PREFIX: str = "/api/v1"

    # Generation task settings
    GENERATION_TASK_MAX_CONCURRENT_TASKS: int = 2
    GENERATION_TASK_QUEUE_SIZE: int = 20
    GENERATION_TASK_HISTORY_LIMIT: int = 100
    GENERATION_TASK_EVENT_LIMIT: int = 300
    GENERATION_TASK_RETRY_AFTER_SECONDS: int = 10
    GENERATION_TASK_PERSISTENCE_PATH: str = "./.tasks/generation_tasks.json"

    # Repository clone safety limits. Set REPO_CLONE_MAX_SIZE_MB=0 to disable
    # the remote metadata size preflight for private/self-hosted environments.
    REPO_CLONE_DEPTH: int = 1
    REPO_CLONE_TIMEOUT_SECONDS: int = 300
    REPO_PULL_TIMEOUT_SECONDS: int = 180
    REPO_CLONE_MAX_SIZE_MB: int = 200
    REPO_CLONE_LOW_SPEED_LIMIT_BPS: int = 1024
    REPO_CLONE_LOW_SPEED_TIME_SECONDS: int = 30


settings = Settings()
