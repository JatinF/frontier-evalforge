"""Application settings and runtime configuration."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="EVALFORGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    database_url: str = "sqlite+aiosqlite:///./.evalforge/evalforge.db"
    sync_database_url: str = "sqlite:///./.evalforge/evalforge.db"
    object_store_dir: Path = Path("./.evalforge/objects")
    secret_key: str = Field(
        default="local-dev-only-change-in-production-32bytes-minimum",
        min_length=16,
    )
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 120
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    worker_concurrency: int = 4
    sandbox_timeout_seconds: int = 10
    sandbox_max_memory_mb: int = 256
    sandbox_max_output_bytes: int = 65536
    strict_container_isolation: bool = False
    sandbox_docker_runtime: str | None = None
    enable_ray: bool = False
    redis_url: str | None = None
    minio_endpoint: str | None = None
    mlflow_tracking_uri: str | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    huggingface_token: str | None = None
    require_auth: bool = False

    def ensure_local_dirs(self) -> None:
        """Create local runtime directories for SQLite and object storage."""
        self.object_store_dir.mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite"):
            db_path_str = self.database_url.split("///", maxsplit=1)[-1]
            if db_path_str and db_path_str != ":memory:":
                Path(db_path_str).parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    settings = Settings()
    settings.ensure_local_dirs()
    return settings
