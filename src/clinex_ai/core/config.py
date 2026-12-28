"""Application settings validated with Pydantic v2."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def resolve_project_root() -> Path:
    """Resolve repository/runtime root cleanly for both editable and installed packages."""
    env_root = os.environ.get("CLINEX_PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()
    env_data = os.environ.get("CLINEX_DATA_DIR", "").strip()
    if env_data:
        return Path(env_data).resolve().parent
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "pyproject.toml").is_file() or (candidate / ".git").exists():
            return candidate
    if (Path.cwd() / "data").is_dir():
        return Path.cwd().resolve()
    return here.parents[3]


def resolve_data_dir() -> Path:
    """Resolve data directory honoring `CLINEX_DATA_DIR` inside containers (P0-A04)."""
    env_data = os.environ.get("CLINEX_DATA_DIR", "").strip()
    if env_data:
        return Path(env_data).resolve()
    return resolve_project_root() / "data"


_PROJECT_ROOT = resolve_project_root()


def _strip_inline_comment(raw_value: str) -> str:
    """Remove unquoted inline `#` comments from `.env` values."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(raw_value):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif (
            ch == "#"
            and not in_single
            and not in_double
            and (idx == 0 or raw_value[idx - 1].isspace())
        ):
            return raw_value[:idx].strip()
    return raw_value.strip()


def _unquote_env_value(value: str) -> str:
    """Unwrap a single matching pair of outer quotes without stripping inner characters."""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def _load_dotenv_file(dotenv_path: Path) -> dict[str, str]:
    """Parse a KEY=VALUE `.env` file supporting `export` prefixes and inline comments."""
    values: dict[str, str] = {}
    if not dotenv_path.is_file():
        return values

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, raw_value = line.split("=", 1)
        key = key.strip()
        value = _unquote_env_value(_strip_inline_comment(raw_value))
        if key:
            values[key] = value
    return values


def _resolve_default_dotenv() -> Path:
    """Locate `.env` in the current working directory, falling back to project root."""
    cwd_env = Path(".env")
    if cwd_env.is_file():
        return cwd_env
    return _PROJECT_ROOT / ".env"


class Settings(BaseModel):
    """Validated runtime configuration for Clinex AI."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    # Application
    app_name: str = Field(default="Clinex AI")
    app_env: Literal["development", "staging", "production", "test"] = Field(
        default="development"
    )
    app_debug: bool = Field(default=True)
    app_version: str = Field(default="0.1.0")
    api_v1_prefix: str = Field(default="/api/v1")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO"
    )

    # Relational Database (Phase 1)
    db_backend: Literal["postgresql", "mssql", "sqlite"] = Field(default="postgresql")
    database_url: str = Field(
        default="postgresql+psycopg://clinex:clinex_dev_password@localhost:5432/clinex_ai"
    )
    db_echo: bool = Field(default=False)

    # Vector Database & Embeddings (Phase 2 & 2.5)
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_path: str | None = Field(default=None)
    qdrant_api_key: str | None = Field(default=None, repr=False)
    qdrant_collection_name: str = Field(default="clinex_doctors")
    qdrant_doctors_alias: str = Field(default="clinex_doctors_active")
    qdrant_bridges_alias: str = Field(default="clinex_bridges_active")
    embedding_model_name: str = Field(
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    hybrid_weight_semantic: float = Field(default=1.00, ge=0.0, le=1.0)
    hybrid_weight_rating: float = Field(default=0.00, ge=0.0, le=1.0)
    hybrid_weight_availability: float = Field(default=0.00, ge=0.0, le=1.0)
    bayesian_prior_weight: int = Field(default=10, ge=1, le=500)
    unrated_rating_prior: float = Field(default=4.3, ge=0.0, le=5.0)

    # Online LLM, GapGPT Gateway & Confidence Gate (Phase 2.5 / Phase 3)
    llm_provider: Literal["gapgpt", "ollama", "openai", "gemini", "custom"] = Field(
        default="gapgpt"
    )
    llm_base_url: str = Field(default="http://localhost:11434")
    llm_api_key: str | None = Field(default=None, repr=False)
    llm_model_name: str = Field(default="qwen2.5:7b")

    gapgpt_base_url: str = Field(default="https://api.gapgpt.ir/v1")
    gapgpt_api_key: str | None = Field(default=None, repr=False)
    llm_offline_model: str = Field(default="gpt-6.1-terra")
    llm_online_model: str = Field(default="gpt-6-luna")
    llm_judge_model: str = Field(default="gemini-3.5-flash-lite")
    embedding_model: str = Field(default="gemini-embedding-2")

    online_llm_timeout_ms: int = Field(default=10000, ge=100, le=30000)
    confidence_gate_min_score: float = Field(default=0.55, ge=0.0, le=1.0)
    confidence_gate_specialty_margin: float = Field(default=0.06, ge=0.0, le=1.0)

    # Runtime data directory (Docker / non-editable install safe, P0-A04)
    clinex_data_dir: str | None = Field(default=None)

    # Phase A: Redis Exact Versioned Hash Cache, Embedding Resilience & Telemetry
    redis_url: str | None = Field(default=None)
    cache_embedding_ttl_seconds: int = Field(default=86400, ge=60, le=604800)
    cache_llm_ttl_seconds: int = Field(default=3600, ge=60, le=86400)
    embedding_timeout_ms: int = Field(default=8000, ge=500, le=60000)
    embedding_max_retries: int = Field(default=1, ge=0, le=3)
    telemetry_enabled: bool = Field(default=True)

    @field_validator("api_v1_prefix")
    @classmethod
    def _validate_api_prefix(cls, value: str) -> str:
        if not value.startswith("/"):
            raise ValueError("api_v1_prefix must start with '/'.")
        cleaned = value.rstrip("/")
        if not cleaned:
            raise ValueError("api_v1_prefix cannot be empty or '/'.")
        return cleaned

    @field_validator(
        "qdrant_path",
        "qdrant_api_key",
        "llm_api_key",
        "gapgpt_api_key",
        "redis_url",
        mode="before",
    )
    @classmethod
    def _empty_string_to_none(cls, value: str | None) -> str | None:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value

    @model_validator(mode="after")
    def _validate_security_and_backend(self) -> Settings:
        if self.app_env == "production":
            if "app_debug" not in self.model_fields_set:
                self.app_debug = False
            elif self.app_debug:
                raise ValueError("app_debug cannot be True in production environment.")

        url_lower = self.database_url.lower()
        if self.db_backend == "sqlite" and not url_lower.startswith("sqlite"):
            raise ValueError(
                "database_url scheme must start with 'sqlite' when db_backend='sqlite'."
            )
        if self.db_backend == "postgresql" and not url_lower.startswith("postgresql"):
            raise ValueError(
                "database_url scheme must start with 'postgresql' when db_backend='postgresql'."
            )
        if self.db_backend == "mssql" and not url_lower.startswith("mssql"):
            raise ValueError(
                "database_url scheme must start with 'mssql' when db_backend='mssql'."
            )

        weight_sum = (
            self.hybrid_weight_semantic
            + self.hybrid_weight_rating
            + self.hybrid_weight_availability
        )
        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(
                "Hybrid ranking weights (semantic + rating + availability) must sum to 1.0."
            )
        return self

    @property
    def async_database_url(self) -> str:
        """Convert configured database URL into an async-driver URL (asyncpg / aiosqlite)."""
        url = self.database_url
        if url.startswith("postgresql+psycopg://"):
            return "postgresql+asyncpg://" + url[len("postgresql+psycopg://") :]
        if url.startswith("postgresql://"):
            return "postgresql+asyncpg://" + url[len("postgresql://") :]
        if url.startswith("sqlite:///"):
            return "sqlite+aiosqlite:///" + url[len("sqlite:///") :]
        return url

    @property
    def sync_database_url(self) -> str:
        """Convert configured database URL into a sync-driver URL for Alembic and CLIs."""
        url = self.database_url
        if url.startswith("postgresql+asyncpg://"):
            return "postgresql+psycopg://" + url[len("postgresql+asyncpg://") :]
        if url.startswith("sqlite+aiosqlite:///"):
            return "sqlite:///" + url[len("sqlite+aiosqlite:///") :]
        return url

    @classmethod
    def from_env(cls, dotenv_path: Path | None = None) -> Settings:
        """Build validated Settings from `.env` (if present) overlaid with `os.environ`."""
        resolved_env = dotenv_path if dotenv_path is not None else _resolve_default_dotenv()
        file_vars = _load_dotenv_file(resolved_env)
        merged: dict[str, str] = {**file_vars, **dict(os.environ)}

        field_data: dict[str, object] = {}
        for field_name in cls.model_fields:
            env_key = field_name.upper()
            if env_key in merged:
                field_data[field_name] = merged[env_key]
        return cls.model_validate(field_data)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings.from_env()
