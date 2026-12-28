"""Alembic migration environment configured for Clinex AI (sync psycopg / sqlite)."""

from __future__ import annotations

import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

import clinex_ai.db.models  # noqa: F401 — register all ORM models on Base.metadata
from clinex_ai.core.config import Settings
from clinex_ai.db.base import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _detect_backend_from_url(url: str) -> str:
    lowered = url.lower()
    if lowered.startswith("postgresql"):
        return "postgresql"
    if lowered.startswith("mssql"):
        return "mssql"
    return "sqlite"


def _resolve_migration_url() -> str:
    env_override = os.environ.get("ALEMBIC_DATABASE_URL")
    if env_override:
        settings = Settings.model_validate(
            {
                "database_url": env_override,
                "db_backend": _detect_backend_from_url(env_override),
            }
        )
        return settings.sync_database_url
    return Settings.from_env().sync_database_url


def run_migrations_offline() -> None:
    url = _resolve_migration_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    cfg = config.get_section(config.config_ini_section, {})
    cfg["sqlalchemy.url"] = _resolve_migration_url()
    connectable = engine_from_config(
        cfg,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
