"""Database session interface stub prepared for Phase 1, Step 2."""

from __future__ import annotations

from clinex_ai.core.config import get_settings


def get_database_url() -> str:
    """Return the configured relational database connection string."""
    return get_settings().database_url
