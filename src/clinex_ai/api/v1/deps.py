"""Shared FastAPI dependency providers for API v1 routers."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from clinex_ai.core.config import Settings, get_settings
from clinex_ai.db.session import get_db
from clinex_ai.services.doctor_service import (
    DoctorRepositoryProtocol,
    SQLAlchemyDoctorRepository,
)


def get_active_settings(request: Request) -> Settings:
    """Resolve app-scoped settings injected via `create_app`, falling back to cached settings."""
    state_settings = getattr(request.app.state, "settings", None)
    if isinstance(state_settings, Settings):
        return state_settings
    return get_settings()


def get_doctor_repository(
    db: Annotated[Session, Depends(get_db)],
) -> DoctorRepositoryProtocol:
    """Provide a database-backed doctor and specialty repository."""
    return SQLAlchemyDoctorRepository(db)
