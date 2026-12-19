"""Health check endpoint."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from clinex_ai.core.config import Settings, get_settings
from clinex_ai.schemas.common import HealthResponse

router = APIRouter(tags=["health"])


def get_active_settings(request: Request) -> Settings:
    """Resolve app-scoped settings injected via `create_app`, falling back to cached settings."""
    state_settings = getattr(request.app.state, "settings", None)
    if isinstance(state_settings, Settings):
        return state_settings
    return get_settings()


@router.get("/health", response_model=HealthResponse, summary="Service health check")
def health_check(
    settings: Annotated[Settings, Depends(get_active_settings)],
) -> HealthResponse:
    """Return service status, version, and active environment."""
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
    )
