"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from clinex_ai.core.config import Settings, get_settings
from clinex_ai.schemas.common import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
def health_check(request: Request | None = None) -> HealthResponse:
    """Return service status, version, and active environment."""
    settings: Settings = (
        getattr(request.app.state, "settings", None) if request is not None else None
    ) or get_settings()
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
    )
