"""Health check endpoint."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from clinex_ai.api.v1.deps import get_active_settings
from clinex_ai.core.config import Settings
from clinex_ai.schemas.common import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
async def health_check(
    settings: Annotated[Settings, Depends(get_active_settings)],
) -> HealthResponse:
    """Return service status, version, and active environment."""
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
    )
