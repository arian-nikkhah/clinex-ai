"""Health and deep readiness check endpoints (P2-A11)."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request, Response, status
from sqlalchemy import text

from clinex_ai.api.v1.deps import get_active_settings
from clinex_ai.cache.redis_cache import NoOpHashCache, VersionedCacheProtocol
from clinex_ai.core.config import Settings
from clinex_ai.schemas.common import HealthResponse, ReadinessResponse
from clinex_ai.search.vector_store import AsyncQdrantVectorStore, QdrantVectorStore

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service liveness check")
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


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    summary="Deep readiness probe covering DB, Qdrant, and Redis",
)
async def readiness_check(
    request: Request,
    response: Response,
    settings: Annotated[Settings, Depends(get_active_settings)],
) -> ReadinessResponse:
    """Verify live backing dependencies.

    - DB or Qdrant down -> HTTP 503 (`status="not_ready"`).
    - Redis down (Fail-Open cache) -> HTTP 200 (`status="degraded"`).
    """
    checks: dict[str, Literal["ok", "disabled", "error"]] = {}
    state = request.app.state

    # 1. Database readiness
    async_factory = getattr(state, "async_session_factory", None)
    if async_factory is not None:
        try:
            async with async_factory() as session:
                await session.execute(text("SELECT 1"))
            checks["database"] = "ok"
        except Exception:  # noqa: BLE001
            checks["database"] = "error"
    else:
        checks["database"] = "disabled" if settings.app_env == "test" else "error"

    # 2. Qdrant readiness
    vector_store = getattr(state, "vector_store", None)
    if isinstance(vector_store, AsyncQdrantVectorStore):
        checks["qdrant"] = "ok" if await vector_store.health_check() else "error"
    elif isinstance(vector_store, QdrantVectorStore):
        try:
            _ = vector_store.count()
            checks["qdrant"] = "ok"
        except Exception:  # noqa: BLE001
            checks["qdrant"] = "error"
    else:
        checks["qdrant"] = "disabled" if settings.app_env == "test" else "error"

    # 3. Redis readiness (Fail-Open cache)
    cache_obj: VersionedCacheProtocol | None = getattr(state, "cache", None)
    if cache_obj is None or isinstance(cache_obj, NoOpHashCache):
        checks["redis"] = "disabled"
    else:
        checks["redis"] = "ok" if await cache_obj.ping() else "error"

    critical_error = checks["database"] == "error" or checks["qdrant"] == "error"
    if critical_error:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        overall: Literal["ready", "degraded", "not_ready"] = "not_ready"
    elif checks["redis"] == "error":
        overall = "degraded"
    else:
        overall = "ready"

    return ReadinessResponse(
        status=overall,
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        checks=checks,
    )
