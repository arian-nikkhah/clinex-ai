"""FastAPI application factory for Clinex AI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy import Engine

from clinex_ai.api.v1.router import api_router
from clinex_ai.core.config import Settings, get_settings
from clinex_ai.core.logging import configure_logging
from clinex_ai.db.session import reset_db_caches
from clinex_ai.search.vector_store import QdrantVectorStore


@asynccontextmanager
async def _lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and graceful shutdown lifecycle."""
    yield
    vector_store: QdrantVectorStore | None = getattr(application.state, "vector_store", None)
    if vector_store is not None:
        vector_store.close()
        application.state.vector_store = None
        application.state.search_service = None
    app_engine: Engine | None = getattr(application.state, "db_engine", None)
    if app_engine is not None:
        app_engine.dispose()
        application.state.db_engine = None
        application.state.session_factory = None
    reset_db_caches()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    active_settings = settings or get_settings()
    configure_logging(active_settings.log_level)

    application = FastAPI(
        title=active_settings.app_name,
        version=active_settings.app_version,
        debug=active_settings.app_debug,
        description=(
            "Neuro-Psych Triage, Doctor Matching, and Pre-Visit Intake Copilot "
            "(Backend Microservice)."
        ),
        lifespan=_lifespan,
    )
    application.state.settings = active_settings
    application.include_router(api_router, prefix=active_settings.api_v1_prefix)
    return application


app = create_app()
