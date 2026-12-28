"""FastAPI application factory for Clinex AI (Phase A 100% Async + Startup Warmup)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy import Engine, text
from sqlalchemy.ext.asyncio import AsyncEngine

from clinex_ai.api.v1.deps import _build_search_service
from clinex_ai.api.v1.router import api_router
from clinex_ai.cache.redis_cache import VersionedCacheProtocol
from clinex_ai.core.config import Settings, get_settings
from clinex_ai.core.logging import configure_logging
from clinex_ai.db.session import create_async_db_engine, get_async_session_factory
from clinex_ai.search.vector_store import AsyncQdrantVectorStore, QdrantVectorStore

logger = logging.getLogger("clinex_ai.main")


@asynccontextmanager
async def _lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Warm up async DB, Qdrant, Redis cache, and NLP lexicon at startup; close gracefully."""
    active_settings: Settings = getattr(application.state, "settings", None) or get_settings()

    if active_settings.app_env != "test":
        try:
            async_engine = create_async_db_engine(
                active_settings.database_url,
                echo=active_settings.db_echo,
            )
            async with async_engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            application.state.async_db_engine = async_engine
            application.state.async_session_factory = get_async_session_factory(async_engine)
            logger.info("Async database engine warmed up (%s).", active_settings.db_backend)
        except Exception as exc:  # noqa: BLE001 — degrade gracefully on transient startup race
            logger.warning("Async DB warmup skipped: %s", type(exc).__name__)

        if getattr(application.state, "search_service", None) is None:
            try:
                service, vector_store, cache = _build_search_service(
                    active_settings, use_async_qdrant=True
                )
                if isinstance(vector_store, AsyncQdrantVectorStore):
                    q_ok = await vector_store.health_check()
                    resolved_target = await vector_store.resolve_alias_target(
                        active_settings.qdrant_doctors_alias
                    )
                    if resolved_target:
                        service.set_alias_target(resolved_target)
                    logger.info(
                        "Async Qdrant warmup health=%s alias=%s->%s",
                        q_ok,
                        active_settings.qdrant_doctors_alias,
                        resolved_target or active_settings.qdrant_doctors_alias,
                    )
                r_ok = await cache.ping()
                logger.info("Redis cache warmup ping=%s", r_ok)
                application.state.vector_store = vector_store
                application.state.cache = cache
                application.state.search_service = service
            except Exception as exc:  # noqa: BLE001
                logger.warning("Search/cache warmup skipped: %s", type(exc).__name__)

    yield

    # Graceful shutdown in reverse order
    cache_obj: VersionedCacheProtocol | None = getattr(application.state, "cache", None)
    if cache_obj is not None:
        await cache_obj.aclose()
        application.state.cache = None

    search_svc = getattr(application.state, "search_service", None)
    if search_svc is not None:
        emb = getattr(search_svc, "_embedder", None)
        if emb is not None and callable(getattr(emb, "aclose", None)):
            await emb.aclose()
        llm = getattr(search_svc, "_online_llm", None)
        if llm is not None and callable(getattr(llm, "aclose", None)):
            await llm.aclose()

    vector_store_obj: QdrantVectorStore | AsyncQdrantVectorStore | None = getattr(
        application.state, "vector_store", None
    )
    if vector_store_obj is not None:
        if isinstance(vector_store_obj, AsyncQdrantVectorStore):
            await vector_store_obj.aclose()
        else:
            vector_store_obj.close()
        application.state.vector_store = None
        application.state.search_service = None

    async_db_engine: AsyncEngine | None = getattr(application.state, "async_db_engine", None)
    if async_db_engine is not None:
        await async_db_engine.dispose()
        application.state.async_db_engine = None
        application.state.async_session_factory = None

    app_engine: Engine | None = getattr(application.state, "db_engine", None)
    if app_engine is not None:
        app_engine.dispose()
        application.state.db_engine = None
        application.state.session_factory = None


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
