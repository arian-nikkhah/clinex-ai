"""Shared FastAPI dependency providers for API v1 routers (Phase A 100% Async + Adapters)."""

from __future__ import annotations

import asyncio
import threading
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from clinex_ai.cache.redis_cache import NoOpHashCache, RedisHashCache, VersionedCacheProtocol
from clinex_ai.core.config import Settings, get_settings
from clinex_ai.db.session import get_async_db, get_db
from clinex_ai.nlp.medication_engine import MedicationAwarenessEngine
from clinex_ai.nlp.spell_shield import GeneralSpellShield
from clinex_ai.providers.base import LLMProvider
from clinex_ai.providers.gapgpt import GapGPTEmbeddingProvider, GapGPTLLMProvider
from clinex_ai.search.embedder import EmbedderProtocol, FastEmbedder
from clinex_ai.search.ranking import HybridWeights
from clinex_ai.search.service import HybridDoctorSearchService
from clinex_ai.search.vector_store import AsyncQdrantVectorStore, QdrantVectorStore
from clinex_ai.services.doctor_service import (
    AsyncDoctorRepositoryProtocol,
    AsyncSQLAlchemyDoctorRepository,
    DoctorRepositoryProtocol,
    SQLAlchemyDoctorRepository,
)

_SEARCH_SERVICE_LOCK = threading.Lock()


def get_active_settings(request: Request) -> Settings:
    """Resolve app-scoped settings injected via `create_app`, falling back to cached settings."""
    state_settings = getattr(request.app.state, "settings", None)
    if isinstance(state_settings, Settings):
        return state_settings
    return get_settings()


def get_doctor_repository(
    db: Annotated[Session, Depends(get_db)],
) -> DoctorRepositoryProtocol:
    """Provide a sync database-backed doctor and specialty repository (Phase 1 compat)."""
    return SQLAlchemyDoctorRepository(db)


async def get_async_doctor_repository(
    db: Annotated[AsyncSession, Depends(get_async_db)],
) -> AsyncDoctorRepositoryProtocol:
    """Provide an async database-backed doctor and specialty repository (Phase A)."""
    return AsyncSQLAlchemyDoctorRepository(db)


def _build_cache(settings: Settings) -> VersionedCacheProtocol:
    if settings.redis_url:
        return RedisHashCache(settings.redis_url)
    return NoOpHashCache()


def _build_embedder_and_llm(settings: Settings) -> tuple[EmbedderProtocol, LLMProvider | None]:
    if settings.llm_provider == "gapgpt" and settings.gapgpt_api_key:
        embedder: EmbedderProtocol = GapGPTEmbeddingProvider(
            api_key=settings.gapgpt_api_key,
            model_name=settings.embedding_model,
            base_url=settings.gapgpt_base_url,
            timeout_seconds=settings.embedding_timeout_ms / 1000.0,
            max_retries=settings.embedding_max_retries,
        )
        online_llm: LLMProvider | None = GapGPTLLMProvider(
            api_key=settings.gapgpt_api_key,
            model_name=settings.llm_online_model,
            base_url=settings.gapgpt_base_url,
            default_timeout_seconds=settings.online_llm_timeout_ms / 1000.0,
        )
        return embedder, online_llm
    return FastEmbedder(model_name=settings.embedding_model_name), None


def _build_search_service(
    settings: Settings,
    *,
    use_async_qdrant: bool,
) -> tuple[
    HybridDoctorSearchService,
    QdrantVectorStore | AsyncQdrantVectorStore,
    VersionedCacheProtocol,
]:
    vector_store: QdrantVectorStore | AsyncQdrantVectorStore
    if use_async_qdrant:
        vector_store = AsyncQdrantVectorStore(
            collection_name=settings.qdrant_doctors_alias,
            url=None if settings.qdrant_path is not None else settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            path=settings.qdrant_path,
        )
    else:
        vector_store = QdrantVectorStore(
            collection_name=settings.qdrant_doctors_alias,
            url=None if settings.qdrant_path is not None else settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            path=settings.qdrant_path,
        )

    embedder, online_llm = _build_embedder_and_llm(settings)
    med_engine = MedicationAwarenessEngine(load_native_disk_sources=True)
    spell_shield = GeneralSpellShield(med_engine)
    cache = _build_cache(settings)
    weights = HybridWeights(
        semantic=settings.hybrid_weight_semantic,
        rating=settings.hybrid_weight_rating,
        availability=settings.hybrid_weight_availability,
    )
    service = HybridDoctorSearchService(
        vector_store=vector_store,
        embedder=embedder,
        weights=weights,
        bayesian_prior_weight=settings.bayesian_prior_weight,
        unrated_rating_prior=settings.unrated_rating_prior,
        online_llm=online_llm,
        medication_engine=med_engine,
        spell_shield=spell_shield,
        online_llm_timeout_seconds=settings.online_llm_timeout_ms / 1000.0,
        confidence_gate_min_score=settings.confidence_gate_min_score,
        confidence_gate_specialty_margin=settings.confidence_gate_specialty_margin,
        doctors_alias=settings.qdrant_doctors_alias,
        cache=cache,
        cache_embedding_ttl_seconds=settings.cache_embedding_ttl_seconds,
        cache_llm_ttl_seconds=settings.cache_llm_ttl_seconds,
        telemetry_enabled=settings.telemetry_enabled,
    )
    return service, vector_store, cache


def get_hybrid_search_service(request: Request) -> HybridDoctorSearchService:
    """Resolve or lazily initialize an app-scoped Phase 2.5/A hybrid search & triage service."""
    state = request.app.state
    existing = getattr(state, "search_service", None)
    if isinstance(existing, HybridDoctorSearchService):
        return existing

    with _SEARCH_SERVICE_LOCK:
        existing = getattr(state, "search_service", None)
        if isinstance(existing, HybridDoctorSearchService):
            return existing
        settings = get_active_settings(request)
        service, vector_store, cache = _build_search_service(settings, use_async_qdrant=True)
        state.vector_store = vector_store
        state.cache = cache
        state.search_service = service
        return service


async def aget_hybrid_search_service(request: Request) -> HybridDoctorSearchService:
    """Async dependency resolving the app-scoped Phase A hybrid search service."""
    state = request.app.state
    existing = getattr(state, "search_service", None)
    if isinstance(existing, HybridDoctorSearchService):
        return existing
    loop = asyncio.get_running_loop()
    lock_state = getattr(state, "_async_service_lock_pair", None)
    if lock_state is None or lock_state[0] is not loop:
        lock_state = (loop, asyncio.Lock())
        state._async_service_lock_pair = lock_state
    async with lock_state[1]:
        existing = getattr(state, "search_service", None)
        if isinstance(existing, HybridDoctorSearchService):
            return existing
        settings = get_active_settings(request)
        service, vector_store, cache = _build_search_service(settings, use_async_qdrant=True)
        state.vector_store = vector_store
        state.cache = cache
        state.search_service = service
        return service
