"""Shared FastAPI dependency providers for API v1 routers."""

from __future__ import annotations

import threading
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from clinex_ai.core.config import Settings, get_settings
from clinex_ai.db.session import get_db
from clinex_ai.search.embedder import FastEmbedder
from clinex_ai.search.ranking import HybridWeights
from clinex_ai.search.service import HybridDoctorSearchService
from clinex_ai.search.vector_store import QdrantVectorStore
from clinex_ai.services.doctor_service import (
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
    """Provide a database-backed doctor and specialty repository."""
    return SQLAlchemyDoctorRepository(db)


def get_hybrid_search_service(request: Request) -> HybridDoctorSearchService:
    """Resolve or lazily initialize an app-scoped hybrid semantic search service."""
    state = request.app.state
    existing = getattr(state, "search_service", None)
    if isinstance(existing, HybridDoctorSearchService):
        return existing

    with _SEARCH_SERVICE_LOCK:
        existing = getattr(state, "search_service", None)
        if isinstance(existing, HybridDoctorSearchService):
            return existing

        settings = get_active_settings(request)
        vector_store = QdrantVectorStore(
            collection_name=settings.qdrant_collection_name,
            url=None if settings.qdrant_path is not None else settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            path=settings.qdrant_path,
        )
        embedder = FastEmbedder(model_name=settings.embedding_model_name)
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
        )
        state.vector_store = vector_store
        state.search_service = service
        return service
