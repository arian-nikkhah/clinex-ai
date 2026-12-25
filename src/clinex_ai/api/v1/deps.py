"""Shared FastAPI dependency providers for API v1 routers (Adapter Pattern wired)."""

from __future__ import annotations

import threading
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from clinex_ai.core.config import Settings, get_settings
from clinex_ai.db.session import get_db
from clinex_ai.nlp.medication_engine import MedicationAwarenessEngine
from clinex_ai.nlp.spell_shield import GeneralSpellShield
from clinex_ai.providers.base import LLMProvider
from clinex_ai.providers.gapgpt import GapGPTEmbeddingProvider, GapGPTLLMProvider
from clinex_ai.search.embedder import EmbedderProtocol, FastEmbedder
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
    """Resolve or lazily initialize an app-scoped Phase 2.5 hybrid search & triage service."""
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
            collection_name=settings.qdrant_doctors_alias,
            url=None if settings.qdrant_path is not None else settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            path=settings.qdrant_path,
        )

        # Adapter Pattern: use GapGPT online embedding + online LLM when configured, else local
        embedder: EmbedderProtocol
        online_llm: LLMProvider | None = None
        if settings.llm_provider == "gapgpt" and settings.gapgpt_api_key:
            embedder = GapGPTEmbeddingProvider(
                api_key=settings.gapgpt_api_key,
                model_name=settings.embedding_model,
                base_url=settings.gapgpt_base_url,
            )
            online_llm = GapGPTLLMProvider(
                api_key=settings.gapgpt_api_key,
                model_name=settings.llm_online_model,
                base_url=settings.gapgpt_base_url,
                default_timeout_seconds=settings.online_llm_timeout_ms / 1000.0,
            )
        else:
            embedder = FastEmbedder(model_name=settings.embedding_model_name)

        med_engine = MedicationAwarenessEngine(load_native_disk_sources=True)
        spell_shield = GeneralSpellShield(med_engine)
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
        )
        state.vector_store = vector_store
        state.search_service = service
        return service
