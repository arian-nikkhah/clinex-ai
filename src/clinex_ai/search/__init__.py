"""Semantic search, vector indexing, and hybrid ranking layer (Phase 2)."""

from clinex_ai.search.embedder import EmbedderProtocol, FastEmbedder, build_doctor_passage
from clinex_ai.search.indexer import IndexRunReport, sync_doctors_to_qdrant
from clinex_ai.search.ranking import (
    HybridWeights,
    compute_bayesian_rating_score,
    compute_hybrid_score,
)
from clinex_ai.search.service import HybridDoctorSearchService, SpecialtyNotFoundError
from clinex_ai.search.vector_store import QdrantVectorStore, VectorHit

__all__ = [
    "EmbedderProtocol",
    "FastEmbedder",
    "build_doctor_passage",
    "VectorHit",
    "QdrantVectorStore",
    "HybridWeights",
    "compute_bayesian_rating_score",
    "compute_hybrid_score",
    "IndexRunReport",
    "sync_doctors_to_qdrant",
    "HybridDoctorSearchService",
    "SpecialtyNotFoundError",
]
