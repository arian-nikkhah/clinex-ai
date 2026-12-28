"""Semantic search, vector indexing, and hybrid ranking layer (Phase 2)."""

from clinex_ai.search.confidence_gate import evaluate_confidence_gate
from clinex_ai.search.embedder import EmbedderProtocol, FastEmbedder, build_doctor_passage
from clinex_ai.search.indexer import (
    IndexRunReport,
    sync_clinical_bridges_to_qdrant,
    sync_doctors_hybrid_v2,
    sync_doctors_to_qdrant,
)
from clinex_ai.search.ranking import (
    URGENT_ONLINE_QUALITY_FLOOR,
    HybridWeights,
    compute_bayesian_rating_score,
    compute_hybrid_score,
)
from clinex_ai.search.service import HybridDoctorSearchService, SpecialtyNotFoundError
from clinex_ai.search.sparse_encoders import (
    encode_persian_bm25_sparse,
    encode_phonetic_ngram_sparse,
)
from clinex_ai.search.vector_store import (
    AsyncQdrantVectorStore,
    QdrantVectorStore,
    VectorHit,
)

__all__ = [
    "EmbedderProtocol",
    "FastEmbedder",
    "build_doctor_passage",
    "VectorHit",
    "QdrantVectorStore",
    "AsyncQdrantVectorStore",
    "HybridWeights",
    "URGENT_ONLINE_QUALITY_FLOOR",
    "compute_bayesian_rating_score",
    "compute_hybrid_score",
    "IndexRunReport",
    "sync_doctors_to_qdrant",
    "sync_doctors_hybrid_v2",
    "sync_clinical_bridges_to_qdrant",
    "evaluate_confidence_gate",
    "encode_persian_bm25_sparse",
    "encode_phonetic_ngram_sparse",
    "HybridDoctorSearchService",
    "SpecialtyNotFoundError",
]
