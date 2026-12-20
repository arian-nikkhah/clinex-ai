"""Hybrid semantic search + live SQL filtering & ranking service (Phase 2, Steps 3–4)."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from clinex_ai.db.models import Doctor
from clinex_ai.schemas.doctor import DoctorPublic
from clinex_ai.schemas.search import (
    DoctorSearchMatch,
    DoctorSemanticSearchRequest,
    DoctorSemanticSearchResponse,
)
from clinex_ai.search.embedder import EmbedderProtocol
from clinex_ai.search.ranking import HybridWeights, compute_hybrid_score
from clinex_ai.search.vector_store import QdrantVectorStore

_DEFAULT_GLOBAL_MEAN_RATING = 4.7


class HybridDoctorSearchService:
    """Executes Qdrant semantic retrieval re-ranked with live SQL operational signals."""

    def __init__(
        self,
        *,
        vector_store: QdrantVectorStore,
        embedder: EmbedderProtocol,
        weights: HybridWeights | None = None,
        bayesian_prior_weight: int = 10,
    ) -> None:
        self._vector_store = vector_store
        self._embedder = embedder
        self._weights = weights or HybridWeights()
        self._prior_weight = bayesian_prior_weight

    def search(
        self,
        db: Session,
        request: DoctorSemanticSearchRequest,
    ) -> DoctorSemanticSearchResponse:
        """Retrieve semantically similar doctors and rank them using live SQL metadata."""
        query_vector = self._embedder.embed_query(request.query)
        candidate_limit = max(request.limit * 4, 40)
        hits = self._vector_store.search(
            query_vector,
            limit=candidate_limit,
            specialty_slug=request.specialty_slug,
            available_only=request.available_only,
        )
        if not hits:
            return DoctorSemanticSearchResponse(
                query=request.query,
                total=0,
                items=[],
            )

        hit_scores = {hit.doctor_id: hit.score for hit in hits}
        doctors = (
            db.execute(select(Doctor).where(Doctor.id.in_(list(hit_scores.keys()))))
            .scalars()
            .all()
        )
        if not doctors:
            return DoctorSemanticSearchResponse(
                query=request.query,
                total=0,
                items=[],
            )

        mean_val = db.execute(
            select(func.avg(Doctor.rating)).where(Doctor.review_count > 0)
        ).scalar_one()
        global_mean = float(mean_val) if mean_val is not None else _DEFAULT_GLOBAL_MEAN_RATING

        ranked_matches: list[DoctorSearchMatch] = []
        for doc in doctors:
            # Always re-apply live SQL operational filters so SQL updates take immediate effect.
            if request.specialty_slug is not None and doc.specialty_slug != request.specialty_slug:
                continue
            if request.min_rating is not None and doc.rating < request.min_rating:
                continue
            if request.available_only and not doc.is_available:
                continue

            scores = compute_hybrid_score(
                semantic_similarity=hit_scores[doc.id],
                rating=doc.rating,
                review_count=doc.review_count,
                is_available=doc.is_available,
                weights=self._weights,
                global_mean_rating=global_mean,
                prior_weight=self._prior_weight,
            )
            ranked_matches.append(
                DoctorSearchMatch(
                    doctor=DoctorPublic.model_validate(doc),
                    scores=scores,
                )
            )

        ranked_matches.sort(
            key=lambda m: (
                -m.scores.hybrid_score,
                -m.scores.semantic_score,
                -m.doctor.review_count,
                m.doctor.id,
            )
        )
        top_items = ranked_matches[: request.limit]
        return DoctorSemanticSearchResponse(
            query=request.query,
            total=len(ranked_matches),
            items=top_items,
        )
