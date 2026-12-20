"""Hybrid semantic search + live SQL filtering & ranking service (Phase 2, Steps 3–4)."""

from __future__ import annotations

import threading
import time

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from clinex_ai.db.models import Doctor, Specialty
from clinex_ai.schemas.doctor import DoctorPublic
from clinex_ai.schemas.search import (
    DoctorSearchMatch,
    DoctorSemanticSearchRequest,
    DoctorSemanticSearchResponse,
    ScoreBreakdown,
)
from clinex_ai.search.embedder import EmbedderProtocol
from clinex_ai.search.ranking import HybridWeights, compute_hybrid_score
from clinex_ai.search.vector_store import QdrantVectorStore

_DEFAULT_GLOBAL_MEAN_RATING = 4.7


class SpecialtyNotFoundError(LookupError):
    """Raised when a search request specifies a specialty_slug not present in SQL."""


class HybridDoctorSearchService:
    """Executes Qdrant semantic retrieval re-ranked with live SQL operational signals."""

    def __init__(
        self,
        *,
        vector_store: QdrantVectorStore,
        embedder: EmbedderProtocol,
        weights: HybridWeights | None = None,
        bayesian_prior_weight: int = 10,
        unrated_rating_prior: float = 4.3,
        mean_cache_ttl_seconds: float = 300.0,
    ) -> None:
        self._vector_store = vector_store
        self._embedder = embedder
        self._weights = weights or HybridWeights()
        self._prior_weight = bayesian_prior_weight
        self._unrated_rating_prior = unrated_rating_prior
        self._mean_cache_ttl = mean_cache_ttl_seconds
        self._mean_lock = threading.Lock()
        self._cached_global_mean: float | None = None
        self._cached_mean_at: float = 0.0

    def _get_global_mean_rating(self, db: Session) -> float:
        """Return TTL-cached average rating across rated doctors to avoid per-request AVG scans."""
        now = time.monotonic()
        if (
            self._cached_global_mean is not None
            and (now - self._cached_mean_at) < self._mean_cache_ttl
        ):
            return self._cached_global_mean

        with self._mean_lock:
            now = time.monotonic()
            if (
                self._cached_global_mean is not None
                and (now - self._cached_mean_at) < self._mean_cache_ttl
            ):
                return self._cached_global_mean

            mean_val = db.execute(
                select(func.avg(Doctor.rating)).where(Doctor.review_count > 0)
            ).scalar_one()
            resolved = float(mean_val) if mean_val is not None else _DEFAULT_GLOBAL_MEAN_RATING
            self._cached_global_mean = resolved
            self._cached_mean_at = now
            return resolved

    def search(
        self,
        db: Session,
        request: DoctorSemanticSearchRequest,
    ) -> DoctorSemanticSearchResponse:
        """Retrieve semantically similar doctors and rank them using live SQL metadata."""
        if request.specialty_slug is not None:
            specialty_exists = db.execute(
                select(Specialty.id).where(Specialty.slug == request.specialty_slug)
            ).scalar_one_or_none()
            if specialty_exists is None:
                raise SpecialtyNotFoundError(
                    f"Specialty '{request.specialty_slug}' was not found."
                )

        # `DoctorSemanticSearchRequest` already normalizes `request.query`.
        query_vector = self._embedder.embed_query(request.query, already_cleaned=True)

        # Keep the candidate pool size consistent regardless of SQL post-filters so
        # `response.total` is strictly monotonic (never increases when adding a stricter filter).
        candidate_limit = max(request.limit * 10, 120)
        hits = self._vector_store.search(
            query_vector,
            limit=candidate_limit,
            specialty_slug=request.specialty_slug,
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

        global_mean = self._get_global_mean_rating(db)

        scored_candidates: list[tuple[ScoreBreakdown, Doctor]] = []
        for doc in doctors:
            # Live SQL operational filters take immediate effect without vector re-indexing.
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
                unrated_prior=self._unrated_rating_prior,
            )
            scored_candidates.append((scores, doc))

        scored_candidates.sort(
            key=lambda pair: (
                -pair[0].hybrid_score,
                -pair[0].semantic_score,
                -pair[1].rating,
                -pair[1].review_count,
                pair[1].id,
            )
        )
        top_items = [
            DoctorSearchMatch(
                doctor=DoctorPublic.model_validate(doc),
                scores=scores,
            )
            for scores, doc in scored_candidates[: request.limit]
        ]
        return DoctorSemanticSearchResponse(
            query=request.query,
            total=len(scored_candidates),
            items=top_items,
        )
