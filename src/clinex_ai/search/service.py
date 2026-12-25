"""Hybrid semantic search, 4-level triage, medication awareness, and Confidence Gate (Phase 2.5)."""

from __future__ import annotations

import threading
import time

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from clinex_ai.db.models import Doctor, Specialty
from clinex_ai.nlp.medication_engine import MedicationAwarenessEngine
from clinex_ai.nlp.spell_shield import GeneralSpellShield
from clinex_ai.providers.base import LLMProvider
from clinex_ai.schemas.clinical import DoctorClinicalEnrichment
from clinex_ai.schemas.doctor import DoctorPublic
from clinex_ai.schemas.search import (
    DoctorSearchMatch,
    DoctorSemanticSearchRequest,
    DoctorSemanticSearchResponse,
    ScoreBreakdown,
)
from clinex_ai.search.confidence_gate import evaluate_confidence_gate
from clinex_ai.search.embedder import EmbedderProtocol
from clinex_ai.search.ranking import HybridWeights, compute_hybrid_score
from clinex_ai.search.sparse_encoders import (
    encode_persian_bm25_sparse,
    encode_phonetic_ngram_sparse,
)
from clinex_ai.search.vector_store import QdrantVectorStore
from clinex_ai.triage.rules_engine import evaluate_triage_level
from clinex_ai.triage.signal_extractor import (
    extract_deterministic_signals,
    extract_signals_with_llm,
)

_DEFAULT_GLOBAL_MEAN_RATING = 4.7
_OUT_OF_DOMAIN_MAX_SCORE = 0.48


class SpecialtyNotFoundError(LookupError):
    """Raised when a search request specifies a specialty_slug not present in SQL."""


def _build_profile_evidence_rationale(doc: Doctor) -> str:
    """Build a strictly non-diagnostic rationale grounded ONLY in the doctor's profile."""
    spec_label = doc.specialty_name_fa or doc.specialty_slug
    highlights: list[str] = []

    if isinstance(doc.clinical_card_json, dict):
        try:
            enr = DoctorClinicalEnrichment.model_validate(doc.clinical_card_json)
            highlights.extend(enr.clean_card.subspecialties[:2])
            highlights.extend(enr.clean_card.clinical_focus[:2])
            if enr.clean_card.publications_summary:
                highlights.append(enr.clean_card.publications_summary[0])
        except Exception:  # noqa: BLE001
            pass

    if not highlights and isinstance(doc.metadata_json, dict):
        subs = doc.metadata_json.get("subspecialties")
        if isinstance(subs, list):
            highlights.extend(str(s) for s in subs[:2] if isinstance(s, str) and s.strip())

    deduped = list(dict.fromkeys(h for h in highlights if h))[:3]
    if deduped:
        return f"حوزه ثبت‌شده در پروفایل پزشک ({spec_label}): " + "، ".join(deduped)
    return f"تخصص ثبت‌شده در پروفایل پزشک: {spec_label}"


class HybridDoctorSearchService:
    """Executes Qdrant hybrid retrieval, 4-level triage, drug awareness & live SQL ranking."""

    def __init__(
        self,
        *,
        vector_store: QdrantVectorStore,
        embedder: EmbedderProtocol,
        weights: HybridWeights | None = None,
        bayesian_prior_weight: int = 10,
        unrated_rating_prior: float = 4.3,
        mean_cache_ttl_seconds: float = 300.0,
        online_llm: LLMProvider | None = None,
        medication_engine: MedicationAwarenessEngine | None = None,
        spell_shield: GeneralSpellShield | None = None,
        online_llm_timeout_seconds: float = 10.0,
        confidence_gate_min_score: float = 0.55,
        confidence_gate_specialty_margin: float = 0.06,
        doctors_alias: str | None = None,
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

        self._online_llm = online_llm
        self._med_engine = medication_engine or MedicationAwarenessEngine(
            load_native_disk_sources=False
        )
        self._spell_shield = spell_shield or GeneralSpellShield(self._med_engine)
        self._online_llm_timeout = online_llm_timeout_seconds
        self._gate_min_score = confidence_gate_min_score
        self._gate_specialty_margin = confidence_gate_specialty_margin
        self._doctors_alias = doctors_alias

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

    def _retrieve_hits(
        self,
        *,
        query_text: str,
        query_vector: list[float],
        limit: int,
        specialty_slug: str | None,
        expanded_vector: list[float] | None = None,
    ) -> dict[int, float]:
        target_col = self._doctors_alias or self._vector_store.collection_name
        if self._vector_store.is_hybrid_collection(target_col):
            hits = self._vector_store.search_hybrid(
                query_vector=query_vector,
                bm25_sparse=encode_persian_bm25_sparse(query_text),
                phonetic_sparse=encode_phonetic_ngram_sparse(query_text),
                expanded_query_vector=expanded_vector,
                limit=limit,
                specialty_slug=specialty_slug,
                collection_name=target_col,
            )
        else:
            hits = self._vector_store.search(
                query_vector,
                limit=limit,
                specialty_slug=specialty_slug,
                collection_name=target_col,
            )
        return {hit.doctor_id: hit.score for hit in hits}

    def search(
        self,
        db: Session,
        request: DoctorSemanticSearchRequest,
    ) -> DoctorSemanticSearchResponse:
        """Execute full Phase 2.5 matching, medication check, 4-level triage & live SQL ranking."""
        if request.specialty_slug is not None:
            specialty_exists = db.execute(
                select(Specialty.id).where(Specialty.slug == request.specialty_slug)
            ).scalar_one_or_none()
            if specialty_exists is None:
                raise SpecialtyNotFoundError(f"Specialty '{request.specialty_slug}' was not found.")

        # 1. Zero-Assumption medication scan (0% silent mutation, 100% requires_confirmation)
        med_result = self._med_engine.scan(request.query)

        # 2. Silent general Persian typo correction (strictly skips drugs & protected entities)
        spell_result = self._spell_shield.normalize_query(request.query)
        effective_query = spell_result.corrected_text

        # 3. Deterministic baseline signals (always available in 0ms for Fail-Open & Gate)
        det_signals = extract_deterministic_signals(effective_query)

        # 4. Initial retrieval pass (Fast Path)
        query_vector = self._embedder.embed_query(effective_query, already_cleaned=True)
        candidate_limit = max(request.limit * 10, 120)
        hit_scores = self._retrieve_hits(
            query_text=effective_query,
            query_vector=query_vector,
            limit=candidate_limit,
            specialty_slug=request.specialty_slug,
        )

        # Compute per-specialty top scores dynamically from DB (zero hardcoded specialty names)
        initial_top_score = max(hit_scores.values()) if hit_scores else 0.0
        doctors_by_id: dict[int, Doctor] = {}
        specialty_top_scores: dict[str, float] = {}
        if hit_scores:
            fetched_docs = (
                db.execute(select(Doctor).where(Doctor.id.in_(list(hit_scores.keys()))))
                .scalars()
                .all()
            )
            for doc in fetched_docs:
                doctors_by_id[doc.id] = doc
                sc = hit_scores[doc.id]
                prev = specialty_top_scores.get(doc.specialty_slug, 0.0)
                if sc > prev:
                    specialty_top_scores[doc.specialty_slug] = sc

        # 5. Evaluate 5-Condition Confidence Gate
        gate_result = evaluate_confidence_gate(
            query_text=effective_query,
            initial_top_score=initial_top_score,
            specialty_top_scores=specialty_top_scores,
            medication_check=med_result,
            deterministic_signals=det_signals,
            min_score_threshold=self._gate_min_score,
            specialty_margin_threshold=self._gate_specialty_margin,
        )

        # 6. Conditional online LLM extraction under configured Fail-Open timeout budget
        fail_open_triggered = False
        active_signals = det_signals
        if gate_result.escalate_to_llm and self._online_llm is not None:
            active_signals, fail_open_triggered = extract_signals_with_llm(
                effective_query,
                self._online_llm,
                timeout_seconds=self._online_llm_timeout,
            )

        # Optional latent clinical bridge query expansion (only when entities stay intact)
        if active_signals.clinical_expansion_terms and hit_scores:
            expansion_text = f"{effective_query} | " + " ".join(
                active_signals.clinical_expansion_terms
            )
            if self._spell_shield.validate_rewrite_preserves_entities(
                expansion_text, spell_result.protected_entities
            ):
                expanded_vec = self._embedder.embed_query(expansion_text, already_cleaned=True)
                expanded_hits = self._retrieve_hits(
                    query_text=expansion_text,
                    query_vector=query_vector,
                    expanded_vector=expanded_vec,
                    limit=candidate_limit,
                    specialty_slug=request.specialty_slug,
                )
                for did, sc in expanded_hits.items():
                    if sc > hit_scores.get(did, 0.0):
                        hit_scores[did] = sc
                missing_ids = [did for did in hit_scores if did not in doctors_by_id]
                if missing_ids:
                    extra_docs = (
                        db.execute(select(Doctor).where(Doctor.id.in_(missing_ids))).scalars().all()
                    )
                    for doc in extra_docs:
                        doctors_by_id[doc.id] = doc

        # 7. Deterministic Python 4-level emergency triage engine (pending_clinical_review)
        triage_decision = evaluate_triage_level(active_signals)

        # 8. Out-of-domain guardrail (never force irrelevant neuro/psych doctors)
        best_score = max(hit_scores.values()) if hit_scores else 0.0
        if (
            active_signals.complaint_domain == "out_of_domain"
            and best_score < _OUT_OF_DOMAIN_MAX_SCORE
            and triage_decision.emergency_level == 0
        ):
            return DoctorSemanticSearchResponse(
                query=request.query,
                normalized_query=effective_query,
                total=0,
                emergency_level=0,
                triage=triage_decision,
                medication_check=med_result,
                confidence_gate=gate_result,
                fail_open_triggered=fail_open_triggered,
                is_out_of_domain=True,
                out_of_domain_notice_fa=(
                    "شکایت مطرح‌شده خارج از حوزه‌های تخصصی فعلی کلینیکس (مغز و اعصاب، "
                    "روانپزشکی و روانشناسی) تشخیص داده شد؛ لطفاً به پزشک عمومی یا متخصص مرتبط "
                    "مراجعه فرمایید."
                ),
                items=[],
            )

        if not doctors_by_id:
            return DoctorSemanticSearchResponse(
                query=request.query,
                normalized_query=effective_query,
                total=0,
                emergency_level=triage_decision.emergency_level,
                triage=triage_decision,
                medication_check=med_result,
                confidence_gate=gate_result,
                fail_open_triggered=fail_open_triggered,
                items=[],
            )

        global_mean = self._get_global_mean_rating(db)

        # 9. Live SQL operational filtering & Level 0/1 vs Level 2/3 online priority ranking
        scored_candidates: list[tuple[ScoreBreakdown, Doctor]] = []
        for doc in doctors_by_id.values():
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
                is_online=doc.is_online,
                online_priority_flipped=triage_decision.online_priority_flipped,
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
                match_rationale_fa=_build_profile_evidence_rationale(doc),
            )
            for scores, doc in scored_candidates[: request.limit]
        ]
        return DoctorSemanticSearchResponse(
            query=request.query,
            normalized_query=effective_query,
            total=len(scored_candidates),
            emergency_level=triage_decision.emergency_level,
            triage=triage_decision,
            medication_check=med_result,
            confidence_gate=gate_result,
            fail_open_triggered=fail_open_triggered,
            items=top_items,
        )
