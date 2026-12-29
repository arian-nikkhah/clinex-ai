"""Hybrid semantic search, 4-level triage, medication awareness & Phase A resilience.

Phase A additions:
- Exact versioned Redis hash cache for query embeddings & LLM signals (NEVER live SQL flags).
- Structured `Fail-Open` embedding resilience (`P0-03`): primary failure degrades cleanly to
  local Qdrant sparse legs (`lexical_bm25` + `phonetic_ngram`) with 0% HTTP 500; expansion
  failure skips expansion and keeps initial results intact.
- Full `async def asearch(...)` runtime path backed by `AsyncSession` & `AsyncQdrantVectorStore`.
- PII-free `TelemetryEvent` logging to PostgreSQL (Data Flywheel foundation).
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections.abc import Sequence
from typing import Any

from fastapi import BackgroundTasks
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import Session

from clinex_ai.cache.redis_cache import (
    NoOpHashCache,
    VersionedCacheProtocol,
    build_versioned_cache_key,
)
from clinex_ai.db.models import Doctor, Specialty, TelemetryEvent
from clinex_ai.etl.clinical_enrichment import ENRICHMENT_VERSION
from clinex_ai.knowledge.bridges import BridgeMatchResult, LocalClinicalBridgeMatcher
from clinex_ai.nlp.medication_engine import (
    MedicationAwarenessEngine,
    infer_medication_specialty_clues,
)
from clinex_ai.nlp.pii_scrubber import scrub_patient_pii
from clinex_ai.nlp.spell_shield import GeneralSpellShield
from clinex_ai.providers.base import LLMProvider
from clinex_ai.schemas.clinical import DoctorClinicalEnrichment, LLMClinicalSignals
from clinex_ai.schemas.doctor import DoctorPublic
from clinex_ai.schemas.search import (
    DoctorSearchMatch,
    DoctorSemanticSearchRequest,
    DoctorSemanticSearchResponse,
    ScoreBreakdown,
)
from clinex_ai.search.confidence_gate import evaluate_confidence_gate
from clinex_ai.search.embedder import EmbedderProtocol
from clinex_ai.search.ranking import (
    URGENT_ONLINE_QUALITY_FLOOR,
    HybridWeights,
    apply_mmr_rerank,
    blend_retrieval_scores,
    clamp_unit,
    compute_hybrid_score,
)
from clinex_ai.search.sparse_encoders import (
    encode_persian_bm25_sparse,
    encode_phonetic_ngram_sparse,
)
from clinex_ai.search.vector_store import AsyncQdrantVectorStore, QdrantVectorStore
from clinex_ai.triage.rules_engine import evaluate_triage_level
from clinex_ai.triage.signal_extractor import (
    aextract_signals_with_llm,
    extract_deterministic_signals,
    extract_signals_with_llm,
)

logger = logging.getLogger("clinex_ai.search")

_DEFAULT_GLOBAL_MEAN_RATING = 4.7
_OUT_OF_DOMAIN_MAX_SCORE = 0.48
_DEGRADED_SPARSE_URGENT_FLOOR = 0.30
_MAX_LOCAL_SPARSE_EXPANSION_TERMS = 4
_BRIDGE_CONFIDENCE_FLOOR = 0.28
_BRIDGE_CONFIDENCE_SPAN = 0.32
_DENSE_SPECIALTY_CALIBRATION_WEIGHT = 0.15
_SPARSE_SPECIALTY_CALIBRATION_WEIGHT = 0.22
_SPARSE_BRIDGE_FALLBACK_TOP_THRESHOLD = 0.72
_SPARSE_BRIDGE_FALLBACK_MIN_HITS = 8
_SPARSE_BRIDGE_FALLBACK_LIMIT = 60
_PERSIAN_CHAR_RE_START = "\u0600"
_PERSIAN_CHAR_RE_END = "\u06ff"


def _top_specialty_slug(scores: dict[str, float]) -> str | None:
    if not scores:
        return None
    return max(scores.items(), key=lambda item: (item[1], item[0]))[0]


def _has_persian_chars(text: str) -> bool:
    return any(_PERSIAN_CHAR_RE_START <= ch <= _PERSIAN_CHAR_RE_END for ch in text)


def _combine_specialty_affinities(
    bridge_priors: dict[str, float],
    med_clues: dict[str, float],
    *,
    bridge_confidence: float = 1.0,
) -> dict[str, float]:
    """Dynamically fuse confidence-gated local bridge priors and ATC medication clues.

    Bridge hits below ``_BRIDGE_CONFIDENCE_FLOOR`` (0.28) receive ``0.0`` scale so weak/noisy
    bridge matches can never hijack strong dense embeddings (Decision 10 col_neuro_08 fix).
    Above 0.28, scale ramps smoothly to 1.0 at 0.60. WHO ATC medication clues stay full strength.
    """
    conf = clamp_unit(bridge_confidence)
    if conf < _BRIDGE_CONFIDENCE_FLOOR:
        bridge_scale = 0.0
    else:
        bridge_scale = clamp_unit((conf - _BRIDGE_CONFIDENCE_FLOOR) / _BRIDGE_CONFIDENCE_SPAN)
    combined: dict[str, float] = {}
    for slug in set(bridge_priors) | set(med_clues):
        b_val = clamp_unit(float(bridge_priors.get(slug, 0.0))) * bridge_scale
        m_val = clamp_unit(float(med_clues.get(slug, 0.0)))
        if b_val > 0.0 and m_val > 0.0:
            # Medication ATC code corroborates or breaks psych/neuro/psychology ties cleanly.
            combined[slug] = clamp_unit(0.55 * max(b_val, m_val) + 0.45 * m_val + 0.15 * b_val)
        elif m_val > 0.0:
            combined[slug] = m_val
        elif b_val > 0.0:
            combined[slug] = b_val
    return combined


def _apply_specialty_routing_calibration(
    raw_scores: dict[int, float],
    doctors_by_id: dict[int, Doctor],
    specialty_affinities: dict[str, float],
    *,
    calibration_weight: float,
    specialty_filter_active: bool,
) -> dict[int, float]:
    """Apply bounded, transparent specialty affinity calibration (Decision 05 safe)."""
    if (
        specialty_filter_active
        or calibration_weight <= 0.0
        or not specialty_affinities
        or not raw_scores
    ):
        return dict(raw_scores)
    calibrated: dict[int, float] = {}
    for doc_id, base_score in raw_scores.items():
        doc = doctors_by_id.get(doc_id)
        if doc is None:
            calibrated[doc_id] = base_score
            continue
        affinity = specialty_affinities.get(doc.specialty_slug, 0.0)
        calibrated[doc_id] = clamp_unit(base_score + calibration_weight * affinity)
    return calibrated


def _build_local_rationale_terms(
    effective_query: str,
    bridge_result: BridgeMatchResult,
) -> tuple[str, ...]:
    """Collect normalized query + local bridge terms for evidence-prioritized rationale text."""
    raw_terms: list[str] = []
    for tok in effective_query.split():
        cleaned = tok.strip(".,،؛:؟!()[]{}\"'«»|-_")
        if len(cleaned) >= 3:
            raw_terms.append(cleaned.lower())
    for card in bridge_result.matched_cards:
        if card.concept_fa:
            raw_terms.append(card.concept_fa.lower())
            for tok in card.concept_fa.split():
                if len(tok) >= 3:
                    raw_terms.append(tok.lower())
    for term in bridge_result.expansion_terms:
        low = term.strip().lower()
        if len(low) >= 3:
            raw_terms.append(low)
    return tuple(dict.fromkeys(raw_terms))


def _rationale_overlap_score(snippet: str, matched_terms: Sequence[str]) -> int:
    if not matched_terms:
        return 0
    low = snippet.lower()
    score = 0
    for term in matched_terms:
        if term in low:
            score += 2 if " " in term or len(term) >= 5 else 1
    return score


def _shares_upstream_gateway(embedder: object, online_llm: object | None) -> bool:
    """Return True when embedder and online LLM hit the exact same HTTP gateway base URL."""
    if online_llm is None:
        return False
    emb_url = getattr(embedder, "base_url", None)
    llm_url = getattr(online_llm, "base_url", None)
    if isinstance(emb_url, str) and isinstance(llm_url, str) and emb_url and llm_url:
        return emb_url.rstrip("/").lower() == llm_url.rstrip("/").lower()
    return False


class SpecialtyNotFoundError(LookupError):
    """Raised when a search request specifies a specialty_slug not present in SQL."""


def _hash_query_pii_free(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _build_profile_evidence_rationale(
    doc: Doctor,
    *,
    matched_terms: Sequence[str] = (),
) -> str:
    """Build a strictly non-diagnostic rationale grounded ONLY in the doctor's profile.

    Prioritizes profile fields (`subspecialties`, `clinical_focus`, `conditions_treated`,
    `publications_summary`) that overlap with matched local bridge/query terms.
    """
    spec_label = doc.specialty_name_fa or doc.specialty_slug
    candidates: list[str] = []

    if isinstance(doc.clinical_card_json, dict):
        try:
            enr = DoctorClinicalEnrichment.model_validate(doc.clinical_card_json)
            candidates.extend(enr.clean_card.subspecialties[:4])
            candidates.extend(enr.clean_card.clinical_focus[:4])
            candidates.extend(enr.clean_card.conditions_treated[:4])
            candidates.extend(enr.clean_card.publications_summary[:2])
        except Exception:  # noqa: BLE001
            pass

    if not candidates and isinstance(doc.metadata_json, dict):
        subs = doc.metadata_json.get("subspecialties")
        if isinstance(subs, list):
            candidates.extend(str(s) for s in subs[:4] if isinstance(s, str) and s.strip())

    deduped_candidates = list(dict.fromkeys(c.strip() for c in candidates if c and c.strip()))
    if matched_terms and deduped_candidates:
        ranked = sorted(
            enumerate(deduped_candidates),
            key=lambda pair: (-_rationale_overlap_score(pair[1], matched_terms), pair[0]),
        )
        deduped = [text for _, text in ranked[:3]]
    else:
        deduped = deduped_candidates[:3]

    if deduped:
        return f"حوزه ثبت‌شده در پروفایل پزشک ({spec_label}): " + "، ".join(deduped)
    return f"تخصص ثبت‌شده در پروفایل پزشک: {spec_label}"


class HybridDoctorSearchService:
    """Executes Qdrant hybrid retrieval, 4-level triage, drug awareness & live SQL ranking."""

    def __init__(
        self,
        *,
        vector_store: QdrantVectorStore | AsyncQdrantVectorStore,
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
        alias_target: str | None = None,
        cache: VersionedCacheProtocol | None = None,
        cache_embedding_ttl_seconds: int = 86400,
        cache_llm_ttl_seconds: int = 3600,
        telemetry_enabled: bool = True,
        enrichment_version: str = ENRICHMENT_VERSION,
        async_vector_store: AsyncQdrantVectorStore | None = None,
        local_bridge_matcher: LocalClinicalBridgeMatcher | None = None,
        mmr_lambda: float = 0.80,
        specialty_calibration_weight: float | None = None,
        dense_specialty_calibration_weight: float = _DENSE_SPECIALTY_CALIBRATION_WEIGHT,
        sparse_specialty_calibration_weight: float = _SPARSE_SPECIALTY_CALIBRATION_WEIGHT,
    ) -> None:
        self._vector_store = vector_store
        if async_vector_store is not None:
            self._async_vector_store: AsyncQdrantVectorStore = async_vector_store
        elif isinstance(vector_store, AsyncQdrantVectorStore):
            self._async_vector_store = vector_store
        else:
            self._async_vector_store = AsyncQdrantVectorStore(
                collection_name=vector_store.collection_name,
                sync_store=vector_store,
            )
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
        self._doctors_alias = doctors_alias or vector_store.collection_name
        self._alias_target = alias_target or self._doctors_alias
        self._alias_target_overridden = alias_target is not None
        self._cache: VersionedCacheProtocol = cache if cache is not None else NoOpHashCache()
        self._emb_ttl = cache_embedding_ttl_seconds
        self._llm_ttl = cache_llm_ttl_seconds
        self._telemetry_enabled = telemetry_enabled
        self._enrichment_version = enrichment_version
        self._local_bridge_matcher = (
            local_bridge_matcher
            if local_bridge_matcher is not None
            else LocalClinicalBridgeMatcher()
        )
        self._mmr_lambda = clamp_unit(mmr_lambda)
        self._specialty_calibration_weight_override: float | None = (
            max(0.0, min(0.35, specialty_calibration_weight))
            if specialty_calibration_weight is not None
            else None
        )
        self._dense_calibration_weight = max(0.0, min(0.35, dense_specialty_calibration_weight))
        self._sparse_calibration_weight = max(0.0, min(0.35, sparse_specialty_calibration_weight))

    @property
    def alias_target(self) -> str:
        """Resolved physical Qdrant collection name used in exact hash cache keys."""
        return self._alias_target

    def set_alias_target(self, physical_collection: str) -> None:
        """Update resolved alias target (e.g., after startup warmup or blue-green swap)."""
        if physical_collection.strip():
            self._alias_target = physical_collection.strip()
            self._alias_target_overridden = True

    def _get_global_mean_rating(self, db: Session) -> float:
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

    async def _aget_global_mean_rating(self, db: AsyncSession) -> float:
        now = time.monotonic()
        if (
            self._cached_global_mean is not None
            and (now - self._cached_mean_at) < self._mean_cache_ttl
        ):
            return self._cached_global_mean
        mean_val = (
            await db.execute(select(func.avg(Doctor.rating)).where(Doctor.review_count > 0))
        ).scalar_one()
        resolved = float(mean_val) if mean_val is not None else _DEFAULT_GLOBAL_MEAN_RATING
        with self._mean_lock:
            self._cached_global_mean = resolved
            self._cached_mean_at = time.monotonic()
        return resolved

    def _build_local_bridge_expansion_query(
        self,
        *,
        effective_query: str,
        bridge_result: BridgeMatchResult,
        det_signals: LLMClinicalSignals,
        protected_entities: tuple[str, ...],
    ) -> str | None:
        """Build a concise Persian-only bridge query for separate 0.70/0.30 blended retrieval.

        Keeping base retrieval clean prevents diluting exact patient words (meds, symptoms) and
        prevents long English mechanism phrases from biasing BM25/phonetic n-gram scores toward
        verbose bios.
        """
        persian_terms: list[str] = []
        if bridge_result.matched_cards:
            top_card = bridge_result.matched_cards[0]
            if top_card.concept_fa and _has_persian_chars(top_card.concept_fa):
                persian_terms.append(top_card.concept_fa)
        for term in bridge_result.expansion_terms:
            if _has_persian_chars(term) and len(term) <= 45:
                persian_terms.append(term)
            if len(persian_terms) >= _MAX_LOCAL_SPARSE_EXPANSION_TERMS:
                break
        for term in det_signals.clinical_expansion_terms[:2]:
            if _has_persian_chars(term):
                persian_terms.append(term)
        extra_terms = list(dict.fromkeys(persian_terms))[:_MAX_LOCAL_SPARSE_EXPANSION_TERMS]
        if not extra_terms:
            return None
        candidate = f"{effective_query} " + " ".join(extra_terms)
        if self._spell_shield.validate_rewrite_preserves_entities(candidate, protected_entities):
            return candidate
        return None

    def _retrieve_hits(
        self,
        *,
        query_text: str,
        query_vector: list[float],
        limit: int,
        specialty_slug: str | None,
        expanded_vector: list[float] | None = None,
        sparse_query_text: str | None = None,
    ) -> dict[int, float]:
        assert isinstance(self._vector_store, QdrantVectorStore)
        target_col = self._doctors_alias
        sparse_text = sparse_query_text if sparse_query_text is not None else query_text
        if self._vector_store.is_hybrid_collection(target_col):
            hits = self._vector_store.search_hybrid(
                query_vector=query_vector,
                bm25_sparse=encode_persian_bm25_sparse(sparse_text),
                phonetic_sparse=encode_phonetic_ngram_sparse(sparse_text),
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

    def _retrieve_sparse_fallback(
        self,
        *,
        query_text: str,
        limit: int,
        specialty_slug: str | None,
    ) -> dict[int, float]:
        assert isinstance(self._vector_store, QdrantVectorStore)
        hits = self._vector_store.search_sparse_only(
            bm25_sparse=encode_persian_bm25_sparse(query_text),
            phonetic_sparse=encode_phonetic_ngram_sparse(query_text),
            limit=limit,
            specialty_slug=specialty_slug,
            collection_name=self._doctors_alias,
        )
        return {hit.doctor_id: hit.score for hit in hits}

    async def _aretrieve_hits(
        self,
        *,
        query_text: str,
        query_vector: list[float],
        limit: int,
        specialty_slug: str | None,
        expanded_vector: list[float] | None = None,
        sparse_query_text: str | None = None,
    ) -> dict[int, float]:
        target_col = self._doctors_alias
        sparse_text = sparse_query_text if sparse_query_text is not None else query_text
        if await self._async_vector_store.is_hybrid_collection(target_col):
            hits = await self._async_vector_store.search_hybrid(
                query_vector=query_vector,
                bm25_sparse=encode_persian_bm25_sparse(sparse_text),
                phonetic_sparse=encode_phonetic_ngram_sparse(sparse_text),
                expanded_query_vector=expanded_vector,
                limit=limit,
                specialty_slug=specialty_slug,
                collection_name=target_col,
            )
        else:
            hits = await self._async_vector_store.search(
                query_vector,
                limit=limit,
                specialty_slug=specialty_slug,
                collection_name=target_col,
            )
        return {hit.doctor_id: hit.score for hit in hits}

    async def _aretrieve_sparse_fallback(
        self,
        *,
        query_text: str,
        limit: int,
        specialty_slug: str | None,
    ) -> dict[int, float]:
        hits = await self._async_vector_store.search_sparse_only(
            bm25_sparse=encode_persian_bm25_sparse(query_text),
            phonetic_sparse=encode_phonetic_ngram_sparse(query_text),
            limit=limit,
            specialty_slug=specialty_slug,
            collection_name=self._doctors_alias,
        )
        return {hit.doctor_id: hit.score for hit in hits}

    def _build_final_response(
        self,
        *,
        request: DoctorSemanticSearchRequest,
        effective_query: str,
        doctors_by_id: dict[int, Doctor],
        hit_scores: dict[int, float],
        global_mean: float,
        triage_decision: Any,
        med_result: Any,
        gate_result: Any,
        fail_open_triggered: bool,
        degraded_mode: bool,
        degraded_reason: str | None,
        cache_status: dict[str, bool],
        specialty_affinities: dict[str, float] | None = None,
        rationale_terms: Sequence[str] = (),
    ) -> DoctorSemanticSearchResponse:
        best_score = max(hit_scores.values()) if hit_scores else 0.0
        if (
            triage_decision.signals.complaint_domain == "out_of_domain"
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
                degraded_mode=degraded_mode,
                degraded_reason=degraded_reason,
                cache_status=cache_status,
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
                degraded_mode=degraded_mode,
                degraded_reason=degraded_reason,
                cache_status=cache_status,
                items=[],
            )

        calibration_weight = (
            self._specialty_calibration_weight_override
            if self._specialty_calibration_weight_override is not None
            else (
                self._sparse_calibration_weight
                if degraded_mode
                else self._dense_calibration_weight
            )
        )
        calibrated_scores = _apply_specialty_routing_calibration(
            hit_scores,
            doctors_by_id,
            specialty_affinities or {},
            calibration_weight=calibration_weight,
            specialty_filter_active=request.specialty_slug is not None,
        )
        urgent_floor = (
            _DEGRADED_SPARSE_URGENT_FLOOR
            if degraded_mode
            else URGENT_ONLINE_QUALITY_FLOOR
        )

        scored_candidates: list[tuple[ScoreBreakdown, Doctor]] = []
        for doc in doctors_by_id.values():
            if request.specialty_slug is not None and doc.specialty_slug != request.specialty_slug:
                continue
            if request.min_rating is not None and doc.rating < request.min_rating:
                continue
            if request.available_only and not doc.is_available:
                continue

            scores = compute_hybrid_score(
                semantic_similarity=calibrated_scores[doc.id],
                rating=doc.rating,
                review_count=doc.review_count,
                is_available=doc.is_available,
                weights=self._weights,
                global_mean_rating=global_mean,
                prior_weight=self._prior_weight,
                unrated_prior=self._unrated_rating_prior,
                is_online=doc.is_online,
                online_priority_flipped=triage_decision.online_priority_flipped,
                urgent_quality_floor=urgent_floor,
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
        reranked_candidates = apply_mmr_rerank(
            scored_candidates,
            limit=request.limit,
            lambda_mult=self._mmr_lambda,
            online_priority_flipped=triage_decision.online_priority_flipped,
            urgent_quality_floor=urgent_floor,
        )
        top_items = [
            DoctorSearchMatch(
                doctor=DoctorPublic.model_validate(doc),
                scores=scores,
                match_rationale_fa=_build_profile_evidence_rationale(
                    doc, matched_terms=rationale_terms
                ),
            )
            for scores, doc in reranked_candidates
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
            degraded_mode=degraded_mode,
            degraded_reason=degraded_reason,
            cache_status=cache_status,
            items=top_items,
        )

    def _build_telemetry_event(
        self,
        *,
        effective_query: str,
        request: DoctorSemanticSearchRequest,
        response: DoctorSemanticSearchResponse,
        latency_total_ms: float,
        stage_latencies_ms: dict[str, float],
        embedding_cache_hit: bool,
        llm_cache_hit: bool,
    ) -> TelemetryEvent:
        gate = response.confidence_gate
        return TelemetryEvent(
            query_hash=_hash_query_pii_free(effective_query),
            query_length=len(effective_query),
            specialty_filter=request.specialty_slug,
            emergency_level=response.emergency_level,
            confidence_gate_escalated=bool(gate and gate.escalate_to_llm),
            confidence_gate_triggers_json=list(gate.triggered_conditions) if gate else [],
            fail_open_triggered=response.fail_open_triggered,
            degraded_mode=response.degraded_mode,
            degraded_reason=response.degraded_reason,
            embedding_cache_hit=embedding_cache_hit,
            llm_cache_hit=llm_cache_hit,
            top_score=gate.initial_top_score if gate else None,
            specialty_margin=gate.specialty_margin if gate else None,
            result_count=response.total,
            latency_total_ms=round(latency_total_ms, 2),
            stage_latencies_json={k: round(v, 2) for k, v in stage_latencies_ms.items()},
            embedding_model=self._embedder.model_name,
            online_llm_model=(
                self._online_llm.model_name if self._online_llm is not None else None
            ),
            enrichment_version=self._enrichment_version,
            collection_alias=self._doctors_alias,
        )

    async def _arecord_telemetry(
        self,
        db: AsyncSession,
        *,
        effective_query: str,
        request: DoctorSemanticSearchRequest,
        response: DoctorSemanticSearchResponse,
        latency_total_ms: float,
        stage_latencies_ms: dict[str, float],
        embedding_cache_hit: bool,
        llm_cache_hit: bool,
    ) -> None:
        if not self._telemetry_enabled:
            return
        try:
            event = self._build_telemetry_event(
                effective_query=effective_query,
                request=request,
                response=response,
                latency_total_ms=latency_total_ms,
                stage_latencies_ms=stage_latencies_ms,
                embedding_cache_hit=embedding_cache_hit,
                llm_cache_hit=llm_cache_hit,
            )
            db.add(event)
            await db.commit()
        except Exception as exc:  # noqa: BLE001 — telemetry must never break patient search
            logger.warning("Telemetry write failed (fail-open): %s", type(exc).__name__)
            try:
                await db.rollback()
            except Exception:  # noqa: BLE001
                pass

    async def _arecord_telemetry_isolated(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        effective_query: str,
        request: DoctorSemanticSearchRequest,
        response: DoctorSemanticSearchResponse,
        latency_total_ms: float,
        stage_latencies_ms: dict[str, float],
        embedding_cache_hit: bool,
        llm_cache_hit: bool,
    ) -> None:
        """Persist PII-free telemetry inside a background session (non-blocking UX, P2-A12)."""
        if not self._telemetry_enabled:
            return
        try:
            async with session_factory() as bg_db:
                await self._arecord_telemetry(
                    bg_db,
                    effective_query=effective_query,
                    request=request,
                    response=response,
                    latency_total_ms=latency_total_ms,
                    stage_latencies_ms=stage_latencies_ms,
                    embedding_cache_hit=embedding_cache_hit,
                    llm_cache_hit=llm_cache_hit,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Background telemetry session failed (fail-open): %s",
                type(exc).__name__,
            )

    def search(
        self,
        db: Session,
        request: DoctorSemanticSearchRequest,
    ) -> DoctorSemanticSearchResponse:
        """Synchronous search entrypoint with P0-03 Fail-Open resilience."""
        if request.specialty_slug is not None:
            specialty_exists = db.execute(
                select(Specialty.id).where(Specialty.slug == request.specialty_slug)
            ).scalar_one_or_none()
            if specialty_exists is None:
                raise SpecialtyNotFoundError(f"Specialty '{request.specialty_slug}' was not found.")

        med_result = self._med_engine.scan(request.query)
        med_specialty_clues = infer_medication_specialty_clues(med_result)
        spell_result = self._spell_shield.normalize_query(request.query)
        effective_query = spell_result.corrected_text
        pii_scrub_result = scrub_patient_pii(effective_query)
        scrubbed_query = (
            pii_scrub_result.scrubbed_text if pii_scrub_result.pii_detected else effective_query
        )
        bridge_result = self._local_bridge_matcher.match(effective_query)
        det_signals = extract_deterministic_signals(effective_query)
        bridge_expansion_query = self._build_local_bridge_expansion_query(
            effective_query=effective_query,
            bridge_result=bridge_result,
            det_signals=det_signals,
            protected_entities=spell_result.protected_entities,
        )
        specialty_affinities = _combine_specialty_affinities(
            bridge_result.specialty_prior_scores,
            med_specialty_clues,
            bridge_confidence=bridge_result.top_score,
        )
        rationale_terms = _build_local_rationale_terms(effective_query, bridge_result)
        candidate_limit = max(request.limit * 10, 120)

        fail_open_triggered = False
        degraded_mode = False
        degraded_reason: str | None = None
        query_vector: list[float] | None = None

        try:
            query_vector = self._embedder.embed_query(scrubbed_query, already_cleaned=True)
            hit_scores = self._retrieve_hits(
                query_text=effective_query,
                query_vector=query_vector,
                limit=candidate_limit,
                specialty_slug=request.specialty_slug,
            )
            base_hit_scores = dict(hit_scores)
        except Exception as exc:  # noqa: BLE001 — P0-03 primary Fail-Open
            logger.warning(
                "Primary embedding failed; falling back to sparse: %s",
                type(exc).__name__,
            )
            fail_open_triggered = True
            degraded_mode = True
            degraded_reason = "embedding_fallback_sparse"
            hit_scores = self._retrieve_sparse_fallback(
                query_text=effective_query,
                limit=candidate_limit,
                specialty_slug=request.specialty_slug,
            )
            base_hit_scores = dict(hit_scores)
            base_top = max(base_hit_scores.values()) if base_hit_scores else 0.0
            if bridge_expansion_query is not None and (
                base_top < _SPARSE_BRIDGE_FALLBACK_TOP_THRESHOLD
                or len(hit_scores) < _SPARSE_BRIDGE_FALLBACK_MIN_HITS
            ):
                bridge_hits = self._retrieve_sparse_fallback(
                    query_text=bridge_expansion_query,
                    limit=min(candidate_limit, _SPARSE_BRIDGE_FALLBACK_LIMIT),
                    specialty_slug=request.specialty_slug,
                )
                for did, sc in bridge_hits.items():
                    hit_scores[did] = blend_retrieval_scores(
                        hit_scores.get(did),
                        sc,
                        base_weight=0.70,
                        expansion_weight=0.30,
                        expanded_only_weight=0.50,
                    )

        initial_top_score = max(base_hit_scores.values()) if base_hit_scores else 0.0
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
                if doc.id in base_hit_scores:
                    sc = base_hit_scores[doc.id]
                    if sc > specialty_top_scores.get(doc.specialty_slug, 0.0):
                        specialty_top_scores[doc.specialty_slug] = sc

        gate_result = evaluate_confidence_gate(
            query_text=effective_query,
            initial_top_score=initial_top_score,
            specialty_top_scores=specialty_top_scores,
            medication_check=med_result,
            deterministic_signals=det_signals,
            min_score_threshold=self._gate_min_score,
            specialty_margin_threshold=self._gate_specialty_margin,
            local_bridge_confidence=bridge_result.top_score,
            local_bridge_specialty_margin=bridge_result.specialty_margin,
            has_medication_specialty_clue=bool(med_specialty_clues),
            top1_specialty=_top_specialty_slug(specialty_top_scores),
            local_bridge_top_specialty=_top_specialty_slug(bridge_result.specialty_prior_scores),
            medication_top_specialty=_top_specialty_slug(med_specialty_clues),
        )

        active_signals = det_signals
        if gate_result.escalate_to_llm and self._online_llm is not None:
            active_signals, llm_fo = extract_signals_with_llm(
                scrubbed_query,
                self._online_llm,
                timeout_seconds=self._online_llm_timeout,
            )
            fail_open_triggered = fail_open_triggered or llm_fo

        if active_signals.clinical_expansion_terms and hit_scores and query_vector is not None:
            expansion_text = f"{scrubbed_query} | " + " ".join(
                active_signals.clinical_expansion_terms
            )
            if self._spell_shield.validate_rewrite_preserves_entities(
                expansion_text, spell_result.protected_entities
            ):
                try:
                    expanded_vec = self._embedder.embed_query(expansion_text, already_cleaned=True)
                    expanded_hits = self._retrieve_hits(
                        query_text=expansion_text,
                        sparse_query_text=bridge_expansion_query or effective_query,
                        query_vector=query_vector,
                        expanded_vector=expanded_vec,
                        limit=candidate_limit,
                        specialty_slug=request.specialty_slug,
                    )
                    for did, sc in expanded_hits.items():
                        hit_scores[did] = blend_retrieval_scores(hit_scores.get(did), sc)
                    missing_ids = [did for did in hit_scores if did not in doctors_by_id]
                    if missing_ids:
                        extra_docs = (
                            db.execute(select(Doctor).where(Doctor.id.in_(missing_ids)))
                            .scalars()
                            .all()
                        )
                        for doc in extra_docs:
                            doctors_by_id[doc.id] = doc
                except Exception as exc:  # noqa: BLE001 — P0-03 expansion Fail-Open
                    logger.warning(
                        "Expansion embedding failed; keeping base results: %s",
                        type(exc).__name__,
                    )
                    fail_open_triggered = True
                    degraded_mode = True
                    degraded_reason = degraded_reason or "expansion_embedding_skipped"

        triage_decision = evaluate_triage_level(active_signals)
        global_mean = self._get_global_mean_rating(db)
        return self._build_final_response(
            request=request,
            effective_query=effective_query,
            doctors_by_id=doctors_by_id,
            hit_scores=hit_scores,
            global_mean=global_mean,
            triage_decision=triage_decision,
            med_result=med_result,
            gate_result=gate_result,
            fail_open_triggered=fail_open_triggered,
            degraded_mode=degraded_mode,
            degraded_reason=degraded_reason,
            cache_status={"embedding_hit": False, "llm_hit": False},
            specialty_affinities=specialty_affinities,
            rationale_terms=rationale_terms,
        )

    async def asearch(
        self,
        db: AsyncSession,
        request: DoctorSemanticSearchRequest,
        *,
        background_tasks: BackgroundTasks | None = None,
        telemetry_session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> DoctorSemanticSearchResponse:
        """100% async search with TTL alias refresh, exact hash cache & P0-03 Fail-Open."""
        t_start = time.perf_counter()
        stages: dict[str, float] = {}

        # Refresh TTL-cached alias target so runtime Blue-Green swaps invalidate cache keys (P1-A06)
        resolved_alias = await self._async_vector_store.resolve_alias_target(self._doctors_alias)
        if resolved_alias and (
            resolved_alias != self._doctors_alias or not self._alias_target_overridden
        ):
            self._alias_target = resolved_alias

        if request.specialty_slug is not None:
            specialty_exists = (
                await db.execute(
                    select(Specialty.id).where(Specialty.slug == request.specialty_slug)
                )
            ).scalar_one_or_none()
            if specialty_exists is None:
                raise SpecialtyNotFoundError(f"Specialty '{request.specialty_slug}' was not found.")

        t0 = time.perf_counter()
        med_result = self._med_engine.scan(request.query)
        med_specialty_clues = infer_medication_specialty_clues(med_result)
        stages["med_scan_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        spell_result = self._spell_shield.normalize_query(request.query)
        effective_query = spell_result.corrected_text
        stages["spell_shield_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        pii_scrub_result = scrub_patient_pii(effective_query)
        scrubbed_query = (
            pii_scrub_result.scrubbed_text if pii_scrub_result.pii_detected else effective_query
        )
        stages["pii_scrub_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        bridge_result = self._local_bridge_matcher.match(effective_query)
        stages["local_bridge_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        det_signals = extract_deterministic_signals(effective_query)
        stages["det_signals_ms"] = (time.perf_counter() - t0) * 1000

        bridge_expansion_query = self._build_local_bridge_expansion_query(
            effective_query=effective_query,
            bridge_result=bridge_result,
            det_signals=det_signals,
            protected_entities=spell_result.protected_entities,
        )
        specialty_affinities = _combine_specialty_affinities(
            bridge_result.specialty_prior_scores,
            med_specialty_clues,
            bridge_confidence=bridge_result.top_score,
        )
        rationale_terms = _build_local_rationale_terms(effective_query, bridge_result)

        candidate_limit = max(request.limit * 10, 120)
        fail_open_triggered = False
        degraded_mode = False
        degraded_reason: str | None = None
        emb_cache_hit = False
        llm_cache_hit = False
        query_vector: list[float] | None = None

        emb_key = build_versioned_cache_key(
            namespace="emb",
            normalized_query=scrubbed_query,
            model_name=self._embedder.model_name,
            alias_target=self._alias_target,
            enrichment_version=self._enrichment_version,
        )

        t0 = time.perf_counter()
        try:
            query_vector = await self._cache.aget_embedding(emb_key)
            if query_vector is not None:
                emb_cache_hit = True
            else:
                aembed = getattr(self._embedder, "aembed_query", None)
                if callable(aembed):
                    query_vector = await aembed(scrubbed_query, already_cleaned=True)
                else:
                    query_vector = self._embedder.embed_query(scrubbed_query, already_cleaned=True)
                await self._cache.aset_embedding(
                    emb_key, query_vector, ttl_seconds=self._emb_ttl
                )
            stages["embed_primary_ms"] = (time.perf_counter() - t0) * 1000

            t_qd = time.perf_counter()
            hit_scores = await self._aretrieve_hits(
                query_text=effective_query,
                query_vector=query_vector,
                limit=candidate_limit,
                specialty_slug=request.specialty_slug,
            )
            base_hit_scores = dict(hit_scores)
            stages["qdrant_primary_ms"] = (time.perf_counter() - t_qd) * 1000
        except Exception as exc:  # noqa: BLE001 — P0-03 primary Fail-Open
            stages["embed_primary_ms"] = (time.perf_counter() - t0) * 1000
            logger.warning(
                "Async primary embedding failed; degrading to local sparse RRF: %s",
                type(exc).__name__,
            )
            fail_open_triggered = True
            degraded_mode = True
            degraded_reason = "embedding_fallback_sparse"
            query_vector = None
            t_qd = time.perf_counter()
            hit_scores = await self._aretrieve_sparse_fallback(
                query_text=effective_query,
                limit=candidate_limit,
                specialty_slug=request.specialty_slug,
            )
            base_hit_scores = dict(hit_scores)
            base_top = max(base_hit_scores.values()) if base_hit_scores else 0.0
            if bridge_expansion_query is not None and (
                base_top < _SPARSE_BRIDGE_FALLBACK_TOP_THRESHOLD
                or len(hit_scores) < _SPARSE_BRIDGE_FALLBACK_MIN_HITS
            ):
                bridge_hits = await self._aretrieve_sparse_fallback(
                    query_text=bridge_expansion_query,
                    limit=min(candidate_limit, _SPARSE_BRIDGE_FALLBACK_LIMIT),
                    specialty_slug=request.specialty_slug,
                )
                for did, sc in bridge_hits.items():
                    hit_scores[did] = blend_retrieval_scores(
                        hit_scores.get(did),
                        sc,
                        base_weight=0.70,
                        expansion_weight=0.30,
                        expanded_only_weight=0.50,
                    )
            stages["qdrant_sparse_fallback_ms"] = (time.perf_counter() - t_qd) * 1000

        # Live SQL fetch (ALWAYS uncached for real-time is_online / is_available / rating)
        t0 = time.perf_counter()
        initial_top_score = max(base_hit_scores.values()) if base_hit_scores else 0.0
        doctors_by_id: dict[int, Doctor] = {}
        specialty_top_scores: dict[str, float] = {}
        if hit_scores:
            fetched_docs = (
                (await db.execute(select(Doctor).where(Doctor.id.in_(list(hit_scores.keys())))))
                .scalars()
                .all()
            )
            for doc in fetched_docs:
                doctors_by_id[doc.id] = doc
                if doc.id in base_hit_scores:
                    sc = base_hit_scores[doc.id]
                    if sc > specialty_top_scores.get(doc.specialty_slug, 0.0):
                        specialty_top_scores[doc.specialty_slug] = sc
        stages["sql_fetch_live_ms"] = (time.perf_counter() - t0) * 1000

        gate_result = evaluate_confidence_gate(
            query_text=effective_query,
            initial_top_score=initial_top_score,
            specialty_top_scores=specialty_top_scores,
            medication_check=med_result,
            deterministic_signals=det_signals,
            min_score_threshold=self._gate_min_score,
            specialty_margin_threshold=self._gate_specialty_margin,
            local_bridge_confidence=bridge_result.top_score,
            local_bridge_specialty_margin=bridge_result.specialty_margin,
            has_medication_specialty_clue=bool(med_specialty_clues),
            top1_specialty=_top_specialty_slug(specialty_top_scores),
            local_bridge_top_specialty=_top_specialty_slug(bridge_result.specialty_prior_scores),
            medication_top_specialty=_top_specialty_slug(med_specialty_clues),
        )

        active_signals: LLMClinicalSignals = det_signals
        skip_online_llm_shared_outage = (
            degraded_reason == "embedding_fallback_sparse"
            and _shares_upstream_gateway(self._embedder, self._online_llm)
        )
        if gate_result.escalate_to_llm and self._online_llm is not None:
            if skip_online_llm_shared_outage:
                logger.warning(
                    "Skipping online LLM call because shared upstream gateway failed "
                    "during embedding (P1-A07)."
                )
                fail_open_triggered = True
                stages["online_llm_skipped_ms"] = 0.0
            else:
                t0 = time.perf_counter()
                llm_key = build_versioned_cache_key(
                    namespace="llm",
                    normalized_query=scrubbed_query,
                    model_name=self._online_llm.model_name,
                    alias_target=self._alias_target,
                    enrichment_version=self._enrichment_version,
                )
                cached_sig = await self._cache.aget_signals(llm_key)
                if cached_sig is not None:
                    try:
                        active_signals = LLMClinicalSignals.model_validate(cached_sig)
                        llm_cache_hit = True
                    except Exception:  # noqa: BLE001
                        cached_sig = None
                if cached_sig is None:
                    active_signals, llm_fo = await aextract_signals_with_llm(
                        scrubbed_query,
                        self._online_llm,
                        timeout_seconds=self._online_llm_timeout,
                    )
                    fail_open_triggered = fail_open_triggered or llm_fo
                    if not llm_fo:
                        await self._cache.aset_signals(
                            llm_key, active_signals.model_dump(), ttl_seconds=self._llm_ttl
                        )
                stages["online_llm_ms"] = (time.perf_counter() - t0) * 1000

        if active_signals.clinical_expansion_terms and hit_scores and query_vector is not None:
            expansion_text = f"{scrubbed_query} | " + " ".join(
                active_signals.clinical_expansion_terms
            )
            if self._spell_shield.validate_rewrite_preserves_entities(
                expansion_text, spell_result.protected_entities
            ):
                t0 = time.perf_counter()
                try:
                    exp_key = build_versioned_cache_key(
                        namespace="emb",
                        normalized_query=expansion_text,
                        model_name=self._embedder.model_name,
                        alias_target=self._alias_target,
                        enrichment_version=self._enrichment_version,
                    )
                    expanded_vec = await self._cache.aget_embedding(exp_key)
                    if expanded_vec is None:
                        aembed = getattr(self._embedder, "aembed_query", None)
                        if callable(aembed):
                            expanded_vec = await aembed(expansion_text, already_cleaned=True)
                        else:
                            expanded_vec = self._embedder.embed_query(
                                expansion_text, already_cleaned=True
                            )
                        await self._cache.aset_embedding(
                            exp_key, expanded_vec, ttl_seconds=self._emb_ttl
                        )
                    expanded_hits = await self._aretrieve_hits(
                        query_text=expansion_text,
                        sparse_query_text=bridge_expansion_query or effective_query,
                        query_vector=query_vector,
                        expanded_vector=expanded_vec,
                        limit=candidate_limit,
                        specialty_slug=request.specialty_slug,
                    )
                    for did, sc in expanded_hits.items():
                        hit_scores[did] = blend_retrieval_scores(hit_scores.get(did), sc)
                    missing_ids = [did for did in hit_scores if did not in doctors_by_id]
                    if missing_ids:
                        extra_docs = (
                            (await db.execute(select(Doctor).where(Doctor.id.in_(missing_ids))))
                            .scalars()
                            .all()
                        )
                        for doc in extra_docs:
                            doctors_by_id[doc.id] = doc
                except Exception as exc:  # noqa: BLE001 — P0-03 expansion Fail-Open
                    logger.warning(
                        "Async expansion embedding failed; keeping base results: %s",
                        type(exc).__name__,
                    )
                    fail_open_triggered = True
                    degraded_mode = True
                    degraded_reason = degraded_reason or "expansion_embedding_skipped"
                stages["expansion_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        triage_decision = evaluate_triage_level(active_signals)
        global_mean = await self._aget_global_mean_rating(db)
        response = self._build_final_response(
            request=request,
            effective_query=effective_query,
            doctors_by_id=doctors_by_id,
            hit_scores=hit_scores,
            global_mean=global_mean,
            triage_decision=triage_decision,
            med_result=med_result,
            gate_result=gate_result,
            fail_open_triggered=fail_open_triggered,
            degraded_mode=degraded_mode,
            degraded_reason=degraded_reason,
            cache_status={
                "embedding_hit": emb_cache_hit,
                "llm_hit": llm_cache_hit,
            },
            specialty_affinities=specialty_affinities,
            rationale_terms=rationale_terms,
        )
        stages["rank_serialize_ms"] = (time.perf_counter() - t0) * 1000
        total_ms = (time.perf_counter() - t_start) * 1000

        if background_tasks is not None and telemetry_session_factory is not None:
            background_tasks.add_task(
                self._arecord_telemetry_isolated,
                telemetry_session_factory,
                effective_query=effective_query,
                request=request,
                response=response,
                latency_total_ms=total_ms,
                stage_latencies_ms=stages,
                embedding_cache_hit=emb_cache_hit,
                llm_cache_hit=llm_cache_hit,
            )
        else:
            await self._arecord_telemetry(
                db,
                effective_query=effective_query,
                request=request,
                response=response,
                latency_total_ms=total_ms,
                stage_latencies_ms=stages,
                embedding_cache_hit=emb_cache_hit,
                llm_cache_hit=llm_cache_hit,
            )
        return response
