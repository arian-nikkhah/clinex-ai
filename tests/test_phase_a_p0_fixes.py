"""Comprehensive tests for Phase A commercial infrastructure & P0-01/P0-02/P0-03 fixes."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from openai import APIConnectionError, APITimeoutError, InternalServerError
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from clinex_ai.cache.redis_cache import (
    InMemoryHashCache,
    RedisHashCache,
    build_versioned_cache_key,
)
from clinex_ai.core.config import Settings
from clinex_ai.db import (
    Doctor,
    IntakeSummary,
    Specialty,
    TelemetryEvent,
    TriageSession,
    create_async_db_engine,
    create_db_engine,
    get_async_db_for_factory,
    get_async_session_factory,
    get_session_factory,
    init_db,
)
from clinex_ai.db.session import get_async_db
from clinex_ai.main import create_app
from clinex_ai.providers.base import EmbeddingProviderError
from clinex_ai.providers.gapgpt import GapGPTEmbeddingProvider
from clinex_ai.schemas.clinical import LLMClinicalSignals
from clinex_ai.schemas.search import DoctorSemanticSearchRequest
from clinex_ai.schemas.session import ConfirmedMedicationItem, IntakeSummaryDraft
from clinex_ai.search import (
    AsyncQdrantVectorStore,
    HybridDoctorSearchService,
    HybridWeights,
    QdrantVectorStore,
    sync_doctors_hybrid_v2,
)
from clinex_ai.triage.rules_engine import evaluate_triage_level
from clinex_ai.triage.signal_extractor import (
    _merge_det_and_llm_signals,
    extract_deterministic_signals,
)

_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "persian_negation_triage_cases.json"
_NEGATION_CASES: list[dict[str, Any]] = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))


class _KeywordEmbedder:
    """Deterministic lightweight embedder for isolated async search tests."""

    _AXES: tuple[tuple[str, ...], ...] = (
        ("سردرد", "تشنج", "ضعف", "سکته", "فلج", "میگرن"),
        ("افسردگی", "خودکشی", "اضطراب", "پانیک", "بحران"),
        ("تمرکز", "ADHD", "بیش‌فعالی", "دوپامین", "روانشناس"),
    )

    def __init__(self, model_name: str = "mock-emb-v1") -> None:
        self._model_name = model_name
        self.calls: int = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return len(self._AXES)

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        raw = [
            float(sum(1 for kw in group if kw.lower() in lowered)) + 0.05
            for group in self._AXES
        ]
        norm = math.sqrt(sum(v * v for v in raw))
        return [v / norm for v in raw]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str, *, already_cleaned: bool = False) -> list[float]:
        _ = already_cleaned
        self.calls += 1
        return self._encode(text)

    async def aembed_query(self, text: str, *, already_cleaned: bool = False) -> list[float]:
        _ = already_cleaned
        self.calls += 1
        return self._encode(text)


class _FailingEmbedder:
    """Embedder that raises a configured error on primary or expansion query embedding."""

    def __init__(self, exc: Exception, *, fail_only_on_expansion: bool = False) -> None:
        self._exc = exc
        self._fail_only_on_expansion = fail_only_on_expansion
        self._base = _KeywordEmbedder(model_name="mock-failing-emb")
        self.query_calls: int = 0

    @property
    def model_name(self) -> str:
        return self._base.model_name

    @property
    def dimension(self) -> int:
        return self._base.dimension

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return self._base.embed_passages(texts)

    def embed_query(self, text: str, *, already_cleaned: bool = False) -> list[float]:
        self.query_calls += 1
        if not self._fail_only_on_expansion or "|" in text:
            raise self._exc
        return self._base.embed_query(text, already_cleaned=already_cleaned)

    async def aembed_query(self, text: str, *, already_cleaned: bool = False) -> list[float]:
        self.query_calls += 1
        if not self._fail_only_on_expansion or "|" in text:
            raise self._exc
        return await self._base.aembed_query(text, already_cleaned=already_cleaned)


class _ExpandingMockLLM:
    """Mock LLM returning expansion terms to verify expansion-leg Fail-Open."""

    @property
    def model_name(self) -> str:
        return "mock-expanding-llm"

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        timeout_seconds: float | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        _ = (system_prompt, user_prompt, timeout_seconds, max_tokens, temperature)
        return {
            "complaint_domain": "psychiatry",
            "onset_speed": "chronic_months_years",
            "neuro_red_flags": [],
            "psych_risk_signals": [],
            "is_persian_colloquial_hyperbole": False,
            "clinical_expansion_terms": ["ADHD", "dopaminergic pathway"],
            "negated_conditions": [],
            "multi_complaint": False,
        }

    async def acomplete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        timeout_seconds: float | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        return self.complete_json(
            system_prompt,
            user_prompt,
            timeout_seconds=timeout_seconds,
            max_tokens=max_tokens,
            temperature=temperature,
        )


def _seed_mini_doctors(db_url: str, vstore: QdrantVectorStore, embedder: _KeywordEmbedder) -> None:
    engine = create_db_engine(db_url, echo=False)
    init_db(engine)
    factory = get_session_factory(engine)
    with factory() as session:
        neuro = Specialty(slug="neurology", name_fa="مغز و اعصاب", name_en="Neurology")
        psych = Specialty(slug="psychiatry", name_fa="روانپزشکی", name_en="Psychiatry")
        session.add_all([neuro, psych])
        session.flush()

        d1 = Doctor(
            external_id="doc-high-offline",
            full_name="دکتر آفلاین دقیق",
            specialty_id=psych.id,
            bio="فوق تخصص روانپزشکی، درمان بحران روحی، پانیک حاد، افکار خودکشی و افسردگی.",
            rating=4.9,
            review_count=120,
            is_available=True,
            is_online=False,
            source_platform="snappdoctor",
        )
        d2 = Doctor(
            external_id="doc-good-online",
            full_name="دکتر آنلاین فوری",
            specialty_id=psych.id,
            bio="متخصص روانپزشکی، مشاوره اضطراب، پانیک و افکار خودکشی، آماده ویزیت آنلاین.",
            rating=4.4,
            review_count=60,
            is_available=True,
            is_online=True,
            source_platform="snappdoctor",
        )
        d3 = Doctor(
            external_id="doc-neuro-migraine",
            full_name="دکتر مغز و اعصاب",
            specialty_id=neuro.id,
            bio="متخصص مغز و اعصاب، درمان سردرد مزمن، میگرن، گزگز و تشنج.",
            rating=4.8,
            review_count=85,
            is_available=True,
            is_online=True,
            source_platform="snappdoctor",
        )
        session.add_all([d1, d2, d3])
        session.commit()
        sync_doctors_hybrid_v2(
            session,
            vstore,
            embedder,
            physical_collection="clinex_doctors_v2",
            alias_name="clinex_doctors_active",
        )
    engine.dispose()


# --- P0-01: Clause-Boundary Persian Negation & Fail-Safe ---


@pytest.mark.parametrize(
    "case",
    _NEGATION_CASES,
    ids=[str(item["id"]) for item in _NEGATION_CASES],
)
def test_p0_01_negation_fixture_case(case: dict[str, Any]) -> None:
    signals = extract_deterministic_signals(
        case["text_fa"],
        context_risk_code=case.get("context_risk_code"),
    )
    decision = evaluate_triage_level(signals)

    assert decision.emergency_level == case["expected_triage_level"], (
        f"{case['id']}: got level {decision.emergency_level} "
        f"(rules={decision.triggered_rules}, signals={signals.model_dump()})"
    )
    has_115 = bool(
        decision.emergency_alert is not None
        and decision.emergency_alert.show_banner
        and "115" in decision.emergency_alert.emergency_numbers
    )
    assert has_115 is case["expected_alert_115"], f"{case['id']}: alert_115 mismatch"
    if case["expected_alert_115"]:
        assert decision.emergency_alert is not None
        assert decision.emergency_alert.blocks_user_flow is False


def test_p0_01_anti_resurrection_blocks_llm_reinjecting_negated_flag() -> None:
    det = extract_deterministic_signals(
        "از دیروز بی‌حالم ولی فلج یک سمت بدن یا کج شدن صورت ندارم."
    )
    assert "hemiparesis" in det.negated_conditions
    assert "facial_droop" in det.negated_conditions

    hallucinating_llm = LLMClinicalSignals(
        complaint_domain="neurology",
        onset_speed="acute_hours_days",
        neuro_red_flags=["hemiparesis", "facial_droop"],
        psych_risk_signals=[],
        is_persian_colloquial_hyperbole=False,
    )
    merged = _merge_det_and_llm_signals(det, hallucinating_llm)
    assert "hemiparesis" not in merged.neuro_red_flags
    assert "facial_droop" not in merged.neuro_red_flags

    decision = evaluate_triage_level(merged)
    assert decision.emergency_level == 0


def test_p0_01_thunderclap_keeps_sudden_onset_on_merge() -> None:
    det = extract_deterministic_signals("ناگهان دچار سردرد رعدآسا شدم.")
    llm_sig = LLMClinicalSignals(
        complaint_domain="neurology",
        onset_speed="acute_hours_days",
        neuro_red_flags=[],
        psych_risk_signals=[],
        is_persian_colloquial_hyperbole=False,
    )
    merged = _merge_det_and_llm_signals(det, llm_sig)
    assert "thunderclap_headache" in merged.neuro_red_flags
    assert merged.onset_speed == "sudden_thunderclap"
    assert evaluate_triage_level(merged).emergency_level == 3


# --- P0-02: 4-Level Triage Constraints, Confirmed Medications & PII-Free Telemetry ---


def test_p0_02_session_four_level_constraints_and_med_confirmation_lock() -> None:
    engine = create_db_engine("sqlite:///:memory:", echo=False)
    init_db(engine)
    factory = get_session_factory(engine)
    try:
        with factory() as db:
            # Valid Level 1 soft screening session
            s1 = TriageSession(
                initial_complaint="افسردگی شدید دارم",
                emergency_level=1,
                red_flag_triggered=False,
                red_flag_severity="soft_screening",
                clinical_signals_json={"complaint_domain": "psychiatry"},
                medications_state_json=[
                    {"name": "سرترالین", "requires_confirmation": True, "confirmed": False}
                ],
            )
            db.add(s1)
            db.flush()

            summary = IntakeSummary(
                session_id=s1.id,
                chief_complaint="افسردگی شدید",
                symptom_summary="شکایت از افسردگی شدید و ناامیدی طی چند هفته اخیر",
                clarifying_qa=[],
                confirmed_medications_json=[
                    ConfirmedMedicationItem(
                        canonical_generic="sertraline",
                        matched_name="سرترالین ۵۰",
                        dose="50mg daily",
                        duration="6 months",
                    ).model_dump()
                ],
                patient_approved=True,
                approved_at=datetime.now(UTC),
            )
            db.add(summary)
            db.commit()

        # Mismatched emergency_level=2 with red_flag_triggered=False MUST be rejected
        with factory() as db:
            bad_session = TriageSession(
                initial_complaint="حمله پانیک شدید",
                emergency_level=2,
                red_flag_triggered=False,
                red_flag_severity="urgent",
            )
            db.add(bad_session)
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()
    finally:
        engine.dispose()

    # Pydantic enforces requires_confirmation=True & confirmed_by_patient=True
    with pytest.raises(ValidationError):
        ConfirmedMedicationItem(
            canonical_generic="sertraline",
            matched_name="سرترالین",
            requires_confirmation=False,  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        ConfirmedMedicationItem(
            canonical_generic="sertraline",
            matched_name="سرترالین",
            confirmed_by_patient=False,  # type: ignore[arg-type]
        )

    draft = IntakeSummaryDraft(
        session_id=uuid4(),
        chief_complaint="بی‌خوابی مزمن",
        symptom_summary="شکایت از بی‌خوابی مزمن در طول دو ماه گذشته بدون علائم خطر",
        confirmed_medications_json=[
            ConfirmedMedicationItem(
                canonical_generic="melatonin",
                matched_name="ملاتونین",
            )
        ],
    )
    assert draft.confirmed_medications_json[0].requires_confirmation is True
    assert draft.confirmed_medications_json[0].confirmed_by_patient is True


# --- P0-03: Embedding Resilience & Fail-Open (HTTP 200, 0% HTTP 500) ---


@pytest.mark.parametrize(
    "error_factory",
    [
        lambda: APITimeoutError(
            request=httpx.Request("POST", "https://api.gapgpt.ir/v1/embeddings")  # type: ignore[arg-type]
        ),
        lambda: InternalServerError(
            message="503 Service Unavailable",
            response=httpx.Response(
                503, request=httpx.Request("POST", "https://api.gapgpt.ir/v1/embeddings")
            ),  # type: ignore[arg-type]
            body=None,
        ),
        lambda: APIConnectionError(
            request=httpx.Request("POST", "https://api.gapgpt.ir/v1/embeddings")  # type: ignore[arg-type]
        ),
    ],
    ids=["timeout", "http_503", "disconnect"],
)
async def test_p0_03_primary_embedding_outage_returns_200_sparse_fallback(
    tmp_path: Path,
    error_factory: Any,
) -> None:
    db_file = tmp_path / "p0_03.db"
    sync_url = f"sqlite:///{db_file.as_posix()}"
    vstore = QdrantVectorStore(collection_name="clinex_doctors_active", path=":memory:")
    _seed_mini_doctors(sync_url, vstore, _KeywordEmbedder())

    async_engine = create_async_db_engine(sync_url, echo=False)
    async_factory = get_async_session_factory(async_engine)
    async_vstore = AsyncQdrantVectorStore(
        collection_name="clinex_doctors_active", sync_store=vstore
    )
    service = HybridDoctorSearchService(
        vector_store=vstore,
        async_vector_store=async_vstore,
        embedder=_FailingEmbedder(error_factory()),
        weights=HybridWeights(semantic=1.0, rating=0.0, availability=0.0),
        doctors_alias="clinex_doctors_active",
        alias_target="clinex_doctors_v2",
        cache=InMemoryHashCache(),
        telemetry_enabled=True,
    )

    app = create_app(
        Settings(
            app_env="test",
            db_backend="sqlite",
            database_url=sync_url,
            qdrant_path=":memory:",
        )
    )
    app.state.search_service = service
    app.state.vector_store = async_vstore

    async def _override_db() -> Any:
        async for sess in get_async_db_for_factory(async_factory):
            yield sess

    app.dependency_overrides[get_async_db] = _override_db

    raw_complaint = "میگرن و سردرد شدید قدیمی دارم نام من علی رضایی 09120001122"
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            resp = await client.post(
                "/api/v1/doctors/search",
                json={"query": raw_complaint, "limit": 5},
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["fail_open_triggered"] is True
        assert body["degraded_mode"] is True
        assert body["degraded_reason"] == "embedding_fallback_sparse"
        assert body["total"] >= 1
        assert body["disclaimer"]["is_diagnosis"] is False
        assert body["disclaimer"]["is_prescription"] is False

        # Verify PII-free TelemetryEvent persisted WITHOUT raw patient text
        async with async_factory() as check_db:
            events = (await check_db.execute(select(TelemetryEvent))).scalars().all()
            assert len(events) == 1
            ev = events[0]
            assert len(ev.query_hash) == 64
            assert ev.degraded_mode is True
            assert ev.degraded_reason == "embedding_fallback_sparse"
            serialized = json.dumps(
                {
                    "query_hash": ev.query_hash,
                    "degraded_reason": ev.degraded_reason,
                    "stages": ev.stage_latencies_json,
                },
                ensure_ascii=False,
            )
            assert "علی رضایی" not in serialized
            assert "09120001122" not in serialized
    finally:
        app.dependency_overrides.clear()
        await async_engine.dispose()
        vstore.close()


async def test_p0_03_expansion_embedding_failure_preserves_base_hits(tmp_path: Path) -> None:
    db_file = tmp_path / "p0_03_exp.db"
    sync_url = f"sqlite:///{db_file.as_posix()}"
    vstore = QdrantVectorStore(collection_name="clinex_doctors_active", path=":memory:")
    _seed_mini_doctors(sync_url, vstore, _KeywordEmbedder())

    async_engine = create_async_db_engine(sync_url, echo=False)
    async_factory = get_async_session_factory(async_engine)
    service = HybridDoctorSearchService(
        vector_store=vstore,
        embedder=_FailingEmbedder(
            TimeoutError("expansion timed out"), fail_only_on_expansion=True
        ),
        online_llm=_ExpandingMockLLM(),
        weights=HybridWeights(semantic=1.0, rating=0.0, availability=0.0),
        confidence_gate_min_score=0.99,  # force escalation so expansion runs
        doctors_alias="clinex_doctors_active",
        alias_target="clinex_doctors_v2",
        cache=InMemoryHashCache(),
        telemetry_enabled=False,
    )
    try:
        async with async_factory() as db:
            res = await service.asearch(
                db,
                DoctorSemanticSearchRequest(query="عدم تمرکز شدید و اضطراب دارم", limit=3),
            )
        assert res.total >= 1
        assert res.fail_open_triggered is True
        assert res.degraded_mode is True
        assert res.degraded_reason == "expansion_embedding_skipped"
    finally:
        await async_engine.dispose()
        vstore.close()


async def test_p0_03_gapgpt_aembed_query_retries_then_wraps_error() -> None:
    provider = GapGPTEmbeddingProvider(
        api_key="test-key-not-real",
        model_name="gemini-embedding-2",
        base_url="http://127.0.0.1:1/v1",
        timeout_seconds=0.5,
        max_retries=1,
    )
    attempts = 0

    class _FakeEmbeddings:
        async def create(self, **kwargs: Any) -> Any:
            nonlocal attempts
            attempts += 1
            _ = kwargs
            raise APITimeoutError(
                request=httpx.Request("POST", "http://127.0.0.1:1/v1/embeddings")  # type: ignore[arg-type]
            )

    class _FakeClient:
        embeddings = _FakeEmbeddings()

    provider._async_client = _FakeClient()  # type: ignore[assignment]
    with pytest.raises(EmbeddingProviderError) as exc_info:
        await provider.aembed_query("سردرد مزمن")
    assert exc_info.value.reason == "embedding_timeout_or_5xx"
    assert attempts == 2  # initial attempt + 1 bounded retry


# --- Redis Exact Hash Cache & Live SQL Bypass ---


def test_versioned_cache_key_determinism_and_invalidation() -> None:
    base = build_versioned_cache_key(
        namespace="emb",
        normalized_query="سردرد مزمن",
        model_name="gemini-embedding-2",
        alias_target="clinex_doctors_v2",
        enrichment_version="p2.5_v1",
    )
    same = build_versioned_cache_key(
        namespace="emb",
        normalized_query="سردرد مزمن",
        model_name="gemini-embedding-2",
        alias_target="clinex_doctors_v2",
        enrichment_version="p2.5_v1",
    )
    assert base == same
    assert base != build_versioned_cache_key(
        namespace="emb",
        normalized_query="سردرد مزمن",
        model_name="bge-m3",
        alias_target="clinex_doctors_v2",
        enrichment_version="p2.5_v1",
    )
    assert base != build_versioned_cache_key(
        namespace="emb",
        normalized_query="سردرد مزمن",
        model_name="gemini-embedding-2",
        alias_target="clinex_doctors_v3",
        enrichment_version="p2.5_v1",
    )
    assert base != build_versioned_cache_key(
        namespace="emb",
        normalized_query="سردرد مزمن",
        model_name="gemini-embedding-2",
        alias_target="clinex_doctors_v2",
        enrichment_version="p2.5_v2",
    )


async def test_redis_hash_cache_unreachable_is_fail_open() -> None:
    cache = RedisHashCache("redis://127.0.0.1:1/0", socket_timeout_seconds=0.2)
    try:
        assert await cache.ping() is False
        assert await cache.aget_embedding("k") is None
        assert await cache.aget_signals("k") is None
        await cache.aset_embedding("k", [0.1, 0.2], ttl_seconds=60)
        await cache.aset_signals("k", {"a": 1}, ttl_seconds=60)
    finally:
        await cache.aclose()


async def test_cache_hit_never_caches_live_sql_is_online_flag(tmp_path: Path) -> None:
    db_file = tmp_path / "cache_live_sql.db"
    sync_url = f"sqlite:///{db_file.as_posix()}"
    vstore = QdrantVectorStore(collection_name="clinex_doctors_active", path=":memory:")
    embedder = _KeywordEmbedder()
    _seed_mini_doctors(sync_url, vstore, embedder)

    async_engine = create_async_db_engine(sync_url, echo=False)
    async_factory = get_async_session_factory(async_engine)
    cache = InMemoryHashCache()
    service = HybridDoctorSearchService(
        vector_store=vstore,
        embedder=embedder,
        weights=HybridWeights(semantic=1.0, rating=0.0, availability=0.0),
        doctors_alias="clinex_doctors_active",
        alias_target="clinex_doctors_v2",
        cache=cache,
        telemetry_enabled=False,
    )
    req = DoctorSemanticSearchRequest(
        query="افکار خودکشی دارم ولی هنوز اقدامی نکردم",
        limit=3,
    )
    try:
        # 1st call: cache miss -> embeds once; doc-good-online is online (L2 flips it first!)
        async with async_factory() as db:
            r1 = await service.asearch(db, req)
        assert r1.emergency_level == 2
        assert r1.cache_status is not None and r1.cache_status["embedding_hit"] is False
        assert embedder.calls == 1
        assert r1.items[0].doctor.external_id == "doc-good-online"

        # Flip live SQL is_online on both doctors WITHOUT clearing cache
        async with async_factory() as db:
            d_offline = (
                await db.execute(select(Doctor).where(Doctor.external_id == "doc-high-offline"))
            ).scalar_one()
            d_online = (
                await db.execute(select(Doctor).where(Doctor.external_id == "doc-good-online"))
            ).scalar_one()
            d_offline.is_online = True
            d_online.is_online = False
            await db.commit()

        # 2nd call: cache HIT (0 extra embedding calls!) yet live SQL flag flips top doctor!
        async with async_factory() as db:
            r2 = await service.asearch(db, req)
        assert r2.cache_status is not None and r2.cache_status["embedding_hit"] is True
        assert embedder.calls == 1
        assert r2.items[0].doctor.external_id == "doc-high-offline"
    finally:
        await async_engine.dispose()
        vstore.close()
