"""Unit and HTTP integration tests for Phase 2 Qdrant indexing and hybrid semantic search."""

from __future__ import annotations

import asyncio
import math
import tempfile
import unittest
from collections.abc import AsyncGenerator, Sequence
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession

from clinex_ai.api.v1.deps import aget_hybrid_search_service
from clinex_ai.core.config import Settings
from clinex_ai.db import (
    Doctor,
    Specialty,
    create_async_db_engine,
    create_db_engine,
    get_async_db,
    get_async_db_for_factory,
    get_async_session_factory,
    get_session_factory,
    init_db,
)
from clinex_ai.main import create_app
from clinex_ai.search import (
    HybridDoctorSearchService,
    HybridWeights,
    QdrantVectorStore,
    build_doctor_passage,
    compute_bayesian_rating_score,
    compute_hybrid_score,
    sync_doctors_to_qdrant,
)
from clinex_ai.search.__main__ import main as search_cli_main


class _DeterministicKeywordEmbedder:
    """Fast deterministic embedder mapping clinical Persian themes to unit 4D vectors."""

    _THEMES: tuple[tuple[str, ...], ...] = (
        ("میگرن", "سردرد", "مغز", "صرع", "سرگیجه"),
        ("خواب", "بیخوابی", "استرس", "اضطراب", "پانیک"),
        ("بیش\u200cفعالی", "کودک", "تمرکز", "روانشناسی", "روان\u200cدرمانی"),
        ("وسواس", "افسردگی", "دوقطبی", "روانپزشکی"),
    )

    @property
    def model_name(self) -> str:
        return "test-deterministic-4d"

    @property
    def dimension(self) -> int:
        return len(self._THEMES)

    def _encode(self, text: str) -> list[float]:
        raw = [
            float(sum(1 for kw in group if kw in text)) + 0.05
            for group in self._THEMES
        ]
        norm = math.sqrt(sum(v * v for v in raw))
        return [v / norm for v in raw]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str, *, already_cleaned: bool = False) -> list[float]:
        _ = already_cleaned
        return self._encode(text)


class TestPhase2RankingAndSearch(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_url = f"sqlite:///{(Path(self.tmpdir.name) / 'phase2_test.db').as_posix()}"
        self.engine = create_db_engine(self.db_url, echo=False)
        init_db(self.engine)
        self.SessionLocal = get_session_factory(self.engine)
        self.async_engine = create_async_db_engine(self.db_url, echo=False)
        self.AsyncSessionLocal = get_async_session_factory(self.async_engine)
        self.vector_store = QdrantVectorStore(
            collection_name="test_clinex_doctors",
            path=":memory:",
        )
        self.embedder = _DeterministicKeywordEmbedder()

        with self.SessionLocal() as db:
            neuro = Specialty(slug="neurology", name_fa="مغز و اعصاب", name_en="Neurology")
            psych = Specialty(slug="psychiatry", name_fa="روانپزشکی", name_en="Psychiatry")
            psycho = Specialty(slug="psychology", name_fa="روانشناسی", name_en="Psychology")
            db.add_all([neuro, psych, psycho])
            db.flush()

            db.add_all(
                [
                    Doctor(
                        external_id="n-high",
                        source_platform="snappdoctor",
                        full_name="دکتر میگرن برتر",
                        specialty_id=neuro.id,
                        bio="متخصص مغز و اعصاب، درمان میگرن شدید، سردرد تنشی و سرگیجه.",
                        rating=4.9,
                        review_count=200,
                        is_available=True,
                    ),
                    Doctor(
                        external_id="n-low",
                        source_platform="snappdoctor",
                        full_name="دکتر میگرن کم‌امتیاز",
                        specialty_id=neuro.id,
                        bio="متخصص مغز و اعصاب، درمان میگرن شدید، سردرد تنشی و سرگیجه.",
                        rating=3.2,
                        review_count=50,
                        is_available=True,
                    ),
                    Doctor(
                        external_id="p-panic",
                        source_platform="snappdoctor",
                        full_name="دکتر اضطراب و خواب",
                        specialty_id=psych.id,
                        bio="متخصص روانپزشکی، درمان حملات پانیک، اضطراب، افسردگی و اختلال خواب.",
                        rating=4.8,
                        review_count=120,
                        is_available=True,
                    ),
                    Doctor(
                        external_id="c-adhd",
                        source_platform="snappdoctor",
                        full_name="روانشناس کودک و تمرکز",
                        specialty_id=psycho.id,
                        bio="متخصص روانشناسی و روان‌درمانی، درمان بیش‌فعالی کودک و عدم تمرکز.",
                        rating=0.0,
                        review_count=0,
                        is_available=False,
                    ),
                ]
            )
            db.commit()

    def tearDown(self) -> None:
        self.vector_store.close()
        self.engine.dispose()
        asyncio.run(self.async_engine.dispose())
        self.tmpdir.cleanup()

    def test_bayesian_rating_and_hybrid_weights_math(self) -> None:
        # Unrated doctor receives conservative capped prior (`min(global_mean, unrated_prior)`)
        unrated_capped = compute_bayesian_rating_score(
            0.0, 0, global_mean=4.79, prior_weight=10, unrated_prior=4.3
        )
        self.assertAlmostEqual(unrated_capped, 4.3 / 5.0, places=4)

        # When global mean is lower than unrated_prior, global mean wins
        unrated_low_mean = compute_bayesian_rating_score(
            0.0, 0, global_mean=4.0, prior_weight=10, unrated_prior=4.3
        )
        self.assertAlmostEqual(unrated_low_mean, 4.0 / 5.0, places=4)

        # High review count pulls rating closer to observed score than 1 review
        many_reviews = compute_bayesian_rating_score(5.0, 200, global_mean=4.5, prior_weight=10)
        one_review = compute_bayesian_rating_score(5.0, 1, global_mean=4.5, prior_weight=10)
        self.assertGreater(many_reviews, one_review)

        weights = HybridWeights(semantic=0.70, rating=0.20, availability=0.10)
        avail = compute_hybrid_score(
            semantic_similarity=0.85,
            rating=4.9,
            review_count=100,
            is_available=True,
            weights=weights,
        )
        unavail = compute_hybrid_score(
            semantic_similarity=0.85,
            rating=4.9,
            review_count=100,
            is_available=False,
            weights=weights,
        )
        self.assertAlmostEqual(avail.hybrid_score - unavail.hybrid_score, 0.10, places=3)

        with self.assertRaises(ValueError):
            HybridWeights(semantic=0.5, rating=0.5, availability=0.5)

    def test_passage_deduplicates_subspecialties_already_in_bio(self) -> None:
        with self.SessionLocal() as db:
            doc = db.query(Doctor).filter(Doctor.external_id == "n-high").one()
            doc.metadata_json = {
                "title": "فلوشیپ سردرد",
                "subspecialties": ["درمان میگرن شدید", "نوار مغز (EEG)"],
            }
            passage = build_doctor_passage(doc)
        self.assertIn("نوار مغز (EEG)", passage)
        self.assertEqual(passage.count("درمان میگرن شدید"), 1)

    def test_incremental_qdrant_indexing_and_stale_pruning(self) -> None:
        with self.SessionLocal() as db:
            r1 = sync_doctors_to_qdrant(db, self.vector_store, self.embedder)
        self.assertEqual(r1.total_sql_doctors, 4)
        self.assertEqual(r1.indexed_count, 4)
        self.assertEqual(r1.skipped_already_indexed, 0)
        self.assertEqual(r1.total_qdrant_points, 4)

        # Second run without changes is completely incremental
        with self.SessionLocal() as db:
            r2 = sync_doctors_to_qdrant(db, self.vector_store, self.embedder)
        self.assertEqual(r2.indexed_count, 0)
        self.assertEqual(r2.skipped_already_indexed, 4)
        self.assertEqual(r2.pruned_stale_count, 0)

        # Updating passage-relevant metadata triggers selective re-embedding via passage hash
        with self.SessionLocal() as db:
            d_panic = db.query(Doctor).filter(Doctor.external_id == "p-panic").one()
            d_panic.metadata_json = {"title": "فلوشیپ اختلالات خواب"}
            db.commit()

        with self.SessionLocal() as db:
            r_meta = sync_doctors_to_qdrant(db, self.vector_store, self.embedder)
        self.assertEqual(r_meta.indexed_count, 1)
        self.assertEqual(r_meta.skipped_already_indexed, 3)

        # Deleting one doctor in SQL prunes its stale Qdrant vector on next sync
        with self.SessionLocal() as db:
            to_delete = db.query(Doctor).filter(Doctor.external_id == "n-low").one()
            db.delete(to_delete)
            db.commit()

        with self.SessionLocal() as db:
            r3 = sync_doctors_to_qdrant(db, self.vector_store, self.embedder)
        self.assertEqual(r3.pruned_stale_count, 1)
        self.assertEqual(r3.total_qdrant_points, 3)

        # Dimension mismatch must raise ValueError unless recreate_on_mismatch=True
        with self.assertRaises(ValueError):
            self.vector_store.ensure_collection(vector_size=999)

        self.vector_store.ensure_collection(vector_size=8, recreate_on_mismatch=True)
        self.assertEqual(self.vector_store.count(), 0)

    def test_semantic_search_endpoint_live_sql_sensitivity_and_safety_disclaimer(self) -> None:
        with self.SessionLocal() as db:
            sync_doctors_to_qdrant(db, self.vector_store, self.embedder)

        search_service = HybridDoctorSearchService(
            vector_store=self.vector_store,
            embedder=self.embedder,
            weights=HybridWeights(semantic=0.70, rating=0.20, availability=0.10),
        )
        app = create_app(
            Settings(app_env="test", db_backend="sqlite", database_url=self.db_url)
        )

        async def _override_async_db() -> AsyncGenerator[AsyncSession, None]:
            async for session in get_async_db_for_factory(self.AsyncSessionLocal):
                yield session

        app.dependency_overrides[get_async_db] = _override_async_db
        app.dependency_overrides[aget_hybrid_search_service] = lambda: search_service

        with TestClient(app) as client:
            # Verify OpenAPI route registration
            self.assertIn("/api/v1/doctors/search", app.openapi()["paths"])

            # 1. Layperson migraine query ranks top-rated neurologist first
            resp = client.post(
                "/api/v1/doctors/search",
                json={"query": "سردرد شدید و میگرن و سرگیجه دارم", "limit": 5},
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertFalse(body["disclaimer"]["is_diagnosis"])
            self.assertFalse(body["disclaimer"]["is_prescription"])
            self.assertEqual(body["items"][0]["doctor"]["external_id"], "n-high")
            self.assertEqual(body["items"][1]["doctor"]["external_id"], "n-low")

            # 2. Live SQL update (rating & availability) immediately shifts ranking without re-index
            with self.SessionLocal() as db:
                d_high = db.query(Doctor).filter(Doctor.external_id == "n-high").one()
                d_low = db.query(Doctor).filter(Doctor.external_id == "n-low").one()
                d_high.is_available = False
                d_high.rating = 2.5
                d_low.rating = 5.0
                d_low.review_count = 300
                db.commit()

            resp_after = client.post(
                "/api/v1/doctors/search",
                json={"query": "سردرد شدید و میگرن و سرگیجه دارم", "limit": 5},
            )
            self.assertEqual(resp_after.status_code, 200)
            self.assertEqual(resp_after.json()["items"][0]["doctor"]["external_id"], "n-low")

            # 3. Doctor indexed with is_available=False flipped to True in SQL MUST appear
            # under available_only=True without re-indexing Qdrant (CRITICAL-1 fix)
            with self.SessionLocal() as db:
                d_adhd = db.query(Doctor).filter(Doctor.external_id == "c-adhd").one()
                d_adhd.is_available = True
                db.commit()

            resp_flipped = client.post(
                "/api/v1/doctors/search",
                json={
                    "query": "بیش‌فعالی کودک و عدم تمرکز",
                    "specialty_slug": "psychology",
                    "available_only": True,
                },
            )
            self.assertEqual(resp_flipped.status_code, 200)
            flipped_ids = [item["doctor"]["external_id"] for item in resp_flipped.json()["items"]]
            self.assertEqual(flipped_ids, ["c-adhd"])

            # 4. Specialty and availability filtering
            resp_filtered = client.post(
                "/api/v1/doctors/search",
                json={
                    "query": "حملات پانیک و اضطراب و اختلال خواب",
                    "specialty_slug": "psychiatry",
                    "available_only": True,
                    "min_rating": 4.5,
                },
            )
            self.assertEqual(resp_filtered.status_code, 200)
            items = resp_filtered.json()["items"]
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["doctor"]["external_id"], "p-panic")

            # 5. Unknown specialty_slug fails fast with HTTP 404 (MEDIUM-5 fix)
            resp_unknown = client.post(
                "/api/v1/doctors/search",
                json={
                    "query": "سردرد شدید و میگرن دارم",
                    "specialty_slug": "dermatology",
                },
            )
            self.assertEqual(resp_unknown.status_code, 404)

    def test_search_cli_rejects_conflicting_qdrant_flags(self) -> None:
        rc = search_cli_main(
            [
                "--qdrant-path",
                ":memory:",
                "--qdrant-url",
                "http://localhost:6333",
            ]
        )
        self.assertEqual(rc, 2)

    def test_token_aware_chunking_covers_entire_long_persian_bio(self) -> None:
        from clinex_ai.search.embedder import chunk_text_with_tokenizer

        class _FakeEncoding:
            def __init__(self, text: str) -> None:
                self.offsets: list[tuple[int, int]] = []
                idx = 0
                for word in text.split(" "):
                    end = idx + len(word)
                    self.offsets.append((idx, end))
                    idx = end + 1

        class _FakeTokenizer:
            def encode(self, text: str, add_special_tokens: bool = False) -> _FakeEncoding:
                _ = add_special_tokens
                return _FakeEncoding(text)

        words = [f"علائم_{i}" for i in range(60)]
        words[-1] = "نوار‌مغز_پایانی"
        long_bio = " ".join(words)
        chunks = chunk_text_with_tokenizer(long_bio, _FakeTokenizer(), max_tokens=20)
        self.assertGreaterEqual(len(chunks), 3)
        # First token and final tail token must BOTH be preserved (zero truncation)
        self.assertIn("علائم_0", chunks[0])
        self.assertIn("نوار‌مغز_پایانی", chunks[-1])

    def test_fast_embedder_empty_string_guard_and_prefix_budget(self) -> None:
        from clinex_ai.search.embedder import FastEmbedder

        class _FakeArray:
            def __init__(self, values: list[float]) -> None:
                self._values = values

            def tolist(self) -> list[float]:
                return list(self._values)

        class _FakeModel:
            def embed(self, texts: Sequence[str], batch_size: int = 32) -> list[_FakeArray]:
                assert batch_size >= 1
                return [_FakeArray([1.0, 0.0, 0.0, 0.0]) for _ in texts]

        class _FakeEnc:
            def __init__(self, text: str) -> None:
                words = text.split(" ") if text else []
                self.ids = list(range(len(words)))
                self.offsets: list[tuple[int, int]] = []
                idx = 0
                for w in words:
                    self.offsets.append((idx, idx + len(w)))
                    idx += len(w) + 1

        class _FakeTok:
            def encode(self, text: str, add_special_tokens: bool = False) -> _FakeEnc:
                _ = add_special_tokens
                return _FakeEnc(text)

        embedder = FastEmbedder("Qwen/Qwen3-Embedding-0.6B-Q")
        embedder._model = _FakeModel()
        embedder._chunk_tokenizer = _FakeTok()
        embedder._max_query_chunk_tokens = 32
        embedder._max_passage_chunk_tokens = 48

        # Empty strings must never crash embed_query or embed_passages
        q_vec = embedder.embed_query("")
        self.assertEqual(len(q_vec), 4)
        p_vecs = embedder.embed_passages(["", "میگرن"])
        self.assertEqual(len(p_vecs), 2)

        # Prefix-aware query budget must be strictly smaller than passage budget for Qwen3
        self.assertTrue(embedder._query_prefix)
        self.assertEqual(embedder._passage_prefix, "")
        self.assertLess(
            embedder._max_query_chunk_tokens,
            embedder._max_passage_chunk_tokens,
        )

    def test_total_is_monotonic_when_adding_stricter_sql_filters(self) -> None:
        with self.SessionLocal() as db:
            sync_doctors_to_qdrant(db, self.vector_store, self.embedder)

        search_service = HybridDoctorSearchService(
            vector_store=self.vector_store,
            embedder=self.embedder,
        )
        with self.SessionLocal() as db:
            from clinex_ai.schemas.search import DoctorSemanticSearchRequest

            base = search_service.search(
                db,
                DoctorSemanticSearchRequest(query="سردرد و اضطراب و خواب", limit=2),
            )
            avail_only = search_service.search(
                db,
                DoctorSemanticSearchRequest(
                    query="سردرد و اضطراب و خواب",
                    available_only=True,
                    limit=2,
                ),
            )
            high_rated = search_service.search(
                db,
                DoctorSemanticSearchRequest(
                    query="سردرد و اضطراب و خواب",
                    available_only=True,
                    min_rating=4.5,
                    limit=2,
                ),
            )
        self.assertGreaterEqual(base.total, avail_only.total)
        self.assertGreaterEqual(avail_only.total, high_rated.total)

    def test_mvp_default_ranking_ignores_availability_and_returns_relevance_ordered_list(
        self,
    ) -> None:
        with self.SessionLocal() as db:
            sync_doctors_to_qdrant(db, self.vector_store, self.embedder)

        # Default HybridWeights() uses semantic=1.0, rating=0.0, availability=0.0
        search_service = HybridDoctorSearchService(
            vector_store=self.vector_store,
            embedder=self.embedder,
        )
        with self.SessionLocal() as db:
            from clinex_ai.schemas.search import DoctorSemanticSearchRequest

            result = search_service.search(
                db,
                DoctorSemanticSearchRequest(query="بیش‌فعالی کودک و عدم تمرکز"),
            )

        # Returns a multi-doctor list ordered strictly by specialty relevance:
        # `c-adhd` (rating=0.0, is_available=False) MUST rank #1 for ADHD query!
        self.assertGreater(len(result.items), 1)
        self.assertEqual(result.items[0].doctor.external_id, "c-adhd")
        self.assertEqual(
            result.items[0].scores.hybrid_score,
            result.items[0].scores.semantic_score,
        )
        self.assertIn("بیشترین همبستگی", result.disclaimer.message_fa)

    def test_calibrated_blending_resolves_unweighted_max(self) -> None:
        from clinex_ai.search.ranking import blend_retrieval_scores
        from clinex_ai.search.vector_store import _blend_dual_dense_cosines

        # Both base and expanded present -> 0.70 * base + 0.30 * expanded
        blended = blend_retrieval_scores(0.80, 0.40)
        self.assertAlmostEqual(blended, 0.68, places=4)

        # Base-only preserved so exact hits aren't penalized when outside expansion window
        self.assertAlmostEqual(blend_retrieval_scores(0.85, None), 0.85, places=4)

        # Expanded-only weighted lower so noisy expansion cannot beat strong base hit
        exp_only = blend_retrieval_scores(None, 0.90)
        self.assertAlmostEqual(exp_only, 0.54, places=4)
        self.assertLess(exp_only, 0.85)
        self.assertGreater(exp_only, 0.40)

        # Dual dense cosine blending: 0.70 * max + 0.30 * min
        self.assertAlmostEqual(
            _blend_dual_dense_cosines(0.90, 0.50, has_bio=True, has_br=True),
            0.78,
            places=4,
        )
        self.assertAlmostEqual(
            _blend_dual_dense_cosines(0.50, 0.90, has_bio=True, has_br=True),
            0.78,
            places=4,
        )
        # Missing one leg falls back to the present leg
        self.assertAlmostEqual(
            _blend_dual_dense_cosines(0.82, 0.0, has_bio=True, has_br=False),
            0.82,
            places=4,
        )

    def test_mmr_rerank_balances_diversity_and_preserves_urgent_online_tier(self) -> None:
        from types import SimpleNamespace

        from clinex_ai.search.ranking import ScoreBreakdown, apply_mmr_rerank

        d1 = SimpleNamespace(
            id=1,
            is_online=False,
            specialty_slug="neurology",
            clinical_card_json={
                "clean_card": {
                    "subspecialties": ["سردرد میگرنی"],
                    "clinical_focus": ["میگرن مزمن و درمان سردرد"],
                    "conditions_treated": [],
                }
            },
        )
        d2 = SimpleNamespace(
            id=2,
            is_online=False,
            specialty_slug="neurology",
            clinical_card_json={
                "clean_card": {
                    "subspecialties": ["سردرد میگرنی"],
                    "clinical_focus": ["میگرن مزمن و درمان سردرد"],
                    "conditions_treated": [],
                }
            },
        )
        d3 = SimpleNamespace(
            id=3,
            is_online=False,
            specialty_slug="neurology",
            clinical_card_json={
                "clean_card": {
                    "subspecialties": ["سرگیجه و تعادل"],
                    "clinical_focus": ["اختلالات وستیبولار و نورولوژی"],
                    "conditions_treated": [],
                }
            },
        )
        candidates = [
            (
                ScoreBreakdown(
                    semantic_score=0.90, rating_score=0.9, availability_score=1.0, hybrid_score=0.90
                ),
                d1,
            ),
            (
                ScoreBreakdown(
                    semantic_score=0.88, rating_score=0.9, availability_score=1.0, hybrid_score=0.88
                ),
                d2,
            ),
            (
                ScoreBreakdown(
                    semantic_score=0.86, rating_score=0.9, availability_score=1.0, hybrid_score=0.86
                ),
                d3,
            ),
        ]
        reranked = apply_mmr_rerank(candidates, limit=3, lambda_mult=0.75)
        # Rank #1 stays highest relevance; Rank #2 favors distinct focus profile over duplicate bio
        self.assertEqual([doc.id for _, doc in reranked], [1, 3, 2])

        # Urgent online priority flip tiering: qualified online MUST stay above offline
        d_offline_high = SimpleNamespace(
            id=10, is_online=False, specialty_slug="neurology", bio="میگرن شدید"
        )
        d_online_mid = SimpleNamespace(
            id=11, is_online=True, specialty_slug="neurology", bio="میگرن شدید"
        )
        d_online_low = SimpleNamespace(
            id=12, is_online=True, specialty_slug="psychology", bio="مشاوره خانواده"
        )
        urgent_cands = [
            (
                ScoreBreakdown(
                    semantic_score=0.70, rating_score=0.9, availability_score=1.0, hybrid_score=0.81
                ),
                d_online_mid,
            ),
            (
                ScoreBreakdown(
                    semantic_score=0.90, rating_score=0.9, availability_score=0.0, hybrid_score=0.59
                ),
                d_offline_high,
            ),
            (
                ScoreBreakdown(
                    semantic_score=0.35, rating_score=0.9, availability_score=1.0, hybrid_score=0.23
                ),
                d_online_low,
            ),
        ]
        urgent_out = apply_mmr_rerank(
            urgent_cands,
            limit=3,
            lambda_mult=0.60,
            online_priority_flipped=True,
            urgent_quality_floor=0.50,
        )
        self.assertEqual([doc.id for _, doc in urgent_out], [11, 10, 12])

    def test_confidence_gate_calibration_and_safety_invariants(self) -> None:
        from clinex_ai.schemas.clinical import LLMClinicalSignals, MedicationCheckResult
        from clinex_ai.search.confidence_gate import evaluate_confidence_gate

        empty_med = MedicationCheckResult(mentions=[], has_ambiguous_medication=False)
        story_sig = LLMClinicalSignals(complaint_domain="mixed", multi_complaint=True)

        # Backward compatible: without bridge/med params, multi_complaint still escalates
        legacy_gate = evaluate_confidence_gate(
            query_text="سردرد و تهوع و حساسیت به نور",
            initial_top_score=0.72,
            specialty_top_scores={"neurology": 0.72, "psychiatry": 0.69},
            medication_check=empty_med,
            deterministic_signals=story_sig,
        )
        self.assertTrue(legacy_gate.escalate_to_llm)
        self.assertIn("multi_complaint_or_negation", legacy_gate.triggered_conditions)
        self.assertIn("specialty_ambiguity_tie", legacy_gate.triggered_conditions)

        # Calibrated: clear local bridge resolves both storytelling "و" and tight raw tie
        resolved_gate = evaluate_confidence_gate(
            query_text="سردرد و تهوع و حساسیت به نور",
            initial_top_score=0.72,
            specialty_top_scores={"neurology": 0.72, "psychiatry": 0.69},
            medication_check=empty_med,
            deterministic_signals=story_sig,
            local_bridge_confidence=0.62,
            local_bridge_specialty_margin=0.40,
            has_medication_specialty_clue=False,
        )
        self.assertFalse(resolved_gate.escalate_to_llm)
        self.assertEqual(resolved_gate.triggered_conditions, [])

        # NEVER suppress escalation for negation, red flags, hyperbole, ambiguous med, or low score
        neg_gate = evaluate_confidence_gate(
            query_text="میگرن ندارم ولی سرم تیر میکشه",
            initial_top_score=0.80,
            specialty_top_scores={"neurology": 0.80, "psychiatry": 0.40},
            medication_check=empty_med,
            deterministic_signals=story_sig,
            local_bridge_confidence=0.85,
            local_bridge_specialty_margin=0.50,
            has_medication_specialty_clue=True,
        )
        self.assertTrue(neg_gate.escalate_to_llm)
        self.assertIn("multi_complaint_or_negation", neg_gate.triggered_conditions)

        ambig_med = MedicationCheckResult(mentions=[], has_ambiguous_medication=True)
        med_gate = evaluate_confidence_gate(
            query_text="قرص مصرف میکنم",
            initial_top_score=0.80,
            specialty_top_scores={"psychiatry": 0.80, "neurology": 0.40},
            medication_check=ambig_med,
            deterministic_signals=LLMClinicalSignals(complaint_domain="psychiatry"),
            local_bridge_confidence=0.85,
            local_bridge_specialty_margin=0.50,
            has_medication_specialty_clue=True,
        )
        self.assertTrue(med_gate.escalate_to_llm)
        self.assertIn("ambiguous_medication", med_gate.triggered_conditions)

        hyper_gate = evaluate_confidence_gate(
            query_text="از سردرد دارم میمیرم",
            initial_top_score=0.80,
            specialty_top_scores={"neurology": 0.80, "psychiatry": 0.40},
            medication_check=empty_med,
            deterministic_signals=LLMClinicalSignals(
                complaint_domain="neurology", is_persian_colloquial_hyperbole=True
            ),
            local_bridge_confidence=0.85,
            local_bridge_specialty_margin=0.50,
        )
        self.assertTrue(hyper_gate.escalate_to_llm)
        self.assertIn("soft_warning_level1", hyper_gate.triggered_conditions)

        low_gate = evaluate_confidence_gate(
            query_text="حالم خوب نیست",
            initial_top_score=0.32,
            specialty_top_scores={"psychology": 0.32},
            medication_check=empty_med,
            deterministic_signals=LLMClinicalSignals(complaint_domain="mixed"),
            local_bridge_confidence=0.85,
            local_bridge_specialty_margin=0.50,
        )
        self.assertTrue(low_gate.escalate_to_llm)
        self.assertIn("low_initial_score", low_gate.triggered_conditions)

    def test_profile_evidence_rationale_prioritizes_matching_fields(self) -> None:
        from clinex_ai.search.service import _build_profile_evidence_rationale

        with self.SessionLocal() as db:
            doc = db.query(Doctor).filter(Doctor.external_id == "n-high").one()
            doc.clinical_card_json = {
                "doctor_id": doc.id,
                "clean_card": {
                    "specialty_slug": "neurology",
                    "subspecialties": ["نوار مغز و صرع", "سردرد"],
                    "clinical_focus": ["بیماری‌های حرکتی", "درمان میگرن مزمن"],
                    "conditions_treated": ["سرگیجه وضعیتی"],
                    "publications_summary": ["پژوهش در سردردهای عروقی"],
                },
                "clinical_bio_clean": "متخصص مغز و اعصاب و درمان سردرد و سرگیجه.",
            }
            rationale = _build_profile_evidence_rationale(
                doc, matched_terms=("سرگیجه", "میگرن")
            )
        self.assertTrue(rationale.startswith("حوزه ثبت‌شده در پروفایل پزشک"))
        self.assertIn("سرگیجه وضعیتی", rationale)
        self.assertIn("درمان میگرن مزمن", rationale)
        self.assertNotIn("تشخیص شما", rationale)
        self.assertNotIn("مصرف کنید", rationale)

    def test_local_bridge_integration_respects_filter_and_urgent_flip(self) -> None:
        from clinex_ai.schemas.search import DoctorSemanticSearchRequest

        with self.SessionLocal() as db:
            sync_doctors_to_qdrant(db, self.vector_store, self.embedder)

        search_service = HybridDoctorSearchService(
            vector_store=self.vector_store,
            embedder=self.embedder,
        )
        with self.SessionLocal() as db:
            # Explicit specialty_slug filter MUST be strictly respected even for migraine query
            filtered = search_service.search(
                db,
                DoctorSemanticSearchRequest(
                    query="میگرن شدید و سردرد ضربان‌دار و تهوع",
                    specialty_slug="psychiatry",
                    limit=5,
                ),
            )
            self.assertTrue(all(it.doctor.specialty_slug == "psychiatry" for it in filtered.items))

            # Decision 05 Level 2/3 urgent online priority flip MUST still work with bridge + MMR
            d_high = db.query(Doctor).filter(Doctor.external_id == "n-high").one()
            d_low = db.query(Doctor).filter(Doctor.external_id == "n-low").one()
            d_high.is_online = False
            d_low.is_online = True
            db.commit()

            urgent = search_service.search(
                db,
                DoctorSemanticSearchRequest(
                    query="الان دچار سردرد رعدآسا و بدترین سردرد عمرم شدم",
                    limit=5,
                ),
            )
            self.assertEqual(urgent.emergency_level, 3)
            self.assertTrue(urgent.triage is not None and urgent.triage.online_priority_flipped)
            self.assertEqual(urgent.items[0].doctor.external_id, "n-low")

    def test_sprint_1_5_confidence_gate_non_clinical_negation_and_high_conf_tie(self) -> None:
        from clinex_ai.schemas.clinical import LLMClinicalSignals, MedicationCheckResult
        from clinex_ai.search.confidence_gate import evaluate_confidence_gate

        empty_med = MedicationCheckResult(mentions=[], has_ambiguous_medication=False)
        plain_sig = LLMClinicalSignals(complaint_domain="psychology")

        # Everyday non-clinical negations must NOT falsely escalate
        for non_clinical_q in (
            "دیگه خبری از روابط عاشقانه قبل نیست",
            "الان هیچ مشکلی ندارم و فقط راهنمایی میخوام",
            "توی نه گفتن به دیگران مشکل دارم",
        ):
            gate = evaluate_confidence_gate(
                query_text=non_clinical_q,
                initial_top_score=0.72,
                specialty_top_scores={"psychology": 0.72, "psychiatry": 0.50},
                medication_check=empty_med,
                deterministic_signals=plain_sig,
            )
            self.assertFalse(gate.escalate_to_llm, msg=non_clinical_q)
            self.assertNotIn("multi_complaint_or_negation", gate.triggered_conditions)

        # Genuine clinical/contrastive negation and negated_conditions MUST still escalate
        for clinical_q, sig in (
            ("میگرن ندارم ولی سرم تیر میکشه", plain_sig),
            ("بدون سردرد ولی سرگیجه دارم", plain_sig),
            ("نه تشنج نه تب دارم", plain_sig),
            (
                "حالم بهتره",
                LLMClinicalSignals(complaint_domain="neurology", negated_conditions=["سردرد"]),
            ),
        ):
            gate = evaluate_confidence_gate(
                query_text=clinical_q,
                initial_top_score=0.80,
                specialty_top_scores={"neurology": 0.80, "psychiatry": 0.50},
                medication_check=empty_med,
                deterministic_signals=sig,
                local_bridge_confidence=0.85,
                local_bridge_specialty_margin=0.50,
                has_medication_specialty_clue=True,
                top1_specialty="neurology",
                local_bridge_top_specialty="neurology",
                medication_top_specialty="neurology",
            )
            self.assertTrue(gate.escalate_to_llm, msg=clinical_q)
            self.assertIn("multi_complaint_or_negation", gate.triggered_conditions)

        # High-confidence tight tie resolves locally when bridge/med agrees with top-1
        tie_resolved = evaluate_confidence_gate(
            query_text="سردرد ضربان‌دار یک‌طرفه",
            initial_top_score=0.72,
            specialty_top_scores={"neurology": 0.72, "psychiatry": 0.69},
            medication_check=empty_med,
            deterministic_signals=LLMClinicalSignals(complaint_domain="neurology"),
            local_bridge_confidence=0.40,
            local_bridge_specialty_margin=0.25,
            top1_specialty="neurology",
            local_bridge_top_specialty="neurology",
        )
        self.assertFalse(tie_resolved.escalate_to_llm)

        # Disagreement between top-1 and local bridge MUST still escalate on tight tie
        tie_disagree = evaluate_confidence_gate(
            query_text="سردرد ضربان‌دار یک‌طرفه",
            initial_top_score=0.72,
            specialty_top_scores={"psychiatry": 0.72, "neurology": 0.69},
            medication_check=empty_med,
            deterministic_signals=LLMClinicalSignals(complaint_domain="mixed"),
            local_bridge_confidence=0.40,
            local_bridge_specialty_margin=0.25,
            top1_specialty="psychiatry",
            local_bridge_top_specialty="neurology",
        )
        self.assertTrue(tie_disagree.escalate_to_llm)
        self.assertIn("specialty_ambiguity_tie", tie_disagree.triggered_conditions)

    def test_sprint_1_5_selective_sparse_fallback_and_seizure_bridge_isolation(self) -> None:
        from unittest.mock import patch

        from clinex_ai.knowledge.bridges import LocalClinicalBridgeMatcher
        from clinex_ai.schemas.search import DoctorSemanticSearchRequest
        from clinex_ai.search.vector_store import VectorHit

        class _FailingEmbedder:
            @property
            def model_name(self) -> str:
                return "failing-offline"

            @property
            def dimension(self) -> int:
                return 4

            def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
                _ = texts
                raise RuntimeError("offline")

            def embed_query(self, text: str, *, already_cleaned: bool = False) -> list[float]:
                _ = text, already_cleaned
                raise RuntimeError("offline")

        # 5-minute seizure query must NOT falsely pull ADHD card via "5 دقیقه"
        matcher = LocalClinicalBridgeMatcher()
        br = matcher.match("برادرم همین الان در حال تشنج فعال است و بیش از ۵ دقیقه تشنج کرده")
        card_ids = [c.bridge_id for c in br.matched_cards]
        self.assertIn("icd11_8A60_epilepsy_seizure", card_ids)
        self.assertNotIn("icd11_6A05_adhd_dopamine", card_ids)

        service = HybridDoctorSearchService(
            vector_store=self.vector_store,
            embedder=_FailingEmbedder(),
            local_bridge_matcher=matcher,
        )
        with self.SessionLocal() as db:
            # High base score (>= 0.72) and >= 8 hits -> skip 2nd sparse pass
            high_hits = [VectorHit(doctor_id=i, score=0.80) for i in range(1, 10)]
            with patch.object(
                self.vector_store, "search_sparse_only", return_value=high_hits
            ) as mock_sparse:
                service.search(
                    db,
                    DoctorSemanticSearchRequest(query="سردرد ضربان‌دار و میگرن شدید دارم"),
                )
            self.assertEqual(mock_sparse.call_count, 1)

            # Low base score (< 0.72) -> trigger 2nd selective sparse bridge pass
            low_hits = [VectorHit(doctor_id=1, score=0.40)]
            with patch.object(
                self.vector_store, "search_sparse_only", return_value=low_hits
            ) as mock_sparse_low:
                service.search(
                    db,
                    DoctorSemanticSearchRequest(query="سردرد ضربان‌دار و میگرن شدید دارم"),
                )
            self.assertEqual(mock_sparse_low.call_count, 2)

    def test_sprint_2_bridge_confidence_gate_floor_and_mode_weights(self) -> None:
        from clinex_ai.search.service import (
            _DENSE_SPECIALTY_CALIBRATION_WEIGHT,
            _SPARSE_SPECIALTY_CALIBRATION_WEIGHT,
            _combine_specialty_affinities,
        )

        # Weak noisy bridge hit (0.18, col_neuro_08 root cause) yields ZERO boost
        weak_aff = _combine_specialty_affinities(
            {"psychiatry": 0.98, "psychology": 0.90, "neurology": 0.15},
            {},
            bridge_confidence=0.18,
        )
        self.assertEqual(weak_aff, {})

        # Boundary 0.28 still yields ZERO boost; 0.60 reaches full 1.0 scale
        floor_aff = _combine_specialty_affinities(
            {"neurology": 0.95},
            {},
            bridge_confidence=0.28,
        )
        self.assertEqual(floor_aff, {})
        mid_aff = _combine_specialty_affinities(
            {"neurology": 1.0},
            {},
            bridge_confidence=0.44,
        )
        self.assertAlmostEqual(mid_aff["neurology"], 0.50, places=4)
        full_aff = _combine_specialty_affinities(
            {"neurology": 0.95},
            {},
            bridge_confidence=0.60,
        )
        self.assertAlmostEqual(full_aff["neurology"], 0.95, places=4)

        # WHO ATC medication clues stay full strength even when bridge confidence is weak
        med_aff = _combine_specialty_affinities(
            {"psychiatry": 0.98},
            {"neurology": 0.95},
            bridge_confidence=0.18,
        )
        self.assertAlmostEqual(med_aff["neurology"], 0.95, places=4)
        self.assertNotIn("psychiatry", med_aff)

        # Dense mode weight is gentler (0.15) than degraded sparse weight (0.22)
        self.assertAlmostEqual(_DENSE_SPECIALTY_CALIBRATION_WEIGHT, 0.15, places=4)
        self.assertAlmostEqual(_SPARSE_SPECIALTY_CALIBRATION_WEIGHT, 0.22, places=4)

    def test_sprint_2_outbound_llm_receives_scrubbed_pii_only(self) -> None:
        from typing import Any

        from clinex_ai.schemas.search import DoctorSemanticSearchRequest

        captured_prompts: list[str] = []
        captured_embeds: list[str] = []

        class _CapturingEmbedder(_DeterministicKeywordEmbedder):
            def embed_query(self, text: str, *, already_cleaned: bool = False) -> list[float]:
                captured_embeds.append(text)
                return super().embed_query(text, already_cleaned=already_cleaned)

        class _CapturingLLM:
            @property
            def model_name(self) -> str:
                return "mock-pii-audit-llm"

            def complete_json(
                self,
                system_prompt: str,
                user_prompt: str,
                *,
                timeout_seconds: float | None = None,
                max_tokens: int = 512,
                temperature: float = 0.0,
            ) -> dict[str, Any]:
                _ = system_prompt, timeout_seconds, max_tokens, temperature
                captured_prompts.append(user_prompt)
                return {
                    "complaint_domain": "neurology",
                    "onset_speed": "unspecified",
                    "neuro_red_flags": [],
                    "psych_risk_signals": [],
                    "is_persian_colloquial_hyperbole": False,
                    "clinical_expansion_terms": ["میگرن"],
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

        with self.SessionLocal() as db:
            sync_doctors_to_qdrant(db, self.vector_store, self.embedder)

        capturing_embedder = _CapturingEmbedder()
        search_service = HybridDoctorSearchService(
            vector_store=self.vector_store,
            embedder=capturing_embedder,
            online_llm=_CapturingLLM(),
            confidence_gate_min_score=0.99,  # force escalation so LLM receives payload
        )
        raw_phone = "09123456789"
        raw_nid = "0010350829"
        query = (
            f"میگرن ندارم ولی سرم تیر میکشه، قرص پرانول میخورم، "
            f"شماره‌ام {raw_phone} و کد ملی {raw_nid}"
        )
        with self.SessionLocal() as db:
            resp = search_service.search(db, DoctorSemanticSearchRequest(query=query))
        self.assertEqual(len(captured_prompts), 1)
        self.assertGreaterEqual(len(captured_embeds), 1)
        for outbound_text in (*captured_prompts, *captured_embeds):
            self.assertNotIn(raw_phone, outbound_text)
            self.assertNotIn(raw_nid, outbound_text)
            self.assertIn("[PHONE_REDACTED]", outbound_text)
            self.assertIn("[NATIONAL_ID_REDACTED]", outbound_text)
            self.assertIn("پرانول", outbound_text)
            self.assertIn("میگرن", outbound_text)
        # Local medication detection still sees original query intact
        self.assertTrue(
            resp.medication_check is not None and len(resp.medication_check.mentions) > 0
        )

        # Verify async path scrubs BOTH primary/expansion embeddings AND LLM payload identically
        captured_prompts.clear()
        captured_embeds.clear()

        async def _run_async() -> None:
            async with self.AsyncSessionLocal() as adb:
                await search_service.asearch(adb, DoctorSemanticSearchRequest(query=query))

        asyncio.run(_run_async())
        self.assertEqual(len(captured_prompts), 1)
        self.assertGreaterEqual(len(captured_embeds), 1)
        for outbound_text in (*captured_prompts, *captured_embeds):
            self.assertNotIn(raw_phone, outbound_text)
            self.assertNotIn(raw_nid, outbound_text)
            self.assertIn("[PHONE_REDACTED]", outbound_text)
            self.assertIn("[NATIONAL_ID_REDACTED]", outbound_text)


if __name__ == "__main__":
    unittest.main()
