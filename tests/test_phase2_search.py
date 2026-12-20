"""Unit and HTTP integration tests for Phase 2 Qdrant indexing and hybrid semantic search."""

from __future__ import annotations

import math
import unittest
from collections.abc import Generator, Sequence

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from clinex_ai.api.v1.deps import get_hybrid_search_service
from clinex_ai.core.config import Settings
from clinex_ai.db import (
    Doctor,
    Specialty,
    create_db_engine,
    get_db,
    get_db_for_factory,
    get_session_factory,
    init_db,
)
from clinex_ai.main import create_app
from clinex_ai.search import (
    HybridDoctorSearchService,
    HybridWeights,
    QdrantVectorStore,
    compute_bayesian_rating_score,
    compute_hybrid_score,
    sync_doctors_to_qdrant,
)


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

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class TestPhase2RankingAndSearch(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_db_engine("sqlite:///:memory:", echo=False)
        init_db(self.engine)
        self.SessionLocal = get_session_factory(self.engine)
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

    def test_bayesian_rating_and_hybrid_weights_math(self) -> None:
        # Unrated doctor receives fair neutral prior instead of 0.0
        unrated = compute_bayesian_rating_score(0.0, 0, global_mean=4.7, prior_weight=10)
        self.assertAlmostEqual(unrated, 4.7 / 5.0, places=4)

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

        # Deleting one doctor in SQL prunes its stale Qdrant vector on next sync
        with self.SessionLocal() as db:
            to_delete = db.query(Doctor).filter(Doctor.external_id == "n-low").one()
            db.delete(to_delete)
            db.commit()

        with self.SessionLocal() as db:
            r3 = sync_doctors_to_qdrant(db, self.vector_store, self.embedder)
        self.assertEqual(r3.pruned_stale_count, 1)
        self.assertEqual(r3.total_qdrant_points, 3)

        # Dimension mismatch must raise ValueError
        with self.assertRaises(ValueError):
            self.vector_store.ensure_collection(vector_size=999)

    def test_semantic_search_endpoint_live_sql_sensitivity_and_safety_disclaimer(self) -> None:
        with self.SessionLocal() as db:
            sync_doctors_to_qdrant(db, self.vector_store, self.embedder)

        search_service = HybridDoctorSearchService(
            vector_store=self.vector_store,
            embedder=self.embedder,
            weights=HybridWeights(semantic=0.70, rating=0.20, availability=0.10),
        )
        app = create_app(Settings(app_env="test"))

        def _override_db() -> Generator[Session, None, None]:
            yield from get_db_for_factory(self.SessionLocal)

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_hybrid_search_service] = lambda: search_service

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

            # 3. Specialty and availability filtering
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


if __name__ == "__main__":
    unittest.main()
