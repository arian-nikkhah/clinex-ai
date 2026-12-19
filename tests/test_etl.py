"""Unit and integration tests for the idempotent Phase 1 Step 3 ETL pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select

from clinex_ai.db import Doctor, create_db_engine, get_session_factory, init_db
from clinex_ai.etl import (
    compute_bio_hash,
    load_specialties_from_json,
    normalize_snappdoctor_record,
    run_etl_from_files,
)
from clinex_ai.schemas import SpecialtyCreate


class TestETLPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_db_engine("sqlite:///:memory:", echo=False)
        init_db(self.engine)
        self.SessionLocal = get_session_factory(self.engine)

    def tearDown(self) -> None:
        self.engine.dispose()

    def test_normalize_snappdoctor_record_ignores_online_and_cleans_digits(self) -> None:
        raw = {
            "id": "snapp-42",
            "name": "دكتر   مریم   رضايي",
            "specialty_slug": "NEUROLOGY",
            "about": "<p>متخصص مغز و اعصاب با ۱۵ سال سابقه در درمان میگرن.</p>",
            "rate": "۴.۹",
            "comment_count": "۱۲۰",
            "is_online": True,
            "is_available": True,
            "url": "https://snapp.doctor/dr-rezaei",
            "city": "تهران",
            "medical_code": "12345",
        }
        normalized = normalize_snappdoctor_record(raw)
        self.assertNotIn("is_online", normalized)
        self.assertEqual(normalized["external_id"], "snapp-42")
        self.assertEqual(normalized["rating"], 4.9)
        self.assertEqual(normalized["review_count"], 120)
        self.assertEqual(normalized["source_platform"], "snappdoctor")
        self.assertEqual(
            normalized["metadata_json"],
            {"medical_code": "12345", "city": "تهران"},
        )

    def test_idempotent_etl_run_and_bio_hash_invalidation(self) -> None:
        specialties = load_specialties_from_json(Path("data/specialties.json"))
        self.assertEqual(len(specialties), 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_file = tmp / "snappdoctor_batch.json"
            processed_dir = tmp / "processed"

            batch: list[dict[str, object]] = [
                {
                    "id": "doc-1",
                    "name": "دكتر آرش احمدي",
                    "specialty_slug": "neurology",
                    "about": "متخصص مغز و اعصاب با تمركز بر سردردهاي تنشي و ميگرن.",
                    "rate": "۴.۹",
                    "comment_count": "۸۵",
                    "is_online": True,
                    "url": "https://snapp.doctor/doc-1",
                },
                {
                    "id": "doc-2",
                    "name": "دکتر سارا کریمی",
                    "specialty_slug": "psychiatry",
                    "about": "متخصص روانپزشکی با تمرکز بر اختلالات خواب و اضطراب.",
                    "rate": 4.8,
                    "comment_count": 60,
                    "url": "https://snapp.doctor/doc-2",
                },
                {
                    "id": "doc-bad",
                    "name": "دکتر ناقص",
                    "specialty_slug": "psychology",
                    "about": "کوتاه",
                },
            ]
            raw_file.write_text(json.dumps(batch, ensure_ascii=False), encoding="utf-8")

            # Run 1: initial load
            with self.SessionLocal() as db:
                report1 = run_etl_from_files(
                    db, [raw_file], specialties, processed_dir=processed_dir
                )
            self.assertEqual(report1.specialties_created, 3)
            self.assertEqual(report1.doctors_inserted, 2)
            self.assertEqual(report1.doctors_rejected, 1)
            self.assertEqual(report1.per_specialty_counts, {"neurology": 1, "psychiatry": 1})
            self.assertTrue((processed_dir / "doctors_clean.json").is_file())
            self.assertTrue((processed_dir / "doctors_rejected.json").is_file())
            self.assertTrue((processed_dir / "etl_report.json").is_file())

            # Simulate Phase 2 embedding timestamp on doc-1
            with self.SessionLocal() as db:
                doc1 = db.execute(
                    select(Doctor).where(Doctor.external_id == "doc-1")
                ).scalar_one()
                doc1.embedded_at = datetime.now(UTC)
                old_hash = doc1.bio_hash
                db.commit()

            # Run 2: exact same data -> idempotent, zero changes, embedded_at preserved
            with self.SessionLocal() as db:
                report2 = run_etl_from_files(db, [raw_file], specialties)
                doc1_after = db.execute(
                    select(Doctor).where(Doctor.external_id == "doc-1")
                ).scalar_one()
            self.assertEqual(report2.specialties_created, 0)
            self.assertEqual(report2.doctors_inserted, 0)
            self.assertEqual(report2.doctors_updated, 0)
            self.assertEqual(report2.doctors_unchanged, 2)
            self.assertIsNotNone(doc1_after.embedded_at)

            # Run 3: updated bio on doc-1 + dynamic 4th specialty added without code change
            batch[0]["about"] = "فوق تخصص مغز و اعصاب، درمان تخصصی میگرن مزمن و صرع."
            batch.append(
                {
                    "id": "doc-cardio",
                    "name": "دکتر امید حسینی",
                    "specialty_slug": "cardiology",
                    "about": "متخصص قلب و عروق با تمرکز بر تپش قلب و فشار خون.",
                    "rate": 4.7,
                    "comment_count": 40,
                }
            )
            raw_file.write_text(json.dumps(batch, ensure_ascii=False), encoding="utf-8")

            extended_specialties = [
                *specialties,
                SpecialtyCreate(slug="cardiology", name_fa="قلب و عروق", name_en="Cardiology"),
            ]
            with self.SessionLocal() as db:
                report3 = run_etl_from_files(db, [raw_file], extended_specialties)
                doc1_updated = db.execute(
                    select(Doctor).where(Doctor.external_id == "doc-1")
                ).scalar_one()
            self.assertEqual(report3.specialties_created, 1)
            self.assertEqual(report3.doctors_inserted, 1)
            self.assertEqual(report3.doctors_updated, 1)
            self.assertEqual(report3.doctors_unchanged, 1)
            self.assertNotEqual(doc1_updated.bio_hash, old_hash)
            self.assertEqual(doc1_updated.bio_hash, compute_bio_hash(doc1_updated.bio))
            self.assertIsNone(doc1_updated.embedded_at)


if __name__ == "__main__":
    unittest.main()
