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
    compute_passage_hash,
    load_specialties_from_json,
    normalize_snappdoctor_record,
    run_etl_from_files,
)
from clinex_ai.etl.__main__ import main as etl_cli_main
from clinex_ai.schemas import SpecialtyCreate

_SPECIALTIES_FILE = Path(__file__).resolve().parents[1] / "data" / "specialties.json"


class TestETLPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_db_engine("sqlite:///:memory:", echo=False)
        init_db(self.engine)
        self.SessionLocal = get_session_factory(self.engine)

    def tearDown(self) -> None:
        self.engine.dispose()

    def test_normalize_snappdoctor_record_cleans_metadata_and_bools(self) -> None:
        raw = {
            "id": "snapp-42",
            "name": "دكتر   مریم   رضايي",
            "specialty_slug": "NEUROLOGY",
            "about": "<p>متخصص مغزواعصاب با ۱۵ سال سابقه در درمان میگرن، اماس و بیشفعالی.</p>",
            "rate": "۴.۹",
            "comment_count": "۱۲۰",
            "is_online": True,
            "is_available": "false",
            "url": "https://snapp.doctor/dr-rezaei",
            "city": "تهران",
            "medical_code": "-",
            "consultations": "1,600",
            "rating_count": 120,
            "written_review_count": 30,
            "subspecialties": ["سوابق علمی:", "درمان سکتههای مغزی", "درمان میگرن"],
        }
        normalized = normalize_snappdoctor_record(raw)
        self.assertNotIn("is_online", normalized)
        self.assertFalse(normalized["is_available"])
        self.assertEqual(normalized["external_id"], "snapp-42")
        self.assertEqual(normalized["rating"], 4.9)
        self.assertEqual(normalized["review_count"], 120)
        self.assertEqual(normalized["source_platform"], "snappdoctor")
        meta = normalized["metadata_json"]
        assert isinstance(meta, dict)
        self.assertNotIn("medical_code", meta)
        self.assertEqual(meta["consultations"], 1600)
        self.assertEqual(meta["rating_count"], 120)
        self.assertEqual(meta["written_review_count"], 30)
        self.assertEqual(meta["subspecialties"], ["درمان سکته\u200cهای مغزی", "درمان میگرن"])

    def test_bad_numeric_rows_and_unknown_specialties_are_rejected_without_crashing_or_leaking(
        self,
    ) -> None:
        specialties = load_specialties_from_json(_SPECIALTIES_FILE)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_file = tmp / "mixed_batch.json"
            processed_dir = tmp / "processed"

            batch = [
                {
                    "id": "ok-1",
                    "name": "دکتر سارا احمدی",
                    "specialty_slug": "neurology",
                    "about": "متخصص مغزواعصاب، درمان میگرن، اماس و سکتههای مغزی.",
                    "rate": 4.9,
                    "comment_count": 50,
                },
                {
                    "id": "bad-rate",
                    "name": "دکتر امتیاز خراب",
                    "specialty_slug": "neurology",
                    "about": "بیوگرافی معتبر با طول کافی برای تست امتیاز خراب.",
                    "rate": "N/A",
                },
                {
                    "id": "bad-count",
                    "name": "دکتر نظر خراب",
                    "specialty_slug": "neurology",
                    "about": "بیوگرافی معتبر با طول کافی برای تست تعداد نظر خراب.",
                    "comment_count": "10+",
                },
                {
                    "id": "bad-bool-rate",
                    "name": "دکتر امتیاز بولی",
                    "specialty_slug": "neurology",
                    "about": "بیوگرافی معتبر با طول کافی برای تست امتیاز بولی.",
                    "rate": True,
                },
                {
                    "id": "unknown-spec",
                    "name": "دکتر تخصص ناشناخته",
                    "specialty_slug": "dermatology",
                    "about": "بیوگرافی معتبر اما با تخصص تعریف نشده در دیتابیس.",
                    "rate": 4.8,
                },
            ]
            raw_file.write_text(json.dumps(batch, ensure_ascii=False), encoding="utf-8")

            with self.SessionLocal() as db:
                report = run_etl_from_files(
                    db, [raw_file], specialties, processed_dir=processed_dir
                )

            self.assertEqual(report.doctors_valid, 1)
            self.assertEqual(report.doctors_inserted, 1)
            self.assertEqual(report.doctors_rejected, 4)

            clean_rows = json.loads((processed_dir / "doctors_clean.json").read_text("utf-8"))
            rejected_rows = json.loads((processed_dir / "doctors_rejected.json").read_text("utf-8"))
            self.assertEqual(len(clean_rows), 1)
            self.assertEqual(clean_rows[0]["external_id"], "ok-1")
            self.assertIn("ام\u200cاس", clean_rows[0]["bio"])
            self.assertIn("سکته\u200cهای مغزی", clean_rows[0]["bio"])
            self.assertEqual(len(rejected_rows), 4)

    def test_idempotent_etl_run_and_bio_hash_invalidation(self) -> None:
        specialties = load_specialties_from_json(_SPECIALTIES_FILE)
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

            with self.SessionLocal() as db:
                report1 = run_etl_from_files(
                    db, [raw_file], specialties, processed_dir=processed_dir
                )
            self.assertEqual(report1.specialties_created, 3)
            self.assertEqual(report1.doctors_inserted, 2)
            self.assertEqual(report1.doctors_rejected, 1)
            self.assertEqual(report1.per_specialty_counts, {"neurology": 1, "psychiatry": 1})

            with self.SessionLocal() as db:
                doc1 = db.execute(
                    select(Doctor).where(Doctor.external_id == "doc-1")
                ).scalar_one()
                doc1.embedded_at = datetime.now(UTC)
                old_hash = doc1.bio_hash
                db.commit()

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
            self.assertEqual(
                doc1_updated.bio_hash,
                compute_passage_hash(
                    doc1_updated.specialty_slug,
                    doc1_updated.bio,
                    doc1_updated.metadata_json,
                ),
            )
            self.assertIsNone(doc1_updated.embedded_at)

            # Updating passage-relevant metadata (e.g. title) must also invalidate embedded_at
            with self.SessionLocal() as db:
                doc1_ref = db.execute(
                    select(Doctor).where(Doctor.external_id == "doc-1")
                ).scalar_one()
                doc1_ref.embedded_at = datetime.now(UTC)
                db.commit()

            batch[0]["title"] = "فلوشیپ سردرد و میگرن"
            raw_file.write_text(json.dumps(batch, ensure_ascii=False), encoding="utf-8")
            with self.SessionLocal() as db:
                report4 = run_etl_from_files(db, [raw_file], extended_specialties)
                doc1_meta_updated = db.execute(
                    select(Doctor).where(Doctor.external_id == "doc-1")
                ).scalar_one()
            self.assertEqual(report4.doctors_updated, 1)
            self.assertIsNone(doc1_meta_updated.embedded_at)

    def test_etl_cli_runs_end_to_end_with_explicit_database_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_dir = tmp / "raw"
            processed_dir = tmp / "processed"
            raw_dir.mkdir()
            (raw_dir / "sample.json").write_text(
                json.dumps(
                    [
                        {
                            "id": "cli-1",
                            "name": "دکتر کلینیکس",
                            "specialty_slug": "neurology",
                            "about": "متخصص مغز و اعصاب برای تست کامل خط فرمان ETL.",
                            "rate": 4.9,
                            "comment_count": 20,
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            db_file = (tmp / "cli.db").as_posix()
            rc = etl_cli_main(
                [
                    "--specialties-file",
                    str(_SPECIALTIES_FILE),
                    "--raw-dir",
                    str(raw_dir),
                    "--processed-dir",
                    str(processed_dir),
                    "--database-url",
                    f"sqlite:///{db_file}",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((processed_dir / "etl_report.json").is_file())


if __name__ == "__main__":
    unittest.main()
