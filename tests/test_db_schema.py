"""Unit tests for the relational database schema, constraints, and indexes (Phase 1, Step 2)."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from sqlalchemy import event, inspect
from sqlalchemy.exc import IntegrityError

from clinex_ai.db import (
    Doctor,
    IntakeSummary,
    Specialty,
    TriageSession,
    create_db_engine,
    get_session_factory,
    init_db,
)
from clinex_ai.schemas import DoctorPublic


class TestRelationalSchema(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_db_engine("sqlite:///:memory:")

        @event.listens_for(self.engine, "connect")
        def _enable_sqlite_fks(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        init_db(self.engine)
        self.SessionLocal = get_session_factory(self.engine)

    def tearDown(self) -> None:
        self.engine.dispose()

    def test_tables_and_indexes_created(self) -> None:
        inspector = inspect(self.engine)
        tables = set(inspector.get_table_names())
        self.assertEqual(
            tables,
            {"specialties", "doctors", "triage_sessions", "intake_summaries"},
        )

        doctor_indexes = {idx["name"] for idx in inspector.get_indexes("doctors")}
        self.assertIn("ix_doctors_filter_composite", doctor_indexes)
        self.assertIn("ix_doctors_specialty_id", doctor_indexes)
        self.assertIn("ix_doctors_rating", doctor_indexes)
        self.assertIn("ix_doctors_is_online", doctor_indexes)
        self.assertIn("ix_doctors_is_available", doctor_indexes)

    def test_doctor_specialty_relationship_and_schema_validation(self) -> None:
        with self.SessionLocal() as db:
            neuro = Specialty(
                slug="neurology",
                name_fa="مغز و اعصاب",
                name_en="Neurology",
            )
            db.add(neuro)
            db.flush()

            doctor = Doctor(
                external_id="snapp-1001",
                full_name="دکتر سارا احمدی",
                specialty_id=neuro.id,
                bio="متخصص مغز و اعصاب با تمرکز بر میگرن و اختلالات خواب.",
                rating=4.9,
                review_count=85,
                is_online=True,
                is_available=True,
                metadata_json={"city": "Tehran"},
            )
            db.add(doctor)
            db.commit()
            db.refresh(doctor)

            public = DoctorPublic.model_validate(doctor)
            self.assertEqual(public.specialty_slug, "neurology")
            self.assertEqual(public.rating, 4.9)

    def test_doctor_rating_and_fk_constraints(self) -> None:
        with self.SessionLocal() as db:
            neuro = Specialty(slug="psychiatry", name_fa="روانپزشکی", name_en="Psychiatry")
            db.add(neuro)
            db.flush()

            bad_rating = Doctor(
                external_id="bad-1",
                full_name="دکتر تست",
                specialty_id=neuro.id,
                bio="متن معرفی نمونه برای بررسی محدودیت امتیاز.",
                rating=5.5,
            )
            db.add(bad_rating)
            with self.assertRaises(IntegrityError):
                db.commit()
            db.rollback()

            bad_fk = Doctor(
                external_id="bad-2",
                full_name="دکتر بدون تخصص",
                specialty_id=9999,
                bio="متن معرفی نمونه برای بررسی کلید خارجی.",
                rating=4.0,
            )
            db.add(bad_fk)
            with self.assertRaises(IntegrityError):
                db.commit()

    def test_triage_session_and_intake_summary_approval_constraint(self) -> None:
        with self.SessionLocal() as db:
            session = TriageSession(
                initial_complaint="سردرد شدید و سرگیجه از دیروز",
                status="awaiting_confirmation",
            )
            db.add(session)
            db.flush()

            invalid_summary = IntakeSummary(
                session_id=session.id,
                chief_complaint="سردرد شدید",
                symptom_summary="بیمار از سردرد ضربان‌دار و سرگیجه شکایت دارد.",
                patient_approved=True,
                approved_at=None,
            )
            db.add(invalid_summary)
            with self.assertRaises(IntegrityError):
                db.commit()
            db.rollback()

            session = TriageSession(
                initial_complaint="سردرد شدید و سرگیجه از دیروز",
                status="completed",
            )
            db.add(session)
            db.flush()

            valid_summary = IntakeSummary(
                session_id=session.id,
                chief_complaint="سردرد شدید",
                symptom_summary="بیمار از سردرد ضربان‌دار و سرگیجه شکایت دارد.",
                clarifying_qa=[{"q": "مدت علائم؟", "a": "۲ روز"}],
                patient_approved=True,
                approved_at=datetime.now(timezone.utc),
            )
            db.add(valid_summary)
            db.commit()
            self.assertIsNotNone(valid_summary.id)


if __name__ == "__main__":
    unittest.main()
