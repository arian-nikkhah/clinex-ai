"""Unit tests for the relational database schema, constraints, and indexes (Phase 1, Step 2)."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime

from sqlalchemy import event, inspect
from sqlalchemy.dialects import mssql, postgresql, sqlite
from sqlalchemy.exc import IntegrityError
from sqlalchemy.schema import CreateTable

from clinex_ai.db import (
    Base,
    Doctor,
    IntakeSummary,
    Specialty,
    TriageMessage,
    TriageSession,
    create_db_engine,
    get_db,
    get_session_factory,
    init_db,
)
from clinex_ai.schemas import DoctorPublic, IntakeSummaryRecord, TriageSessionPublic


class TestRelationalSchema(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_db_engine("sqlite:///:memory:")

        @event.listens_for(self.engine, "connect")
        def _enable_sqlite_fks(dbapi_connection: object, _connection_record: object) -> None:
            cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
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
            {
                "specialties",
                "doctors",
                "triage_sessions",
                "triage_messages",
                "intake_summaries",
            },
        )

        doctor_indexes = {idx["name"] for idx in inspector.get_indexes("doctors")}
        self.assertIn("ix_doctors_filter_composite", doctor_indexes)
        self.assertIn("ix_doctors_specialty_id", doctor_indexes)
        self.assertIn("ix_doctors_rating", doctor_indexes)
        self.assertIn("ix_doctors_is_online", doctor_indexes)
        self.assertIn("ix_doctors_is_available", doctor_indexes)
        self.assertIn("ix_doctors_external_id", doctor_indexes)

    def test_ddl_compiles_for_postgresql_mssql_and_sqlite(self) -> None:
        for dialect in (postgresql.dialect(), mssql.dialect(), sqlite.dialect()):
            for table in Base.metadata.sorted_tables:
                ddl = str(CreateTable(table).compile(dialect=dialect))
                self.assertTrue(ddl)

    def test_static_pool_and_get_db_rollback_on_error(self) -> None:
        gen = get_db(self.SessionLocal)
        db = next(gen)
        db.add(Specialty(slug="neurology", name_fa="مغز و اعصاب", name_en="Neurology"))
        db.flush()
        with self.assertRaises(RuntimeError):
            gen.throw(RuntimeError("simulated request failure"))

        # Uncommitted insert must have been rolled back cleanly
        with self.SessionLocal() as verify_db:
            self.assertEqual(verify_db.query(Specialty).count(), 0)

        with self.SessionLocal() as db1:
            db1.add(Specialty(slug="neurology", name_fa="مغز و اعصاب", name_en="Neurology"))
            db1.commit()

        with self.SessionLocal() as db2:
            rows = db2.query(Specialty).all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].slug, "neurology")

    def test_detached_orm_serialization_and_specialty_restrict(self) -> None:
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
            doctor_id = doctor.id
            specialty_id = neuro.id

        with self.SessionLocal() as db:
            loaded_doctor = db.get(Doctor, doctor_id)
            self.assertIsNotNone(loaded_doctor)

        public = DoctorPublic.model_validate(loaded_doctor)
        self.assertEqual(public.specialty_slug, "neurology")
        self.assertEqual(public.specialty_name_fa, "مغز و اعصاب")
        self.assertEqual(public.rating, 4.9)

        with self.SessionLocal() as db:
            loaded_specialty = db.get(Specialty, specialty_id)
            assert loaded_specialty is not None
            _ = loaded_specialty.doctors
            db.delete(loaded_specialty)
            with self.assertRaises(IntegrityError):
                db.commit()
            db.rollback()

    def test_doctor_rating_review_count_platform_uniqueness_and_fk_constraints(self) -> None:
        with self.SessionLocal() as db:
            psych = Specialty(slug="psychiatry", name_fa="روانپزشکی", name_en="Psychiatry")
            db.add(psych)
            db.commit()
            psych_id = psych.id

            db.add(
                Doctor(
                    external_id="100",
                    source_platform="snappdoctor",
                    full_name="دکتر اول",
                    specialty_id=psych_id,
                    bio="متن معرفی معتبر برای پلتفرم اول.",
                    rating=4.5,
                )
            )
            db.add(
                Doctor(
                    external_id="100",
                    source_platform="paziresh24",
                    full_name="دکتر دوم",
                    specialty_id=psych_id,
                    bio="متن معرفی معتبر برای پلتفرم دوم.",
                    rating=4.6,
                )
            )
            db.commit()

            db.add(
                Doctor(
                    external_id="100",
                    source_platform="snappdoctor",
                    full_name="دکتر تکراری",
                    specialty_id=psych_id,
                    bio="متن معرفی تکراری برای تست قید یکتایی.",
                    rating=4.0,
                )
            )
            with self.assertRaises(IntegrityError):
                db.commit()
            db.rollback()

            db.add(
                Doctor(
                    external_id="bad-1",
                    full_name="دکتر تست",
                    specialty_id=psych_id,
                    bio="متن معرفی نمونه برای بررسی محدودیت امتیاز.",
                    rating=5.5,
                )
            )
            with self.assertRaises(IntegrityError):
                db.commit()
            db.rollback()

            db.add(
                Doctor(
                    external_id="bad-reviews",
                    full_name="دکتر نظرات منفی",
                    specialty_id=psych_id,
                    bio="متن معرفی نمونه برای بررسی تعداد نظرات منفی.",
                    rating=4.0,
                    review_count=-1,
                )
            )
            with self.assertRaises(IntegrityError):
                db.commit()
            db.rollback()

            db.add(
                Doctor(
                    external_id="bad-2",
                    full_name="دکتر بدون تخصص",
                    specialty_id=9999,
                    bio="متن معرفی نمونه برای بررسی کلید خارجی.",
                    rating=4.0,
                )
            )
            with self.assertRaises(IntegrityError):
                db.commit()

    def test_triage_session_messages_red_flag_set_null_and_summary_constraints(self) -> None:
        with self.SessionLocal() as db:
            psych = Specialty(slug="psychology", name_fa="روانشناسی", name_en="Psychology")
            db.add(psych)
            db.commit()
            psych_id = psych.id

            for invalid_kwargs in (
                {"red_flag_triggered": True, "red_flag_severity": "none"},
                {"status": "unknown_status"},
                {"red_flag_severity": "critical"},
            ):
                db.add(
                    TriageSession(
                        initial_complaint="احساس ناامیدی شدید",
                        **invalid_kwargs,  # type: ignore[arg-type]
                    )
                )
                with self.assertRaises(IntegrityError):
                    db.commit()
                db.rollback()

            session = TriageSession(
                initial_complaint="سردرد شدید و اضطراب",
                status="awaiting_confirmation",
                recommended_specialty_id=psych_id,
            )
            db.add(session)
            db.flush()

            db.add(
                IntakeSummary(
                    session_id=session.id,
                    chief_complaint="سردرد شدید",
                    symptom_summary="بیمار از سردرد ضربان‌دار و اضطراب شکایت دارد.",
                    patient_approved=True,
                    approved_at=None,
                )
            )
            with self.assertRaises(IntegrityError):
                db.commit()
            db.rollback()

            session = TriageSession(
                initial_complaint="سردرد شدید و اضطراب",
                status="completed",
                recommended_specialty_id=psych_id,
                red_flag_triggered=True,
                red_flag_severity="urgent",
                detected_signals=["severe_headache"],
            )
            db.add(session)
            db.flush()

            db.add(
                TriageMessage(
                    session_id=session.id,
                    turn_index=0,
                    role="assistant",
                    content="علائم شما بیشتر از چه زمانی شروع شده است؟",
                    options_json=["کمتر از 1 هفته", "بیش از 1 ماه"],
                    selected_options_json=["کمتر از 1 هفته"],
                )
            )
            db.add(
                IntakeSummary(
                    session_id=session.id,
                    chief_complaint="سردرد شدید",
                    symptom_summary="بیمار از سردرد ضربان‌دار و اضطراب شکایت دارد.",
                    clarifying_qa=[{"q": "مدت علائم؟", "a": ["کمتر از 1 هفته"]}],
                    red_flag_noted=True,
                    edited_by_patient=True,
                    patient_approved=True,
                    approved_at=datetime.now(UTC),
                )
            )
            db.commit()
            session_id = session.id

            # Duplicate (session_id, turn_index) and invalid role must fail
            db.add(
                TriageMessage(
                    session_id=session_id,
                    turn_index=0,
                    role="user",
                    content="تکراری",
                )
            )
            with self.assertRaises(IntegrityError):
                db.commit()
            db.rollback()

            db.add(
                TriageMessage(
                    session_id=session_id,
                    turn_index=1,
                    role="doctor",
                    content="نقش نامعتبر",
                )
            )
            with self.assertRaises(IntegrityError):
                db.commit()
            db.rollback()

        with self.SessionLocal() as db:
            loaded_session = db.get(TriageSession, session_id)
            assert loaded_session is not None
            loaded_summary = loaded_session.intake_summary
            assert loaded_summary is not None

        session_public = TriageSessionPublic.model_validate(loaded_session)
        self.assertEqual(session_public.session_id, session_id)
        self.assertEqual(session_public.recommended_specialty_slug, "psychology")
        self.assertTrue(session_public.red_flag_triggered)
        self.assertEqual(session_public.red_flag_severity, "urgent")

        summary_record = IntakeSummaryRecord.model_validate(loaded_summary)
        self.assertTrue(summary_record.patient_approved)
        self.assertTrue(summary_record.edited_by_patient)

        # Deleting Specialty with no doctors sets recommended_specialty_id to NULL
        with self.SessionLocal() as db:
            spec = db.get(Specialty, psych_id)
            assert spec is not None
            db.delete(spec)
            db.commit()

        with self.SessionLocal() as db:
            updated_session = db.get(TriageSession, session_id)
            assert updated_session is not None
            self.assertIsNone(updated_session.recommended_specialty_id)

            # Cascade delete removes messages and summary when session is deleted
            db.delete(updated_session)
            db.commit()
            self.assertEqual(db.query(TriageMessage).count(), 0)
            self.assertEqual(db.query(IntakeSummary).count(), 0)


if __name__ == "__main__":
    unittest.main()
