"""Unit tests for Pydantic v2 domain, ETL, and clinical safety schemas."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime
from uuid import uuid4

from pydantic import ValidationError

from clinex_ai.etl.pipeline import validate_doctor_batch
from clinex_ai.schemas import (
    DoctorCreate,
    DoctorFilterParams,
    IntakeSummaryRecord,
    RedFlagAlert,
    SafetyDisclaimer,
    SpecialtyCreate,
    TriageSessionCreate,
    clean_text,
)


class TestSchemas(unittest.TestCase):
    def test_specialty_slug_and_description_normalization(self) -> None:
        specialty = SpecialtyCreate(
            slug="Neurology",
            name_fa="مغز   و   اعصاب",
            name_en="Neurology",
            description="   ",
        )
        self.assertEqual(specialty.slug, "neurology")
        self.assertEqual(specialty.name_fa, "مغز و اعصاب")
        self.assertIsNone(specialty.description)

        with self.assertRaises(ValidationError):
            SpecialtyCreate(slug="invalid slug!", name_fa="تست", name_en="Test")

    def test_clean_text_removes_html_diacritics_digits_and_normalizes_persian(self) -> None:
        raw = "<p>دُكْتُر&nbsp;آرَش&zwnj;\u200cمَهدَوى\u200f — ۱۵ سال سابقه (٠٩)\u200c</p>"
        self.assertEqual(clean_text(raw), "دکتر آرش\u200cمهدوی — 15 سال سابقه (09)")
        self.assertEqual(clean_text("  \u200c\u200c  "), "")

    def test_doctor_normalization_metadata_and_pre_length_check(self) -> None:
        doctor = DoctorCreate(
            external_id="doc-001",
            full_name="  دكتر   آرش   مهدوي  ",
            specialty_slug="PSYCHIATRY",
            bio="متخصص روانپزشكي با تمركز بر اختلالات خواب و اضطراب.",
            rating=4.8,
            review_count=120,
            is_online=True,
            profile_url="",
            metadata_json={"city": "Tehran", "subspecialty": "sleep"},
        )
        self.assertEqual(doctor.full_name, "دکتر آرش مهدوی")
        self.assertEqual(doctor.specialty_slug, "psychiatry")
        self.assertIsNone(doctor.profile_url)
        self.assertEqual(doctor.metadata_json, {"city": "Tehran", "subspecialty": "sleep"})

        with self.assertRaises(ValidationError):
            DoctorCreate(
                external_id="doc-pad",
                full_name="دکتر نمونه",
                specialty_slug="neurology",
                bio="س          د",
            )

        with self.assertRaises(ValidationError):
            DoctorCreate(
                external_id="doc-002",
                full_name="دکتر نمونه",
                specialty_slug="neurology",
                bio="متن معرفی معتبر برای تست محدودیت امتیاز.",
                rating=5.5,
            )

        with self.assertRaises(ValidationError):
            DoctorCreate(
                external_id="doc-003",
                full_name="دکتر نمونه",
                specialty_slug="bad slug",
                bio="متن معرفی معتبر برای تست اسلاگ.",
            )

    def test_doctor_filter_params_empty_slug_and_query_normalization(self) -> None:
        filters = DoctorFilterParams(specialty_slug="  ", q="  سردرد   تنشي  ")
        self.assertIsNone(filters.specialty_slug)
        self.assertEqual(filters.q, "سردرد تنشی")
        self.assertEqual(filters.sort_by, "rating")
        self.assertEqual(filters.sort_order, "desc")

    def test_etl_batch_deduplicates_per_platform_and_separates_invalid_rows(self) -> None:
        raw: list[dict[str, object]] = [
            {
                "external_id": "d-1",
                "source_platform": "snappdoctor",
                "full_name": "دکتر اول",
                "specialty_slug": "neurology",
                "bio": "متخصص مغز و اعصاب با تمرکز بر سردردهای تنشی و میگرن.",
                "rating": 4.7,
                "metadata_json": {"city": "Tehran"},
            },
            {
                "external_id": "d-1",
                "source_platform": "SnappDoctor",
                "full_name": "دکتر تکراری همان پلتفرم",
                "specialty_slug": "neurology",
                "bio": "رکورد تکراری با شناسه و پلتفرم یکسان برای تست پاکسازی.",
                "rating": 4.2,
            },
            {
                "external_id": "d-1",
                "source_platform": "paziresh24",
                "full_name": "دکتر پلتفرم دوم",
                "specialty_slug": "neurology",
                "bio": "شناسه عددی یکسان اما روی پلتفرم متفاوت باید مجاز باشد.",
                "rating": 4.5,
            },
            {
                "external_id": "d-2",
                "full_name": "دکتر ناقص",
                "specialty_slug": "psychology",
                "bio": "کوتاه",
            },
        ]
        valid, rejected = validate_doctor_batch(raw)
        self.assertEqual(len(valid), 2)
        self.assertEqual(len(rejected), 2)

    def test_safety_boundaries_and_session_normalization(self) -> None:
        disclaimer = SafetyDisclaimer()
        self.assertFalse(disclaimer.is_diagnosis)
        self.assertFalse(disclaimer.is_prescription)

        alert = RedFlagAlert(triggered=True, severity="emergency", detected_signals=["self_harm"])
        self.assertFalse(alert.blocks_user_flow)

        with self.assertRaises(ValidationError):
            RedFlagAlert(triggered=True, severity="none")

        with self.assertRaises(ValidationError):
            RedFlagAlert(triggered=False, severity="emergency")

        session_create = TriageSessionCreate(
            initial_complaint="  سردرد   شديد   عصبي  ",
            external_ref="   ",
        )
        self.assertEqual(session_create.initial_complaint, "سردرد شدید عصبی")
        self.assertIsNone(session_create.external_ref)

        with self.assertRaises(ValidationError):
            IntakeSummaryRecord(
                session_id=uuid4(),
                chief_complaint="سردرد مداوم",
                symptom_summary="بیمار از سردرد تنشی دوطرفه و اختلال خواب شکایت دارد.",
                patient_approved=True,
                approved_at=None,
            )

        approved = IntakeSummaryRecord(
            session_id=uuid4(),
            chief_complaint="سردرد مداوم",
            symptom_summary="بیمار از سردرد تنشی دوطرفه و اختلال خواب شکایت دارد.",
            clarifying_qa=[{"q": "  علائم همراه؟  ", "a": ["  تهوع  ", "  سرگيجه  "]}],
            patient_approved=True,
            approved_at=datetime.now(UTC),
        )
        self.assertTrue(approved.patient_approved)
        self.assertEqual(
            approved.clarifying_qa,
            [{"q": "علائم همراه؟", "a": ["تهوع", "سرگیجه"]}],
        )


if __name__ == "__main__":
    unittest.main()
