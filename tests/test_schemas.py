"""Unit tests for Pydantic v2 domain, ETL, and clinical safety schemas."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from uuid import uuid4

from pydantic import ValidationError

from clinex_ai.etl.pipeline import validate_doctor_batch
from clinex_ai.schemas import (
    DoctorCreate,
    IntakeSummaryRecord,
    RedFlagAlert,
    SafetyDisclaimer,
    SpecialtyCreate,
)


class TestSchemas(unittest.TestCase):
    def test_specialty_slug_validation(self) -> None:
        specialty = SpecialtyCreate(
            slug="Neurology",
            name_fa="مغز و اعصاب",
            name_en="Neurology",
        )
        self.assertEqual(specialty.slug, "neurology")

        with self.assertRaises(ValidationError):
            SpecialtyCreate(slug="invalid slug!", name_fa="تست", name_en="Test")

    def test_doctor_normalization_and_bounds(self) -> None:
        doctor = DoctorCreate(
            external_id="doc-001",
            full_name="  دكتر   آرش   مهدوي  ",
            specialty_slug="PSYCHIATRY",
            bio="متخصص روانپزشكي با تمركز بر اختلالات خواب و اضطراب.",
            rating=4.8,
            review_count=120,
            is_online=True,
        )
        self.assertEqual(doctor.full_name, "دکتر آرش مهدوی")
        self.assertEqual(doctor.specialty_slug, "psychiatry")

        with self.assertRaises(ValidationError):
            DoctorCreate(
                external_id="doc-002",
                full_name="دکتر نمونه",
                specialty_slug="neurology",
                bio="متن معرفی معتبر برای تست محدودیت امتیاز.",
                rating=5.5,
            )

    def test_etl_batch_deduplicates_and_separates_invalid_rows(self) -> None:
        raw = [
            {
                "external_id": "d-1",
                "full_name": "دکتر اول",
                "specialty_slug": "neurology",
                "bio": "متخصص مغز و اعصاب با تمرکز بر سردردهای تنشی و میگرن.",
                "rating": 4.7,
            },
            {
                "external_id": "d-1",
                "full_name": "دکتر تکراری",
                "specialty_slug": "neurology",
                "bio": "رکورد تکراری با شناسه یکسان برای تست پاکسازی.",
                "rating": 4.2,
            },
            {
                "external_id": "d-2",
                "full_name": "دکتر ناقص",
                "specialty_slug": "psychology",
                "bio": "کوتاه",
            },
        ]
        valid, rejected = validate_doctor_batch(raw)
        self.assertEqual(len(valid), 1)
        self.assertEqual(len(rejected), 2)

    def test_safety_boundaries_and_patient_approval_rule(self) -> None:
        disclaimer = SafetyDisclaimer()
        self.assertFalse(disclaimer.is_diagnosis)
        self.assertFalse(disclaimer.is_prescription)

        alert = RedFlagAlert(triggered=True, severity="emergency", detected_signals=["self_harm"])
        self.assertFalse(alert.blocks_user_flow)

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
            patient_approved=True,
            approved_at=datetime.now(timezone.utc),
        )
        self.assertTrue(approved.patient_approved)


if __name__ == "__main__":
    unittest.main()
