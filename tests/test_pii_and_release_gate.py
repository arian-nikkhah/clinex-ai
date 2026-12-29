"""Adversarial offline tests for Iranian patient PII scrubbing & commercial release gating."""

from __future__ import annotations

import time
import unittest
from pathlib import Path

from clinex_ai.knowledge.bridges import load_clinical_bridges
from clinex_ai.knowledge.release_gate import (
    COMMERCIAL_ALLOWED_LICENSES,
    SANDBOX_ONLY_LICENSES,
    build_clinician_review_pack,
    evaluate_commercial_release_readiness,
    filter_commercial_assets,
)
from clinex_ai.nlp.medication_engine import _CORE_NEURO_PSYCH_SEED
from clinex_ai.nlp.pii_scrubber import PIIRedaction, PIIScrubResult, scrub_patient_pii
from clinex_ai.schemas.clinical import (
    CleanClinicalCard,
    ClinicalBridgeCard,
    DoctorClinicalEnrichment,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BRIDGES_JSON_PATH = _REPO_ROOT / "data" / "clinical_bridges.json"


class TestIranianPatientPIIScrubber(unittest.TestCase):
    def test_masks_phones_national_ids_cards_emails_handles_and_self_id(self) -> None:
        raw = (
            "اسم من علی رضایی است، کد ملی 0013542419، شماره 09123456789 و تلفن ۰۲۱-۸۸۷۷۶۶۵۵، "
            "کارت 6037-9918-1234-5678، ایمیل ali.rezaei@example.com، "
            "آیدی @ali_patient و لینک https://t.me/ali_patient. "
            "میگرن شدید دارم و قرص سرترالین 500 میلی‌گرم می‌خورم."
        )
        res = scrub_patient_pii(raw)
        self.assertIsInstance(res, PIIScrubResult)
        self.assertTrue(res.pii_detected)
        self.assertEqual(res.counts_by_type.get("name"), 1)
        self.assertEqual(res.counts_by_type.get("national_id"), 1)
        self.assertEqual(res.counts_by_type.get("phone"), 2)
        self.assertEqual(res.counts_by_type.get("card"), 1)
        self.assertEqual(res.counts_by_type.get("email"), 1)
        self.assertEqual(res.counts_by_type.get("handle"), 2)

        for leaked in (
            "علی رضایی",
            "0013542419",
            "09123456789",
            "۰۲۱-۸۸۷۷۶۶۵۵",
            "6037-9918-1234-5678",
            "ali.rezaei@example.com",
            "@ali_patient",
            "https://t.me/ali_patient",
        ):
            self.assertNotIn(leaked, res.scrubbed_text)

        for placeholder in (
            "[NAME_REDACTED]",
            "[NATIONAL_ID_REDACTED]",
            "[PHONE_REDACTED]",
            "[CARD_REDACTED]",
            "[EMAIL_REDACTED]",
            "[HANDLE_REDACTED]",
        ):
            self.assertIn(placeholder, res.scrubbed_text)

        # Clinical symptoms, drug names, doses, and grammar must stay intact
        self.assertIn("میگرن شدید دارم", res.scrubbed_text)
        self.assertIn("قرص سرترالین 500 میلی‌گرم", res.scrubbed_text)
        self.assertIn("اسم من [NAME_REDACTED] است،", res.scrubbed_text)

        # PIIRedaction must NEVER store raw PII values
        for red in res.redactions:
            self.assertIsInstance(red, PIIRedaction)
            self.assertFalse(hasattr(red, "raw_text"))

    def test_phone_formats_persian_arabic_and_international(self) -> None:
        cases = (
            "+98 912 345 6789",
            "00989123456789",
            "0912 345 6789",
            "0912-345-6789",
            "۰۹۱۲۳۴۵۶۷۸۹",
            "٠٩١٢٣٤٥٦٧٨٩",
            "03136612345",
        )
        for sample in cases:
            res = scrub_patient_pii(f"شماره من {sample} است")
            self.assertTrue(res.pii_detected, f"Failed to detect {sample!r}")
            self.assertEqual(res.counts_by_type.get("phone"), 1, f"Wrong kind for {sample!r}")
            self.assertIn("[PHONE_REDACTED]", res.scrubbed_text)
            self.assertNotIn(sample, res.scrubbed_text)

    def test_national_id_checksum_and_labeled_fallback(self) -> None:
        # Valid mod-11 checksum without explicit label -> redacted
        valid = scrub_patient_pii("اطلاعاتم 0013542419 است")
        self.assertEqual(valid.counts_by_type.get("national_id"), 1)
        self.assertNotIn("0013542419", valid.scrubbed_text)

        # Invalid checksum without label -> NOT redacted (avoids false positives)
        invalid_unlabeled = scrub_patient_pii("کد رهگیری 1234567890 است")
        self.assertFalse(invalid_unlabeled.pii_detected)

        # Invalid checksum WITH explicit label -> redacted safely
        invalid_labeled = scrub_patient_pii("کدملی: 1234567890")
        self.assertEqual(invalid_labeled.counts_by_type.get("national_id"), 1)
        self.assertNotIn("1234567890", invalid_labeled.scrubbed_text)

        # All-same digits rejected by mod-11 validator
        repeated = scrub_patient_pii("شماره 1111111111 ثبت شده")
        self.assertFalse(repeated.pii_detected)

    def test_preserves_clinical_doses_ages_durations_and_symptoms(self) -> None:
        safe_texts = (
            "",
            "   ",
            "سردرد ضربان‌دار یک‌طرفه همراه با تهوع دارم",
            "کپسول دولوکستین 60 میلی‌گرم برای 3 ماه می‌خورم",
            "پسرم 3.5 ساله است و 2 هفته است بی‌قراری دارد",
            "بنده سردرد شدید و سرگیجه دارم و دارو مصرف می‌کنم",
            "اسمم خسته است؟ نه، فقط خیلی افسرده‌ام",
        )
        for text in safe_texts:
            res = scrub_patient_pii(text)
            self.assertFalse(res.pii_detected, f"False positive on {text!r}: {res}")
            self.assertEqual(res.scrubbed_text, text)

    def test_pii_scrubber_speed_under_2ms(self) -> None:
        samples = (
            "اسم من علی رضایی است، کد ملی 0013542419، شماره 09123456789 با سردرد شدید",
            "کارت 6037-9918-1234-5678 و تلفن ۰۲۱-۸۸۷۷۶۶۵۵ و ایمیل test@example.com",
            "بچم 3.5 ساله است و 2 هفته است تب و سردرد و بی‌خوابی دارد",
            "قرص سرترالین 50 میلی‌گرم برای 3 ماه مصرف می‌کنم",
        )
        for s in samples:
            scrub_patient_pii(s)

        rounds = 50
        t0 = time.perf_counter()
        for _ in range(rounds):
            for s in samples:
                scrub_patient_pii(s)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / (rounds * len(samples))
        self.assertLess(avg_ms, 2.0, f"PII scrubber avg latency {avg_ms:.3f}ms exceeded 2ms")


class TestCommercialReleaseGateAndReviewPack(unittest.TestCase):
    def _make_card(
        self,
        bridge_id: str,
        *,
        license_tag: str,
        review_status: str,
    ) -> ClinicalBridgeCard:
        return ClinicalBridgeCard(
            bridge_id=bridge_id,
            concept_en="Demo Concept",
            concept_fa="مفهوم آزمایشی",
            source_provenance="unit_test",
            license_tag=license_tag,
            review_status=review_status,  # type: ignore[arg-type]
        )

    def test_license_sets_are_disjoint(self) -> None:
        self.assertTrue(COMMERCIAL_ALLOWED_LICENSES.isdisjoint(SANDBOX_ONLY_LICENSES))
        self.assertIn("clinex_proprietary_clean", COMMERCIAL_ALLOWED_LICENSES)
        self.assertIn("commercial_cleared", COMMERCIAL_ALLOWED_LICENSES)
        self.assertIn("public_domain_cc0", COMMERCIAL_ALLOWED_LICENSES)
        self.assertIn("research_sandbox_internal", SANDBOX_ONLY_LICENSES)
        self.assertIn("research_sandbox_mixed_provenance", SANDBOX_ONLY_LICENSES)

    def test_live_bridges_are_blocked_in_commercial_mode(self) -> None:
        live_cards = load_clinical_bridges(path=_BRIDGES_JSON_PATH)
        report = evaluate_commercial_release_readiness(live_cards)
        self.assertFalse(report.ready_for_commercial_release)
        self.assertEqual(report.bridge_cards_total, 18)
        self.assertEqual(report.bridge_cards_approved, 0)
        self.assertEqual(len(report.bridge_cards_blocked_ids), 18)
        self.assertGreater(len(report.blocking_reasons), 0)

        # Sandbox mode returns all 18; commercial mode filters out all uncertified cards
        self.assertEqual(
            len(filter_commercial_assets(live_cards, commercial_release_mode=False)),
            18,
        )
        self.assertEqual(
            len(filter_commercial_assets(live_cards, commercial_release_mode=True)),
            0,
        )

    def test_cleared_and_approved_assets_pass_gate(self) -> None:
        approved_clean = self._make_card(
            "ok_card",
            license_tag="clinex_proprietary_clean",
            review_status="clinician_approved",
        )
        unapproved_clean = self._make_card(
            "pending_card",
            license_tag="commercial_cleared",
            review_status="pending_clinical_review",
        )
        approved_sandbox = self._make_card(
            "sandbox_card",
            license_tag="research_sandbox_mixed_provenance",
            review_status="clinician_approved",
        )

        # Passing ONLY cleared + approved cards + cleared med + cleared doctor enrichment
        doc_ok = DoctorClinicalEnrichment(
            doctor_id=1,
            clean_card=CleanClinicalCard(specialty_slug="neurology"),
            clinical_bio_clean="متخصص مغز و اعصاب و سردرد",
            license_tag="clinex_proprietary_clean",
            review_status="clinician_approved",
        )
        med_ok = {"canonical_generic": "Sertraline", "license_tag": "public_domain_cc0"}
        ok_report = evaluate_commercial_release_readiness(
            [approved_clean],
            medication_entries=[med_ok],
            doctor_enrichments=[doc_ok],
        )
        self.assertTrue(ok_report.ready_for_commercial_release)
        self.assertEqual(ok_report.blocking_reasons, ())

        filtered = filter_commercial_assets(
            [approved_clean, unapproved_clean, approved_sandbox],
            commercial_release_mode=True,
        )
        self.assertEqual([c.bridge_id for c in filtered], ["ok_card"])

        # Empty card list must NOT report ready
        empty_report = evaluate_commercial_release_readiness([])
        self.assertFalse(empty_report.ready_for_commercial_release)

    def test_clinician_review_pack_is_read_only_and_complete(self) -> None:
        live_cards = load_clinical_bridges(path=_BRIDGES_JSON_PATH)
        pack = build_clinician_review_pack(
            live_cards,
            medication_seed=_CORE_NEURO_PSYCH_SEED,
        )
        self.assertEqual(pack["schema_version"], "1.0")
        self.assertEqual(pack["review_status_summary"]["bridge_cards_total"], 18)
        self.assertEqual(pack["review_status_summary"]["bridge_cards_pending"], 18)
        self.assertEqual(
            pack["review_status_summary"]["medications_total"],
            len(_CORE_NEURO_PSYCH_SEED),
        )
        self.assertGreaterEqual(len(pack["signoff_checklist"]), 3)
        # Input cards remain strictly untouched
        self.assertTrue(all(c.review_status == "pending_clinical_review" for c in live_cards))


if __name__ == "__main__":
    unittest.main()
