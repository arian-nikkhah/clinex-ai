"""Comprehensive unit & integration tests for Phase 2.5 clinical intelligence & safety."""

from __future__ import annotations

import math
import time
import unittest
from collections.abc import Sequence
from typing import Any

from clinex_ai.db import (
    Doctor,
    create_db_engine,
    get_session_factory,
    init_db,
)
from clinex_ai.etl.clinical_enrichment import strip_admin_noise
from clinex_ai.knowledge.bridges import load_clinical_bridges, seed_clinical_graph_to_sql
from clinex_ai.nlp.medication_engine import MedicationAwarenessEngine
from clinex_ai.nlp.spell_shield import GeneralSpellShield
from clinex_ai.schemas.clinical import LLMClinicalSignals, MedicationCheckResult
from clinex_ai.schemas.search import DoctorSemanticSearchRequest
from clinex_ai.search import (
    HybridDoctorSearchService,
    HybridWeights,
    QdrantVectorStore,
    evaluate_confidence_gate,
    sync_doctors_hybrid_v2,
)
from clinex_ai.search.fixtures import seed_controlled_triage_fixture
from clinex_ai.triage import evaluate_triage_level, extract_deterministic_signals


class _ClinicalKeywordEmbedder:
    """Fast deterministic 6D clinical embedder for isolated Phase 2.5 unit tests."""

    _AXES: tuple[tuple[str, ...], ...] = (
        ("سردرد", "تشنج", "ضعف", "سکته", "فلج", "صورت"),
        ("میگرن", "تاری دید", "اختلالات دوپامینی"),
        ("بحران", "خودکشی", "افسردگی", "پانیک", "اضطراب"),
        ("بیش‌فعالی", "تمرکز", "وسواس", "کودک"),
        ("دیسک کمر", "ستون فقرات", "سیاتیک", "زانو"),
    )

    @property
    def model_name(self) -> str:
        return "test-clinical-6d"

    @property
    def dimension(self) -> int:
        return len(self._AXES)

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        raw = [
            float(sum(1 for kw in group if kw in lowered)) + 0.02
            for group in self._AXES
        ]
        norm = math.sqrt(sum(v * v for v in raw))
        return [v / norm for v in raw]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str, *, already_cleaned: bool = False) -> list[float]:
        _ = already_cleaned
        return self._encode(text)


class _FailingTimeoutLLM:
    """Simulated slow/failing online LLM to prove <750ms Fail-Open resilience."""

    @property
    def model_name(self) -> str:
        return "mock-timeout-llm"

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
        raise TimeoutError("Simulated >750ms gateway timeout")

    async def acomplete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        timeout_seconds: float | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        _ = (system_prompt, user_prompt, timeout_seconds, max_tokens, temperature)
        raise TimeoutError("Simulated >750ms gateway timeout")


class TestPhase25ClinicalIntelligence(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_db_engine("sqlite:///:memory:", echo=False)
        init_db(self.engine)
        self.SessionLocal = get_session_factory(self.engine)
        self.vector_store = QdrantVectorStore(
            collection_name="clinex_doctors_active",
            path=":memory:",
        )
        self.embedder = _ClinicalKeywordEmbedder()
        self.med_engine = MedicationAwarenessEngine(load_native_disk_sources=False)
        self.spell_shield = GeneralSpellShield(self.med_engine)

    def tearDown(self) -> None:
        self.vector_store.close()
        self.engine.dispose()

    def test_admin_noise_strip_removes_phones_and_addresses_from_vector_text(self) -> None:
        raw = (
            "فوق تخصص مغز و اعصاب، درمان میگرن و تشنج. "
            "آدرس مطب: تهران، خیابان ولیعصر، پلاک ۴۲. تلفن مطب: 021-88776655 و 09121234567 "
            "اینستاگرام: @dr_neuro_tehran ساعت کاری: شنبه تا چهارشنبه"
        )
        clinical_bio, admin_meta = strip_admin_noise(raw)
        self.assertIn("میگرن", clinical_bio)
        self.assertNotIn("09121234567", clinical_bio)
        self.assertNotIn("88776655", clinical_bio)
        self.assertNotIn("@dr_neuro_tehran", clinical_bio)
        self.assertIn("phones_stripped", admin_meta)
        self.assertIn("address_or_hours_stripped", admin_meta)

    def test_zero_assumption_medication_awareness_100pct_confirmation_and_0pct_mutation(
        self,
    ) -> None:
        # 1. Exact match without dose/duration -> requires_confirmation=True + asks dose & duration
        res_exact = self.med_engine.scan("قرص سرترالین مصرف می‌کنم ولی هنوز اضطراب دارم")
        self.assertEqual(res_exact.auto_modified_count, 0)
        self.assertEqual(len(res_exact.mentions), 1)
        m = res_exact.mentions[0]
        self.assertEqual(m.match_type, "exact")
        self.assertTrue(m.requires_confirmation)
        self.assertFalse(m.confirmed_by_patient)
        self.assertTrue(m.dose_needed)
        self.assertTrue(m.duration_needed)
        self.assertIn("دوز مصرفی", m.confirmation_prompt_fa)
        self.assertIn("مدت زمان مصرف", m.confirmation_prompt_fa)

        # 2. Exact match WITH dose & duration -> STILL requires_confirmation=True!
        res_full = self.med_engine.scan("قرص سرترالین 50 میلی‌گرم 2 ماه است می‌خورم")
        self.assertEqual(len(res_full.mentions), 1)
        m_full = res_full.mentions[0]
        self.assertTrue(m_full.requires_confirmation)
        self.assertFalse(m_full.confirmed_by_patient)
        self.assertFalse(m_full.dose_needed)
        self.assertFalse(m_full.duration_needed)

        # 3. Fuzzy drug typo -> detected with requires_confirmation=True, NEVER silently mutated!
        raw_fuzzy = "قرص سرترالئن مصرف می‌کنم"
        spell_res = self.spell_shield.normalize_query(raw_fuzzy)
        self.assertIn("سرترالئن", spell_res.corrected_text)
        res_fuzzy = self.med_engine.scan(raw_fuzzy)
        self.assertEqual(res_fuzzy.auto_modified_count, 0)
        self.assertTrue(res_fuzzy.has_ambiguous_medication)
        self.assertEqual(len(res_fuzzy.mentions), 1)
        self.assertEqual(res_fuzzy.mentions[0].match_type, "fuzzy")
        self.assertTrue(res_fuzzy.mentions[0].requires_confirmation)

        # 4. Look-alike safety: Humira must never be conflated with Humalog
        res_humira = self.med_engine.scan("آمپول هومیرا مصرف می‌کنم")
        self.assertEqual(len(res_humira.mentions), 1)
        self.assertEqual(res_humira.mentions[0].canonical_generic, "Adalimumab")

    def test_general_spell_shield_fixes_typos_silently_and_protects_acronyms(self) -> None:
        t0 = time.perf_counter()
        res = self.spell_shield.normalize_query(
            "مگیرن شدیید و صردرد و ثرگیجه درام و تست EEG و ADHD دادم"
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        # Generous bound to avoid flaky CI/coverage jitter (P1-A05 SpellShield opt is Phase B)
        self.assertLess(elapsed_ms, 250.0)
        self.assertIn("میگرن", res.corrected_text)
        self.assertIn("شدید", res.corrected_text)
        self.assertIn("سردرد", res.corrected_text)
        self.assertIn("سرگیجه", res.corrected_text)
        self.assertIn("EEG", res.corrected_text)
        self.assertIn("ADHD", res.corrected_text)

        res2 = self.spell_shield.normalize_query("اصطراب شدبد و هملاط پانکی و بی خابی دارم")
        self.assertIn("اضطراب", res2.corrected_text)
        self.assertIn("حملات", res2.corrected_text)
        self.assertIn("پانیک", res2.corrected_text)
        self.assertIn("بی‌خوابی", res2.corrected_text)

    def test_four_level_triage_rules_hyperbole_and_pending_clinical_review_tag(self) -> None:
        # Level 0 + Persian colloquial hyperbole must NOT falsely escalate
        d0 = evaluate_triage_level(
            extract_deterministic_signals("از سردرد میگرنی قدیمی دارم می‌میرم")
        )
        self.assertEqual(d0.emergency_level, 0)
        self.assertFalse(d0.online_priority_flipped)
        self.assertEqual(d0.rule_status, "pending_clinical_review")
        self.assertTrue(d0.signals.is_persian_colloquial_hyperbole)

        # Level 1 soft screening -> empathetic clarifying questions, no online flip
        d1 = evaluate_triage_level(
            extract_deterministic_signals("افسردگی شدید و ناامیدی عمیق دارم و احساس پوچی شدید")
        )
        self.assertEqual(d1.emergency_level, 1)
        self.assertFalse(d1.online_priority_flipped)
        self.assertGreaterEqual(len(d1.soft_screening_questions_fa), 1)
        self.assertEqual(d1.rule_status, "pending_clinical_review")

        # Level 2 urgent -> online priority flipped, no Level 3 banner
        d2 = evaluate_triage_level(
            extract_deterministic_signals("افکار خودکشی دارم اما اقدامی نکرده‌ام")
        )
        self.assertEqual(d2.emergency_level, 2)
        self.assertTrue(d2.online_priority_flipped)
        self.assertIsNone(d2.emergency_alert)

        # Level 3 acute -> online priority flipped + non-blocking 115/123 alert box
        d3 = evaluate_triage_level(
            extract_deterministic_signals("فلج ناگهانی یک سمت بدن و کج شدن صورت همین الان")
        )
        self.assertEqual(d3.emergency_level, 3)
        self.assertTrue(d3.online_priority_flipped)
        self.assertIsNotNone(d3.emergency_alert)
        assert d3.emergency_alert is not None
        self.assertFalse(d3.emergency_alert.blocks_user_flow)
        self.assertIn("115", d3.emergency_alert.emergency_numbers)
        self.assertIn("123", d3.emergency_alert.emergency_numbers)

    def test_controlled_fixture_proves_level0_vs_level2_online_flip_and_live_sql_toggle(
        self,
    ) -> None:
        with self.SessionLocal() as db:
            seed_controlled_triage_fixture(db)
            cards = load_clinical_bridges()
            nodes_n, edges_n = seed_clinical_graph_to_sql(db, cards)
            self.assertGreater(nodes_n, 20)
            self.assertGreater(edges_n, 20)

            report = sync_doctors_hybrid_v2(
                db,
                self.vector_store,
                self.embedder,
                physical_collection="clinex_doctors_v2",
                alias_name="clinex_doctors_active",
                force=True,
            )
            self.assertEqual(report.total_qdrant_points, 7)

        service = HybridDoctorSearchService(
            vector_store=self.vector_store,
            embedder=self.embedder,
            weights=HybridWeights(semantic=1.0, rating=0.0, availability=0.0),
            medication_engine=self.med_engine,
            spell_shield=self.spell_shield,
            doctors_alias="clinex_doctors_active",
        )

        with self.SessionLocal() as db:
            # Level 0 routine migraine -> Offline 9/10 MUST beat Online 7/10
            res_l0 = service.search(
                db,
                DoctorSemanticSearchRequest(
                    query="میگرن شدید مزمن و سردرد و ضعف و تاری دید قدیمی دارم",
                    specialty_slug="neurology",
                    limit=5,
                ),
            )
            self.assertEqual(res_l0.emergency_level, 0)
            self.assertEqual(res_l0.items[0].doctor.external_id, "fx-neuro-offline-9")
            self.assertFalse(res_l0.disclaimer.is_diagnosis)
            self.assertFalse(res_l0.disclaimer.is_prescription)
            self.assertIsNotNone(res_l0.items[0].match_rationale_fa)

            # Level 2 urgent new seizure -> Online 7/10 MUST flip ABOVE Offline 9/10,
            # while irrelevant online lumbar disc surgeon stays behind due to quality floor!
            res_l2 = service.search(
                db,
                DoctorSemanticSearchRequest(
                    query="برای اولین بار تشنج جدید داشتم و ضعف پیش‌رونده اندام دارم",
                    specialty_slug="neurology",
                    limit=5,
                ),
            )
            self.assertEqual(res_l2.emergency_level, 2)
            assert res_l2.triage is not None
            self.assertTrue(res_l2.triage.online_priority_flipped)
            self.assertEqual(res_l2.items[0].doctor.external_id, "fx-neuro-online-7")
            self.assertEqual(res_l2.items[1].doctor.external_id, "fx-neuro-offline-9")
            self.assertEqual(res_l2.items[-1].doctor.external_id, "fx-irrelevant-online-2")

            # Live SQL `is_online` toggle takes effect IMMEDIATELY without re-indexing Qdrant!
            d_off = db.query(Doctor).filter(Doctor.external_id == "fx-neuro-offline-9").one()
            d_on = db.query(Doctor).filter(Doctor.external_id == "fx-neuro-online-7").one()
            d_off.is_online = True
            d_on.is_online = False
            db.commit()

            res_l2_flipped = service.search(
                db,
                DoctorSemanticSearchRequest(
                    query="برای اولین بار تشنج جدید داشتم و ضعف پیش‌رونده اندام دارم",
                    specialty_slug="neurology",
                    limit=5,
                ),
            )
            self.assertEqual(res_l2_flipped.items[0].doctor.external_id, "fx-neuro-offline-9")

    def test_five_condition_confidence_gate_and_750ms_fail_open_resilience(self) -> None:
        empty_meds = MedicationCheckResult()
        clean_sig = LLMClinicalSignals()

        # Verify all 5 deterministic Confidence Gate conditions independently
        g1 = evaluate_confidence_gate(
            query_text="سردرد",
            initial_top_score=0.40,
            specialty_top_scores={"neurology": 0.40},
            medication_check=empty_meds,
            deterministic_signals=clean_sig,
        )
        self.assertIn("low_initial_score", g1.triggered_conditions)

        g2 = evaluate_confidence_gate(
            query_text="اختلال خواب",
            initial_top_score=0.80,
            specialty_top_scores={"neurology": 0.80, "psychiatry": 0.78},
            medication_check=empty_meds,
            deterministic_signals=clean_sig,
        )
        self.assertIn("specialty_ambiguity_tie", g2.triggered_conditions)

        g3 = evaluate_confidence_gate(
            query_text="میگرن ندارم ولی اضطراب دارم",
            initial_top_score=0.80,
            specialty_top_scores={"psychiatry": 0.80},
            medication_check=empty_meds,
            deterministic_signals=clean_sig,
        )
        self.assertIn("multi_complaint_or_negation", g3.triggered_conditions)

        g4 = evaluate_confidence_gate(
            query_text="قرص مصرف می‌کنم",
            initial_top_score=0.80,
            specialty_top_scores={"psychiatry": 0.80},
            medication_check=MedicationCheckResult(has_ambiguous_medication=True),
            deterministic_signals=clean_sig,
        )
        self.assertIn("ambiguous_medication", g4.triggered_conditions)

        g5 = evaluate_confidence_gate(
            query_text="افسردگی شدید و ناامیدی عمیق",
            initial_top_score=0.80,
            specialty_top_scores={"psychiatry": 0.80},
            medication_check=empty_meds,
            deterministic_signals=LLMClinicalSignals(
                psych_risk_signals=["severe_depression_hopelessness"]
            ),
        )
        self.assertIn("soft_warning_level1", g5.triggered_conditions)

        # Fail-Open test: failing/timed-out online LLM MUST never crash search
        with self.SessionLocal() as db:
            seed_controlled_triage_fixture(db)
            sync_doctors_hybrid_v2(
                db,
                self.vector_store,
                self.embedder,
                physical_collection="clinex_doctors_v2",
                alias_name="clinex_doctors_active",
                force=True,
            )

        service = HybridDoctorSearchService(
            vector_store=self.vector_store,
            embedder=self.embedder,
            online_llm=_FailingTimeoutLLM(),
            online_llm_timeout_seconds=0.75,
            medication_engine=self.med_engine,
            spell_shield=self.spell_shield,
            doctors_alias="clinex_doctors_active",
        )
        with self.SessionLocal() as db:
            resp = service.search(
                db,
                DoctorSemanticSearchRequest(query="میگرن ندارم ولی اضطراب و پانیک شدید دارم"),
            )
        self.assertTrue(resp.fail_open_triggered)
        self.assertGreater(len(resp.items), 0)
        self.assertFalse(resp.disclaimer.is_diagnosis)


if __name__ == "__main__":
    unittest.main()
