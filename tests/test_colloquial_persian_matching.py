"""Offline unit tests for colloquial Persian NLP, Iranian drug aliases & local bridge matching."""

from __future__ import annotations

import json
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from clinex_ai.knowledge.bridges import (
    DEFAULT_CLINICAL_BRIDGES,
    BridgeMatchResult,
    LocalClinicalBridgeMatcher,
    load_clinical_bridges,
)
from clinex_ai.nlp.medication_engine import (
    _CORE_NEURO_PSYCH_SEED,
    LOOK_ALIKE_EXCLUSIONS,
    MedicationAwarenessEngine,
    infer_medication_specialty_clues,
)
from clinex_ai.nlp.phonetic import normalize_colloquial_persian
from clinex_ai.nlp.spell_shield import GeneralSpellShield
from clinex_ai.schemas.clinical import (
    ClinicalBridgeCard,
    MedicationCheckResult,
    MedicationMention,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BRIDGES_JSON_PATH = _REPO_ROOT / "data" / "clinical_bridges.json"


class TestColloquialPersianNormalization(unittest.TestCase):
    def setUp(self) -> None:
        self.med_engine = MedicationAwarenessEngine(load_native_disk_sources=False)
        self.spell_shield = GeneralSpellShield(self.med_engine)

    def test_colloquial_forms_and_split_clinical_phrases(self) -> None:
        cases = [
            ("میوفته زمین و دسته چپم گزگز میکنه", ("می‌افتد", "دست چپم", "می‌کند", "گزگز")),
            ("شبا بی خابی و کم خوابی دارم", ("بی‌خوابی", "کم‌خوابی")),
            ("حالم خوب نمیشه و میشع زود خسته بشه", ("نمی‌شود", "می‌شود", "بشود")),
            ("میخام بیام چون سردرد شدید و وسواس فکری دارع", ("می‌خواهم", "سردرد", "وسواس", "دارد")),
            ("دارو میخورم و میاد سراغم", ("می‌خورم", "می‌آید")),
            ("افسوردگی شدید دارم", ("افسردگی", "شدید")),
        ]
        for raw, expected_tokens in cases:
            res = self.spell_shield.normalize_query(raw)
            for tok in expected_tokens:
                self.assertIn(tok, res.corrected_text, f"{raw!r} -> {res.corrected_text!r}")

    def test_common_non_clinical_words_are_not_corrupted(self) -> None:
        res = self.spell_shield.normalize_query(
            "با همسرم همش بحث داریم و از کارم خسته شدم و سردردم بیشتر شده"
        )
        self.assertIn("داریم", res.corrected_text)
        self.assertIn("کارم", res.corrected_text)
        self.assertIn("سردردم", res.corrected_text)
        self.assertNotIn("از دارم", res.corrected_text)

        # Common word 'work/thing' must never be fuzzy-rewritten to 'blurry'
        res_postpartum = self.spell_shield.normalize_query(
            "بعد از زایمان از هیچ کاری لذت نمیبرم"
        )
        self.assertIn("کاری", res_postpartum.corrected_text)
        self.assertNotIn("تاری", res_postpartum.corrected_text)

        # Possessive short clinical nouns (e.g. 'my heart') must stay intact
        res_poss = self.spell_shield.normalize_query("تو جمع قلبم تند میزنه و آزمایش قلبم سالمه")
        self.assertIn("قلبم", res_poss.corrected_text)
        self.assertNotIn("قلب ", res_poss.corrected_text)

    def test_zero_drug_auto_mutation_and_latin_acronym_protection(self) -> None:
        for entry in _CORE_NEURO_PSYCH_SEED:
            for alias in entry.aliases:
                norm_alias = normalize_colloquial_persian(alias)
                self.assertEqual(
                    norm_alias,
                    alias.strip(),
                    f"Colloquial normalizer mutated drug alias {alias!r} -> {norm_alias!r}",
                )

        mixed = "تست EEG و EMG و ADHD دادم و قرص سرترالئن و رهاکین و پرانول و ویاس میخورم"
        res = self.spell_shield.normalize_query(mixed)
        for protected_tok in ("EEG", "EMG", "ADHD", "سرترالئن", "رهاکین", "پرانول", "ویاس"):
            self.assertIn(protected_tok, res.corrected_text)

    def test_spell_shield_cpu_speed_under_8ms(self) -> None:
        queries = (
            "میوفته زمین و دسته چپم گزگز میکنه",
            "شبا بی خابی و کم خوابی دارم و میشع زود خسته میشم",
            "میخام برم پیش دکتر چون وسواس فکری دارم و همش گاز رو چک میکنم",
            "شقیقم نبض میزنه و با نور سردردم بدتر میشه",
            "مادرم اسم آدم‌ها رو یادش میره و فراموشی داره",
            "بچم یک جا بند نمیشه و سر کلاس تمرکز نداره",
            "کف پام میسوزه و دستام جون نداره",
            "دور سرم میچرخه و تعادل ندارم",
            "مگیرن شدیید و صردرد و ثرگیجه درام و تست EEG دادم",
            "قرص رهاکین و پرانول و ویاس مصرف میکنم",
        )
        # Warm up regex/cache paths once
        for q in queries:
            self.spell_shield.normalize_query(q)

        rounds = 15
        t0 = time.perf_counter()
        for _ in range(rounds):
            for q in queries:
                self.spell_shield.normalize_query(q)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / (rounds * len(queries))
        self.assertLess(avg_ms, 8.0, f"SpellShield avg latency {avg_ms:.3f}ms exceeded 8ms")


class TestIranianMedicationAliasesAndClues(unittest.TestCase):
    def setUp(self) -> None:
        self.med_engine = MedicationAwarenessEngine(load_native_disk_sources=False)

    def test_verified_iranian_neuro_psych_aliases_and_atc_codes(self) -> None:
        expected_pairs = (
            ("قرص رهاکین می‌خورم", "Valproic acid", "N03AG01"),
            ("قرص پرانول مصرف می‌کنم", "Propranolol", "C07AA05"),
            ("قرص ایندرال مصرف می‌کنم", "Propranolol", "C07AA05"),
            ("کپسول ویاس می‌خورم", "Lisdexamfetamine", "N06BA12"),
            ("کپسول ویوانس می‌خورم", "Lisdexamfetamine", "N06BA12"),
            ("قرص کلومیپرامین مصرف می‌کنم", "Clomipramine", "N06AA04"),
            ("قرص پاروکستین می‌خورم", "Paroxetine", "N06AB05"),
            ("قرص ترازودون مصرف می‌کنم", "Trazodone", "N06AX05"),
            ("کپسول دولوکستین می‌خورم", "Duloxetine", "N06AX21"),
            ("قرص مدافینیل مصرف می‌کنم", "Modafinil", "N06BA07"),
            ("قرص بیپریدن می‌خورم", "Biperiden", "N04AA02"),
            ("قرص دونپزیل مصرف می‌کنم", "Donepezil", "N06DA02"),
            ("قرص ممانتین می‌خورم", "Memantine", "N06DX01"),
            ("قرص آریپیپرازول مصرف می‌کنم", "Aripiprazole", "N05AX12"),
            ("قرص میرتازاپین می‌خورم", "Mirtazapine", "N06AX11"),
            ("قرص دیازپام مصرف می‌کنم", "Diazepam", "N05BA01"),
            ("قرص ریزاتریپتان می‌خورم", "Rizatriptan", "N02CC04"),
            ("قرص بتاهیستین مصرف می‌کنم", "Betahistine", "N07CA01"),
            ("قرص باکلوفن می‌خورم", "Baclofen", "M03BX01"),
        )
        for text, expected_generic, expected_atc in expected_pairs:
            res = self.med_engine.scan(text)
            self.assertEqual(res.auto_modified_count, 0)
            self.assertEqual(len(res.mentions), 1, f"Failed for {text!r}: {res.mentions}")
            mention = res.mentions[0]
            self.assertEqual(mention.canonical_generic, expected_generic)
            self.assertEqual(mention.atc_code, expected_atc)
            self.assertTrue(mention.requires_confirmation)
            self.assertFalse(mention.confirmed_by_patient)

    def test_look_alike_exclusions_prevent_cross_drug_conflation(self) -> None:
        required_pairs = (
            frozenset({"هومیرا", "هومالوگ"}),
            frozenset({"کلونازپام", "کلوزاپین"}),
            frozenset({"ترازودون", "ترامادول"}),
            frozenset({"دولوکستین", "فلوکستین"}),
            frozenset({"کلومیپرامین", "کلونازپام"}),
        )
        for pair in required_pairs:
            self.assertIn(pair, LOOK_ALIKE_EXCLUSIONS)

        traz_res = self.med_engine.scan("قرص ترازودون مصرف می‌کنم")
        self.assertEqual(len(traz_res.mentions), 1)
        self.assertEqual(traz_res.mentions[0].canonical_generic, "Trazodone")

        dulo_res = self.med_engine.scan("کپسول دولوکستین می‌خورم")
        self.assertEqual(len(dulo_res.mentions), 1)
        self.assertEqual(dulo_res.mentions[0].canonical_generic, "Duloxetine")

    def test_infer_medication_specialty_clues_classes_and_none_safety(self) -> None:
        # Empty result
        self.assertEqual(infer_medication_specialty_clues(MedicationCheckResult()), {})

        # None ATC and non-neuro-psych ATC must never crash
        none_atc_result = MedicationCheckResult(
            mentions=[
                MedicationMention(
                    raw_text="مجهول",
                    matched_name="مجهول",
                    atc_code=None,
                    match_type="exact",
                    confidence=1.0,
                    confirmation_prompt_fa="تایید؟",
                ),
                MedicationMention(
                    raw_text="هومیرا",
                    matched_name="هومیرا",
                    atc_code="L04AB04",
                    match_type="exact",
                    confidence=1.0,
                    confirmation_prompt_fa="تایید؟",
                ),
            ]
        )
        self.assertEqual(infer_medication_specialty_clues(none_atc_result), {})

        # N06 SSRI -> strong psychiatry
        ssri = infer_medication_specialty_clues(self.med_engine.scan("قرص سرترالین می‌خورم"))
        self.assertGreaterEqual(ssri["psychiatry"], 0.85)

        # N05 antipsychotic/anxiolytic -> strong psychiatry
        n05 = infer_medication_specialty_clues(self.med_engine.scan("قرص ریسپریدون می‌خورم"))
        self.assertGreaterEqual(n05["psychiatry"], 0.85)

        # N03/N04/N02CC -> strong neurology
        n03 = infer_medication_specialty_clues(self.med_engine.scan("قرص کاربامازپین می‌خورم"))
        self.assertGreaterEqual(n03["neurology"], 0.85)
        n04 = infer_medication_specialty_clues(self.med_engine.scan("قرص لوودوپا می‌خورم"))
        self.assertGreaterEqual(n04["neurology"], 0.90)
        triptan = infer_medication_specialty_clues(self.med_engine.scan("قرص سوماتریپتان می‌خورم"))
        self.assertGreaterEqual(triptan["neurology"], 0.90)

        # N06BA ADHD -> psychiatry primary + neurology secondary
        adhd = infer_medication_specialty_clues(self.med_engine.scan("کپسول ویاس می‌خورم"))
        self.assertGreater(adhd["psychiatry"], adhd["neurology"])
        self.assertGreaterEqual(adhd["neurology"], 0.50)

        # N06DA / N06DX dementia -> strong neurology primary + softer psychiatry secondary
        dementia = infer_medication_specialty_clues(self.med_engine.scan("قرص دونپزیل می‌خورم"))
        self.assertGreaterEqual(dementia["neurology"], 0.90)
        self.assertLessEqual(dementia["psychiatry"], 0.45)
        self.assertGreaterEqual(dementia["neurology"] - dementia["psychiatry"], 0.50)

        memantine = infer_medication_specialty_clues(self.med_engine.scan("قرص ممانتین می‌خورم"))
        self.assertGreaterEqual(memantine["neurology"], 0.90)
        self.assertLessEqual(memantine["psychiatry"], 0.45)
        self.assertGreaterEqual(memantine["neurology"] - memantine["psychiatry"], 0.50)

        # C07AA05 propranolol -> mild balanced psychiatry + neurology
        prop = infer_medication_specialty_clues(self.med_engine.scan("قرص پرانول می‌خورم"))
        self.assertEqual(prop["psychiatry"], 0.5)
        self.assertEqual(prop["neurology"], 0.5)

        # Confidence scaling for fuzzy match
        fuzzy_res = MedicationCheckResult(
            mentions=[
                MedicationMention(
                    raw_text="سرترالئن",
                    matched_name="سرترالین",
                    atc_code="N06AB06",
                    match_type="fuzzy",
                    confidence=0.80,
                    confirmation_prompt_fa="تایید؟",
                )
            ]
        )
        fuzzy_clues = infer_medication_specialty_clues(fuzzy_res)
        self.assertLess(fuzzy_clues["psychiatry"], ssri["psychiatry"])
        self.assertTrue(all(0.0 <= v <= 1.0 for v in fuzzy_clues.values()))


class TestLocalClinicalBridgeMatcherAndSync(unittest.TestCase):
    def setUp(self) -> None:
        self.matcher = LocalClinicalBridgeMatcher(bridges_path=_BRIDGES_JSON_PATH)

    def test_colloquial_bridge_matching_accuracy_and_non_clinical_silence(self) -> None:
        expected_top = (
            ("شقیقم نبض میزنه و با نور سردردم بدتر میشه", "icd11_8A80_migraine_headache"),
            ("شبا بی خابی و کم خوابی دارم و خوابم نمیبره", "icd11_7A00_sleep_insomnia"),
            ("وسواس فکری دارم و همش گاز رو چک میکنم", "icd11_6B20_ocd_obsessive"),
            ("مادرم اسم آدم‌ها رو یادش میره و فراموشی داره", "icd11_6D70_memory_dementia"),
            ("بچم یک جا بند نمیشه و سر کلاس تمرکز نداره", "icd11_6A02_child_neurodev"),
            ("کف پام میسوزه و دستام جون نداره", "icd11_8C00_neuropathy_myopathy_als"),
            ("دور سرم میچرخه و تعادل ندارم", "icd11_MB48_vertigo_vestibular"),
            (
                "با همسرم همش بحث داریم و از کارم خسته شدم",
                "icd11_QD85_burnout_couples_psychotherapy",
            ),
            ("ADHD", "icd11_6A05_adhd_dopamine"),
        )
        for query, expected_id in expected_top:
            res = self.matcher.match(query)
            self.assertIsInstance(res, BridgeMatchResult)
            self.assertGreater(len(res.matched_cards), 0, f"No match for {query!r}")
            self.assertEqual(
                res.matched_cards[0].bridge_id,
                expected_id,
                f"{query!r} matched {res.matched_cards[0].bridge_id}, expected {expected_id}",
            )
            self.assertGreater(res.top_score, 0.0)
            self.assertLessEqual(res.top_score, 1.0)
            self.assertGreater(len(res.expansion_terms), 0)
            self.assertTrue(all(0.0 <= v <= 1.0 for v in res.specialty_prior_scores.values()))

        # Non-clinical, greeting, drug-only, and empty queries must NOT falsely trigger bridges
        for silent_q in (
            "",
            "   ",
            "?",
            "سلام وقت بخیر بیمه قبول میکنید",
            "قرص رهاکین و پرانول و ویاس مصرف میکنم",
        ):
            res = self.matcher.match(silent_q)
            self.assertEqual(res.matched_cards, (), f"Unexpected match for {silent_q!r}")
            self.assertEqual(res.top_score, 0.0)
            self.assertIsNone(res.specialty_margin)
            self.assertEqual(res.specialty_prior_scores, {})

    def test_duration_tokens_do_not_trigger_false_adhd_match_on_seizure(self) -> None:
        for query in (
            "بیش از ۵ دقیقه تشنج",
            "تشنج بیشتر از 5 دقیقه",
            "پنج دقیقه است که تشنج کرده و هنوز ادامه داره",
        ):
            res = self.matcher.match(query)
            ids = [card.bridge_id for card in res.matched_cards]
            self.assertEqual(ids, ["icd11_8A60_epilepsy_seizure"], f"Unexpected ids for {query!r}")
            self.assertNotIn("icd11_6A05_adhd_dopamine", ids)

        # Genuine focus complaint with duration still matches ADHD
        adhd_res = self.matcher.match("5 دقیقه بیشتر نمیتونم تمرکز کنم")
        self.assertEqual(adhd_res.matched_cards[0].bridge_id, "icd11_6A05_adhd_dopamine")

    def test_sprint2_radiculopathy_postpartum_and_generic_pain_isolation(self) -> None:
        # Radicular neck/arm/hand paresthesia -> neuropathy, NEVER major_depression_suicide
        radic_res = self.matcher.match(
            "درد گردنم میزنه به کتف و بازوی چپم و بعضی وقتا انگشتام خواب میره"
        )
        radic_ids = [card.bridge_id for card in radic_res.matched_cards]
        self.assertIn("icd11_8C00_neuropathy_myopathy_als", radic_ids)
        self.assertEqual(radic_ids[0], "icd11_8C00_neuropathy_myopathy_als")
        self.assertNotIn("icd11_6A70_major_depression_suicide", radic_ids)

        # Postpartum depression -> major_depression_suicide, NEVER ptsd_trauma
        ppd_res = self.matcher.match(
            "بعد از زایمان حالم گرفته شده، همش گریه میکنم و از هیچ کاری لذت نمیبرم"
        )
        ppd_ids = [card.bridge_id for card in ppd_res.matched_cards]
        self.assertEqual(ppd_ids[0], "icd11_6A70_major_depression_suicide")
        self.assertNotIn("icd11_6B40_ptsd_trauma", ppd_ids)

        # Standalone generic 'pain' must NOT trigger depression or unrelated cards
        for generic_q in ("درد دارم", "حالت شدید", "زیاد درد"):
            gen_res = self.matcher.match(generic_q)
            self.assertEqual(gen_res.matched_cards, (), f"Unexpected match for {generic_q!r}")

        # Compound phrase 'emotional pain' still matches major_depression_suicide
        emot_res = self.matcher.match("درد روحی شدید دارم")
        self.assertEqual(emot_res.matched_cards[0].bridge_id, "icd11_6A70_major_depression_suicide")

    def test_sprint3_psychiatric_and_sleep_colloquial_bridge_calibration(self) -> None:
        cases = (
            (
                "تو جمع قلبم تند میزنه و عرق سرد میکنم و صورتم سرخ میشه",
                "icd11_6B01_panic_anxiety",
            ),
            (
                "تپش قلب و لرزش دارم ولی آزمایش قلبم سالم بوده، نکنه سکته کنم",
                "icd11_6B01_panic_anxiety",
            ),
            (
                "افسردگی و کم‌خوابی امانمو بریده، همش فکروخیال منفی می‌آید سراغم",
                "icd11_6A70_major_depression_suicide",
            ),
            (
                "از استرس کار بی‌خوابی شدید و کلافگی دارم و اعصابم خرده",
                "icd11_7A00_sleep_insomnia",
            ),
        )
        for query, expected_id in cases:
            res = self.matcher.match(query)
            self.assertGreater(len(res.matched_cards), 0, f"No bridge match for {query!r}")
            self.assertEqual(res.matched_cards[0].bridge_id, expected_id)
            self.assertGreaterEqual(res.top_score, 0.35, f"Low score for {query!r}: {res}")

    def test_dynamic_specialty_slug_aggregation(self) -> None:
        custom_card = ClinicalBridgeCard(
            bridge_id="custom_sleep_apnea_demo",
            icd11_code="7A41",
            concept_en="Obstructive Sleep Apnea",
            concept_fa="آپنه انسدادی خواب",
            lay_expressions_fa=["خر و پف شبانه و قطع تنفس در خواب"],
            neurobiology_mechanisms=["upper airway collapse"],
            specialty_routing_weights={"sleep-medicine": 0.92, "pulmonology": 0.60},
            source_provenance="unit_test_fixture",
            license_tag="unit_test_only",
            review_status="pending_clinical_review",
        )
        custom_matcher = LocalClinicalBridgeMatcher(cards=[custom_card])
        res = custom_matcher.match("خر و پف شبانه و قطع تنفس")
        self.assertEqual(len(res.matched_cards), 1)
        self.assertEqual(res.specialty_prior_scores["sleep-medicine"], 0.92)
        self.assertEqual(res.specialty_prior_scores["pulmonology"], 0.60)
        self.assertAlmostEqual(res.specialty_margin or 0.0, 0.32, places=4)

    def test_bridge_matcher_thread_safety_and_speed_under_5ms(self) -> None:
        queries = (
            "شقیقم نبض میزنه و با نور سردردم بدتر میشه",
            "شبا بی خابی و کم خوابی دارم",
            "وسواس فکری و چک کردن گاز",
            "مادرم اسم آدم‌ها رو یادش میره و فراموشی داره",
            "کف پام میسوزه و گزگز میکنه",
            "دور سرم میچرخه و تعادل ندارم",
            "با همسرم همش بحث داریم",
            "عدم تمرکز شدید و حواس‌پرتی",
        )
        for q in queries:
            self.matcher.match(q)

        rounds = 25
        t0 = time.perf_counter()
        for _ in range(rounds):
            for q in queries:
                self.matcher.match(q)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / (rounds * len(queries))
        self.assertLess(avg_ms, 5.0, f"BridgeMatcher avg latency {avg_ms:.3f}ms exceeded 5ms")

        def _worker(q: str) -> str:
            return self.matcher.match(q).matched_cards[0].bridge_id

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_worker, queries * 4))
        self.assertEqual(len(results), len(queries) * 4)

    def test_clinical_bridges_json_sync_and_provenance_preserved(self) -> None:
        self.assertEqual(len(DEFAULT_CLINICAL_BRIDGES), 18)
        json_raw = json.loads(_BRIDGES_JSON_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(json_raw), 18)

        default_cards = [ClinicalBridgeCard.model_validate(c) for c in DEFAULT_CLINICAL_BRIDGES]
        loaded_cards = load_clinical_bridges(path=_BRIDGES_JSON_PATH)
        self.assertEqual(
            [c.model_dump() for c in default_cards],
            [c.model_dump() for c in loaded_cards],
        )

        for card in loaded_cards:
            self.assertTrue(card.source_provenance.strip())
            self.assertTrue(card.license_tag.strip())
            self.assertEqual(card.review_status, "pending_clinical_review")
            self.assertGreaterEqual(len(card.lay_expressions_fa), 5)


if __name__ == "__main__":
    unittest.main()
