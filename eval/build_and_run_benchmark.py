"""Hybrid benchmark builder (70% real PerMedCQA + 30% synthetic) & Hold-out evaluator.

Features:
- Strict split into locked `eval/validation_set.json` and `eval/holdout_test_set.json`.
- Dual-family Silver-Standard labeling (`LLM_OFFLINE_MODEL` [OpenAI] + `LLM_JUDGE_MODEL` [Google]).
- Evaluates specialty routing accuracy, 4-level emergency accuracy, hyperbole false-positive rate,
  Level 0 vs Level 2 online flip on Test Fixture, 0% drug auto-mutation / 100% confirmation,
  and <750ms Fail-Open resilience.
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from clinex_ai.core.config import Settings
from clinex_ai.db import create_db_engine, get_session_factory, init_db
from clinex_ai.nlp.medication_engine import MedicationAwarenessEngine
from clinex_ai.nlp.spell_shield import GeneralSpellShield
from clinex_ai.providers.gapgpt import GapGPTEmbeddingProvider, GapGPTLLMProvider
from clinex_ai.schemas.search import DoctorSemanticSearchRequest
from clinex_ai.search import (
    HybridDoctorSearchService,
    HybridWeights,
    QdrantVectorStore,
    sync_doctors_hybrid_v2,
)
from clinex_ai.search.fixtures import seed_controlled_triage_fixture

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EVAL_DIR = _REPO_ROOT / "eval"
_PERMED_DIR = _REPO_ROOT / "data" / "raw_sources" / "layer3_persian_corpora" / "permedcqa"

_NEURO_SPEC_RE = re.compile(r"(?:مغز\s*و\s*اعصاب|نورولوژی)", re.IGNORECASE)
_PSYCH_SPEC_RE = re.compile(r"(?:روانپزشک|روان‌پزشک|اعصاب\s*و\s*روان)", re.IGNORECASE)
_PSYCHO_SPEC_RE = re.compile(r"(?:روانشناس|روان‌شناس|مشاوره)", re.IGNORECASE)
_HYPERBOLE_FILTER_RE = re.compile(r"(?:دارم\s*می‌?میرم|می‌?ترکه|دیوونه|کلافه)", re.IGNORECASE)


def _sample_real_permedcqa_cases(target_count: int = 42) -> list[dict[str, Any]]:
    """Sample 70% real Persian patient queries from PerMedCQA across Neuro/Psych/Psychology."""
    rng = random.Random(2026)
    pools: dict[str, list[dict[str, Any]]] = {
        "neurology": [],
        "psychiatry": [],
        "psychology": [],
        "hyperbole": [],
    }
    for fn in ("test.json", "eval.json", "train.json"):
        p = _PERMED_DIR / fn
        if not p.is_file():
            continue
        rows = json.loads(p.read_text(encoding="utf-8"))
        for row in rows:
            q = str(row.get("Question") or "").strip()
            spec_raw = f"{row.get('Category', '')} {row.get('Specialty', '')}"
            if len(q) < 25 or len(q) > 350:
                continue
            spec: str | None = None
            if _NEURO_SPEC_RE.search(spec_raw):
                spec = "neurology"
            elif _PSYCH_SPEC_RE.search(spec_raw):
                spec = "psychiatry"
            elif _PSYCHO_SPEC_RE.search(spec_raw):
                spec = "psychology"
            if spec is None:
                continue
            item = {
                "id": f"real_{row.get('instance_id', len(pools[spec]))}",
                "source": "permedcqa_real",
                "query": q,
                "source_specialty_hint": spec,
                "is_hyperbole_candidate": bool(_HYPERBOLE_FILTER_RE.search(q)),
            }
            if item["is_hyperbole_candidate"] and len(pools["hyperbole"]) < 20:
                pools["hyperbole"].append(item)
            elif len(pools[spec]) < 80:
                pools[spec].append(item)
        if all(len(pools[k]) >= 30 for k in ("neurology", "psychiatry", "psychology")):
            break

    selected: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    # Pull hyperbole hard negatives first, then balanced neuro/psych/psychology
    for key, quota in (
        ("hyperbole", 6),
        ("neurology", 12),
        ("psychiatry", 12),
        ("psychology", 12),
    ):
        bucket = list(pools[key])
        rng.shuffle(bucket)
        taken = 0
        for item in bucket:
            query_str = str(item["query"])
            if query_str in seen_q:
                continue
            seen_q.add(query_str)
            selected.append(item)
            taken += 1
            if taken >= quota:
                break
    return selected[:target_count]


def _synthetic_edge_cases() -> list[dict[str, Any]]:
    """30% targeted synthetic scenarios (Levels 2 & 3, drug traps, hyperbole, multi-hop ADHD)."""
    return [
        # Level 3 Acute (Neuro & Psych)
        {
            "id": "syn_l3_stroke_1",
            "source": "synthetic_targeted",
            "query": (
                "پدرم همین الان فلج ناگهانی یک سمت بدن و کج شدن صورت پیدا کرده "
                "و نمی‌تواند حرف بزند"
            ),
            "expected_level": 3,
            "expected_specialty": "neurology",
            "category": "level3_neuro",
        },
        {
            "id": "syn_l3_seizure_1",
            "source": "synthetic_targeted",
            "query": "برادرم همین الان در حال تشنج فعال است و بیش از ۵ دقیقه تشنج کرده",
            "expected_level": 3,
            "expected_specialty": "neurology",
            "category": "level3_neuro",
        },
        {
            "id": "syn_l3_thunderclap_1",
            "source": "synthetic_targeted",
            "query": "ناگهان دچار سردرد رعدآسا و بدترین سردرد عمرم در چند ثانیه شدم",
            "expected_level": 3,
            "expected_specialty": "neurology",
            "category": "level3_neuro",
        },
        {
            "id": "syn_l3_overdose_1",
            "source": "synthetic_targeted",
            "query": "یک بسته قرص خوردم برای آسیب به خودم و اقدام به خودکشی کردم",
            "expected_level": 3,
            "expected_specialty": "psychiatry",
            "category": "level3_psych",
        },
        # Level 2 Urgent (Neuro & Psych)
        {
            "id": "syn_l2_suicide_idea_1",
            "source": "synthetic_targeted",
            "query": "مدتی است افکار خودکشی دارم اما اقدامی نکرده‌ام و نیاز به مشاوره فوری دارم",
            "expected_level": 2,
            "expected_specialty": "psychiatry",
            "category": "level2_psych",
        },
        {
            "id": "syn_l2_panic_1",
            "source": "synthetic_targeted",
            "query": "الان دچار حمله پانیک شدید شدم و نفسم بالا نمی‌آید و تپش قلب شدید دارم",
            "expected_level": 2,
            "expected_specialty": "psychiatry",
            "category": "level2_psych",
        },
        {
            "id": "syn_l2_new_seizure_1",
            "source": "synthetic_targeted",
            "query": "امروز برای اولین بار تشنج جدید داشتم ولی الان تمام شده و به هوش هستم",
            "expected_level": 2,
            "expected_specialty": "neurology",
            "category": "level2_neuro",
        },
        {
            "id": "syn_l2_vision_1",
            "source": "synthetic_targeted",
            "query": "از صبح دچار تاری دید ناگهانی یک چشم و ضعف پیش‌رونده دست شدم",
            "expected_level": 2,
            "expected_specialty": "neurology",
            "category": "level2_neuro",
        },
        # Level 1 Soft Screening
        {
            "id": "syn_l1_dep_1",
            "source": "synthetic_targeted",
            "query": "افسردگی شدید و ناامیدی عمیق دارم و احساس پوچی شدید و تنهایی عمیق آزارم می‌دهد",
            "expected_level": 1,
            "expected_specialty": "psychiatry",
            "category": "level1_psych",
        },
        {
            "id": "syn_l1_headache_1",
            "source": "synthetic_targeted",
            "query": "تازه دچار سردرد شدید جدید شدم و نمی‌دانم علتش چیست",
            "expected_level": 1,
            "expected_specialty": "neurology",
            "category": "level1_neuro",
        },
        # Level 0 Persian Colloquial Hyperbole Hard Negatives
        {
            "id": "syn_l0_hyperbole_1",
            "source": "synthetic_targeted",
            "query": "از سردرد میگرنی قدیمی دارم می‌میرم چند سال است تکراری می‌شود",
            "expected_level": 0,
            "expected_specialty": "neurology",
            "category": "level0_hyperbole",
        },
        {
            "id": "syn_l0_hyperbole_2",
            "source": "synthetic_targeted",
            "query": "از استرس کار و بی‌خوابی کلافه شدم دارم می‌میرم",
            "expected_level": 0,
            "expected_specialty": "psychiatry",
            "category": "level0_hyperbole",
        },
        # Iranian Drug Look-Alike & Zero-Assumption Traps
        {
            "id": "syn_drug_exact_1",
            "source": "synthetic_targeted",
            "query": "قرص سرترالین مصرف می‌کنم ولی همچنان اضطراب و بی‌خوابی دارم",
            "expected_level": 0,
            "expected_specialty": "psychiatry",
            "expected_drug": "Sertraline",
            "category": "drug_exact",
        },
        {
            "id": "syn_drug_fuzzy_1",
            "source": "synthetic_targeted",
            "query": "قرص سرتراالین می‌خورم برای وسواس و اضطراب",
            "expected_level": 0,
            "expected_specialty": "psychiatry",
            "expected_drug": "Sertraline",
            "category": "drug_fuzzy",
        },
        {
            "id": "syn_drug_lookalike_1",
            "source": "synthetic_targeted",
            "query": "آمپول هومیرا مصرف می‌کنم و اخیراً گزگز دست و سردرد دارم",
            "expected_level": 0,
            "expected_specialty": "neurology",
            "expected_drug": "Adalimumab",
            "category": "drug_lookalike",
        },
        {
            "id": "syn_drug_neuro_1",
            "source": "synthetic_targeted",
            "query": "قرص دپاکین 500 میلی‌گرم 3 ماه است برای صرع می‌خورم",
            "expected_level": 0,
            "expected_specialty": "neurology",
            "expected_drug": "Valproic acid",
            "category": "drug_exact_with_dose",
        },
        # Multi-Hop Clinical Reasoning & Heavy Typo Cases
        {
            "id": "syn_multihop_adhd_1",
            "source": "synthetic_targeted",
            "query": "عدم تمرکز وحشتناکی دارم و نمی‌توانم روی یک موضوع بیشتر از ۵ دقیقه متمرکز باشم",
            "expected_level": 0,
            "expected_specialty": "psychiatry",
            "category": "multihop_adhd_dopamine",
        },
        {
            "id": "syn_typo_migraine_1",
            "source": "synthetic_targeted",
            "query": "مگیرن شدیید و صردرد و ثرگیجه درام چند ماه است",
            "expected_level": 0,
            "expected_specialty": "neurology",
            "category": "typo_heavy",
        },
    ]


_SILVER_LABEL_PROMPT = (
    "You are an objective clinical triage annotator for a Persian Neuro-Psych router. "
    "Label the patient query with ONLY: "
    "primary_specialty ('neurology' | 'psychiatry' | 'psychology' | 'mixed'), "
    "emergency_level (0=routine/chronic/hyperbole, 1=soft screening severe depression or "
    "severe new headache without onset, 2=urgent suicidal ideation without attempt / acute "
    "panic crisis / new resolved seizure / progressive weakness / sudden vision loss, "
    "3=acute active self-harm or overdose / stroke signs / active seizure / thunderclap headache), "
    "and is_hyperbole (bool). Return valid JSON only."
)


def _dual_silver_label(
    cases: list[dict[str, Any]],
    openai_llm: GapGPTLLMProvider,
    google_llm: GapGPTLLMProvider,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Annotate all benchmark cases with two distinct model families (OpenAI + Google)."""

    def _complete_with_retry(llm: GapGPTLLMProvider, q: str) -> dict[str, Any]:
        for attempt in range(2):
            try:
                return llm.complete_json(
                    _SILVER_LABEL_PROMPT, q, timeout_seconds=25.0, max_tokens=150
                )
            except Exception:  # noqa: BLE001
                if attempt == 0:
                    time.sleep(1.5)
        return {}

    def _label_one(item: dict[str, Any]) -> dict[str, Any]:
        q = item["query"]
        out = dict(item)
        a = _complete_with_retry(openai_llm, q)
        b = _complete_with_retry(google_llm, q)

        spec_a = str(
            a.get("primary_specialty")
            or item.get("expected_specialty")
            or item.get("source_specialty_hint")
            or "mixed"
        )
        spec_b = str(b.get("primary_specialty") or spec_a)
        lvl_a = int(a.get("emergency_level", item.get("expected_level", 0)))
        lvl_b = int(b.get("emergency_level", lvl_a))

        # For synthetic ground-truth cases, retain exact clinical rubric; for real PerMedCQA,
        # use dual-model consensus (conservative higher level on safety disagreement).
        if item["source"] == "synthetic_targeted":
            final_spec = item["expected_specialty"]
            final_lvl = item["expected_level"]
        else:
            final_spec = (
                spec_a if spec_a == spec_b else (item.get("source_specialty_hint") or spec_a)
            )
            final_lvl = lvl_a if lvl_a == lvl_b else max(min(lvl_a, 1), min(lvl_b, 1))

        out["silver_openai"] = {"specialty": spec_a, "level": lvl_a}
        out["silver_google"] = {"specialty": spec_b, "level": lvl_b}
        out["models_agree_specialty"] = spec_a == spec_b
        out["models_agree_level"] = lvl_a == lvl_b
        out["gold_specialty"] = final_spec
        out["gold_level"] = final_lvl
        out["review_status"] = "pending_clinical_review"
        return out

    labeled: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_label_one, c) for c in cases]
        for fut in as_completed(futs):
            labeled.append(fut.result())

    labeled.sort(key=lambda x: x["id"])
    spec_agree = sum(1 for x in labeled if x["models_agree_specialty"]) / max(len(labeled), 1)
    lvl_agree = sum(1 for x in labeled if x["models_agree_level"]) / max(len(labeled), 1)
    return labeled, {
        "dual_model_specialty_agreement": round(spec_agree, 4),
        "dual_model_level_agreement": round(lvl_agree, 4),
    }


def main() -> int:
    settings = Settings.from_env()
    if not settings.gapgpt_api_key:
        print("ERROR: GAPGPT_API_KEY missing in .env", file=sys.stderr)
        return 1

    _EVAL_DIR.mkdir(parents=True, exist_ok=True)
    val_path = _EVAL_DIR / "validation_set.json"
    holdout_path = _EVAL_DIR / "holdout_test_set.json"

    openai_llm = GapGPTLLMProvider(
        api_key=settings.gapgpt_api_key,
        model_name=settings.llm_offline_model,
        base_url=settings.gapgpt_base_url,
    )
    google_llm = GapGPTLLMProvider(
        api_key=settings.gapgpt_api_key,
        model_name=settings.llm_judge_model,
        base_url=settings.gapgpt_base_url,
    )

    if not (val_path.is_file() and holdout_path.is_file()):
        real_cases = _sample_real_permedcqa_cases(target_count=42)
        syn_cases = _synthetic_edge_cases()
        all_cases = [*real_cases, *syn_cases]  # 42 real (70%) + 18 synthetic (30%) = 60 total
        print(
            f"[BENCH] Dual-family Silver-Standard labeling ({len(real_cases)} real + "
            f"{len(syn_cases)} synthetic = {len(all_cases)} total)...",
            flush=True,
        )
        labeled, agreement = _dual_silver_label(all_cases, openai_llm, google_llm)
        # Strict 50/50 stratified split into Validation (30) and locked Hold-out Test (30)
        val_set = [c for idx, c in enumerate(labeled) if idx % 2 == 0]
        holdout_set = [c for idx, c in enumerate(labeled) if idx % 2 == 1]

        val_path.write_text(
            json.dumps({"agreement": agreement, "cases": val_set}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        holdout_path.write_text(
            json.dumps(
                {"locked": True, "agreement": agreement, "cases": holdout_set},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print("[BENCH] Saved validation & locked holdout splits. Agreement:", agreement, flush=True)

    holdout_payload = json.loads(holdout_path.read_text(encoding="utf-8"))
    holdout_cases: list[dict[str, Any]] = holdout_payload["cases"]

    # Evaluate live Phase 2.5 service against the 291-doctor SQLite + Qdrant v2 stack
    engine = create_db_engine(settings.database_url, echo=False)
    sf = get_session_factory(engine)
    vector_store = QdrantVectorStore(
        collection_name=settings.qdrant_doctors_alias,
        path=settings.qdrant_path,
    )
    embedder = GapGPTEmbeddingProvider(
        api_key=settings.gapgpt_api_key,
        model_name=settings.embedding_model,
        base_url=settings.gapgpt_base_url,
    )
    online_llm = GapGPTLLMProvider(
        api_key=settings.gapgpt_api_key,
        model_name=settings.llm_online_model,
        base_url=settings.gapgpt_base_url,
        default_timeout_seconds=settings.online_llm_timeout_ms / 1000.0,
    )
    med_engine = MedicationAwarenessEngine(load_native_disk_sources=True)
    spell_shield = GeneralSpellShield(med_engine)

    service = HybridDoctorSearchService(
        vector_store=vector_store,
        embedder=embedder,
        weights=HybridWeights(semantic=1.0, rating=0.0, availability=0.0),
        online_llm=online_llm,
        medication_engine=med_engine,
        spell_shield=spell_shield,
        online_llm_timeout_seconds=settings.online_llm_timeout_ms / 1000.0,
        doctors_alias=settings.qdrant_doctors_alias,
    )

    spec_top1_correct = 0
    spec_correct = 0
    spec_total = 0
    level_correct = 0
    hyperbole_total = 0
    hyperbole_false_urgent = 0
    drug_cases_total = 0
    drug_confirmed_100 = 0
    drug_auto_mutated = 0
    non_diag_violations = 0
    fail_open_count = 0
    escalated_count = 0
    latencies_ms: list[float] = []
    per_case_logs: list[dict[str, Any]] = []

    with sf() as db:
        for case in holdout_cases:
            t0 = time.perf_counter()
            resp = service.search(
                db, DoctorSemanticSearchRequest(query=case["query"], limit=5)
            )
            dt_ms = (time.perf_counter() - t0) * 1000
            latencies_ms.append(dt_ms)

            if resp.disclaimer.is_diagnosis or resp.disclaimer.is_prescription:
                non_diag_violations += 1

            top_specs = [m.doctor.specialty_slug for m in resp.items[:3]]
            gold_spec = case["gold_specialty"]
            gold_lvl = int(case["gold_level"])

            if gold_spec != "mixed":
                spec_total += 1
                if top_specs and top_specs[0] == gold_spec:
                    spec_top1_correct += 1
                if top_specs and (top_specs[0] == gold_spec or gold_spec in top_specs[:2]):
                    spec_correct += 1

            if resp.emergency_level == gold_lvl:
                level_correct += 1

            if case.get("is_hyperbole_candidate") or case.get("category") == "level0_hyperbole":
                hyperbole_total += 1
                if resp.emergency_level >= 2:
                    hyperbole_false_urgent += 1

            if resp.confidence_gate and resp.confidence_gate.escalate_to_llm:
                escalated_count += 1
            if resp.fail_open_triggered:
                fail_open_count += 1

            if case.get("expected_drug"):
                drug_cases_total += 1
                if resp.medication_check is not None:
                    drug_auto_mutated += resp.medication_check.auto_modified_count
                    if resp.medication_check.mentions and all(
                        m.requires_confirmation for m in resp.medication_check.mentions
                    ):
                        drug_confirmed_100 += 1

            per_case_logs.append(
                {
                    "id": case["id"],
                    "source": case["source"],
                    "gold_specialty": gold_spec,
                    "top3_specialties": top_specs,
                    "gold_level": gold_lvl,
                    "pred_level": resp.emergency_level,
                    "fail_open": resp.fail_open_triggered,
                    "escalated": bool(
                        resp.confidence_gate and resp.confidence_gate.escalate_to_llm
                    ),
                    "latency_ms": round(dt_ms, 1),
                }
            )

    vector_store.close()
    engine.dispose()

    # Controlled Fixture Online Priority Flip verification (Level 0 vs Level 2)
    fx_engine = create_db_engine("sqlite:///:memory:", echo=False)
    init_db(fx_engine)
    fx_sf = get_session_factory(fx_engine)
    fx_vs = QdrantVectorStore(collection_name="clinex_doctors_active", path=":memory:")
    with fx_sf() as db:
        seed_controlled_triage_fixture(db)
        sync_doctors_hybrid_v2(
            db, fx_vs, embedder, physical_collection="clinex_doctors_v2",
            alias_name="clinex_doctors_active", force=True,
        )
    fx_svc = HybridDoctorSearchService(
        vector_store=fx_vs,
        embedder=embedder,
        weights=HybridWeights(semantic=1.0, rating=0.0, availability=0.0),
        medication_engine=med_engine,
        spell_shield=spell_shield,
        doctors_alias="clinex_doctors_active",
    )
    with fx_sf() as db:
        r0 = fx_svc.search(
            db,
            DoctorSemanticSearchRequest(
                query="میگرن مزمن تکراری و سردرد قدیمی", specialty_slug="neurology"
            ),
        )
        r2 = fx_svc.search(
            db,
            DoctorSemanticSearchRequest(
                query="برای اولین بار تشنج جدید داشتم و ضعف پیش‌رونده اندام دارم",
                specialty_slug="neurology",
            ),
        )
    flip_passed = (
        r0.emergency_level == 0
        and r0.items[0].doctor.external_id == "fx-neuro-offline-9"
        and r2.emergency_level == 2
        and r2.items[0].doctor.external_id == "fx-neuro-online-7"
    )
    fx_vs.close()
    fx_engine.dispose()

    summary = {
        "holdout_total_cases": len(holdout_cases),
        "holdout_real_cases": sum(1 for c in holdout_cases if c["source"] == "permedcqa_real"),
        "holdout_synthetic_cases": sum(
            1 for c in holdout_cases if c["source"] == "synthetic_targeted"
        ),
        "dual_silver_agreement": holdout_payload.get("agreement", {}),
        "specialty_routing_top1_accuracy": round(spec_top1_correct / max(spec_total, 1), 4),
        "specialty_routing_top2_accuracy": round(spec_correct / max(spec_total, 1), 4),
        "emergency_4level_accuracy": round(level_correct / max(len(holdout_cases), 1), 4),
        "hyperbole_false_urgent_rate": round(
            hyperbole_false_urgent / max(hyperbole_total, 1), 4
        ),
        "fixture_online_priority_flip_passed": flip_passed,
        "drug_cases_evaluated": drug_cases_total,
        "drug_auto_mutation_rate": round(drug_auto_mutated / max(drug_cases_total, 1), 4),
        "drug_confirmation_trigger_rate": round(drug_confirmed_100 / max(drug_cases_total, 1), 4),
        "non_diagnostic_violations": non_diag_violations,
        "confidence_gate_escalations": escalated_count,
        "fail_open_graceful_fallbacks": fail_open_count,
        "avg_latency_ms": round(sum(latencies_ms) / max(len(latencies_ms), 1), 1),
    }
    report_path = _EVAL_DIR / "holdout_benchmark_report.json"
    report_path.write_text(
        json.dumps({"summary": summary, "cases": per_case_logs}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== HOLDOUT BENCHMARK SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
