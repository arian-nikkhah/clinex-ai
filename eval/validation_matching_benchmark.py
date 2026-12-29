"""Offline validation & colloquial Persian patient-matching benchmark (Sprint 1).

Features:
- 100% offline ($0.0) by default: safely copies SQLite DB and Qdrant storage from
  `D:\\clinex-ai\\data\\processed` into a temporary directory so source files are NEVER modified.
- Evaluates `Top-1`, `Top-2`, `MRR`, `escalation_rate`, `avg_cpu_ms`, `p95_cpu_ms`,
  `mmr_diversity` (unique doctors, specialty coverage, and clinical-focus diversity in top-5),
  and drug-case specialty accuracy separately on `eval/validation_set.json` and
  `eval/colloquial_matching_eval_set.json`.
- Transparently excludes non-clinical/mixed admin queries from the specialty denominator and
  reports their count separately.
- Optional `--live` flag runs ONLY on `eval/validation_set.json` (NEVER `holdout_test_set.json`)
  with an explicit case-count & cost-safety cap.
- Never overwrites `eval/holdout_benchmark_report.json`.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import math
import os
import shutil
import statistics
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from clinex_ai.db import create_db_engine, get_session_factory  # noqa: E402
from clinex_ai.nlp.medication_engine import MedicationAwarenessEngine  # noqa: E402
from clinex_ai.nlp.spell_shield import GeneralSpellShield  # noqa: E402
from clinex_ai.schemas.clinical import DoctorClinicalEnrichment  # noqa: E402
from clinex_ai.schemas.search import (  # noqa: E402
    DoctorSemanticSearchRequest,
    DoctorSemanticSearchResponse,
)
from clinex_ai.search import (  # noqa: E402
    HybridDoctorSearchService,
    HybridWeights,
    QdrantVectorStore,
)

_EVAL_DIR = _REPO_ROOT / "eval"
_DEFAULT_PROCESSED_DIR = Path(r"D:\clinex-ai\data\processed")
_DEFAULT_VALIDATION_SET = _EVAL_DIR / "validation_set.json"
_DEFAULT_COLLOQUIAL_SET = _EVAL_DIR / "colloquial_matching_eval_set.json"
_FORBIDDEN_OUTPUT_NAME = "holdout_benchmark_report.json"

_NON_CLINICAL_ADMIN_MARKERS: tuple[str, ...] = (
    "روزهای حضور",
    "ساعت کاری",
    "آدرس مطب",
    "شماره تماس",
    "روزهای حضور در مطلب",
)


class _OfflineSparseFallbackEmbedder:
    """Offline embedder stub triggering local sparse-only retrieval ($0.0, zero network)."""

    @property
    def model_name(self) -> str:
        return "offline-sparse-benchmark"

    @property
    def dimension(self) -> int:
        return 3072

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        _ = texts
        raise RuntimeError("Offline sparse-only benchmark mode.")

    def embed_query(self, text: str, *, already_cleaned: bool = False) -> list[float]:
        _ = text, already_cleaned
        raise RuntimeError("Offline sparse-only benchmark mode.")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def _is_non_clinical_or_excluded(case: dict[str, Any]) -> bool:
    gold = str(case.get("gold_specialty") or case.get("expected_specialty") or "").strip().lower()
    if gold in {"", "mixed", "admin", "out_of_domain", "none"}:
        return True
    silver_openai = case.get("silver_openai") or {}
    if isinstance(silver_openai, dict) and silver_openai.get("specialty") == "mixed":
        q = str(case.get("query") or "")
        if any(marker in q for marker in _NON_CLINICAL_ADMIN_MARKERS):
            return True
    return False


def _is_drug_case(case: dict[str, Any]) -> bool:
    category = str(case.get("category") or "").lower()
    if "drug" in category or "med" in category:
        return True
    if case.get("expected_drug") or case.get("expected_drugs"):
        return True
    return False


def _extract_focus_signature(item: Any) -> frozenset[str]:
    doc = item.doctor
    tokens: set[str] = set()
    card = getattr(doc, "clinical_card_json", None)
    if isinstance(card, dict):
        try:
            enr = DoctorClinicalEnrichment.model_validate(card)
            for field in (
                enr.clean_card.subspecialties,
                enr.clean_card.clinical_focus,
                enr.clean_card.conditions_treated,
            ):
                for entry in field:
                    for tok in str(entry).split():
                        if len(tok) >= 3:
                            tokens.add(tok)
        except Exception:  # noqa: BLE001
            pass
    if not tokens and item.match_rationale_fa:
        for tok in item.match_rationale_fa.split():
            if len(tok) >= 3:
                tokens.add(tok)
    if not tokens:
        tokens.add(doc.specialty_slug)
    return frozenset(tokens)


def _compute_top5_diversity(response: DoctorSemanticSearchResponse) -> dict[str, float]:
    top5 = response.items[:5]
    if not top5:
        return {
            "unique_doctors_ratio": 0.0,
            "unique_specialties": 0.0,
            "avg_pairwise_focus_diversity": 0.0,
        }
    unique_docs = len({it.doctor.id for it in top5}) / len(top5)
    unique_specs = float(len({it.doctor.specialty_slug for it in top5}))
    if len(top5) == 1:
        pairwise_div = 1.0
    else:
        sigs = [_extract_focus_signature(it) for it in top5]
        dists: list[float] = []
        for i in range(len(sigs)):
            for j in range(i + 1, len(sigs)):
                a, b = sigs[i], sigs[j]
                union = len(a | b)
                jaccard = (len(a & b) / union) if union else 0.0
                dists.append(1.0 - jaccard)
        pairwise_div = statistics.mean(dists) if dists else 0.0
    return {
        "unique_doctors_ratio": unique_docs,
        "unique_specialties": unique_specs,
        "avg_pairwise_focus_diversity": pairwise_div,
    }


def _build_local_service(
    vector_store: QdrantVectorStore,
    embedder: Any,
    *,
    collection_alias: str,
) -> HybridDoctorSearchService:
    med_engine = MedicationAwarenessEngine(load_native_disk_sources=False)
    spell_shield = GeneralSpellShield(med_engine)
    kwargs: dict[str, Any] = {
        "vector_store": vector_store,
        "embedder": embedder,
        "weights": HybridWeights(),
        "medication_engine": med_engine,
        "spell_shield": spell_shield,
        "doctors_alias": collection_alias,
        "online_llm": None,
        "telemetry_enabled": False,
    }
    sig = inspect.signature(HybridDoctorSearchService.__init__)
    if "local_bridge_matcher" in sig.parameters:
        from clinex_ai.knowledge.bridges import LocalClinicalBridgeMatcher

        bridges_path = _REPO_ROOT / "data" / "clinical_bridges.json"
        if bridges_path.is_file():
            kwargs["local_bridge_matcher"] = LocalClinicalBridgeMatcher(bridges_path=bridges_path)
        else:
            kwargs["local_bridge_matcher"] = LocalClinicalBridgeMatcher()
    return HybridDoctorSearchService(**kwargs)


def _evaluate_dataset(
    *,
    name: str,
    cases: list[dict[str, Any]],
    service: HybridDoctorSearchService,
    session_factory: Any,
    top_k: int = 5,
) -> dict[str, Any]:
    excluded_ids: list[str] = []
    top1_hits = 0
    top2_hits = 0
    rr_sum = 0.0
    escalations = 0
    drug_total = 0
    drug_top1 = 0
    drug_top2 = 0
    latencies_ms: list[float] = []
    doc_div_list: list[float] = []
    spec_div_list: list[float] = []
    focus_div_list: list[float] = []
    case_details: list[dict[str, Any]] = []

    with session_factory() as db:
        for case in cases:
            cid = str(case.get("id", "unknown"))
            query = str(case.get("query") or "").strip()
            if not query:
                continue
            if _is_non_clinical_or_excluded(case):
                excluded_ids.append(cid)
                continue

            gold_spec = str(
                case.get("gold_specialty") or case.get("expected_specialty") or ""
            ).strip().lower()

            req = DoctorSemanticSearchRequest(query=query, limit=top_k)
            t0 = time.perf_counter()
            resp = service.search(db, req)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            ranked_specs = [it.doctor.specialty_slug for it in resp.items]
            first_hit_rank: int | None = None
            for idx, sp in enumerate(ranked_specs, start=1):
                if sp == gold_spec:
                    first_hit_rank = idx
                    break

            is_top1 = first_hit_rank == 1
            is_top2 = first_hit_rank is not None and first_hit_rank <= 2
            rr = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0

            top1_hits += int(is_top1)
            top2_hits += int(is_top2)
            rr_sum += rr

            escalated = bool(resp.confidence_gate and resp.confidence_gate.escalate_to_llm)
            escalations += int(escalated)

            is_drug = _is_drug_case(case)
            if is_drug:
                drug_total += 1
                drug_top1 += int(is_top1)
                drug_top2 += int(is_top2)

            div = _compute_top5_diversity(resp)
            doc_div_list.append(div["unique_doctors_ratio"])
            spec_div_list.append(div["unique_specialties"])
            focus_div_list.append(div["avg_pairwise_focus_diversity"])

            case_details.append(
                {
                    "id": cid,
                    "category": case.get("category") or case.get("source"),
                    "gold_specialty": gold_spec,
                    "top1_specialty": ranked_specs[0] if ranked_specs else None,
                    "top2_specialties": ranked_specs[:2],
                    "first_hit_rank": first_hit_rank,
                    "top1_hit": is_top1,
                    "top2_hit": is_top2,
                    "escalated": escalated,
                    "gate_triggers": (
                        list(resp.confidence_gate.triggered_conditions)
                        if resp.confidence_gate
                        else []
                    ),
                    "cpu_ms": round(elapsed_ms, 2),
                    "is_drug_case": is_drug,
                    "med_mentions": (
                        [m.matched_name for m in resp.medication_check.mentions]
                        if resp.medication_check
                        else []
                    ),
                }
            )

    evaluated_count = len(case_details)
    denom = float(evaluated_count) if evaluated_count > 0 else 1.0
    return {
        "dataset": name,
        "total_loaded": len(cases),
        "excluded_non_clinical_count": len(excluded_ids),
        "excluded_non_clinical_ids": excluded_ids,
        "evaluated_count": evaluated_count,
        "top1_accuracy": round(top1_hits / denom, 4),
        "top2_accuracy": round(top2_hits / denom, 4),
        "mrr": round(rr_sum / denom, 4),
        "escalation_rate": round(escalations / denom, 4),
        "avg_cpu_ms": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
        "p95_cpu_ms": round(_percentile(latencies_ms, 95.0), 2),
        "mmr_diversity": {
            "unique_doctors_ratio": round(statistics.mean(doc_div_list), 4)
            if doc_div_list
            else 0.0,
            "avg_unique_specialties_top5": round(statistics.mean(spec_div_list), 4)
            if spec_div_list
            else 0.0,
            "avg_pairwise_focus_diversity": round(statistics.mean(focus_div_list), 4)
            if focus_div_list
            else 0.0,
        },
        "drug_cases": {
            "count": drug_total,
            "top1_accuracy": round(drug_top1 / drug_total, 4) if drug_total else 0.0,
            "top2_accuracy": round(drug_top2 / drug_total, 4) if drug_total else 0.0,
        },
        "cases": case_details,
    }


def _copy_processed_data_safely(processed_dir: Path, tmp_root: Path) -> tuple[Path, Path]:
    src_db = processed_dir / "clinex_ai.db"
    src_qdrant = processed_dir / "qdrant_db"
    if not src_db.is_file():
        raise FileNotFoundError(f"SQLite DB not found: {src_db}")
    if not src_qdrant.is_dir():
        raise FileNotFoundError(f"Qdrant directory not found: {src_qdrant}")

    dst_db = tmp_root / "clinex_ai.db"
    dst_qdrant = tmp_root / "qdrant_db"
    shutil.copy2(src_db, dst_db)
    shutil.copytree(src_qdrant, dst_qdrant)
    return dst_db, dst_qdrant


def _load_cases(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("cases"), list):
        return [c for c in data["cases"] if isinstance(c, dict)]
    raise ValueError(f"Expected dict with 'cases' list in {path}")


def _build_live_embedder_if_requested(*, max_cases: int) -> tuple[Any, float]:
    """Instantiate live embedding provider ONLY when --live is passed with valid env key."""
    api_key = os.environ.get("GAPGPT_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GAPGPT_API_KEY not set in environment; refusing --live call. Run offline default."
        )
    from clinex_ai.providers.gapgpt import GapGPTEmbeddingProvider

    est_cost = round(max_cases * 0.0005, 4)
    if est_cost > 0.25:
        raise ValueError(f"Estimated live cost ${est_cost:.4f} exceeds safety cap $0.25.")
    base_url = os.environ.get("GAPGPT_BASE_URL", "https://api.gapgpt.ir/v1").strip()
    model_name = os.environ.get("EMBEDDING_MODEL", "gemini-embedding-2").strip()
    return (
        GapGPTEmbeddingProvider(api_key=api_key, model_name=model_name, base_url=base_url),
        est_cost,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline validation & colloquial Persian matching benchmark."
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=_DEFAULT_PROCESSED_DIR,
        help="Read-only source directory containing clinex_ai.db and qdrant_db.",
    )
    parser.add_argument(
        "--validation-set",
        type=Path,
        default=_DEFAULT_VALIDATION_SET,
    )
    parser.add_argument(
        "--colloquial-set",
        type=Path,
        default=_DEFAULT_COLLOQUIAL_SET,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path (must NOT overwrite holdout_benchmark_report.json).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run capped live embedding check on validation_set.json ONLY (never holdout).",
    )
    parser.add_argument(
        "--max-live-cases",
        type=int,
        default=10,
        help="Maximum validation cases to run in --live mode (1..28).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-case summary lines and print JSON only if --output is omitted.",
    )
    args = parser.parse_args(argv)

    if args.output is not None and args.output.name == _FORBIDDEN_OUTPUT_NAME:
        print(f"Refusing to overwrite {_FORBIDDEN_OUTPUT_NAME}.", file=sys.stderr)
        return 2

    if (
        "holdout" in args.validation_set.name.lower()
        or "holdout" in args.colloquial_set.name.lower()
    ):
        print("Refusing to run against holdout dataset.", file=sys.stderr)
        return 2

    logging.getLogger("clinex_ai.search").setLevel(logging.ERROR)

    val_cases = _load_cases(args.validation_set)
    col_cases = _load_cases(args.colloquial_set)

    mode = "offline_sparse_only"
    est_cost_usd = 0.0
    embedder: Any = _OfflineSparseFallbackEmbedder()
    if args.live:
        capped = max(1, min(28, int(args.max_live_cases)))
        embedder, est_cost_usd = _build_live_embedder_if_requested(max_cases=capped)
        val_cases = val_cases[:capped]
        col_cases = []
        mode = f"live_validation_capped_{capped}"

    with tempfile.TemporaryDirectory(prefix="clinex_bench_") as tmp:
        tmp_root = Path(tmp)
        tmp_db, tmp_qdrant = _copy_processed_data_safely(args.processed_dir, tmp_root)
        engine = create_db_engine(f"sqlite:///{tmp_db.as_posix()}", echo=False)
        session_factory = get_session_factory(engine)
        vector_store = QdrantVectorStore(
            collection_name="clinex_doctors_active",
            path=str(tmp_qdrant),
        )
        try:
            service = _build_local_service(
                vector_store,
                embedder,
                collection_alias="clinex_doctors_active",
            )
            import clinex_ai

            results: dict[str, Any] = {
                "benchmark": "validation_matching_benchmark",
                "mode": mode,
                "clinex_ai_source": str(Path(clinex_ai.__file__).resolve()),
                "estimated_api_cost_usd": est_cost_usd,
                "processed_dir_copied_to_temp": True,
                "datasets": {},
            }
            if val_cases:
                results["datasets"]["validation_set"] = _evaluate_dataset(
                    name="validation_set",
                    cases=val_cases,
                    service=service,
                    session_factory=session_factory,
                )
            if col_cases:
                results["datasets"]["colloquial_matching_eval_set"] = _evaluate_dataset(
                    name="colloquial_matching_eval_set",
                    cases=col_cases,
                    service=service,
                    session_factory=session_factory,
                )
        finally:
            vector_store.close()
            engine.dispose()

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if args.quiet and args.output is None:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    print(f"Mode: {mode} | Estimated API cost: ${est_cost_usd:.4f}")
    for ds_name, ds in results["datasets"].items():
        div = ds["mmr_diversity"]
        drug = ds["drug_cases"]
        print(
            f"[{ds_name}] n={ds['evaluated_count']} (excluded={ds['excluded_non_clinical_count']}) "
            f"| Top-1={ds['top1_accuracy']:.4f} Top-2={ds['top2_accuracy']:.4f} "
            f"MRR={ds['mrr']:.4f} | Escalation={ds['escalation_rate']:.4f} "
            f"| AvgMs={ds['avg_cpu_ms']:.2f} P95Ms={ds['p95_cpu_ms']:.2f} "
            f"| FocusDiv={div['avg_pairwise_focus_diversity']:.4f} "
            f"SpecDiv={div['avg_unique_specialties_top5']:.2f} "
            f"DocUniq={div['unique_doctors_ratio']:.2f} "
            f"| Drug(n={drug['count']}): Top-1={drug['top1_accuracy']:.4f} "
            f"Top-2={drug['top2_accuracy']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
