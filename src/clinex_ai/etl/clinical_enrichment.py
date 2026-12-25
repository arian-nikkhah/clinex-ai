"""Offline doctor profile cleaning and bidirectional clinical bridge enrichment (Phase 2.5)."""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from clinex_ai.db.models import Doctor
from clinex_ai.providers.base import LLMProvider
from clinex_ai.schemas.clinical import CleanClinicalCard, DoctorClinicalEnrichment
from clinex_ai.schemas.common import clean_text

ENRICHMENT_VERSION = "phase2_5_v1"

# Deterministic regexes to strip 100% of administrative/contact noise from searchable vectors
_PHONE_RE = re.compile(
    r"(?:\+?98|0)?(?:9\d{2}|[1-8]\d{1,2})[\s\-–ـ]?\d{3,4}[\s\-–ـ]?\d{4}"
    r"|\b\d{8,11}\b"
)
_URL_OR_HANDLE_RE = re.compile(r"https?://\S+|www\.\S+|@[A-Za-z0-9_.]{3,}")
_ADMIN_SEGMENT_RE = re.compile(
    r"(?:آدرس\s*(?:مطب|کلینیک)?|نشانی|تلفن\s*(?:مطب|تماس)?|شماره\s*(?:تماس|تلفن|نظام\s*پزشکی|پروانه)|"
    r"ساعت\s*(?:کاری|پاسخگویی|ویزیت)|روزهای\s*کاری|اینستاگرام|تلگرام|واتساپ)\s*[:：\-]?\s*[^.\n؛|]{0,180}",
    re.IGNORECASE,
)


def strip_admin_noise(raw_bio: str) -> tuple[str, dict[str, list[str]]]:
    """Remove phone numbers, social handles, and clinic address snippets from bio text.

    Moved fields are preserved inside `admin_metadata` for non-searchable Qdrant payload.
    """
    cleaned = clean_text(raw_bio)
    phones = _PHONE_RE.findall(cleaned)
    handles = _URL_OR_HANDLE_RE.findall(cleaned)
    admin_segments = _ADMIN_SEGMENT_RE.findall(cleaned)

    clinical = _ADMIN_SEGMENT_RE.sub(" ", cleaned)
    clinical = _URL_OR_HANDLE_RE.sub(" ", clinical)
    clinical = _PHONE_RE.sub(" ", clinical)
    clinical = " ".join(clinical.split()).strip(" ،؛-|")

    # Never collapse a bio to empty string if it only had brief credentials
    if len(clinical) < 10:
        clinical = cleaned

    admin_meta: dict[str, list[str]] = {}
    if phones:
        admin_meta["phones_stripped"] = list(dict.fromkeys(phones))
    if handles:
        admin_meta["handles_stripped"] = list(dict.fromkeys(handles))
    if admin_segments:
        admin_meta["address_or_hours_stripped"] = [
            " ".join(seg.split())[:180] for seg in dict.fromkeys(admin_segments)
        ]
    return clinical, admin_meta


_ENRICHMENT_SYSTEM_PROMPT = (
    "You are a biomedical knowledge engineer extracting a structured, non-diagnostic "
    "Clean Clinical Card and multi-hop clinical bridge tags from a Persian physician profile. "
    "NEVER invent degrees, fellowships, or publications not evidenced in the profile. "
    "Strip all clinic addresses, phone numbers, office hours, and administrative boilerplate. "
    "Map genuine clinical areas, fellowships, and ISI papers to standard concepts "
    "(ICD-11 codes, MeSH terms, neurobiological mechanisms like dopaminergic pathway for "
    "ADHD/Parkinsonism/psychosis, and probable colloquial Persian patient complaints). "
    "Return strictly a JSON object with keys: "
    "subspecialties (list[str]), clinical_focus (list[str]), conditions_treated (list[str]), "
    "procedures (list[str]), academic_credentials (list[str]), publications_summary (list[str]), "
    "icd11_codes (list[str]), mesh_terms (list[str]), clinical_concepts_fa (list[str]), "
    "clinical_concepts_en (list[str]), neurobiology_mechanisms (list[str]), "
    "colloquial_complaints_fa (list[str]). Keep every list concise (max 8 items)."
)


def _safe_str_list(value: Any, limit: int = 8) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        if isinstance(item, str) and item.strip():
            cleaned = clean_text(item)
            if cleaned and cleaned not in out:
                out.append(cleaned)
        if len(out) >= limit:
            break
    return out


def build_deterministic_enrichment(doctor: Doctor) -> DoctorClinicalEnrichment:
    """Build a zero-LLM deterministic Clean Clinical Card when offline API is unavailable."""
    clinical_bio, admin_meta = strip_admin_noise(doctor.bio)
    meta = doctor.metadata_json or {}
    subspecialties = _safe_str_list(meta.get("subspecialties"), limit=8)
    title = meta.get("title")
    credentials = [clean_text(title)] if isinstance(title, str) and title.strip() else []
    if meta.get("city"):
        admin_meta["city"] = [str(meta["city"])]

    card = CleanClinicalCard(
        specialty_slug=doctor.specialty_slug,
        subspecialties=subspecialties,
        clinical_focus=subspecialties[:5],
        conditions_treated=[],
        procedures=[],
        academic_credentials=credentials,
        publications_summary=[],
        admin_metadata=dict(admin_meta),
    )
    return DoctorClinicalEnrichment(
        doctor_id=doctor.id,
        clean_card=card,
        clinical_bio_clean=clinical_bio,
        source_provenance="snappdoctor_bio+deterministic_cleaner",
        license_tag="research_sandbox_internal",
        enrichment_model="deterministic_fallback",
        review_status="pending_clinical_review",
    )


def enrich_single_doctor(
    doctor: Doctor,
    llm: LLMProvider,
    *,
    timeout_seconds: float = 25.0,
) -> DoctorClinicalEnrichment:
    """Clean admin noise and extract a bidirectional clinical bridge card via offline LLM."""
    clinical_bio, admin_meta = strip_admin_noise(doctor.bio)
    meta = doctor.metadata_json or {}
    if meta.get("city"):
        admin_meta["city"] = [str(meta["city"])]
    if meta.get("medical_code"):
        admin_meta["medical_code"] = [str(meta["medical_code"])]

    spec_label = doctor.specialty_name_fa or doctor.specialty_slug
    user_prompt = (
        f"Specialty: {spec_label} ({doctor.specialty_slug})\n"
        f"Title: {meta.get('title', '')}\n"
        f"Subspecialties: {meta.get('subspecialties', [])}\n"
        f"Cleaned Biography:\n{clinical_bio[:2500]}"
    )

    parsed: dict[str, Any] | None = None
    for attempt in range(3):
        try:
            parsed = llm.complete_json(
                _ENRICHMENT_SYSTEM_PROMPT,
                user_prompt,
                timeout_seconds=timeout_seconds,
                max_tokens=700,
                temperature=0.0,
            )
            break
        except Exception:  # noqa: BLE001
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    if parsed is None:
        return build_deterministic_enrichment(doctor)

    card = CleanClinicalCard(
        specialty_slug=doctor.specialty_slug,
        subspecialties=_safe_str_list(parsed.get("subspecialties"))
        or _safe_str_list(meta.get("subspecialties")),
        clinical_focus=_safe_str_list(parsed.get("clinical_focus")),
        conditions_treated=_safe_str_list(parsed.get("conditions_treated")),
        procedures=_safe_str_list(parsed.get("procedures")),
        academic_credentials=_safe_str_list(parsed.get("academic_credentials")),
        publications_summary=_safe_str_list(parsed.get("publications_summary")),
        admin_metadata=dict(admin_meta),
    )
    return DoctorClinicalEnrichment(
        doctor_id=doctor.id,
        clean_card=card,
        clinical_bio_clean=clinical_bio,
        icd11_codes=_safe_str_list(parsed.get("icd11_codes"), limit=6),
        mesh_terms=_safe_str_list(parsed.get("mesh_terms"), limit=6),
        clinical_concepts_fa=_safe_str_list(parsed.get("clinical_concepts_fa")),
        clinical_concepts_en=_safe_str_list(parsed.get("clinical_concepts_en")),
        neurobiology_mechanisms=_safe_str_list(parsed.get("neurobiology_mechanisms"), limit=6),
        colloquial_complaints_fa=_safe_str_list(parsed.get("colloquial_complaints_fa")),
        source_provenance="snappdoctor_bio+offline_llm_enrichment",
        license_tag="research_sandbox_internal",
        enrichment_model=llm.model_name,
        review_status="pending_clinical_review",
    )


def build_enriched_bridge_passage(doctor: Doctor, enrichment: DoctorClinicalEnrichment) -> str:
    """Assemble the enriched clinical bridge passage for Qdrant `bridge_dense` indexing."""
    card = enrichment.clean_card
    parts: list[str] = []
    if doctor.specialty is not None:
        parts.append(f"تخصص: {doctor.specialty.name_fa} ({doctor.specialty.name_en})")
    if card.subspecialties:
        parts.append("زیرتخصص‌ها: " + "، ".join(card.subspecialties))
    if card.clinical_focus:
        parts.append("تمرکز بالینی: " + "، ".join(card.clinical_focus))
    if card.conditions_treated:
        parts.append("اختلالات تحت پوشش: " + "، ".join(card.conditions_treated))
    if card.publications_summary:
        parts.append("سوابق پژوهشی: " + "، ".join(card.publications_summary))
    if enrichment.clinical_concepts_fa:
        parts.append("مفاهیم بالینی: " + "، ".join(enrichment.clinical_concepts_fa))
    if enrichment.clinical_concepts_en:
        parts.append("Clinical Concepts: " + ", ".join(enrichment.clinical_concepts_en))
    if enrichment.neurobiology_mechanisms:
        parts.append("مسیرهای نوروبیولوژیک: " + "، ".join(enrichment.neurobiology_mechanisms))
    if enrichment.colloquial_complaints_fa:
        parts.append("شکایت‌های عامیانه مرتبط: " + "، ".join(enrichment.colloquial_complaints_fa))
    if enrichment.icd11_codes:
        parts.append("ICD-11: " + ", ".join(enrichment.icd11_codes))
    if enrichment.mesh_terms:
        parts.append("MeSH: " + ", ".join(enrichment.mesh_terms))
    if not parts:
        return enrichment.clinical_bio_clean
    return " | ".join(parts)


def run_offline_enrichment_pipeline(
    db: Session,
    llm: LLMProvider,
    *,
    cache_path: Path,
    max_workers: int = 6,
    force: bool = False,
) -> dict[str, int]:
    """Run resumable offline enrichment across all SQL doctors and persist to SQL + JSON cache."""
    doctors = list(db.execute(select(Doctor).order_by(Doctor.id.asc())).scalars().all())
    cached: dict[int, dict[str, Any]] = {}
    if cache_path.is_file() and not force:
        try:
            raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(raw_cache, dict):
                cached = {int(k): v for k, v in raw_cache.items()}
        except Exception:  # noqa: BLE001
            cached = {}

    to_enrich: list[Doctor] = []
    reused_count = 0
    for doc in doctors:
        if (
            not force
            and doc.id in cached
            and cached[doc.id].get("enrichment_model") != "deterministic_fallback"
        ):
            doc.clinical_card_json = cached[doc.id]
            doc.enrichment_version = ENRICHMENT_VERSION
            reused_count += 1
        else:
            to_enrich.append(doc)

    enriched_count = 0
    fallback_count = 0

    def _work(doc: Doctor) -> tuple[int, DoctorClinicalEnrichment]:
        return doc.id, enrich_single_doctor(doc, llm)

    if to_enrich:
        doc_by_id = {d.id: d for d in to_enrich}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_work, d) for d in to_enrich]
            for fut in as_completed(futures):
                doc_id, result = fut.result()
                dumped = result.model_dump()
                cached[doc_id] = dumped
                doc_by_id[doc_id].clinical_card_json = dumped
                doc_by_id[doc_id].enrichment_version = ENRICHMENT_VERSION
                if result.enrichment_model == "deterministic_fallback":
                    fallback_count += 1
                else:
                    enriched_count += 1
                # Periodic checkpoint every 25 doctors
                if (enriched_count + fallback_count) % 25 == 0:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(
                        json.dumps(cached, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
    db.commit()

    return {
        "total_doctors": len(doctors),
        "reused_cached": reused_count,
        "newly_enriched_llm": enriched_count,
        "fallback_deterministic": fallback_count,
    }
