"""ETL data contract, SnappDoctor record normalization, and hashing helpers (Phase 1, Step 3)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from typing import Any

from clinex_ai.schemas.common import clean_text
from clinex_ai.schemas.doctor import DoctorCreate

_NON_DIGIT_RE = re.compile(r"[^\d]")


def compute_bio_hash(bio: str) -> str:
    """Return deterministic SHA-256 hex digest of a cleaned biography."""
    return hashlib.sha256(clean_text(bio).encode("utf-8")).hexdigest()


def extract_deduped_subspecialties(
    bio: str,
    metadata_json: dict[str, Any] | None,
) -> list[str]:
    """Return cleaned subspecialties not already stated verbatim inside the doctor's bio."""
    if not metadata_json:
        return []
    raw_subs = metadata_json.get("subspecialties")
    if not isinstance(raw_subs, list):
        return []

    bio_clean = clean_text(bio)
    bio_space = bio_clean.replace("\u200c", " ")
    result: list[str] = []
    seen: set[str] = set()
    for entry in raw_subs:
        if not isinstance(entry, str) or not entry.strip():
            continue
        item = clean_text(entry)
        item_space = item.replace("\u200c", " ")
        if not item or item_space in seen:
            continue
        if item in bio_clean or item_space in bio_space:
            continue
        seen.add(item_space)
        result.append(item)
    return result


def compute_passage_hash(
    specialty_slug: str,
    bio: str,
    metadata_json: dict[str, Any] | None = None,
) -> str:
    """Return deterministic SHA-256 digest of all fields embedded in a doctor's semantic passage.

    Covers `specialty_slug`, `metadata_json["title"]`, deduplicated `subspecialties`, and `bio`
    so any change to passage-relevant attributes triggers incremental re-embedding.
    """
    metadata = metadata_json or {}
    raw_title = metadata.get("title")
    title = clean_text(raw_title) if isinstance(raw_title, str) and raw_title.strip() else ""
    payload = {
        "specialty_slug": specialty_slug.strip().lower(),
        "title": title,
        "subspecialties": extract_deduped_subspecialties(bio, metadata),
        "bio": clean_text(bio),
    }
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _parse_rating(value: object) -> float:
    """Normalize numeric or string ratings (including Persian/Arabic digits) into float."""
    if value is None or value == "":
        return 0.0
    if isinstance(value, bool):
        raise ValueError(f"Boolean rating is not valid: {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = clean_text(str(value)).replace(",", ".")
    return float(cleaned)


def _parse_int(value: object) -> int:
    """Normalize numeric or string counts (including Persian/Arabic digits) into int."""
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        raise ValueError(f"Boolean integer count is not valid: {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"Non-integer float count is not valid: {value!r}")
        return int(value)
    cleaned = clean_text(str(value)).replace(",", "")
    return int(cleaned)


def _parse_bool(value: object, *, default: bool = True) -> bool:
    """Parse boolean or string flags cleanly without turning `'false'` into `True`."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off", ""}:
            return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def _clean_metadata(raw_metadata: dict[str, Any]) -> dict[str, Any] | None:
    """Sanitize scraped metadata values (placeholder dashes, formatted counts, HTML headings)."""
    cleaned: dict[str, Any] = {}
    for key, val in raw_metadata.items():
        if val is None:
            continue
        if key == "medical_code":
            code_str = clean_text(str(val))
            if code_str and code_str not in {"-", "—", "نامشخص"}:
                cleaned[key] = code_str
            continue
        if key == "consultations":
            digits = _NON_DIGIT_RE.sub("", clean_text(str(val)))
            if digits:
                cleaned["consultations"] = int(digits)
            continue
        if key == "subspecialties" and isinstance(val, list):
            items: list[str] = []
            for entry in val:
                if not isinstance(entry, str):
                    continue
                item = clean_text(entry)
                if not item or item.endswith(":") or item.endswith("؟"):
                    continue
                if item not in items:
                    items.append(item)
            if items:
                cleaned[key] = items
            continue
        if isinstance(val, str):
            text = clean_text(val)
            if text:
                cleaned[key] = text
            continue
        cleaned[key] = val
    return cleaned or None


def normalize_snappdoctor_record(
    raw: dict[str, Any],
    *,
    default_specialty_slug: str | None = None,
) -> dict[str, Any]:
    """Map a raw SnappDoctor record into a DoctorCreate-compatible payload.

    Explicitly ignores ephemeral online-status fields (`is_online` / `online_status`)
    per the MVP focus on accurate specialty and doctor matching.
    """
    external_id = raw.get("external_id") or raw.get("id") or raw.get("slug") or raw.get("code")
    full_name = raw.get("full_name") or raw.get("name") or raw.get("doctor_name")
    specialty_slug = raw.get("specialty_slug") or default_specialty_slug

    bio_candidates = [
        raw.get("bio"),
        raw.get("about"),
        raw.get("description"),
        raw.get("summary"),
    ]
    bio_parts: list[str] = []
    for part in bio_candidates:
        if isinstance(part, str) and part.strip():
            stripped = part.strip()
            if stripped not in bio_parts:
                bio_parts.append(stripped)
    bio = " ".join(bio_parts)

    raw_metadata = raw.get("metadata_json")
    metadata: dict[str, Any] = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}
    for extra_key in (
        "medical_code",
        "city",
        "degree",
        "title",
        "subspecialties",
        "services",
        "experience_years",
        "consultations",
        "rating_count",
        "written_review_count",
    ):
        if extra_key in raw and raw[extra_key] not in (None, "", []):
            metadata[extra_key] = raw[extra_key]

    return {
        "external_id": "" if external_id is None else str(external_id),
        "full_name": "" if full_name is None else str(full_name),
        "specialty_slug": "" if specialty_slug is None else str(specialty_slug),
        "bio": bio,
        "rating": _parse_rating(raw.get("rating", raw.get("rate", 0.0))),
        "review_count": _parse_int(raw.get("review_count", raw.get("comment_count", 0))),
        "is_available": _parse_bool(raw.get("is_available"), default=True),
        "source_platform": str(raw.get("source_platform", "snappdoctor")),
        "profile_url": raw.get("profile_url") or raw.get("url"),
        "metadata_json": _clean_metadata(metadata),
    }


def validate_doctor_batch(
    raw_records: Iterable[dict[str, object]],
) -> tuple[list[DoctorCreate], list[dict[str, object]]]:
    """Validate raw doctor payloads against DoctorCreate, separating valid and rejected rows."""
    valid: list[DoctorCreate] = []
    rejected: list[dict[str, object]] = []
    seen_keys: set[tuple[str, str]] = set()

    for record in raw_records:
        try:
            doctor = DoctorCreate.model_validate(record)
        except Exception as exc:  # noqa: BLE001
            rejected.append({"record": record, "error": str(exc)})
            continue

        dedup_key = (doctor.source_platform, doctor.external_id)
        if dedup_key in seen_keys:
            rejected.append(
                {
                    "record": record,
                    "error": (
                        f"Duplicate (source_platform, external_id): "
                        f"({doctor.source_platform}, {doctor.external_id})"
                    ),
                }
            )
            continue

        seen_keys.add(dedup_key)
        valid.append(doctor)

    return valid, rejected
