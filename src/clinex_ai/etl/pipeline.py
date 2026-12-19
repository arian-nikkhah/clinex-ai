"""ETL data contract, SnappDoctor record normalization, and hashing helpers (Phase 1, Step 3)."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from typing import Any

from clinex_ai.schemas.common import clean_text
from clinex_ai.schemas.doctor import DoctorCreate


def compute_bio_hash(bio: str) -> str:
    """Return deterministic SHA-256 hex digest of a cleaned biography for Phase 2 vector sync."""
    return hashlib.sha256(clean_text(bio).encode("utf-8")).hexdigest()


def _parse_rating(value: object) -> float:
    """Normalize numeric or string ratings (including Persian/Arabic digits) into [0.0, 5.0]."""
    if value is None or value == "":
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = clean_text(str(value)).replace(",", ".")
    return float(cleaned)


def _parse_int(value: object) -> int:
    """Normalize numeric or string counts (including Persian/Arabic digits) into int."""
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    cleaned = clean_text(str(value)).replace(",", "")
    return int(cleaned)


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
    bio_parts = [str(part) for part in bio_candidates if isinstance(part, str) and part.strip()]
    bio = " ".join(bio_parts) if bio_parts else ""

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
        "is_available": bool(raw.get("is_available", True)),
        "source_platform": str(raw.get("source_platform", "snappdoctor")),
        "profile_url": raw.get("profile_url") or raw.get("url"),
        "metadata_json": metadata or None,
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
