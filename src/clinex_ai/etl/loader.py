"""Idempotent relational ETL loader for specialties and doctor profiles (Phase 1, Step 3)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session, raiseload

from clinex_ai.db.models import Doctor, Specialty
from clinex_ai.etl.pipeline import (
    compute_passage_hash,
    normalize_snappdoctor_record,
    validate_doctor_batch,
)
from clinex_ai.schemas.common import BaseSchema
from clinex_ai.schemas.doctor import DoctorCreate
from clinex_ai.schemas.specialty import SpecialtyCreate


class ETLRunReport(BaseSchema):
    """Structured summary of an idempotent ETL run."""

    specialties_created: int = Field(default=0, ge=0)
    specialties_updated: int = Field(default=0, ge=0)
    doctors_valid: int = Field(default=0, ge=0)
    doctors_rejected: int = Field(default=0, ge=0)
    doctors_inserted: int = Field(default=0, ge=0)
    doctors_updated: int = Field(default=0, ge=0)
    doctors_unchanged: int = Field(default=0, ge=0)
    per_specialty_counts: dict[str, int] = Field(default_factory=dict)


def upsert_specialties(
    db: Session,
    specialties: Iterable[SpecialtyCreate],
) -> tuple[dict[str, Specialty], int, int]:
    """Insert or update specialties idempotently by slug."""
    created = 0
    updated = 0
    existing_by_slug = {
        spec.slug: spec for spec in db.execute(select(Specialty)).scalars().all()
    }

    for item in specialties:
        existing = existing_by_slug.get(item.slug)
        if existing is None:
            record = Specialty(
                slug=item.slug,
                name_fa=item.name_fa,
                name_en=item.name_en,
                description=item.description,
            )
            db.add(record)
            db.flush()
            existing_by_slug[item.slug] = record
            created += 1
        else:
            changed = False
            if existing.name_fa != item.name_fa:
                existing.name_fa = item.name_fa
                changed = True
            if existing.name_en != item.name_en:
                existing.name_en = item.name_en
                changed = True
            if existing.description != item.description:
                existing.description = item.description
                changed = True
            if changed:
                updated += 1

    return existing_by_slug, created, updated


def upsert_doctors(
    db: Session,
    doctors: Iterable[DoctorCreate],
    specialty_map: dict[str, Specialty],
) -> tuple[list[DoctorCreate], int, int, int, list[dict[str, object]]]:
    """Insert or update doctors idempotently by `(source_platform, external_id)`."""
    accepted: list[DoctorCreate] = []
    inserted = 0
    updated = 0
    unchanged = 0
    skipped: list[dict[str, object]] = []

    existing_by_key = {
        (doc.source_platform, doc.external_id): doc
        for doc in db.execute(select(Doctor).options(raiseload(Doctor.specialty))).scalars().all()
    }

    for item in doctors:
        specialty = specialty_map.get(item.specialty_slug)
        if specialty is None:
            skipped.append(
                {
                    "record": item.model_dump(),
                    "error": f"Unknown specialty_slug: {item.specialty_slug}",
                }
            )
            continue

        accepted.append(item)
        new_bio_hash = compute_passage_hash(item.specialty_slug, item.bio, item.metadata_json)
        key = (item.source_platform, item.external_id)
        existing = existing_by_key.get(key)

        if existing is None:
            record = Doctor(
                external_id=item.external_id,
                source_platform=item.source_platform,
                full_name=item.full_name,
                specialty_id=specialty.id,
                bio=item.bio,
                rating=item.rating,
                review_count=item.review_count,
                is_available=item.is_available,
                profile_url=item.profile_url,
                metadata_json=item.metadata_json,
                bio_hash=new_bio_hash,
            )
            db.add(record)
            existing_by_key[key] = record
            inserted += 1
            continue

        bio_changed = existing.bio_hash != new_bio_hash
        changed = any(
            (
                existing.full_name != item.full_name,
                existing.specialty_id != specialty.id,
                existing.bio != item.bio,
                existing.rating != item.rating,
                existing.review_count != item.review_count,
                existing.is_available != item.is_available,
                existing.profile_url != item.profile_url,
                existing.metadata_json != item.metadata_json,
                bio_changed,
            )
        )
        if not changed:
            unchanged += 1
            continue

        existing.full_name = item.full_name
        existing.specialty_id = specialty.id
        existing.bio = item.bio
        existing.rating = item.rating
        existing.review_count = item.review_count
        existing.is_available = item.is_available
        existing.profile_url = item.profile_url
        existing.metadata_json = item.metadata_json
        existing.bio_hash = new_bio_hash
        if bio_changed:
            existing.embedded_at = None
        updated += 1

    db.flush()
    return accepted, inserted, updated, unchanged, skipped


def load_specialties_from_json(path: Path) -> list[SpecialtyCreate]:
    """Load and validate dynamic specialty definitions from a JSON file."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected JSON array of specialties in {path}")
    return [SpecialtyCreate.model_validate(item) for item in payload]


def run_etl_from_files(
    db: Session,
    raw_files: Sequence[Path],
    specialties: Iterable[SpecialtyCreate],
    *,
    processed_dir: Path | None = None,
    normalize_snappdoctor: bool = True,
) -> ETLRunReport:
    """Execute end-to-end Extract-Transform-Load idempotently into the relational database."""
    raw_records: list[dict[str, object]] = []
    pre_rejected: list[dict[str, object]] = []

    for file_path in raw_files:
        loaded: Any = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"Expected JSON array of doctor records in {file_path}")
        for entry in loaded:
            if not isinstance(entry, dict):
                pre_rejected.append({"record": entry, "error": "Record is not a JSON object."})
                continue
            if normalize_snappdoctor:
                try:
                    raw_records.append(normalize_snappdoctor_record(entry))
                except Exception as exc:  # noqa: BLE001
                    pre_rejected.append({"record": entry, "error": str(exc)})
            else:
                raw_records.append(entry)

    valid_doctors, validation_rejected = validate_doctor_batch(raw_records)

    try:
        specialty_map, spec_created, spec_updated = upsert_specialties(db, specialties)
        accepted_doctors, inserted, updated, unchanged, skipped = upsert_doctors(
            db, valid_doctors, specialty_map
        )
        db.commit()
    except Exception:
        db.rollback()
        raise

    all_rejected = [*pre_rejected, *validation_rejected, *skipped]

    counts_stmt = (
        select(Specialty.slug, func.count(Doctor.id))
        .join(Doctor, Doctor.specialty_id == Specialty.id)
        .group_by(Specialty.slug)
        .order_by(Specialty.slug.asc())
    )
    per_specialty = {slug: int(cnt) for slug, cnt in db.execute(counts_stmt).all()}

    report = ETLRunReport(
        specialties_created=spec_created,
        specialties_updated=spec_updated,
        doctors_valid=len(accepted_doctors),
        doctors_rejected=len(all_rejected),
        doctors_inserted=inserted,
        doctors_updated=updated,
        doctors_unchanged=unchanged,
        per_specialty_counts=per_specialty,
    )

    if processed_dir is not None:
        processed_dir.mkdir(parents=True, exist_ok=True)
        (processed_dir / "doctors_clean.json").write_text(
            json.dumps(
                [doc.model_dump() for doc in accepted_doctors],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        (processed_dir / "doctors_rejected.json").write_text(
            json.dumps(all_rejected, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (processed_dir / "etl_report.json").write_text(
            json.dumps(report.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return report
