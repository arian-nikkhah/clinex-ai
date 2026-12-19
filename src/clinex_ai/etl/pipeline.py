"""ETL data contract and normalization helpers prepared for Phase 1, Step 3."""

from __future__ import annotations

from collections.abc import Iterable

from clinex_ai.schemas.doctor import DoctorCreate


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
