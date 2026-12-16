"""ETL data contract and normalization helpers prepared for Phase 1, Step 3."""

from __future__ import annotations

from collections.abc import Iterable

from clinex_ai.schemas.doctor import DoctorCreate


def validate_doctor_batch(raw_records: Iterable[dict[str, object]]) -> tuple[list[DoctorCreate], list[dict[str, object]]]:
    """Validate raw doctor payloads against DoctorCreate, separating valid and rejected rows."""
    valid: list[DoctorCreate] = []
    rejected: list[dict[str, object]] = []
    seen_external_ids: set[str] = set()

    for record in raw_records:
        try:
            doctor = DoctorCreate.model_validate(record)
        except Exception as exc:  # noqa: BLE001
            rejected.append({"record": record, "error": str(exc)})
            continue

        if doctor.external_id in seen_external_ids:
            rejected.append({"record": record, "error": f"Duplicate external_id: {doctor.external_id}"})
            continue

        seen_external_ids.add(doctor.external_id)
        valid.append(doctor)

    return valid, rejected
