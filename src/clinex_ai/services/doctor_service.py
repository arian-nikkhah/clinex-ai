"""Doctor service interface stub prepared for Phase 1, Steps 2–4."""

from __future__ import annotations

from typing import Protocol

from clinex_ai.schemas.doctor import DoctorFilterParams, DoctorPublic


class DoctorRepositoryProtocol(Protocol):
    """Repository contract decoupled from any specific SQL engine."""

    def list_doctors(self, filters: DoctorFilterParams) -> tuple[list[DoctorPublic], int]:
        ...

    def get_doctor_by_id(self, doctor_id: int) -> DoctorPublic | None:
        ...
