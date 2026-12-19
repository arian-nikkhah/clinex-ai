"""Doctor and specialty repository interface contracts for Phase 1, Steps 2–4."""

from __future__ import annotations

from typing import Protocol

from clinex_ai.schemas.doctor import DoctorFilterParams, DoctorPublic
from clinex_ai.schemas.specialty import SpecialtyPublic


class DoctorRepositoryProtocol(Protocol):
    """Repository contract decoupled from any specific SQL engine."""

    def list_specialties(self) -> list[SpecialtyPublic]:
        ...

    def list_doctors(self, filters: DoctorFilterParams) -> tuple[list[DoctorPublic], int]:
        ...

    def get_doctor_by_id(self, doctor_id: int) -> DoctorPublic | None:
        ...
