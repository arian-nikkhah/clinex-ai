"""Dynamic specialty listing endpoint (no hardcoded specialties)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from clinex_ai.api.v1.deps import get_doctor_repository
from clinex_ai.schemas.specialty import SpecialtyPublic
from clinex_ai.services.doctor_service import DoctorRepositoryProtocol

router = APIRouter(prefix="/specialties", tags=["specialties"])


@router.get(
    "",
    response_model=list[SpecialtyPublic],
    summary="List all available medical specialties dynamically from the database",
)
def list_specialties(
    repo: Annotated[DoctorRepositoryProtocol, Depends(get_doctor_repository)],
) -> list[SpecialtyPublic]:
    """Return all specialties registered in the operational database."""
    return repo.list_specialties()
