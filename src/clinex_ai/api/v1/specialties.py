"""Dynamic specialty listing endpoint (no hardcoded specialties)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from clinex_ai.api.v1.deps import get_async_doctor_repository
from clinex_ai.schemas.specialty import SpecialtyPublic
from clinex_ai.services.doctor_service import AsyncDoctorRepositoryProtocol

router = APIRouter(prefix="/specialties", tags=["specialties"])


@router.get(
    "",
    response_model=list[SpecialtyPublic],
    summary="List all available medical specialties dynamically from the database",
)
async def list_specialties(
    repo: Annotated[AsyncDoctorRepositoryProtocol, Depends(get_async_doctor_repository)],
) -> list[SpecialtyPublic]:
    """Return all specialties registered in the operational database."""
    return await repo.list_specialties()
