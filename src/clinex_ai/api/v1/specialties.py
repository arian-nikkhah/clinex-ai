"""Dynamic specialty listing endpoint (no hardcoded specialties)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from clinex_ai.db.session import get_db
from clinex_ai.schemas.specialty import SpecialtyPublic
from clinex_ai.services.doctor_service import (
    DoctorRepositoryProtocol,
    SQLAlchemyDoctorRepository,
)

router = APIRouter(prefix="/specialties", tags=["specialties"])


def get_doctor_repository(
    db: Annotated[Session, Depends(get_db)],
) -> DoctorRepositoryProtocol:
    """FastAPI dependency providing a database-backed doctor/specialty repository."""
    return SQLAlchemyDoctorRepository(db)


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
