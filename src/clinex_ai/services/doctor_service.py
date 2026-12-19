"""Doctor and specialty repository protocol and SQLAlchemy implementation (Phase 1, Step 4)."""

from __future__ import annotations

from typing import Any, Protocol

from sqlalchemy import ColumnElement, func, or_, select
from sqlalchemy.orm import Session

from clinex_ai.db.models import Doctor, Specialty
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


def _escape_like(term: str) -> str:
    """Escape SQL LIKE wildcards so user search terms are matched literally."""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class SQLAlchemyDoctorRepository:
    """Dynamic SQLAlchemy repository reading specialties and doctors solely from the database."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def list_specialties(self) -> list[SpecialtyPublic]:
        stmt = select(Specialty).order_by(Specialty.id.asc())
        rows = self._db.execute(stmt).scalars().all()
        return [SpecialtyPublic.model_validate(row) for row in rows]

    def list_doctors(self, filters: DoctorFilterParams) -> tuple[list[DoctorPublic], int]:
        conditions: list[ColumnElement[bool]] = []
        base_stmt = select(Doctor)

        if filters.specialty_slug is not None:
            base_stmt = base_stmt.join(Doctor.specialty)
            conditions.append(Specialty.slug == filters.specialty_slug)

        if filters.min_rating is not None:
            conditions.append(Doctor.rating >= filters.min_rating)

        if filters.available_only:
            conditions.append(Doctor.is_available.is_(True))

        if filters.q is not None:
            pattern = f"%{_escape_like(filters.q)}%"
            conditions.append(
                or_(
                    Doctor.full_name.ilike(pattern, escape="\\"),
                    Doctor.bio.ilike(pattern, escape="\\"),
                )
            )

        if conditions:
            base_stmt = base_stmt.where(*conditions)

        count_stmt = select(func.count()).select_from(base_stmt.subquery())
        total = int(self._db.execute(count_stmt).scalar_one())

        sort_column_map: dict[str, Any] = {
            "rating": Doctor.rating,
            "review_count": Doctor.review_count,
            "id": Doctor.id,
        }
        primary_col = sort_column_map[filters.sort_by]
        primary_order: ColumnElement[Any] = (
            primary_col.asc() if filters.sort_order == "asc" else primary_col.desc()
        )

        order_clauses: list[ColumnElement[Any]] = [primary_order]
        if filters.sort_by == "rating":
            order_clauses.append(Doctor.review_count.desc())
        if filters.sort_by != "id":
            order_clauses.append(Doctor.id.asc())

        paged_stmt = base_stmt.order_by(*order_clauses).offset(filters.offset).limit(filters.limit)
        rows = self._db.execute(paged_stmt).scalars().all()
        return [DoctorPublic.model_validate(row) for row in rows], total

    def get_doctor_by_id(self, doctor_id: int) -> DoctorPublic | None:
        doctor = self._db.get(Doctor, doctor_id)
        if doctor is None:
            return None
        return DoctorPublic.model_validate(doctor)
