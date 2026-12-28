"""Doctor and specialty repository protocol and SQLAlchemy implementation (Phase 1, Step 4)."""

from __future__ import annotations

from typing import Any, Protocol

from sqlalchemy import ColumnElement, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session, contains_eager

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
        join_specialty = filters.specialty_slug is not None

        if filters.specialty_slug is not None:
            conditions.append(Specialty.slug == filters.specialty_slug)

        if filters.min_rating is not None:
            conditions.append(Doctor.rating >= filters.min_rating)

        if filters.available_only:
            conditions.append(Doctor.is_available.is_(True))

        if filters.online_only:
            conditions.append(Doctor.is_online.is_(True))

        if filters.q is not None:
            zwnj_space_query = filters.q.replace("\u200c", " ")
            space_pattern = f"%{_escape_like(zwnj_space_query)}%"
            zwnj_compact_query = filters.q.replace("\u200c", "")
            compact_pattern = f"%{_escape_like(zwnj_compact_query)}%"

            name_norm_space = func.replace(Doctor.full_name, "\u200c", " ")
            bio_norm_space = func.replace(Doctor.bio, "\u200c", " ")
            name_norm_compact = func.replace(Doctor.full_name, "\u200c", "")
            bio_norm_compact = func.replace(Doctor.bio, "\u200c", "")

            conditions.append(
                or_(
                    name_norm_space.ilike(space_pattern, escape="\\"),
                    bio_norm_space.ilike(space_pattern, escape="\\"),
                    name_norm_compact.ilike(compact_pattern, escape="\\"),
                    bio_norm_compact.ilike(compact_pattern, escape="\\"),
                )
            )

        count_stmt = select(func.count(Doctor.id))
        if join_specialty:
            count_stmt = count_stmt.join(Doctor.specialty)
        if conditions:
            count_stmt = count_stmt.where(*conditions)
        total = int(self._db.execute(count_stmt).scalar_one())

        base_stmt = select(Doctor)
        if join_specialty:
            base_stmt = base_stmt.join(Doctor.specialty).options(
                contains_eager(Doctor.specialty)
            )
        if conditions:
            base_stmt = base_stmt.where(*conditions)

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

        paged_stmt = (
            base_stmt.order_by(*order_clauses).offset(filters.offset).limit(filters.limit)
        )
        rows = self._db.execute(paged_stmt).scalars().all()
        return [DoctorPublic.model_validate(row) for row in rows], total

    def get_doctor_by_id(self, doctor_id: int) -> DoctorPublic | None:
        doctor = self._db.get(Doctor, doctor_id)
        if doctor is None:
            return None
        return DoctorPublic.model_validate(doctor)


class AsyncDoctorRepositoryProtocol(Protocol):
    """Async repository contract decoupled from any specific SQL engine."""

    async def list_specialties(self) -> list[SpecialtyPublic]: ...

    async def list_doctors(self, filters: DoctorFilterParams) -> tuple[list[DoctorPublic], int]: ...

    async def get_doctor_by_id(self, doctor_id: int) -> DoctorPublic | None: ...


class AsyncSQLAlchemyDoctorRepository:
    """Async SQLAlchemy repository backed by `AsyncSession` (`asyncpg` / `aiosqlite`)."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def list_specialties(self) -> list[SpecialtyPublic]:
        stmt = select(Specialty).order_by(Specialty.id.asc())
        rows = (await self._db.execute(stmt)).scalars().all()
        return [SpecialtyPublic.model_validate(row) for row in rows]

    async def list_doctors(self, filters: DoctorFilterParams) -> tuple[list[DoctorPublic], int]:
        conditions: list[ColumnElement[bool]] = []
        join_specialty = filters.specialty_slug is not None

        if filters.specialty_slug is not None:
            conditions.append(Specialty.slug == filters.specialty_slug)

        if filters.min_rating is not None:
            conditions.append(Doctor.rating >= filters.min_rating)

        if filters.available_only:
            conditions.append(Doctor.is_available.is_(True))

        if filters.online_only:
            conditions.append(Doctor.is_online.is_(True))

        if filters.q is not None:
            zwnj_space_query = filters.q.replace("\u200c", " ")
            space_pattern = f"%{_escape_like(zwnj_space_query)}%"
            zwnj_compact_query = filters.q.replace("\u200c", "")
            compact_pattern = f"%{_escape_like(zwnj_compact_query)}%"

            name_norm_space = func.replace(Doctor.full_name, "\u200c", " ")
            bio_norm_space = func.replace(Doctor.bio, "\u200c", " ")
            name_norm_compact = func.replace(Doctor.full_name, "\u200c", "")
            bio_norm_compact = func.replace(Doctor.bio, "\u200c", "")

            conditions.append(
                or_(
                    name_norm_space.ilike(space_pattern, escape="\\"),
                    bio_norm_space.ilike(space_pattern, escape="\\"),
                    name_norm_compact.ilike(compact_pattern, escape="\\"),
                    bio_norm_compact.ilike(compact_pattern, escape="\\"),
                )
            )

        count_stmt = select(func.count(Doctor.id))
        if join_specialty:
            count_stmt = count_stmt.join(Doctor.specialty)
        if conditions:
            count_stmt = count_stmt.where(*conditions)
        total = int((await self._db.execute(count_stmt)).scalar_one())

        base_stmt = select(Doctor)
        if join_specialty:
            base_stmt = base_stmt.join(Doctor.specialty).options(contains_eager(Doctor.specialty))
        if conditions:
            base_stmt = base_stmt.where(*conditions)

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

        paged_stmt = (
            base_stmt.order_by(*order_clauses).offset(filters.offset).limit(filters.limit)
        )
        rows = (await self._db.execute(paged_stmt)).scalars().all()
        return [DoctorPublic.model_validate(row) for row in rows], total

    async def get_doctor_by_id(self, doctor_id: int) -> DoctorPublic | None:
        doctor = await self._db.get(Doctor, doctor_id)
        if doctor is None:
            return None
        return DoctorPublic.model_validate(doctor)
