"""Relational ORM models for Clinex AI (Phase 1, Step 2)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from clinex_ai.db.base import Base


def _utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Specialty(Base):
    """Dynamic medical specialty catalog (no hardcoded specialty enums)."""

    __tablename__ = "specialties"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    slug: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    name_fa: Mapped[str] = mapped_column(String(120), nullable=False)
    name_en: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    doctors: Mapped[list[Doctor]] = relationship(
        back_populates="specialty",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    triage_sessions: Mapped[list[TriageSession]] = relationship(
        back_populates="recommended_specialty"
    )


class Doctor(Base):
    """Public doctor profile ingested via ETL and served by search/filter APIs."""

    __tablename__ = "doctors"
    __table_args__ = (
        CheckConstraint("rating >= 0.0 AND rating <= 5.0", name="rating_range"),
        CheckConstraint("review_count >= 0", name="review_count_non_negative"),
        Index(
            "ix_doctors_filter_composite",
            "specialty_id",
            "is_available",
            "is_online",
            "rating",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    external_id: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    full_name: Mapped[str] = mapped_column(String(160), nullable=False)
    specialty_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("specialties.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    bio: Mapped[str] = mapped_column(Text, nullable=False)
    rating: Mapped[float] = mapped_column(Float, nullable=False, default=0.0, index=True)
    review_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_online: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    is_available: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    source_platform: Mapped[str] = mapped_column(
        String(64), nullable=False, default="public_directory"
    )
    profile_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    specialty: Mapped[Specialty] = relationship(back_populates="doctors")

    @property
    def specialty_slug(self) -> str:
        """Return related specialty slug for Pydantic schema serialization."""
        return self.specialty.slug


class TriageSession(Base):
    """Skeleton table for conversational intake & triage sessions (used in Phase 3)."""

    __tablename__ = "triage_sessions"
    __table_args__ = (
        CheckConstraint(
            "status IN ('active', 'awaiting_confirmation', 'completed')",
            name="valid_status",
        ),
        CheckConstraint(
            "red_flag_severity IN ('none', 'urgent', 'emergency')",
            name="valid_red_flag_severity",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    initial_complaint: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="active", index=True
    )
    recommended_specialty_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("specialties.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    red_flag_triggered: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    red_flag_severity: Mapped[str] = mapped_column(String(16), nullable=False, default="none")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    recommended_specialty: Mapped[Specialty | None] = relationship(
        back_populates="triage_sessions"
    )
    intake_summary: Mapped[IntakeSummary | None] = relationship(
        back_populates="session",
        uselist=False,
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class IntakeSummary(Base):
    """Skeleton table for patient-approved pre-visit clinical summaries (used in Phase 3)."""

    __tablename__ = "intake_summaries"
    __table_args__ = (
        CheckConstraint(
            "(patient_approved = false AND approved_at IS NULL) "
            "OR (patient_approved = true AND approved_at IS NOT NULL)",
            name="approval_consistency",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("triage_sessions.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    chief_complaint: Mapped[str] = mapped_column(String(500), nullable=False)
    symptom_summary: Mapped[str] = mapped_column(Text, nullable=False)
    clarifying_qa: Mapped[list[dict[str, str]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    red_flag_noted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    patient_approved: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, index=True
    )
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    session: Mapped[TriageSession] = relationship(back_populates="intake_summary")
