"""Relational ORM models for Clinex AI (Phase 1, Step 2)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa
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
    Unicode,
    UnicodeText,
    UniqueConstraint,
    Uuid,
    false,
    func,
    or_,
    true,
)
from sqlalchemy import (
    inspect as sa_inspect,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from clinex_ai.db.base import Base

JSONVariant = JSON().with_variant(JSONB(), "postgresql")
UnicodeTextVariant = UnicodeText().with_variant(Unicode(None), "mssql")


def _utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class Specialty(Base):
    """Dynamic medical specialty catalog (no hardcoded specialty enums)."""

    __tablename__ = "specialties"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    slug: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    name_fa: Mapped[str] = mapped_column(Unicode(120), nullable=False)
    name_en: Mapped[str] = mapped_column(Unicode(120), nullable=False)
    category: Mapped[str | None] = mapped_column(
        String(64), nullable=True, default="neuro_psych", server_default=sa.text("'neuro_psych'")
    )
    description: Mapped[str | None] = mapped_column(UnicodeTextVariant, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
        server_default=func.now(),
    )

    # Delegate delete enforcement directly to DB FK (ON DELETE NO ACTION) without cascading deletes.
    doctors: Mapped[list[Doctor]] = relationship(
        back_populates="specialty", passive_deletes="all"
    )
    triage_sessions: Mapped[list[TriageSession]] = relationship(
        back_populates="recommended_specialty"
    )


class Doctor(Base):
    """Public doctor profile ingested via ETL and served by search/filter/RAG APIs."""

    __tablename__ = "doctors"
    __table_args__ = (
        UniqueConstraint(
            "source_platform", "external_id", name="uq_doctors_platform_external_id"
        ),
        CheckConstraint("rating >= 0.0 AND rating <= 5.0", name="rating_range"),
        CheckConstraint("review_count >= 0", name="review_count_non_negative"),
        Index(
            "ix_doctors_filter_composite",
            "specialty_id",
            "is_available",
            sa.desc("rating"),
        ),
        Index("ix_doctors_is_online", "is_online"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    external_id: Mapped[str] = mapped_column(String(128), nullable=False)
    full_name: Mapped[str] = mapped_column(Unicode(160), nullable=False)
    specialty_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("specialties.id", ondelete="NO ACTION"),
        nullable=False,
    )
    bio: Mapped[str] = mapped_column(UnicodeTextVariant, nullable=False)
    rating: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0, server_default=sa.text("0"), index=True
    )
    review_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=sa.text("0")
    )
    is_available: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )
    is_online: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    source_platform: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        default="public_directory",
        server_default=sa.text("'public_directory'"),
    )
    profile_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSONVariant, nullable=True)
    # Phase 2.5 cleaned clinical card & enrichment provenance
    clinical_card_json: Mapped[dict[str, Any] | None] = mapped_column(JSONVariant, nullable=True)
    enrichment_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # Phase 2 vector-sync tracking (Qdrant idempotent re-indexing)
    bio_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    embedded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
        server_default=func.now(),
    )

    specialty: Mapped[Specialty] = relationship(back_populates="doctors", lazy="joined")

    @property
    def specialty_slug(self) -> str:
        """Return related specialty slug safely without triggering detached lazy-loads."""
        if "specialty" in sa_inspect(self).unloaded:
            raise RuntimeError(
                "Doctor.specialty must be eager-loaded before reading specialty_slug."
            )
        return self.specialty.slug

    @property
    def specialty_name_fa(self) -> str | None:
        """Return Persian specialty display name when specialty is loaded."""
        if "specialty" in sa_inspect(self).unloaded or self.specialty is None:
            return None
        return self.specialty.name_fa


class TriageSession(Base):
    """Conversational intake & 4-level triage session memory table (Phase A / Phase 3)."""

    __tablename__ = "triage_sessions"
    __table_args__ = (
        CheckConstraint(
            "status IN ('active', 'awaiting_confirmation', 'completed', 'abandoned')",
            name="valid_status",
        ),
        CheckConstraint(
            "emergency_level >= 0 AND emergency_level <= 3",
            name="valid_emergency_level",
        ),
        CheckConstraint(
            "red_flag_severity IN ('none', 'soft_screening', 'urgent', 'emergency')",
            name="valid_red_flag_severity",
        ),
        CheckConstraint(
            or_(
                sa.and_(
                    sa.column("emergency_level", Integer) == 0,
                    sa.column("red_flag_triggered", Boolean) == false(),
                    sa.column("red_flag_severity", String(16)) == sa.text("'none'"),
                ),
                sa.and_(
                    sa.column("emergency_level", Integer) == 1,
                    sa.column("red_flag_triggered", Boolean) == false(),
                    sa.column("red_flag_severity", String(16)) == sa.text("'soft_screening'"),
                ),
                sa.and_(
                    sa.column("emergency_level", Integer) == 2,
                    sa.column("red_flag_triggered", Boolean) == true(),
                    sa.column("red_flag_severity", String(16)) == sa.text("'urgent'"),
                ),
                sa.and_(
                    sa.column("emergency_level", Integer) == 3,
                    sa.column("red_flag_triggered", Boolean) == true(),
                    sa.column("red_flag_severity", String(16)) == sa.text("'emergency'"),
                ),
            ),
            name="red_flag_consistency",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    external_ref: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    initial_complaint: Mapped[str] = mapped_column(UnicodeTextVariant, nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="active",
        server_default=sa.text("'active'"),
        index=True,
    )
    recommended_specialty_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("specialties.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    emergency_level: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=sa.text("0")
    )
    red_flag_triggered: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    red_flag_severity: Mapped[str] = mapped_column(
        String(16), nullable=False, default="none", server_default=sa.text("'none'")
    )
    detected_signals: Mapped[list[str]] = mapped_column(
        JSONVariant, nullable=False, default=list, server_default=sa.text("'[]'")
    )
    clinical_signals_json: Mapped[dict[str, Any] | None] = mapped_column(
        JSONVariant, nullable=True
    )
    medications_state_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONVariant, nullable=False, default=list, server_default=sa.text("'[]'")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        server_default=func.now(),
        index=True,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
        server_default=func.now(),
    )

    recommended_specialty: Mapped[Specialty | None] = relationship(
        back_populates="triage_sessions", lazy="joined"
    )
    messages: Mapped[list[TriageMessage]] = relationship(
        back_populates="session",
        order_by="TriageMessage.turn_index",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    intake_summary: Mapped[IntakeSummary | None] = relationship(
        back_populates="session",
        uselist=False,
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    @property
    def session_id(self) -> uuid.UUID:
        """Expose UUID primary key as `session_id` for TriageSessionPublic compatibility."""
        return self.id

    @property
    def recommended_specialty_slug(self) -> str | None:
        """Expose recommended specialty slug for TriageSessionPublic compatibility."""
        if self.recommended_specialty_id is None:
            return None
        if "recommended_specialty" in sa_inspect(self).unloaded:
            raise RuntimeError(
                "TriageSession.recommended_specialty must be eager-loaded before reading "
                "recommended_specialty_slug."
            )
        return self.recommended_specialty.slug if self.recommended_specialty is not None else None


class TriageMessage(Base):
    """Skeleton table for multi-turn conversation & multiple-choice options (Phase 3)."""

    __tablename__ = "triage_messages"
    __table_args__ = (
        UniqueConstraint("session_id", "turn_index", name="uq_triage_messages_session_turn"),
        CheckConstraint("turn_index >= 0", name="turn_index_non_negative"),
        CheckConstraint("role IN ('user', 'assistant', 'system')", name="valid_role"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("triage_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(UnicodeTextVariant, nullable=False)
    options_json: Mapped[list[str] | None] = mapped_column(JSONVariant, nullable=True)
    selected_options_json: Mapped[list[str] | None] = mapped_column(JSONVariant, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, server_default=func.now()
    )

    session: Mapped[TriageSession] = relationship(back_populates="messages")


class IntakeSummary(Base):
    """Skeleton table for patient-approved pre-visit clinical summaries (used in Phase 3)."""

    __tablename__ = "intake_summaries"
    __table_args__ = (
        CheckConstraint(
            or_(
                sa.and_(
                    sa.column("patient_approved", Boolean) == false(),
                    sa.column("approved_at", DateTime(timezone=True)).is_(None),
                ),
                sa.and_(
                    sa.column("patient_approved", Boolean) == true(),
                    sa.column("approved_at", DateTime(timezone=True)).is_not(None),
                ),
            ),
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
    chief_complaint: Mapped[str] = mapped_column(Unicode(500), nullable=False)
    symptom_summary: Mapped[str] = mapped_column(UnicodeTextVariant, nullable=False)
    clarifying_qa: Mapped[list[dict[str, str | list[str]]]] = mapped_column(
        JSONVariant, nullable=False, default=list, server_default=sa.text("'[]'")
    )
    confirmed_medications_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONVariant, nullable=False, default=list, server_default=sa.text("'[]'")
    )
    red_flag_noted: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    edited_by_patient: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    patient_approved: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false(), index=True
    )
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
        server_default=func.now(),
    )

    session: Mapped[TriageSession] = relationship(back_populates="intake_summary")


class ClinicalNode(Base):
    """Graph-ready clinical knowledge entity (portable to Neo4j without schema rewrite)."""

    __tablename__ = "clinical_nodes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    node_key: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    node_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    label_en: Mapped[str] = mapped_column(Unicode(255), nullable=False)
    label_fa: Mapped[str | None] = mapped_column(Unicode(255), nullable=True)
    canonical_ids_json: Mapped[dict[str, str]] = mapped_column(
        JSONVariant, nullable=False, default=dict, server_default=sa.text("'{}'")
    )
    source_provenance: Mapped[str] = mapped_column(String(255), nullable=False)
    license_tag: Mapped[str] = mapped_column(String(128), nullable=False)
    review_status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="pending_clinical_review",
        server_default=sa.text("'pending_clinical_review'"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, server_default=func.now()
    )


class ClinicalEdge(Base):
    """Graph-ready directed clinical relationship between two ClinicalNode records."""

    __tablename__ = "clinical_edges"
    __table_args__ = (
        UniqueConstraint(
            "source_node_id",
            "target_node_id",
            "relation_type",
            name="uq_clinical_edges_src_tgt_rel",
        ),
        CheckConstraint("weight >= 0.0 AND weight <= 1.0", name="edge_weight_range"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_node_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("clinical_nodes.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    target_node_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("clinical_nodes.id", ondelete="NO ACTION"),
        nullable=False,
        index=True,
    )
    relation_type: Mapped[str] = mapped_column(String(64), nullable=False)
    weight: Mapped[float] = mapped_column(
        Float, nullable=False, default=1.0, server_default=sa.text("1")
    )
    source_provenance: Mapped[str] = mapped_column(String(255), nullable=False)
    license_tag: Mapped[str] = mapped_column(String(128), nullable=False)
    review_status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="pending_clinical_review",
        server_default=sa.text("'pending_clinical_review'"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, server_default=func.now()
    )


class TelemetryEvent(Base):
    """PII-free structured operational telemetry for Data Flywheel & SLA monitoring (Phase A)."""

    __tablename__ = "telemetry_events"
    __table_args__ = (
        CheckConstraint(
            "emergency_level >= 0 AND emergency_level <= 3",
            name="valid_telemetry_emergency_level",
        ),
        CheckConstraint("query_length >= 0", name="query_length_non_negative"),
        CheckConstraint("result_count >= 0", name="result_count_non_negative"),
        CheckConstraint("latency_total_ms >= 0.0", name="latency_non_negative"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        server_default=func.now(),
        index=True,
    )
    query_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    query_length: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    specialty_filter: Mapped[str | None] = mapped_column(String(64), nullable=True)
    emergency_level: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=sa.text("0")
    )
    confidence_gate_escalated: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    confidence_gate_triggers_json: Mapped[list[str]] = mapped_column(
        JSONVariant, nullable=False, default=list, server_default=sa.text("'[]'")
    )
    fail_open_triggered: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    degraded_mode: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    degraded_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    embedding_cache_hit: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    llm_cache_hit: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    top_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    specialty_margin: Mapped[float | None] = mapped_column(Float, nullable=True)
    result_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    latency_total_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    stage_latencies_json: Mapped[dict[str, float]] = mapped_column(
        JSONVariant, nullable=False, default=dict, server_default=sa.text("'{}'")
    )
    embedding_model: Mapped[str] = mapped_column(String(128), nullable=False)
    online_llm_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    enrichment_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    collection_alias: Mapped[str | None] = mapped_column(String(128), nullable=True)
