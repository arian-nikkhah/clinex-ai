"""Initial Phase A PostgreSQL schema (4-level triage, memory, graph, telemetry).

Revision ID: 0001_phase_a_initial
Revises: None
Create Date: 2026-12-28
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_phase_a_initial"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _json_type() -> sa.JSON:
    return sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    json_col = _json_type()

    op.create_table(
        "specialties",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("slug", sa.String(length=64), nullable=False),
        sa.Column("name_fa", sa.Unicode(length=120), nullable=False),
        sa.Column("name_en", sa.Unicode(length=120), nullable=False),
        sa.Column(
            "category",
            sa.String(length=64),
            server_default=sa.text("'neuro_psych'"),
            nullable=True,
        ),
        sa.Column("description", sa.UnicodeText(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_specialties"),
        sa.UniqueConstraint("slug", name="uq_specialties_slug"),
    )

    op.create_table(
        "doctors",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("external_id", sa.String(length=128), nullable=False),
        sa.Column("full_name", sa.Unicode(length=160), nullable=False),
        sa.Column("specialty_id", sa.Integer(), nullable=False),
        sa.Column("bio", sa.UnicodeText(), nullable=False),
        sa.Column("rating", sa.Float(), server_default=sa.text("0"), nullable=False),
        sa.Column("review_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("is_available", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column("is_online", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column(
            "source_platform",
            sa.String(length=64),
            server_default=sa.text("'public_directory'"),
            nullable=False,
        ),
        sa.Column("profile_url", sa.String(length=512), nullable=True),
        sa.Column("metadata_json", json_col, nullable=True),
        sa.Column("clinical_card_json", json_col, nullable=True),
        sa.Column("enrichment_version", sa.String(length=64), nullable=True),
        sa.Column("bio_hash", sa.String(length=64), nullable=True),
        sa.Column("embedded_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint("rating >= 0.0 AND rating <= 5.0", name="ck_doctors_rating_range"),
        sa.CheckConstraint("review_count >= 0", name="ck_doctors_review_count_non_negative"),
        sa.ForeignKeyConstraint(
            ["specialty_id"],
            ["specialties.id"],
            name="fk_doctors_specialty_id_specialties",
            ondelete="NO ACTION",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_doctors"),
        sa.UniqueConstraint(
            "source_platform",
            "external_id",
            name="uq_doctors_platform_external_id",
        ),
    )
    op.create_index("ix_doctors_rating", "doctors", ["rating"])
    op.create_index(
        "ix_doctors_filter_composite",
        "doctors",
        ["specialty_id", "is_available", sa.desc("rating")],
    )
    op.create_index("ix_doctors_is_online", "doctors", ["is_online"])

    op.create_table(
        "triage_sessions",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("external_ref", sa.String(length=128), nullable=True),
        sa.Column("initial_complaint", sa.UnicodeText(), nullable=False),
        sa.Column(
            "status",
            sa.String(length=32),
            server_default=sa.text("'active'"),
            nullable=False,
        ),
        sa.Column("recommended_specialty_id", sa.Integer(), nullable=True),
        sa.Column("emergency_level", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("red_flag_triggered", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column(
            "red_flag_severity",
            sa.String(length=16),
            server_default=sa.text("'none'"),
            nullable=False,
        ),
        sa.Column(
            "detected_signals",
            json_col,
            server_default=sa.text("'[]'"),
            nullable=False,
        ),
        sa.Column("clinical_signals_json", json_col, nullable=True),
        sa.Column(
            "medications_state_json",
            json_col,
            server_default=sa.text("'[]'"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('active', 'awaiting_confirmation', 'completed', 'abandoned')",
            name="ck_triage_sessions_valid_status",
        ),
        sa.CheckConstraint(
            "emergency_level >= 0 AND emergency_level <= 3",
            name="ck_triage_sessions_valid_emergency_level",
        ),
        sa.CheckConstraint(
            "red_flag_severity IN ('none', 'soft_screening', 'urgent', 'emergency')",
            name="ck_triage_sessions_valid_red_flag_severity",
        ),
        sa.CheckConstraint(
            "(emergency_level = 0 AND red_flag_triggered = FALSE AND red_flag_severity = 'none')"
            " OR (emergency_level = 1 AND red_flag_triggered = FALSE"
            " AND red_flag_severity = 'soft_screening')"
            " OR (emergency_level = 2 AND red_flag_triggered = TRUE"
            " AND red_flag_severity = 'urgent')"
            " OR (emergency_level = 3 AND red_flag_triggered = TRUE"
            " AND red_flag_severity = 'emergency')",
            name="ck_triage_sessions_red_flag_consistency",
        ),
        sa.ForeignKeyConstraint(
            ["recommended_specialty_id"],
            ["specialties.id"],
            name="fk_triage_sessions_recommended_specialty_id_specialties",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_triage_sessions"),
    )
    op.create_index("ix_triage_sessions_external_ref", "triage_sessions", ["external_ref"])
    op.create_index("ix_triage_sessions_status", "triage_sessions", ["status"])
    op.create_index(
        "ix_triage_sessions_recommended_specialty_id",
        "triage_sessions",
        ["recommended_specialty_id"],
    )
    op.create_index("ix_triage_sessions_created_at", "triage_sessions", ["created_at"])

    op.create_table(
        "triage_messages",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("session_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False),
        sa.Column("content", sa.UnicodeText(), nullable=False),
        sa.Column("options_json", json_col, nullable=True),
        sa.Column("selected_options_json", json_col, nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint("turn_index >= 0", name="ck_triage_messages_turn_index_non_negative"),
        sa.CheckConstraint("role IN ('user', 'assistant', 'system')", name="ck_triage_messages_valid_role"),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["triage_sessions.id"],
            name="fk_triage_messages_session_id_triage_sessions",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_triage_messages"),
        sa.UniqueConstraint("session_id", "turn_index", name="uq_triage_messages_session_turn"),
    )
    op.create_index("ix_triage_messages_session_id", "triage_messages", ["session_id"])

    op.create_table(
        "intake_summaries",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("session_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("chief_complaint", sa.Unicode(length=500), nullable=False),
        sa.Column("symptom_summary", sa.UnicodeText(), nullable=False),
        sa.Column(
            "clarifying_qa",
            json_col,
            server_default=sa.text("'[]'"),
            nullable=False,
        ),
        sa.Column(
            "confirmed_medications_json",
            json_col,
            server_default=sa.text("'[]'"),
            nullable=False,
        ),
        sa.Column("red_flag_noted", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("edited_by_patient", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("patient_approved", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(patient_approved = FALSE AND approved_at IS NULL)"
            " OR (patient_approved = TRUE AND approved_at IS NOT NULL)",
            name="ck_intake_summaries_approval_consistency",
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["triage_sessions.id"],
            name="fk_intake_summaries_session_id_triage_sessions",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_intake_summaries"),
        sa.UniqueConstraint("session_id", name="uq_intake_summaries_session_id"),
    )
    op.create_index("ix_intake_summaries_patient_approved", "intake_summaries", ["patient_approved"])

    op.create_table(
        "clinical_nodes",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("node_key", sa.String(length=128), nullable=False),
        sa.Column("node_type", sa.String(length=32), nullable=False),
        sa.Column("label_en", sa.Unicode(length=255), nullable=False),
        sa.Column("label_fa", sa.Unicode(length=255), nullable=True),
        sa.Column(
            "canonical_ids_json",
            json_col,
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
        sa.Column("source_provenance", sa.String(length=255), nullable=False),
        sa.Column("license_tag", sa.String(length=128), nullable=False),
        sa.Column(
            "review_status",
            sa.String(length=32),
            server_default=sa.text("'pending_clinical_review'"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_clinical_nodes"),
        sa.UniqueConstraint("node_key", name="uq_clinical_nodes_node_key"),
    )
    op.create_index("ix_clinical_nodes_node_type", "clinical_nodes", ["node_type"])

    op.create_table(
        "clinical_edges",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("source_node_id", sa.Integer(), nullable=False),
        sa.Column("target_node_id", sa.Integer(), nullable=False),
        sa.Column("relation_type", sa.String(length=64), nullable=False),
        sa.Column("weight", sa.Float(), server_default=sa.text("1"), nullable=False),
        sa.Column("source_provenance", sa.String(length=255), nullable=False),
        sa.Column("license_tag", sa.String(length=128), nullable=False),
        sa.Column(
            "review_status",
            sa.String(length=32),
            server_default=sa.text("'pending_clinical_review'"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint("weight >= 0.0 AND weight <= 1.0", name="ck_clinical_edges_edge_weight_range"),
        sa.ForeignKeyConstraint(
            ["source_node_id"],
            ["clinical_nodes.id"],
            name="fk_clinical_edges_source_node_id_clinical_nodes",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["target_node_id"],
            ["clinical_nodes.id"],
            name="fk_clinical_edges_target_node_id_clinical_nodes",
            ondelete="NO ACTION",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_clinical_edges"),
        sa.UniqueConstraint(
            "source_node_id",
            "target_node_id",
            "relation_type",
            name="uq_clinical_edges_src_tgt_rel",
        ),
    )
    op.create_index("ix_clinical_edges_source_node_id", "clinical_edges", ["source_node_id"])
    op.create_index("ix_clinical_edges_target_node_id", "clinical_edges", ["target_node_id"])

    op.create_table(
        "telemetry_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("query_hash", sa.String(length=64), nullable=False),
        sa.Column("query_length", sa.Integer(), nullable=False),
        sa.Column("specialty_filter", sa.String(length=64), nullable=True),
        sa.Column("emergency_level", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column(
            "confidence_gate_escalated",
            sa.Boolean(),
            server_default=sa.false(),
            nullable=False,
        ),
        sa.Column(
            "confidence_gate_triggers_json",
            json_col,
            server_default=sa.text("'[]'"),
            nullable=False,
        ),
        sa.Column("fail_open_triggered", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("degraded_mode", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("degraded_reason", sa.String(length=64), nullable=True),
        sa.Column("embedding_cache_hit", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("llm_cache_hit", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("top_score", sa.Float(), nullable=True),
        sa.Column("specialty_margin", sa.Float(), nullable=True),
        sa.Column("result_count", sa.Integer(), nullable=False),
        sa.Column("latency_total_ms", sa.Float(), nullable=False),
        sa.Column(
            "stage_latencies_json",
            json_col,
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
        sa.Column("embedding_model", sa.String(length=128), nullable=False),
        sa.Column("online_llm_model", sa.String(length=128), nullable=True),
        sa.Column("enrichment_version", sa.String(length=64), nullable=True),
        sa.Column("collection_alias", sa.String(length=128), nullable=True),
        sa.CheckConstraint(
            "emergency_level >= 0 AND emergency_level <= 3",
            name="ck_telemetry_events_valid_telemetry_emergency_level",
        ),
        sa.CheckConstraint("query_length >= 0", name="ck_telemetry_events_query_length_non_negative"),
        sa.CheckConstraint("result_count >= 0", name="ck_telemetry_events_result_count_non_negative"),
        sa.CheckConstraint("latency_total_ms >= 0.0", name="ck_telemetry_events_latency_non_negative"),
        sa.PrimaryKeyConstraint("id", name="pk_telemetry_events"),
    )
    op.create_index("ix_telemetry_events_created_at", "telemetry_events", ["created_at"])
    op.create_index("ix_telemetry_events_query_hash", "telemetry_events", ["query_hash"])


def downgrade() -> None:
    op.drop_table("telemetry_events")
    op.drop_table("clinical_edges")
    op.drop_table("clinical_nodes")
    op.drop_table("intake_summaries")
    op.drop_table("triage_messages")
    op.drop_table("triage_sessions")
    op.drop_table("doctors")
    op.drop_table("specialties")
