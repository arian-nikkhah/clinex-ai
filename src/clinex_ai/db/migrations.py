"""Idempotent SQL schema migrations for Phase 2.5 columns and graph-ready tables."""

from __future__ import annotations

from sqlalchemy import Engine, inspect, text

from clinex_ai.db.base import Base


def migrate_phase_2_5_schema(engine: Engine) -> list[str]:
    """Ensure Phase 2.5 tables and columns exist idempotently on an existing database."""
    applied: list[str] = []
    Base.metadata.create_all(bind=engine)

    inspector = inspect(engine)
    dialect = engine.dialect.name
    json_sql_type = (
        "JSONB" if dialect == "postgresql" else ("NVARCHAR(MAX)" if dialect == "mssql" else "JSON")
    )
    bool_false = "FALSE" if dialect == "postgresql" else "0"

    if inspector.has_table("specialties"):
        spec_cols = {c["name"] for c in inspector.get_columns("specialties")}
        if "category" not in spec_cols:
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "ALTER TABLE specialties "
                        "ADD COLUMN category VARCHAR(64) DEFAULT 'neuro_psych'"
                    )
                )
            applied.append("specialties.category")

    if inspector.has_table("doctors"):
        doc_cols = {c["name"] for c in inspector.get_columns("doctors")}
        additions = [
            ("is_online", f"BOOLEAN NOT NULL DEFAULT {bool_false}"),
            ("clinical_card_json", json_sql_type),
            ("enrichment_version", "VARCHAR(64)"),
        ]
        for col_name, col_ddl in additions:
            if col_name not in doc_cols:
                with engine.begin() as conn:
                    conn.execute(text(f"ALTER TABLE doctors ADD COLUMN {col_name} {col_ddl}"))
                applied.append(f"doctors.{col_name}")

    return applied
