"""Add PostgreSQL `clinex_set_updated_at()` function and 4 BEFORE UPDATE triggers.

Aligns Alembic migrations with `src/clinex_ai/db/schema.sql` (P2-A13). No-op on SQLite.

Revision ID: 0002_phase_a_triggers
Revises: 0001_phase_a_initial
Create Date: 2026-12-28
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0002_phase_a_triggers"
down_revision: str | None = "0001_phase_a_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLES: tuple[str, ...] = (
    "specialties",
    "doctors",
    "triage_sessions",
    "intake_summaries",
)


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    op.execute(
        """
        CREATE OR REPLACE FUNCTION clinex_set_updated_at()
        RETURNS TRIGGER AS $$
        BEGIN
            NEW.updated_at = NOW();
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    for table in _TABLES:
        trg = f"trg_{table}_updated_at"
        op.execute(f"DROP TRIGGER IF EXISTS {trg} ON {table};")
        op.execute(
            f"""
            CREATE TRIGGER {trg}
                BEFORE UPDATE ON {table}
                FOR EACH ROW EXECUTE FUNCTION clinex_set_updated_at();
            """
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    for table in reversed(_TABLES):
        op.execute(f"DROP TRIGGER IF EXISTS trg_{table}_updated_at ON {table};")
    op.execute("DROP FUNCTION IF EXISTS clinex_set_updated_at();")
