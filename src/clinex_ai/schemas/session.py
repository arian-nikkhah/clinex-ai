"""Intake session and patient-approved pre-visit summary schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import Field, model_validator

from clinex_ai.schemas.common import BaseSchema, normalize_text


class TriageSessionCreate(BaseSchema):
    """Input payload to start a new intake session."""

    initial_complaint: str = Field(..., min_length=3, max_length=2000)

    def normalized_complaint(self) -> str:
        return normalize_text(self.initial_complaint)


class TriageSessionPublic(BaseSchema):
    """Public state of a patient intake session."""

    session_id: UUID
    status: Literal["active", "awaiting_confirmation", "completed"] = "active"
    recommended_specialty_slug: str | None = None
    created_at: datetime


class IntakeSummaryDraft(BaseSchema):
    """Editable pre-visit clinical summary awaiting explicit patient approval."""

    session_id: UUID
    chief_complaint: str = Field(..., min_length=3, max_length=500)
    symptom_summary: str = Field(..., min_length=10, max_length=3000)
    clarifying_qa: list[dict[str, str]] = Field(default_factory=list)
    red_flag_noted: bool = False
    patient_approved: bool = False


class IntakeSummaryRecord(IntakeSummaryDraft):
    """Persisted summary that can only be finalized once approved by the patient."""

    approved_at: datetime | None = None

    @model_validator(mode="after")
    def _validate_approval_consistency(self) -> "IntakeSummaryRecord":
        if self.patient_approved and self.approved_at is None:
            raise ValueError("approved_at is required when patient_approved is True.")
        if not self.patient_approved and self.approved_at is not None:
            raise ValueError("approved_at must be None when patient_approved is False.")
        return self
