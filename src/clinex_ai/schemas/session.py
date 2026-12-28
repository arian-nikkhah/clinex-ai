"""Intake session and patient-approved pre-visit summary schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import Field, field_validator, model_validator

from clinex_ai.schemas.common import BaseSchema, normalize_text


class TriageSessionCreate(BaseSchema):
    """Input payload to start a new intake session."""

    initial_complaint: str = Field(..., min_length=3, max_length=2000)
    external_ref: str | None = Field(default=None, max_length=128)

    @field_validator("initial_complaint", mode="before")
    @classmethod
    def _normalize_complaint(cls, value: object) -> object:
        if isinstance(value, str):
            return normalize_text(value)
        return value

    @field_validator("external_ref", mode="before")
    @classmethod
    def _normalize_external_ref(cls, value: object) -> object:
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned or None
        return value


class ConfirmedMedicationItem(BaseSchema):
    """Patient-confirmed medication entry eligible for final pre-visit intake summary."""

    canonical_generic: str = Field(min_length=1, max_length=200)
    matched_name: str = Field(min_length=1, max_length=200)
    atc_code: str | None = Field(default=None, max_length=32)
    dose: str | None = Field(default=None, max_length=128)
    duration: str | None = Field(default=None, max_length=128)
    requires_confirmation: Literal[True] = True
    confirmed_by_patient: Literal[True] = True


class TriageSessionPublic(BaseSchema):
    """Public state of a patient intake session (Phase A 4-level triage & memory ready)."""

    session_id: UUID
    status: Literal["active", "awaiting_confirmation", "completed", "abandoned"] = "active"
    recommended_specialty_slug: str | None = None
    emergency_level: Literal[0, 1, 2, 3] = 0
    red_flag_triggered: bool = False
    red_flag_severity: Literal["none", "soft_screening", "urgent", "emergency"] = "none"
    clinical_signals_json: dict[str, Any] | None = None
    medications_state_json: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime


class IntakeSummaryDraft(BaseSchema):
    """Editable pre-visit clinical summary awaiting explicit patient approval."""

    session_id: UUID
    chief_complaint: str = Field(..., min_length=3, max_length=500)
    symptom_summary: str = Field(..., min_length=10, max_length=3000)
    clarifying_qa: list[dict[str, str | list[str]]] = Field(default_factory=list)
    confirmed_medications_json: list[ConfirmedMedicationItem] = Field(default_factory=list)
    red_flag_noted: bool = False
    edited_by_patient: bool = False
    patient_approved: bool = False

    @field_validator("chief_complaint", "symptom_summary", mode="before")
    @classmethod
    def _normalize_summary_text(cls, value: object) -> object:
        if isinstance(value, str):
            return normalize_text(value)
        return value

    @field_validator("clarifying_qa", mode="before")
    @classmethod
    def _normalize_clarifying_qa(cls, value: object) -> object:
        if not isinstance(value, list):
            return value
        normalized_items: list[object] = []
        for item in value:
            if not isinstance(item, dict):
                normalized_items.append(item)
                continue
            cleaned_entry: dict[object, object] = {}
            for k, v in item.items():
                key = normalize_text(k) if isinstance(k, str) else k
                if isinstance(v, str):
                    cleaned_entry[key] = normalize_text(v)
                elif isinstance(v, list):
                    cleaned_entry[key] = [
                        normalize_text(opt) if isinstance(opt, str) else opt for opt in v
                    ]
                else:
                    cleaned_entry[key] = v
            normalized_items.append(cleaned_entry)
        return normalized_items


class IntakeSummaryRecord(IntakeSummaryDraft):
    """Persisted summary that can only be finalized once approved by the patient."""

    approved_at: datetime | None = None

    @model_validator(mode="after")
    def _validate_approval_consistency(self) -> IntakeSummaryRecord:
        if self.patient_approved and self.approved_at is None:
            raise ValueError("approved_at is required when patient_approved is True.")
        if not self.patient_approved and self.approved_at is not None:
            raise ValueError("approved_at must be None when patient_approved is False.")
        return self
