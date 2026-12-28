"""Pydantic v2 request and response schemas for Phase 2 semantic & hybrid doctor search."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator

from clinex_ai.schemas.clinical import (
    ConfidenceGateResult,
    MedicationCheckResult,
    TriageDecision,
)
from clinex_ai.schemas.common import BaseSchema, normalize_text, validate_slug
from clinex_ai.schemas.doctor import DoctorPublic
from clinex_ai.schemas.safety import SafetyDisclaimer


class DoctorSemanticSearchRequest(BaseSchema):
    """Input payload for layperson complaint semantic & hybrid doctor search."""

    query: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Patient symptom description in layperson Persian or English.",
    )
    specialty_slug: str | None = Field(
        default=None,
        min_length=2,
        max_length=64,
        description="Optional dynamic specialty filter (omit for cross-specialty matching).",
    )
    min_rating: float | None = Field(
        default=None,
        ge=0.0,
        le=5.0,
        description="Optional minimum SQL doctor rating filter.",
    )
    available_only: bool = Field(
        default=False,
        description="When true, return only available doctors.",
    )
    limit: int = Field(default=10, ge=1, le=50)

    @field_validator("query", mode="before")
    @classmethod
    def _clean_query(cls, value: object) -> object:
        if isinstance(value, str):
            return normalize_text(value)
        return value

    @field_validator("specialty_slug", mode="before")
    @classmethod
    def _clean_specialty_slug(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip().lower()
            return validate_slug(cleaned) if cleaned else None
        return value


class ScoreBreakdown(BaseSchema):
    """Transparent component scores used to compute the final hybrid rank."""

    semantic_score: float = Field(ge=0.0, le=1.0)
    rating_score: float = Field(ge=0.0, le=1.0)
    availability_score: float = Field(ge=0.0, le=1.0)
    hybrid_score: float = Field(ge=0.0, le=1.0)


class DoctorSearchMatch(BaseSchema):
    """Single ranked doctor match returned by semantic/hybrid search."""

    doctor: DoctorPublic
    scores: ScoreBreakdown
    match_rationale_fa: str | None = Field(
        default=None,
        description="Non-diagnostic evidence-only rationale citing the doctor's profile.",
    )


class DoctorSemanticSearchResponse(BaseSchema):
    """Response payload for semantic & hybrid doctor matching (includes safety & triage info)."""

    query: str
    normalized_query: str | None = None
    total: int = Field(ge=0)
    emergency_level: Literal[0, 1, 2, 3] = 0
    triage: TriageDecision | None = None
    medication_check: MedicationCheckResult | None = None
    confidence_gate: ConfidenceGateResult | None = None
    fail_open_triggered: bool = False
    degraded_mode: bool = False
    degraded_reason: str | None = None
    cache_status: dict[str, bool] | None = None
    is_out_of_domain: bool = False
    out_of_domain_notice_fa: str | None = None
    disclaimer: SafetyDisclaimer = Field(default_factory=SafetyDisclaimer)
    items: list[DoctorSearchMatch]
