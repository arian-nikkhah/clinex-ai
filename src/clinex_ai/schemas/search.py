"""Pydantic v2 request and response schemas for Phase 2 semantic & hybrid doctor search."""

from __future__ import annotations

from pydantic import Field, field_validator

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


class DoctorSemanticSearchResponse(BaseSchema):
    """Response payload for semantic & hybrid doctor matching (includes safety disclaimer)."""

    query: str
    total: int = Field(ge=0)
    disclaimer: SafetyDisclaimer = Field(default_factory=SafetyDisclaimer)
    items: list[DoctorSearchMatch]
