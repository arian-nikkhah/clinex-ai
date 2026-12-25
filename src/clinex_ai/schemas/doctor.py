"""Pydantic v2 schemas for doctor ingestion, storage, filtering, and API responses."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, field_validator

from clinex_ai.schemas.common import (
    BaseSchema,
    normalize_text,
    validate_platform_key,
    validate_slug,
)


class DoctorCreate(BaseSchema):
    """Validated input contract for ETL ingestion of a public doctor profile."""

    external_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description=(
            "Unique identifier from the source consultation platform for idempotent upserts."
        ),
    )
    full_name: str = Field(..., min_length=2, max_length=160)
    specialty_slug: str = Field(..., min_length=2, max_length=64)
    bio: str = Field(
        ...,
        min_length=10,
        max_length=5000,
        description="Cleaned biography and clinical focus text used for semantic matching.",
    )
    rating: float = Field(default=0.0, ge=0.0, le=5.0)
    review_count: int = Field(default=0, ge=0)
    is_available: bool = Field(default=True)
    is_online: bool = Field(
        default=False,
        description="Real-time instant consultation availability flag owned by SQL.",
    )
    source_platform: str = Field(default="public_directory", min_length=2, max_length=64)
    profile_url: str | None = Field(default=None, max_length=512)
    metadata_json: dict[str, Any] | None = Field(default=None)

    @field_validator("full_name", "bio", mode="before")
    @classmethod
    def _normalize_persian_fields(cls, value: object) -> object:
        if isinstance(value, str):
            return normalize_text(value)
        return value

    @field_validator("specialty_slug")
    @classmethod
    def _normalize_slug(cls, value: str) -> str:
        return validate_slug(value)

    @field_validator("source_platform")
    @classmethod
    def _normalize_source_platform(cls, value: str) -> str:
        return validate_platform_key(value)

    @field_validator("profile_url", mode="before")
    @classmethod
    def _validate_profile_url(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                return None
            if not cleaned.startswith(("http://", "https://")):
                raise ValueError("profile_url must start with 'http://' or 'https://'.")
            return cleaned
        return value


class DoctorPublic(BaseSchema):
    """Public API schema returned by doctor search and profile endpoints."""

    id: int = Field(..., ge=1)
    external_id: str
    source_platform: str
    full_name: str
    specialty_slug: str
    specialty_name_fa: str | None = None
    bio: str
    rating: float = Field(ge=0.0, le=5.0)
    review_count: int = Field(ge=0)
    is_available: bool
    is_online: bool = Field(default=False)
    profile_url: str | None = None
    metadata_json: dict[str, Any] | None = None


class DoctorFilterParams(BaseSchema):
    """Query parameters for structured doctor filtering and sorting in Phase 1."""

    specialty_slug: str | None = Field(default=None, min_length=2, max_length=64)
    min_rating: float | None = Field(default=None, ge=0.0, le=5.0)
    available_only: bool = Field(default=False)
    online_only: bool = Field(default=False)
    q: str | None = Field(default=None, max_length=200)
    sort_by: Literal["rating", "review_count", "id"] = Field(default="rating")
    sort_order: Literal["asc", "desc"] = Field(default="desc")
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)

    @field_validator("specialty_slug", mode="before")
    @classmethod
    def _normalize_optional_slug(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip().lower()
            return validate_slug(cleaned) if cleaned else None
        return value

    @field_validator("q", mode="before")
    @classmethod
    def _normalize_search_query(cls, value: object) -> object:
        if isinstance(value, str):
            cleaned = normalize_text(value)
            return cleaned or None
        return value
