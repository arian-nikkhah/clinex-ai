"""Pydantic v2 schemas for doctor ingestion, storage, filtering, and API responses."""

from __future__ import annotations

from pydantic import Field, field_validator

from clinex_ai.schemas.common import BaseSchema, normalize_text


class DoctorCreate(BaseSchema):
    """Validated input contract for ETL ingestion of a public doctor profile."""

    external_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Unique identifier from the source consultation platform for idempotent upserts.",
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
    is_online: bool = Field(default=False)
    is_available: bool = Field(default=True)
    source_platform: str = Field(default="public_directory", min_length=2, max_length=64)
    profile_url: str | None = Field(default=None, max_length=512)

    @field_validator("full_name", "bio")
    @classmethod
    def _normalize_persian_fields(cls, value: str) -> str:
        cleaned = normalize_text(value)
        if not cleaned:
            raise ValueError("Field cannot be empty after normalization.")
        return cleaned

    @field_validator("specialty_slug")
    @classmethod
    def _normalize_slug(cls, value: str) -> str:
        return value.strip().lower()


class DoctorRecord(DoctorCreate):
    """Database-backed doctor record including internal primary key."""

    id: int = Field(..., ge=1)


class DoctorPublic(BaseSchema):
    """Public API schema returned by doctor search and profile endpoints."""

    id: int = Field(..., ge=1)
    full_name: str
    specialty_slug: str
    bio: str
    rating: float = Field(ge=0.0, le=5.0)
    review_count: int = Field(ge=0)
    is_online: bool
    is_available: bool
    profile_url: str | None = None


class DoctorFilterParams(BaseSchema):
    """Query parameters for structured doctor filtering in Phase 1."""

    specialty_slug: str | None = Field(default=None, min_length=2, max_length=64)
    min_rating: float | None = Field(default=None, ge=0.0, le=5.0)
    online_only: bool = Field(default=False)
    available_only: bool = Field(default=False)
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)

    @field_validator("specialty_slug")
    @classmethod
    def _normalize_optional_slug(cls, value: str | None) -> str | None:
        return value.strip().lower() if value else None
