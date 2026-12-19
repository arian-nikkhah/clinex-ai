"""Dynamic specialty schemas (no hardcoded specialty enums in core code)."""

from __future__ import annotations

from pydantic import Field, field_validator

from clinex_ai.schemas.common import BaseSchema, normalize_text, validate_slug


class SpecialtyCreate(BaseSchema):
    """Schema for registering a medical specialty dynamically via ETL or DB seed."""

    slug: str = Field(
        ...,
        min_length=2,
        max_length=64,
        description="URL-safe lowercase identifier, e.g. 'neurology', 'psychiatry', 'psychology'.",
    )
    name_fa: str = Field(..., min_length=2, max_length=120)
    name_en: str = Field(..., min_length=2, max_length=120)
    description: str | None = Field(default=None, max_length=1000)

    @field_validator("slug")
    @classmethod
    def _validate_slug(cls, value: str) -> str:
        return validate_slug(value)

    @field_validator("name_fa", "name_en", mode="before")
    @classmethod
    def _normalize_names(cls, value: object) -> object:
        if isinstance(value, str):
            return normalize_text(value)
        return value

    @field_validator("description", mode="before")
    @classmethod
    def _normalize_description(cls, value: object) -> object:
        if isinstance(value, str):
            cleaned = normalize_text(value)
            return cleaned or None
        return value


class SpecialtyPublic(SpecialtyCreate):
    """Public API representation of a specialty."""

    id: int = Field(..., ge=1)
