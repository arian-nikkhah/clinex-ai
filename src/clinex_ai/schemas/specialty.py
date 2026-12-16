"""Dynamic specialty schemas (no hardcoded specialty enums in core code)."""

from __future__ import annotations

import re

from pydantic import Field, field_validator

from clinex_ai.schemas.common import BaseSchema, normalize_text

_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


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
        lowered = value.strip().lower()
        if not _SLUG_RE.match(lowered):
            raise ValueError("slug must contain only lowercase ASCII letters, digits, and hyphens.")
        return lowered

    @field_validator("name_fa", "name_en")
    @classmethod
    def _normalize_names(cls, value: str) -> str:
        return normalize_text(value)


class SpecialtyPublic(SpecialtyCreate):
    """Public API representation of a specialty."""

    id: int = Field(..., ge=1)
