"""Shared Pydantic v2 base schemas, slug validation, and Persian text normalization."""

from __future__ import annotations

import html
import re
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CONTROL_CHARS_RE = re.compile(r"[\u200b\u200e\u200f\ufeff]")
_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670\u0640]")
_MULTI_ZWNJ_RE = re.compile(r"\u200c+")
_ZWNJ_SPACE_RE = re.compile(r"\s*\u200c\s*")
_WHITESPACE_RE = re.compile(r"\s+")
_DIGIT_TRANSLATION = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
PLATFORM_RE = re.compile(r"^[a-z0-9]+(?:[-_][a-z0-9]+)*$")


def normalize_text(value: str) -> str:
    """Clean and normalize Persian/Arabic/Latin text for consistent storage and matching."""
    cleaned = _HTML_TAG_RE.sub(" ", value)
    cleaned = html.unescape(cleaned)
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    cleaned = _DIACRITICS_RE.sub("", cleaned)
    cleaned = (
        cleaned.replace("\u064a", "\u06cc")
        .replace("\u0649", "\u06cc")
        .replace("\u0643", "\u06a9")
        .replace("\u0629", "\u0647")
        .translate(_DIGIT_TRANSLATION)
    )
    cleaned = _MULTI_ZWNJ_RE.sub("\u200c", cleaned)
    cleaned = _ZWNJ_SPACE_RE.sub("\u200c", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip(" \t\r\n\u200c")


clean_text = normalize_text


def validate_slug(value: str) -> str:
    """Normalize and validate URL-safe lowercase ASCII slugs."""
    lowered = value.strip().lower()
    if not SLUG_RE.match(lowered):
        raise ValueError("slug must contain only lowercase ASCII letters, digits, and hyphens.")
    return lowered


def validate_platform_key(value: str) -> str:
    """Normalize and validate lowercase source platform identifiers."""
    lowered = value.strip().lower()
    if not PLATFORM_RE.match(lowered):
        raise ValueError(
            "source_platform must contain only lowercase ASCII letters, digits, hyphens, "
            "or underscores."
        )
    return lowered


class BaseSchema(BaseModel):
    """Base schema enforcing strict field contracts and clean whitespace."""

    model_config = ConfigDict(
        from_attributes=True,
        str_strip_whitespace=True,
        extra="forbid",
    )


class HealthResponse(BaseSchema):
    """Standard health check payload."""

    status: Literal["ok", "degraded"] = "ok"
    service: str
    version: str
    environment: str


class PaginatedResponse(BaseSchema, Generic[T]):
    """Generic paginated response wrapper for list endpoints."""

    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)
    offset: int = Field(ge=0)
    items: list[T]
