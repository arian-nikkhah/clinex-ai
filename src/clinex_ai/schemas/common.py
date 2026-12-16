"""Shared Pydantic v2 base schemas and response envelopes."""

from __future__ import annotations

import re
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(value: str) -> str:
    """Normalize Persian/Arabic/Latin whitespace and standardize common Persian characters."""
    cleaned = value.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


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
