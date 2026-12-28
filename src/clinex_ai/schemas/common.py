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

# Precision Persian ZWNJ restoration (protects medical stems like میگرن/میاستنی/میوپاتی)
_EH_HA_RE = re.compile(
    r"([\u0600-\u06ff]{2,}ه)(ها(?:ی|یی|یم|یت|یش|یمان|یتان|یشان)?)(?![\u0600-\u06ff])"
)
_I_HA_RE = re.compile(
    r"((?:بیماری|نگرانی|نوروپاتی|تصویربرداری|توانمندی|توانایی|وابستگی|سختی|تصمیم\u200c?گیری|بازی))"
    r"(ها(?:ی|یی|یم|یت|یش)?)(?![\u0600-\u06ff])"
)
_MI_VERB_RE = re.compile(
    r"(?<![\u0600-\u06ff])(ن?می)"
    r"(شود|شوم|شوند|شوید|شویم|کند|کنم|کنند|کنید|کنیم|"
    r"توان|توانم|تواند|توانند|توانید|توانیم|"
    r"دهد|دهم|دهند|دهید|دهیم|گیرد|گیرم|گیرند|گیرید|گیریم|"
    r"باشد|باشم|باشند|باشید|باشیم|گردد|گردند|برد|برم|برند|"
    r"یابد|یابند|پردازم|پردازد|پردازیم|پردازند|گذرد|گذارد|گذارم|"
    r"رسد|رساند|دانم|داند|بینم|بیند|خواهم|خواهد|گویم|گوید|"
    r"آید|آورد|زند|شناسد|نماید|نمایم|سازد|کوشم|کشم|پرسد)"
    r"(?![\u0600-\u06ff])"
)
_PARTICIPLE_COPULA_RE = re.compile(
    r"(?<![\u0600-\u06ff])"
    r"(کرده|داشته|شده|بوده|گذرانده|دیده|یافته|گرفته|نموده|پرداخته|آموخته|رسانده|نوشته|رفته|مانده|بسته|داده)"
    r"(ام|ای|است|ایم|اید|اند)(?![\u0600-\u06ff])"
)
_EH_I_ADJ_RE = re.compile(
    r"(?<![\u0600-\u06ff])(حرفه|آینده|دوره|رابطه|مشاوره)(ای)(?![\u0600-\u06ff])"
)
_COMPOUND_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![\u0600-\u06ff])بیشفعالی(?![\u0600-\u06ff])"), "بیش\u200cفعالی"),
    (re.compile(r"(?<![\u0600-\u06ff])بیشفعال(?![\u0600-\u06ff])"), "بیش\u200cفعال"),
    (re.compile(r"(?<![\u0600-\u06ff])اماس(?![\u0600-\u06ff])"), "ام\u200cاس"),
    (re.compile(r"(?<![\u0600-\u06ff])رواندرمانی(?![\u0600-\u06ff])"), "روان\u200cدرمانی"),
    (
        re.compile(r"(?<![\u0600-\u06ff])رواندرمانگر(ی|ان)?(?![\u0600-\u06ff])"),
        "روان\u200cدرمانگر\\1",
    ),
    (re.compile(r"(?<![\u0600-\u06ff])زوجدرمانی(?![\u0600-\u06ff])"), "زوج\u200cدرمانی"),
    (
        re.compile(r"(?<![\u0600-\u06ff])زوجدرمانگر(ی|ان)?(?![\u0600-\u06ff])"),
        "زوج\u200cدرمانگر\\1",
    ),
    (re.compile(r"(?<![\u0600-\u06ff])طرحوارهدرمانی(?![\u0600-\u06ff])"), "طرحواره\u200cدرمانی"),
    (
        re.compile(r"(?<![\u0600-\u06ff])طرحوارهدرمانگر(ی|ان)?(?![\u0600-\u06ff])"),
        "طرحواره\u200cدرمانگر\\1",
    ),
    (re.compile(r"(?<![\u0600-\u06ff])بازیدرمانی(?![\u0600-\u06ff])"), "بازی\u200cدرمانی"),
    (
        re.compile(r"(?<![\u0600-\u06ff])بازیدرمانگر(ی|ان)?(?![\u0600-\u06ff])"),
        "بازی\u200cدرمانگر\\1",
    ),
    (re.compile(r"(?<![\u0600-\u06ff])خانوادهدرمانی(?![\u0600-\u06ff])"), "خانواده\u200cدرمانی"),
    (re.compile(r"(?<![\u0600-\u06ff])گروهدرمانی(?![\u0600-\u06ff])"), "گروه\u200cدرمانی"),
    (re.compile(r"(?<![\u0600-\u06ff])شناختیرفتاری(?![\u0600-\u06ff])"), "شناختی\u200cرفتاری"),
    (re.compile(r"(?<![\u0600-\u06ff])بینفردی(?![\u0600-\u06ff])"), "بین\u200cفردی"),
    (re.compile(r"(?<![\u0600-\u06ff])هیجانمدار(?![\u0600-\u06ff])"), "هیجان\u200cمدار"),
    (re.compile(r"(?<![\u0600-\u06ff])فارغالتحصیل(?![\u0600-\u06ff])"), "فارغ\u200cالتحصیل"),
    (re.compile(r"(?<![\u0600-\u06ff])تصمیمگیری"), "تصمیم\u200cگیری"),
    (re.compile(r"(?<![\u0600-\u06ff])برنامهریزی"), "برنامه\u200cریزی"),
    (re.compile(r"(?<![\u0600-\u06ff])مغزواعصاب(?![\u0600-\u06ff])"), "مغز و اعصاب"),
    (re.compile(r"(?<![\u0600-\u06ff])اعصابوروان(?![\u0600-\u06ff])"), "اعصاب و روان"),
    (re.compile(r"(?<![\u0600-\u06ff])کودکونوجوان(?![\u0600-\u06ff])"), "کودک و نوجوان"),
    (re.compile(r"(?<![\u0600-\u06ff])بهعنوان(?![\u0600-\u06ff])"), "به\u200cعنوان"),
    (re.compile(r"(?<![\u0600-\u06ff])بهصورت(?![\u0600-\u06ff])"), "به\u200cصورت"),
    (re.compile(r"(?<![\u0600-\u06ff])بهویژه(?![\u0600-\u06ff])"), "به\u200cویژه"),
    (re.compile(r"(?<![\u0600-\u06ff])بهطور(?![\u0600-\u06ff])"), "به\u200cطور"),
    (re.compile(r"(?<![\u0600-\u06ff])بهمنظور(?![\u0600-\u06ff])"), "به\u200cمنظور"),
    (re.compile(r"(?<![\u0600-\u06ff])برروانشناسی(?![\u0600-\u06ff])"), "بر روانشناسی"),
)
_PUNCT_SPACING_RE = re.compile(r"([،؛])(?=[\u0600-\u06ffA-Za-z0-9])")


def restore_persian_orthography(value: str) -> str:
    """Restore standard Persian half-spaces (ZWNJ) and comma spacing on glued text."""
    text = value
    for pattern, repl in _COMPOUND_REPLACEMENTS:
        text = pattern.sub(repl, text)
    text = _EH_HA_RE.sub("\\1\u200c\\2", text)
    text = _I_HA_RE.sub("\\1\u200c\\2", text)
    text = _MI_VERB_RE.sub("\\1\u200c\\2", text)
    text = _PARTICIPLE_COPULA_RE.sub("\\1\u200c\\2", text)
    text = _EH_I_ADJ_RE.sub("\\1\u200c\\2", text)
    text = _PUNCT_SPACING_RE.sub("\\1 ", text)
    return text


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
    cleaned = restore_persian_orthography(cleaned)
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


class ReadinessResponse(BaseSchema):
    """Deep readiness probe covering PostgreSQL/SQLite, Qdrant, and Redis (P2-A11)."""

    status: Literal["ready", "degraded", "not_ready"] = "ready"
    service: str
    version: str
    environment: str
    checks: dict[str, Literal["ok", "disabled", "error"]] = Field(default_factory=dict)


class PaginatedResponse(BaseSchema, Generic[T]):
    """Generic paginated response wrapper for list endpoints."""

    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)
    offset: int = Field(ge=0)
    items: list[T]
