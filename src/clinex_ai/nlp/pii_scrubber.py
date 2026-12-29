"""Fast deterministic CPU scrubber for Iranian patient PII on outbound cloud payloads."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

PIIRedactionKind = Literal["phone", "national_id", "card", "email", "handle", "name"]

_DIGIT_NORM_TABLE = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

_PLACEHOLDERS: dict[PIIRedactionKind, str] = {
    "phone": "[PHONE_REDACTED]",
    "national_id": "[NATIONAL_ID_REDACTED]",
    "card": "[CARD_REDACTED]",
    "email": "[EMAIL_REDACTED]",
    "handle": "[HANDLE_REDACTED]",
    "name": "[NAME_REDACTED]",
}

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s،,;؛()<>\"']+", re.IGNORECASE)
_HANDLE_RE = re.compile(r"(?<![A-Za-z0-9._%+\-])@[A-Za-z][A-Za-z0-9._]{2,30}\b")
_CARD_RE = re.compile(r"(?<!\d)\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{4}(?!\d)")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+98|0098|0)(?:[\s\-]?\d){10}(?!\d)")
_LABELED_NID_RE = re.compile(
    r"(?:کد\s*ملی|کدملی)\s*[:：\-]?\s*(\d{3}[\s\-]?\d{6}[\s\-]?\d|\d{10})(?!\d)"
)
_STANDALONE_NID_RE = re.compile(r"(?<!\d)(\d{10})(?!\d)")
_LABELED_NAME_RE = re.compile(
    r"(?:نام\s+و\s+نام\s+خانوادگی|نام\s+خانوادگی|اسم\s+و\s+فامیل)\s*[:：\-]\s*"
    r"([^\n،,;؛:.!?؟\d]{2,40})"
)
_SELF_ID_NAME_RE = re.compile(
    r"(?:اسم\s+من|نام\s+من|اسمم)\s+"
    r"((?:(?!هستم\b|هست\b|است\b|می\u200c?باشم\b|دارم\b|بودم\b)[\u0600-\u06FF\u200c]+)"
    r"(?:\s+(?!هستم\b|هست\b|است\b|می\u200c?باشم\b|دارم\b|بودم\b)[\u0600-\u06FF\u200c]+){0,2})"
    r"(?=\s+(?:هستم|هست|است|می\u200c?باشم|دارم|بودم|و|از|با|که)|[\n،,;؛:.!?؟]|$)"
)
_BANDEH_NAME_RE = re.compile(
    r"(?<![\u0600-\u06FF])بنده\s+"
    r"([\u0600-\u06FF\u200c]+(?:\s+[\u0600-\u06FF\u200c]+){0,2})"
    r"\s+(?:هستم|می\u200c?باشم)(?![\u0600-\u06FF])"
)

# Guard against redacting common clinical/symptom terms in overly brief self-ID phrases
_NON_NAME_CLINICAL_TOKENS: frozenset[str] = frozenset(
    {
        "سردرد",
        "میگرن",
        "سرگیجه",
        "اضطراب",
        "افسردگی",
        "افسرده",
        "پانیک",
        "تشنج",
        "صرع",
        "وسواس",
        "بی‌خوابی",
        "بیخوابی",
        "خواب",
        "بیمار",
        "نگران",
        "خسته",
        "عصبانی",
        "مضطرب",
        "قرص",
        "دارو",
        "دکتر",
        "پزشک",
        "مشاور",
        "روانشناس",
        "روانپزشک",
        "سالم",
        "خوب",
        "بد",
        "درد",
        "دچار",
        "آدم",
        "انسانی",
        "کسی",
    }
)


@dataclass(frozen=True, slots=True)
class PIIRedaction:
    """Span metadata for a single redacted PII occurrence (never stores raw PII)."""

    kind: PIIRedactionKind
    placeholder: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class PIIScrubResult:
    """Output of deterministic Iranian patient PII scrubbing."""

    scrubbed_text: str
    redactions: tuple[PIIRedaction, ...] = ()
    pii_detected: bool = False
    counts_by_type: dict[str, int] = field(default_factory=dict)


def _is_valid_iranian_national_id(digits: str) -> bool:
    """Validate a 10-digit Iranian National ID using the official mod-11 checksum."""
    if len(digits) != 10 or not digits.isdigit():
        return False
    if len(set(digits)) == 1:
        return False
    check = int(digits[9])
    weighted_sum = sum(int(digits[idx]) * (10 - idx) for idx in range(9))
    remainder = weighted_sum % 11
    return check == remainder if remainder < 2 else check == (11 - remainder)


def _is_valid_phone_digits(raw_match: str) -> bool:
    digits = (
        raw_match.translate(_DIGIT_NORM_TABLE)
        .replace("+", "")
        .replace(" ", "")
        .replace("-", "")
    )
    if digits.startswith("0098"):
        return len(digits) == 14 and digits[4] in "123456789"
    if digits.startswith("98"):
        return len(digits) == 12 and digits[2] in "123456789"
    if digits.startswith("0"):
        return len(digits) == 11 and digits[1] in "123456789"
    return False


def _looks_like_name_span(candidate: str) -> bool:
    words = [w.strip() for w in candidate.split() if w.strip()]
    if not words or len(words) > 3:
        return False
    if words[0] in _NON_NAME_CLINICAL_TOKENS:
        return False
    return len(words[0]) >= 2


def _overlaps(start: int, end: int, occupied: list[tuple[int, int]]) -> bool:
    return any(start < occ_end and end > occ_start for occ_start, occ_end in occupied)


def scrub_patient_pii(text: str) -> PIIScrubResult:
    """Scrub Iranian patient PII deterministically on CPU (<2ms) without logging raw text.

    Preserves symptoms, medications, doses, ages, and durations untouched.
    Never stores raw PII strings inside ``PIIRedaction``.
    """
    if not text or not text.strip():
        return PIIScrubResult(
            scrubbed_text=text,
            redactions=(),
            pii_detected=False,
            counts_by_type={},
        )

    # Length-preserving digit normalization ensures match spans map 1:1 to `text`.
    norm = text.translate(_DIGIT_NORM_TABLE)
    found: list[PIIRedaction] = []
    occupied: list[tuple[int, int]] = []

    def _add(kind: PIIRedactionKind, start: int, end: int) -> None:
        if start >= end or _overlaps(start, end, occupied):
            return
        occupied.append((start, end))
        found.append(
            PIIRedaction(
                kind=kind,
                placeholder=_PLACEHOLDERS[kind],
                start=start,
                end=end,
            )
        )

    # 1. Emails, URLs, and social handles (highest structural specificity)
    for m in _EMAIL_RE.finditer(norm):
        _add("email", m.start(), m.end())
    for m in _URL_RE.finditer(norm):
        _add("handle", m.start(), m.end())
    for m in _HANDLE_RE.finditer(norm):
        _add("handle", m.start(), m.end())

    # 2. 16-digit Iranian bank card numbers (must precede phone/NID spans)
    for m in _CARD_RE.finditer(norm):
        digits = m.group(0).replace(" ", "").replace("-", "")
        if len(digits) == 16 and digits.isdigit():
            _add("card", m.start(), m.end())

    # 3. Iranian mobile & landline numbers (Persian/Arabic/Latin digits)
    for m in _PHONE_RE.finditer(norm):
        if _is_valid_phone_digits(m.group(0)):
            _add("phone", m.start(), m.end())

    # 4. Iranian National ID (explicitly labeled OR mod-11 checksum validated)
    for m in _LABELED_NID_RE.finditer(norm):
        _add("national_id", m.start(1), m.end(1))
    for m in _STANDALONE_NID_RE.finditer(norm):
        digits = m.group(1)
        if _is_valid_iranian_national_id(digits):
            _add("national_id", m.start(1), m.end(1))

    # 5. Conservative explicit self-identification / labeled name spans
    for pattern in (_LABELED_NAME_RE, _SELF_ID_NAME_RE, _BANDEH_NAME_RE):
        for m in pattern.finditer(text):
            raw_name = m.group(1).strip()
            if _looks_like_name_span(raw_name):
                leading_ws = len(m.group(1)) - len(m.group(1).lstrip())
                trailing_ws = len(m.group(1)) - len(m.group(1).rstrip())
                _add("name", m.start(1) + leading_ws, m.end(1) - trailing_ws)

    if not found:
        return PIIScrubResult(
            scrubbed_text=text,
            redactions=(),
            pii_detected=False,
            counts_by_type={},
        )

    found.sort(key=lambda r: r.start)
    pieces: list[str] = []
    counts: dict[str, int] = {}
    cursor = 0
    for item in found:
        pieces.append(text[cursor : item.start])
        pieces.append(item.placeholder)
        cursor = item.end
        counts[item.kind] = counts.get(item.kind, 0) + 1
    pieces.append(text[cursor:])

    return PIIScrubResult(
        scrubbed_text="".join(pieces),
        redactions=tuple(found),
        pii_detected=True,
        counts_by_type=counts,
    )
