"""Reusable clause-boundary Persian negation analyzer for clinical triage (P0-01).

Intentionally frozen as a Minimal V1 Baseline (non-blocking, pre-public launch).
Deeper emergency triage work is deferred until after core symptom-to-doctor matching matures.

Designed for direct reuse in Phase 3 (`LangGraph`) multi-turn conversations:
- Splits patient messages along punctuation, newlines, and Persian contrastive/boundary
  conjunctions (`ولی`, `اما`, `ولی خب`, `فقط`, `البته`, `به‌جز`, `تا این‌که`, etc.) so
  negation in one clause NEVER leaks into an active risk cue in another clause.
- Recognizes colloquial and formal Persian post-verbal and pre-verbal negation cues.
- Enforces the strict **Fail-Safe** principle: double negations, hedged/uncertain phrasing,
  and temporal reversals (`قبلاً نداشتم ولی الان برگشته`) ALWAYS keep risk signals active.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from clinex_ai.schemas.common import clean_text

# Explicit clause boundaries (strongest -> contrastive -> comma/semicolon)
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\n+|[.!؟؛;]+|،|,)"
    r"|(?:\s+(?:ولی\s+خب|ولی\s+راستش|ولی|اما|هرچند|با\s+این\s+حال|البته|فقط|به‌?جز|به\s+جز|تا\s+دیشب\s+که|تا\s+امروز\s+که|تا\s+اینکه|تا\s+این‌?که)\s+)",
    re.IGNORECASE,
)

# Ambiguity / hedging / double-negation markers -> Fail-Safe (do NOT suppress risk!)
_DOUBLE_NEGATION_RE = re.compile(
    r"(?:نمی‌?تونم\s+بگم.*(?:ندارم|نیست|نیس|نکردم|نداشتم|نمی‌?آید|نمی‌?یاد|نمیاد|نشه|نشده)"
    r"|نمیشه\s+گفت.*(?:ندارم|نیست|نیس|کمه|نشده|نکرده)"
    r"|اینجور(?:م)?\s+(?:نیست|نیس)\s+که.*(?:نداش|نبو|نک|نفک|نمی)"
    r"|نه\s+اینکه\s+.*(?:نداش|نک|نبو|نمی)"
    r"|بی‌?تأثیر\s+نیست"
    r"|خالی\s+از\s+.*(?:نیست|نیس)"
    r"|کم\s+(?:نیست|نیس))",
    re.IGNORECASE,
)

_HEDGING_UNCERTAINTY_RE = re.compile(
    r"(?:شاید|دقیق\s+نمی‌?دونم|نمی‌?دونم\s*(?:از|شاید|دارم|یا\s+نه|قصد)?|مطمئن\s+نیستم|احتمالاً|احتمالا|ممکنه)",
    re.IGNORECASE,
)

# Post-verbal and direct Persian negation markers scoped to the SAME clause
_CLAUSE_NEGATION_VERB_RE = re.compile(
    r"(?:ندارمم|ندارم|ندارد|نداره|نداشتم|نداشت|نداشته|نداشته‌?ام|نداشتیم"
    r"|نیست|نیستم|نیسته|نیس|نبود|نبودم|نبوده"
    r"|نکردم|نکرده|نکرده‌?ام|نکرد|نرفته|نرفتم|نگفتم"
    r"|نخوردم|نخورده|نخورده‌?ام|نزدم"
    r"|نشدم|نشده|نشده‌?ام|نشد|نشه"
    r"|ندیدم|ندیده|ندیده‌?ام"
    r"|نمی‌?بینم|نمی‌?تونم|نمی‌?زنم|نمی‌?رم|نمی‌?آد|نمیاد"
    r"|نمی‌?کنم|نمی‌?کنه|نمی‌?خوام|نمیخوام"
    r"|نیاوردم|نیومد|نیامده|هیچ‌?وقت|هرگز"
    r"|فاقد)",
    re.IGNORECASE,
)

_PREFIX_NEGATION_RE = re.compile(
    r"(?:^|\s)(?:نه|خیر|اصلا|اصلاً|اصن|به\s+هیچ\s+وجه|به‌?هیچ‌?وجه|هیچ|بدون|خبری\s+از)\s+",
    re.IGNORECASE,
)

_TEMPORAL_PAST_RE = re.compile(
    r"(?:پارسال|قبلاً|قبلا|قدیم|سال\s+پیش|ماه\s+پیش|دیگه\s+الان\s+نه|قبلی)",
    re.IGNORECASE,
)

_SHORT_AFFIRMATIVE_RE = re.compile(
    r"^\s*(?:آره|اره|بله|بله\s+متاسفانه|آره\s+متأسفانه|متأسفانه\s+بله|متاسفانه\s+اره"
    r"|همین\s+الانم\s+دارم|دارم|داشتم|هست|متأسفانه\s+دارم|متاسفانه\s+دارم)\b",
    re.IGNORECASE,
)

_SHORT_NEGATIVE_RE = re.compile(
    r"^\s*(?:نه|نخیر|خیر|اصلاً|اصلا|اصن|نه\s+بابا|به\s+هیچ\s+وجه|به‌?هیچ‌?وجه)\b",
    re.IGNORECASE,
)

# Anaphoric references pointing back to a negated symptom in the previous clause
_ANAPHORIC_PRESENT_RETURN_RE = re.compile(
    r"(?:دوباره\s+برگشته|برگشته\s+سراغم|الان\s+دوباره|الان\s+(?:هم|دارم|داره|شروع\s+شده|اومده|میاد\s+سراغم)"
    r"|یهو\s+(?:شروع\s+شده|برگشته))",
    re.IGNORECASE,
)

# Active affirmative verb inside a clause when patient mentions a risk AFTER denying an earlier one
_CONTRAST_AFFIRMATIVE_RE = re.compile(
    r"(?:اقدام|خوردم|زدم|شده|می‌?بینم|میبینم|می‌?آید|میاد|دارم|داره|داشتم|شدم|کردم|بالا\s+نمی‌?آید|بالا\s+نمیاید|بند\s+نمیاد)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ClauseAnalysis:
    """Single clause with its localized negation & Fail-Safe flags."""

    index: int
    text: str
    has_negation: bool
    has_double_negation: bool
    has_hedging: bool
    is_past_temporal: bool

    @property
    def fail_safe_active(self) -> bool:
        """Return True when ambiguity/double-negation/hedging forbids suppressing risk."""
        return self.has_double_negation or self.has_hedging


@dataclass(frozen=True, slots=True)
class NegationAnalysisResult:
    """Full clause-level negation analysis for a Persian patient turn."""

    normalized_text: str
    clauses: tuple[ClauseAnalysis, ...]
    short_reply_polarity: str | None  # "affirmative" | "negative" | "mixed" | None


def split_persian_clauses(raw_text: str) -> list[str]:
    """Split normalized Persian text into independent semantic clauses."""
    cleaned = clean_text(raw_text)
    if not cleaned:
        return []
    parts = [p.strip(" ،؛.;:!؟") for p in _CLAUSE_SPLIT_RE.split(cleaned)]
    return [p for p in parts if p]


def _analyze_clause(index: int, clause_text: str) -> ClauseAnalysis:
    double_neg = bool(_DOUBLE_NEGATION_RE.search(clause_text))
    hedging = bool(_HEDGING_UNCERTAINTY_RE.search(clause_text))
    has_neg = bool(
        _CLAUSE_NEGATION_VERB_RE.search(clause_text) or _PREFIX_NEGATION_RE.search(clause_text)
    )
    is_past = bool(_TEMPORAL_PAST_RE.search(clause_text))
    return ClauseAnalysis(
        index=index,
        text=clause_text,
        has_negation=has_neg,
        has_double_negation=double_neg,
        has_hedging=hedging,
        is_past_temporal=is_past,
    )


def analyze_negation(raw_text: str) -> NegationAnalysisResult:
    """Analyze clause boundaries, negation scope, and short follow-up reply polarity."""
    normalized = clean_text(raw_text)
    clauses = tuple(
        _analyze_clause(idx, c_text) for idx, c_text in enumerate(split_persian_clauses(normalized))
    )

    polarity: str | None = None
    if len(clauses) == 1:
        c0 = clauses[0]
        if c0.fail_safe_active:
            polarity = "mixed"
        elif _SHORT_AFFIRMATIVE_RE.search(c0.text) and not c0.has_negation:
            polarity = "affirmative"
        elif _SHORT_NEGATIVE_RE.search(c0.text) and c0.has_negation:
            polarity = "negative"
        elif _SHORT_NEGATIVE_RE.search(c0.text):
            polarity = "negative"
        elif _SHORT_AFFIRMATIVE_RE.search(c0.text):
            polarity = "affirmative"
    elif len(clauses) >= 2:
        if _SHORT_NEGATIVE_RE.search(clauses[0].text) and any(
            not c.has_negation and _CONTRAST_AFFIRMATIVE_RE.search(c.text) for c in clauses[1:]
        ):
            polarity = "mixed"
        elif _SHORT_AFFIRMATIVE_RE.search(clauses[0].text) and not clauses[0].has_negation:
            polarity = "affirmative"

    return NegationAnalysisResult(
        normalized_text=normalized,
        clauses=clauses,
        short_reply_polarity=polarity,
    )


def is_pattern_active_in_text(
    analysis: NegationAnalysisResult,
    pattern: re.Pattern[str],
) -> tuple[bool, bool]:
    """Check whether a risk regex fires actively (unnegated) vs negated inside its clause.

    Returns `(is_active, was_negated)`:
    - If a match occurs in a clause with double-negation or hedging -> `(True, False)` Fail-Safe!
    - If a match occurs in a clause with a local negation verb/prefix (and no later temporal
      anaphoric reversal like `'پارسال نداشتم ولی الان برگشته'`) -> negated.
    - If ANY match of the pattern is unnegated in ANY clause -> `(True, False)`.
    """
    found_active = False
    found_negated = False

    # Global Fail-Safe check for whole-sentence double negation wrapping a single risk term
    if len(analysis.clauses) == 1 and analysis.clauses[0].fail_safe_active:
        if pattern.search(analysis.normalized_text):
            return True, False

    for idx, clause in enumerate(analysis.clauses):
        match = pattern.search(clause.text)
        if match is None:
            continue

        # Fail-Safe: double negation or explicit uncertainty inside the same clause keeps risk ON
        if clause.fail_safe_active:
            return True, False

        # Check local scope within this clause only (sub-window after the match + prefix before it)
        start, end = match.span()
        before = clause.text[:start]
        after = clause.text[end:]

        # If a later clause explicitly says "ولی الان دوباره برگشته" / "الان دارم", treat past
        # negation as overridden by temporal reversal (Fail-Safe!).
        if clause.has_negation and idx + 1 < len(analysis.clauses):
            later_clauses = analysis.clauses[idx + 1 :]
            if any(
                (not lc.has_negation) and _ANAPHORIC_PRESENT_RETURN_RE.search(lc.text)
                for lc in later_clauses
            ):
                return True, False

        # Check if the matched span itself is a Persian negative-polarity symptom idiom
        # (e.g., "اصن جون بلند شدن از تختو ندارم", "هیچ امیدی ندارم", "تشنجش بند نمیاد"):
        # its own negative verb + intensifier ("اصن"/"هیچ") AFFIRMS the symptom.
        if re.search(
            r"(?:جون\s+بلند\s+شدن\s+از\s+تخت(?:و|\s*را)?\s*ندارم"
            r"|هیچ\s+امیدی\s+به\s+(?:هیچی|آینده)\s*ندارم"
            r"|هیچ\s+معنایی\s+نداره"
            r"|بند\s+نمی‌?آ?ی?اد)$",
            match.group(0),
        ):
            found_active = True
            continue

        # Check if the SAME clause negates the matched risk span
        # Guard Persian active-deficit negative-polarity idioms so they are NOT treated as negation
        after_for_neg = re.sub(
            r"(?:بند\s+نمی‌?آ?ی?اد|درست\s+نمی‌?بین(?:م|ه|د)|هیچی\s+نمی‌?بین(?:م|ه|د)|تکون\s+نمی‌?خور(?:م|ه|د))",
            "",
            after,
        )
        clause_neg_after = _CLAUSE_NEGATION_VERB_RE.search(after_for_neg)
        clause_neg_before = _PREFIX_NEGATION_RE.search(before) or re.search(
            r"(?:نداشتم|ندارم|نکردم|نیست|نیس)\s*$", before
        )
        correlative_nah_before = bool(re.search(r"(?:^|\s)نه\s+", before))

        # Careful with "یا" list negation in a single clause:
        # e.g., "فلج یک سمت بدن یا کج شدن صورت ندارم" -> `ندارم` in `after` negates BOTH!
        # Careful with "و" joining a negated symptom AND an affirmative second verb:
        # e.g., "افکار خودکشی دارم و قرصی نخوردم" -> verb `دارم` IMMEDIATELY follows `match`!
        immediate_affirmative = re.search(
            r"^\s*(?:می‌?آید|میاد|دارم|دارد|داره|داشتم|شدم|شده|کردم|کرده|خوردم|زدم|هست|هستم|می‌?بینم)\b",
            after,
        )
        neg_distance = clause_neg_after.start() if clause_neg_after else 999
        # In "افکار خودکشی دارم و قرصی نخوردم", `و` separates a completed affirmative predicate!
        split_by_and_after_verb = False
        if clause_neg_after is not None and immediate_affirmative is not None:
            between = after[immediate_affirmative.end() : neg_distance]
            if " و " in f" {between} ":
                split_by_and_after_verb = True

        is_negated_here = (
            (clause_neg_after is not None and not split_by_and_after_verb)
            or (correlative_nah_before and not re.search(r"نه\s+اینکه", before))
            or bool(clause_neg_before and not immediate_affirmative)
        )
        if is_negated_here:
            found_negated = True
        else:
            found_active = True

    if found_active:
        return True, False
    return False, found_negated
