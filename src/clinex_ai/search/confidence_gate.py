"""Deterministic 5-condition Confidence Gate separating simple vs complex queries (Phase 2.5)."""

from __future__ import annotations

import re

from clinex_ai.schemas.clinical import (
    ConfidenceGateResult,
    LLMClinicalSignals,
    MedicationCheckResult,
)

_NEGATION_RE = re.compile(
    r"(?:ندارم|نیست|نمی‌?شود\s+ولی|نمی‌?کنم\s+ولی|نه\s+[\u0600-\u06FF]+|بدون\s+[\u0600-\u06FF]+)",
    re.IGNORECASE,
)


def evaluate_confidence_gate(
    *,
    query_text: str,
    initial_top_score: float,
    specialty_top_scores: dict[str, float],
    medication_check: MedicationCheckResult,
    deterministic_signals: LLMClinicalSignals,
    min_score_threshold: float = 0.55,
    specialty_margin_threshold: float = 0.06,
) -> ConfidenceGateResult:
    """Evaluate all 5 deterministic Confidence Gate conditions to decide LLM escalation.

    Conditions:
    1. `low_initial_score`: initial top semantic/hybrid score < min_score_threshold.
    2. `specialty_ambiguity_tie`: gap between top two specialties < specialty_margin_threshold.
    3. `multi_complaint_or_negation`: multiple symptoms or negation ('میگرن ندارم ولی...').
    4. `ambiguous_medication`: fuzzy/ambiguous medication mention detected.
    5. `soft_warning_level1`: Level 1 soft warning signs (or higher clinical risk cues).
    """
    triggered: list[str] = []

    # Condition 1: Low initial retrieval score
    if initial_top_score < min_score_threshold:
        triggered.append("low_initial_score")

    # Condition 2: Specialty tie / ambiguity
    margin: float | None = None
    if len(specialty_top_scores) >= 2:
        ranked_specs = sorted(specialty_top_scores.values(), reverse=True)
        margin = round(ranked_specs[0] - ranked_specs[1], 4)
        if margin < specialty_margin_threshold:
            triggered.append("specialty_ambiguity_tie")

    # Condition 3: Multi-complaint or negation
    has_negation = bool(_NEGATION_RE.search(query_text))
    if has_negation or deterministic_signals.multi_complaint:
        triggered.append("multi_complaint_or_negation")

    # Condition 4: Ambiguous medication mention
    if medication_check.has_ambiguous_medication:
        triggered.append("ambiguous_medication")

    # Condition 5: Soft warning signs (Level 1) or emergency/hyperbole nuance
    if (
        deterministic_signals.psych_risk_signals
        or deterministic_signals.neuro_red_flags
        or deterministic_signals.is_persian_colloquial_hyperbole
    ):
        triggered.append("soft_warning_level1")

    return ConfidenceGateResult(
        escalate_to_llm=bool(triggered),
        triggered_conditions=triggered,
        initial_top_score=round(max(0.0, min(1.0, initial_top_score)), 4),
        specialty_margin=margin,
    )
