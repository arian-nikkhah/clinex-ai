"""Deterministic Confidence Gate separating routine colloquial vs complex queries."""

from __future__ import annotations

import re

from clinex_ai.schemas.clinical import (
    ConfidenceGateResult,
    LLMClinicalSignals,
    MedicationCheckResult,
)

_CONTRASTIVE_NEGATION_RE = re.compile(
    r"(?:ندارم|نداشتم|نیست|نمی‌?شود|نمی‌?کند|نمی‌?کنم)\s*(?:ولی|اما|فقط|جز)",
    re.IGNORECASE,
)
_CLINICAL_TERM_PATTERN = (
    r"(?:سردرد|میگرن|سرگیجه|تهوع|استفراغ|تب|لرز|تشنج|صرع|بی‌?حسی|بیحسی|گزگز|فلج|تاری"
    r"|دوبینی|لرزش|بی‌?خوابی|بیخوابی|خواب|اضطراب|استرس|پانیک|افسردگی|وسواس|توهم|خودکشی"
    r"|خودزنی|سکته|تپش|ضعف|فراموشی|خونریزی|آسیب|درد|حساسیت|تشخیص|بیماری|دارو|قرص|عوارض)"
)
_CLINICAL_WITHOUT_NEGATION_RE = re.compile(
    rf"(?:^|[\s.,،؛:؟!])(?:بدون|نه)\s+{_CLINICAL_TERM_PATTERN}",
    re.IGNORECASE,
)
_CLINICAL_BEFORE_NEG_RE = re.compile(
    rf"{_CLINICAL_TERM_PATTERN}\s+(?:ندارم|نداشتم|نیست|نداره|ندارد)",
    re.IGNORECASE,
)


def _has_clinical_negation(query_text: str, deterministic_signals: LLMClinicalSignals) -> bool:
    """Return True only for clinical or contrastive negation (skip everyday non-clinical prose)."""
    if deterministic_signals.negated_conditions:
        return True
    if _CONTRASTIVE_NEGATION_RE.search(query_text):
        return True
    if _CLINICAL_WITHOUT_NEGATION_RE.search(query_text):
        return True
    if _CLINICAL_BEFORE_NEG_RE.search(query_text):
        return True
    return False


def evaluate_confidence_gate(
    *,
    query_text: str,
    initial_top_score: float,
    specialty_top_scores: dict[str, float],
    medication_check: MedicationCheckResult,
    deterministic_signals: LLMClinicalSignals,
    min_score_threshold: float = 0.55,
    specialty_margin_threshold: float = 0.06,
    local_bridge_confidence: float = 0.0,
    local_bridge_specialty_margin: float | None = None,
    has_medication_specialty_clue: bool = False,
    top1_specialty: str | None = None,
    local_bridge_top_specialty: str | None = None,
    medication_top_specialty: str | None = None,
) -> ConfidenceGateResult:
    """Evaluate Confidence Gate conditions to decide selective LLM escalation.

    Conditions:
    1. `low_initial_score`: initial top semantic/hybrid score < min_score_threshold.
    2. `specialty_ambiguity_tie`: gap between top two specialties < specialty_margin_threshold
       (unless local clinical bridge + optional medication clue clearly resolve specialty, or
       high-confidence retrieval agrees with the local bridge/medication top specialty).
    3. `multi_complaint_or_negation`: explicit clinical/contrastive negation or genuinely
       ambiguous multi-complaint (ordinary Persian coordinating conjunction storytelling is NOT
       escalated when local bridge / medication clues clearly point to a single specialty
       without safety cues).
    4. `ambiguous_medication`: fuzzy/ambiguous medication mention detected.
    5. `soft_warning_level1`: Level 1 soft warning signs (or higher clinical risk / hyperbole).

    Never suppresses escalation for safety/red-flag cues, hyperbole disambiguation,
    ambiguous medications, explicit clinical negations, or genuinely unresolved low-confidence
    queries.
    """
    triggered: list[str] = []

    bridge_conf = max(0.0, min(1.0, local_bridge_confidence))
    bridge_clear_single = (
        local_bridge_specialty_margin is None or local_bridge_specialty_margin >= 0.12
    )
    bridge_strongly_resolved = (
        bridge_conf >= 0.45
        and (local_bridge_specialty_margin is None or local_bridge_specialty_margin >= 0.12)
    )
    med_plus_bridge_resolved = (
        has_medication_specialty_clue
        and (
            bridge_conf >= 0.25
            and (local_bridge_specialty_margin is None or local_bridge_specialty_margin >= 0.08)
        )
    )
    clear_local_specialty = (
        bridge_strongly_resolved
        or med_plus_bridge_resolved
        or (has_medication_specialty_clue and bridge_conf == 0.0 and bridge_clear_single)
    )

    # Condition 1: Low initial retrieval score (never suppressed for unresolved low scores)
    if initial_top_score < min_score_threshold:
        triggered.append("low_initial_score")

    # Condition 2: Specialty tie / ambiguity
    margin: float | None = None
    if len(specialty_top_scores) >= 2:
        ranked_specs = sorted(specialty_top_scores.values(), reverse=True)
        margin = round(ranked_specs[0] - ranked_specs[1], 4)
        bridge_agrees_with_top1 = (
            (top1_specialty is None or local_bridge_top_specialty == top1_specialty)
            and bridge_conf >= 0.35
            and (local_bridge_specialty_margin is None or local_bridge_specialty_margin >= 0.12)
        )
        med_agrees_with_top1 = has_medication_specialty_clue and (
            top1_specialty is None
            or medication_top_specialty is None
            or medication_top_specialty == top1_specialty
        )
        high_conf_tie_resolved = initial_top_score >= 0.65 and (
            bridge_agrees_with_top1 or med_agrees_with_top1
        )
        tie_resolved_locally = (
            high_conf_tie_resolved
            or (
                bridge_conf >= 0.50
                and local_bridge_specialty_margin is not None
                and local_bridge_specialty_margin >= 0.15
            )
            or (
                has_medication_specialty_clue
                and bridge_conf >= 0.35
                and (local_bridge_specialty_margin is None or local_bridge_specialty_margin >= 0.10)
            )
        )
        if margin < specialty_margin_threshold and not tie_resolved_locally:
            triggered.append("specialty_ambiguity_tie")

    # Condition 3: Clinical/contrastive negation or genuinely unresolved multi-complaint
    if _has_clinical_negation(query_text, deterministic_signals):
        triggered.append("multi_complaint_or_negation")
    elif deterministic_signals.multi_complaint and not clear_local_specialty:
        triggered.append("multi_complaint_or_negation")

    # Condition 4: Ambiguous medication mention (never suppressed)
    if medication_check.has_ambiguous_medication:
        triggered.append("ambiguous_medication")

    # Condition 5: Soft warning signs (Level 1) or emergency/hyperbole nuance (never suppressed)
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
