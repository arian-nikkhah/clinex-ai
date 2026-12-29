"""Deterministic Confidence Gate separating routine colloquial vs complex queries."""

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
    local_bridge_confidence: float = 0.0,
    local_bridge_specialty_margin: float | None = None,
    has_medication_specialty_clue: bool = False,
) -> ConfidenceGateResult:
    """Evaluate Confidence Gate conditions to decide selective LLM escalation.

    Conditions:
    1. `low_initial_score`: initial top semantic/hybrid score < min_score_threshold.
    2. `specialty_ambiguity_tie`: gap between top two specialties < specialty_margin_threshold
       (unless local clinical bridge + optional medication clue clearly resolve specialty).
    3. `multi_complaint_or_negation`: explicit negation or genuinely ambiguous multi-complaint
       (ordinary Persian `"و"` storytelling is NOT escalated when local bridge / medication clues
       clearly point to a single specialty without safety cues).
    4. `ambiguous_medication`: fuzzy/ambiguous medication mention detected.
    5. `soft_warning_level1`: Level 1 soft warning signs (or higher clinical risk / hyperbole).

    Never suppresses escalation for safety/red-flag cues, hyperbole disambiguation,
    ambiguous medications, explicit negations, or genuinely unresolved low-confidence queries.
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
        tie_resolved_locally = (
            (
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

    # Condition 3: Negation or genuinely unresolved multi-complaint
    has_negation = bool(_NEGATION_RE.search(query_text))
    if has_negation:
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
