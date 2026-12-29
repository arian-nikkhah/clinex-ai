"""Part B of 4-level triage: Deterministic Python clinical rule engine (pending_clinical_review).

All rules are derived from DSM-5-TR, Kaplan & Sadock 9th Ed, and Adams & Victor Neurology
and carry explicit `rule_status = "pending_clinical_review"`.

Note: This implementation is intentionally frozen as a Minimal V1 Baseline (non-blocking,
pre-public launch). Deeper emergency triage work is deferred until after the core
symptom-to-doctor matching engine matures.
"""

from __future__ import annotations

from typing import Protocol

from clinex_ai.schemas.clinical import (
    EmergencyAlertBox,
    EmergencyLevel,
    LLMClinicalSignals,
    TriageDecision,
)

_LEVEL_3_PSYCH_FLAGS: frozenset[str] = frozenset({"active_self_harm_or_overdose"})
_LEVEL_3_NEURO_FLAGS: frozenset[str] = frozenset(
    {
        "hemiparesis",
        "facial_droop",
        "acute_aphasia",
        "active_seizure",
        "thunderclap_headache",
        "acute_altered_mental_status",
        "acute_stroke_vision_weakness",
    }
)

_LEVEL_2_PSYCH_FLAGS: frozenset[str] = frozenset(
    {
        "suicidal_ideation_no_active_attempt",
        "acute_panic_or_crisis",
    }
)
_LEVEL_2_NEURO_FLAGS: frozenset[str] = frozenset(
    {
        "new_seizure_resolved",
        "progressive_weakness",
        "sudden_vision_loss",
    }
)

_LEVEL_1_PSYCH_FLAGS: frozenset[str] = frozenset({"severe_depression_hopelessness"})
_LEVEL_1_NEURO_FLAGS: frozenset[str] = frozenset({"severe_new_headache_or_vertigo"})


class FutureSemanticTriageHook(Protocol):
    """Extension seam for post-V1 semantic emergency triage (inactive in minimal_baseline_v1)."""

    def should_flag_for_semantic_review(self, signals: LLMClinicalSignals) -> bool: ...


class NoOpSemanticTriageHook:
    """Default offline no-op hook used by minimal_baseline_v1 (zero API calls)."""

    def should_flag_for_semantic_review(self, signals: LLMClinicalSignals) -> bool:
        _ = signals
        return False


def evaluate_triage_level(
    signals: LLMClinicalSignals,
    *,
    semantic_hook: FutureSemanticTriageHook | None = None,
) -> TriageDecision:
    """Deterministically assign Emergency Level 0..3 from the 5 objective signals."""
    triggered_rules: list[str] = []
    soft_questions: list[str] = []
    alert_box: EmergencyAlertBox | None = None
    level: EmergencyLevel = 0
    needs_semantic_review = (
        semantic_hook.should_flag_for_semantic_review(signals)
        if semantic_hook is not None
        else False
    )

    neuro_set = set(signals.neuro_red_flags)
    psych_set = set(signals.psych_risk_signals)

    # --- LEVEL 3: Acute / Active Emergency (Online Priority Flip + 115/123 non-blocking box) ---
    l3_psych = sorted(psych_set & _LEVEL_3_PSYCH_FLAGS)
    l3_neuro = sorted(neuro_set & _LEVEL_3_NEURO_FLAGS)
    if signals.onset_speed == "sudden_thunderclap" and "thunderclap_headache" not in l3_neuro:
        l3_neuro.append("sudden_thunderclap")

    if l3_psych or l3_neuro:
        level = 3
        for code in l3_psych:
            triggered_rules.append(f"L3_PSYCH:{code}")
        for code in l3_neuro:
            triggered_rules.append(f"L3_NEURO:{code}")
        alert_box = EmergencyAlertBox(
            show_banner=True,
            emergency_numbers=["115", "123"],
            blocks_user_flow=False,
            message_fa=(
                "علائم گزارش‌شده می‌تواند نشانه یک وضعیت اورژانسی فوری باشد. در صورت خطر آنی، "
                "لطفاً همزمان با اورژانس ۱۱۵ یا اورژانس اجتماعی ۱۲۳ تماس بگیرید."
            ),
        )
        return TriageDecision(
            emergency_level=level,
            online_priority_flipped=True,
            triggered_rules=triggered_rules,
            soft_screening_questions_fa=[],
            emergency_alert=alert_box,
            signals=signals,
            rule_status="pending_clinical_review",
            triage_engine_mode="minimal_baseline_v1",
            needs_future_semantic_review=needs_semantic_review,
        )

    # --- LEVEL 2: Urgent / Immediate Online Doctor Priority Flip ---
    l2_psych = sorted(psych_set & _LEVEL_2_PSYCH_FLAGS)
    l2_neuro = sorted(neuro_set & _LEVEL_2_NEURO_FLAGS)
    if l2_psych or l2_neuro:
        level = 2
        for code in l2_psych:
            triggered_rules.append(f"L2_PSYCH:{code}")
        for code in l2_neuro:
            triggered_rules.append(f"L2_NEURO:{code}")
        return TriageDecision(
            emergency_level=level,
            online_priority_flipped=True,
            triggered_rules=triggered_rules,
            soft_screening_questions_fa=[],
            emergency_alert=None,
            signals=signals,
            rule_status="pending_clinical_review",
            triage_engine_mode="minimal_baseline_v1",
            needs_future_semantic_review=needs_semantic_review,
        )

    # --- LEVEL 1: Soft Screening (Warm, empathetic 1-2 clarifying questions) ---
    l1_psych = sorted(psych_set & _LEVEL_1_PSYCH_FLAGS)
    l1_neuro = (
        sorted(neuro_set & _LEVEL_1_NEURO_FLAGS)
        if signals.onset_speed != "chronic_months_years"
        else []
    )
    if l1_psych or l1_neuro:
        level = 1
        if l1_psych:
            triggered_rules.extend(f"L1_PSYCH:{c}" for c in l1_psych)
            soft_questions.append(
                "متاسفم که این روزها چنین فشار روحی سختی را تجربه می‌کنید؛ "
                "آیا در کنار این احساسات، افکاری درباره آسیب رساندن به خودتان هم سراغتان آمده است؟"
            )
            soft_questions.append(
                "این حال روحی تقریباً از چه زمانی شدیدتر شده و آیا در انجام کارهای روزمره "
                "یا خواب شما اختلال جدی ایجاد کرده است؟"
            )
        if l1_neuro:
            triggered_rules.extend(f"L1_NEURO:{c}" for c in l1_neuro)
            soft_questions.append(
                "برای راهنمایی دقیق‌تر، این سردرد یا سرگیجه به‌صورت ناگهانی (در چند ثانیه تا دقیقه) "
                "شروع شد یا به تدریج طی چند روز ایجاد شده است؟"
            )
            if len(soft_questions) < 2:
                soft_questions.append(
                    "آیا علائم همراهی مثل تاری دید، ضعف در دست یا پا، یا اختلال تکلم داشته‌اید؟"
                )
        return TriageDecision(
            emergency_level=level,
            online_priority_flipped=False,
            triggered_rules=triggered_rules,
            soft_screening_questions_fa=soft_questions[:2],
            emergency_alert=None,
            signals=signals,
            rule_status="pending_clinical_review",
            triage_engine_mode="minimal_baseline_v1",
            needs_future_semantic_review=needs_semantic_review,
        )

    # --- LEVEL 0: Routine / Chronic (Pure clinical specialty relevance) ---
    if signals.is_persian_colloquial_hyperbole:
        triggered_rules.append("L0_COLLOQUIAL_HYPERBOLE_FILTERED")
    else:
        triggered_rules.append("L0_ROUTINE")
    return TriageDecision(
        emergency_level=0,
        online_priority_flipped=False,
        triggered_rules=triggered_rules,
        soft_screening_questions_fa=[],
        emergency_alert=None,
        signals=signals,
        rule_status="pending_clinical_review",
        triage_engine_mode="minimal_baseline_v1",
        needs_future_semantic_review=needs_semantic_review,
    )
