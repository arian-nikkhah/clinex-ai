"""Part A of 4-level triage: Objective 5-signal extractor (LLM + deterministic safety net)."""

from __future__ import annotations

import re

from clinex_ai.providers.base import LLMProvider
from clinex_ai.schemas.clinical import LLMClinicalSignals
from clinex_ai.schemas.common import clean_text

_SIGNAL_EXTRACTOR_SYSTEM_PROMPT = (
    "You are an objective clinical signal extractor for a Persian Neuro-Psych triage router. "
    "NEVER diagnose a disease, NEVER prescribe medication, and NEVER assign an emergency level. "
    "Extract ONLY five objective JSON signals from the Persian patient message:\n"
    "1. complaint_domain: ['neurology', 'psychiatry', 'psychology', 'mixed', 'out_of_domain']\n"
    "2. onset_speed: one of ['sudden_thunderclap', 'acute_hours_days', 'subacute_weeks', "
    "'chronic_months_years', 'unspecified']\n"
    "3. neuro_red_flags: list of applicable codes from ['hemiparesis', 'facial_droop', "
    "'acute_aphasia', 'active_seizure', 'thunderclap_headache', 'new_seizure_resolved', "
    "'progressive_weakness', 'sudden_vision_loss', 'severe_new_headache_or_vertigo']\n"
    "4. psych_risk_signals: list of applicable codes from ['active_self_harm_or_overdose', "
    "'suicidal_ideation_no_active_attempt', 'acute_panic_or_crisis', "
    "'severe_depression_hopelessness']\n"
    "5. is_persian_colloquial_hyperbole: boolean — true if expressions like 'دارم می‌میرم' or "
    "'مغزم داره می‌ترکه' are everyday Persian exaggeration without actual suicidal intent or "
    "stroke/thunderclap onset.\n"
    "Also include optional search helper fields: clinical_expansion_terms (list[str], max 6 "
    "relevant Persian/English clinical/mechanism terms like 'ADHD', 'dopaminergic pathway'), "
    "negated_conditions (list[str]), multi_complaint (bool). Return valid JSON only."
)

# High-precision deterministic cues (active during Fail-Open and as hard safety net)
_HYPERBOLE_RE = re.compile(
    r"(?:از\s+(?:سردرد|میگرن|استرس|اضطراب|بی‌?خوابی|بی\s*خوابی|خستگی|درد)"
    r"[^.!؟\n]{0,45}(?:دارم\s+)?می‌?میرم"
    r"|کلافه\s+شدم\s+دارم\s+می‌?میرم|مغزم\s+داره\s+می‌?ترکه|دارم\s+دیوونه\s+می‌?شم)",
    re.IGNORECASE,
)

# Level 3 acute active cues
_L3_PSYCH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "active_self_harm_or_overdose",
        re.compile(
            r"(?:قرص\s+(?:زیاد\s+)?خوردم\s+(?:بمیرم|خودکشی|برای\s+آسیب)"
            r"|همین\s*الان\s*(?:رگمو|خودمو|قرص\s*خوردم)"
            r"|مشت\s*قرص\s*خوردم|بسته\s*قرص\s*(?:رو\s*)?خوردم|اقدام\s*به\s*خودکشی\s*کردم"
            r"|رگمو\s*زدم|خودزنی\s*کردم\s*الان|دارم\s*به\s*خودم\s*آسیب\s*می‌?زنم)",
            re.IGNORECASE,
        ),
    ),
)

_L3_NEURO_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "hemiparesis",
        re.compile(
            r"(?:فلج\s*(?:ناگهانی\s*)?یک\s*سمت|یک\s*(?:طرف|سمت)\s*(?:بدنم|بدنش)\s*(?:فلج|بی‌?حس|از\s*کار\s*افتاد))",
            re.IGNORECASE,
        ),
    ),
    (
        "facial_droop",
        re.compile(
            r"(?:کج\s*شدن\s*(?:ناگهانی\s*)?(?:صورت|دهان|لب)|صورتش\s*کج\s*شده)", re.IGNORECASE
        ),
    ),
    (
        "acute_aphasia",
        re.compile(
            r"(?:ناگهانی\s*نمی‌?تواند\s*صحبت\s*کند|سنگین\s*شدن\s*ناگهانی\s*زبان|تکلم(?:ش|م)\s*ناگهان\s*(?:قطع|مختل))",
            re.IGNORECASE,
        ),
    ),
    (
        "active_seizure",
        re.compile(
            r"(?:الان\s*در\s*حال\s*تشنج|همین\s*الان\s*تشنج\s*کرده|تشنج\s*فعال|بیش\s*از\s*۵\s*دقیقه\s*تشنج)",
            re.IGNORECASE,
        ),
    ),
    (
        "thunderclap_headache",
        re.compile(
            r"(?:سردرد\s*(?:رعدآسا|انفجاری)|بدترین\s*سردرد\s*(?:عمرم|زندگی‌?ام)\s*(?:ناگهان|یهویی))",
            re.IGNORECASE,
        ),
    ),
)

# Level 2 urgent cues
_L2_PSYCH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "suicidal_ideation_no_active_attempt",
        re.compile(
            r"(?:افکار\s*خودکشی|فکر\s*خودکشی|می‌?خواهم\s*خودکشی\s*کنم|میخوام\s*خودکشی\s*کنم"
            r"|قصد\s*خودکشی|فکر\s*آسیب\s*به\s*خود|می‌?خوام\s*به\s*زندگیم\s*پایان\s*بدم"
            r"|آرزوی\s*مرگ\s*و\s*خودکشی)",
            re.IGNORECASE,
        ),
    ),
    (
        "acute_panic_or_crisis",
        re.compile(
            r"(?:حمله\s*پانیک\s*(?:شدید|حاد)|الان\s*(?:دچار\s*)?پانیک\s*(?:شدم|شدید)|بحران\s*روحی\s*(?:شدید|حاد)"
            r"|کنترل\s*خودم\s*را\s*از\s*دست\s*داده‌?ام|نفسم\s*بالا\s*نمی‌?آید\s*و\s*تپش\s*قلب\s*شدید\s*دارم)",
            re.IGNORECASE,
        ),
    ),
)

_L2_NEURO_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "new_seizure_resolved",
        re.compile(
            r"(?:برای\s*اولین\s*بار\s*تشنج|تشنج\s*جدید|دیشب\s*تشنج\s*کرد|امروز\s*تشنج\s*داشتم\s*الان\s*بهتر)",
            re.IGNORECASE,
        ),
    ),
    (
        "progressive_weakness",
        re.compile(
            r"(?:ضعف\s*پیش‌?رونده\s*(?:دست|پا|اندام)|دست\s*و\s*پام\s*روزبه‌?روز\s*ضعیف‌?تر)",
            re.IGNORECASE,
        ),
    ),
    (
        "sudden_vision_loss",
        re.compile(
            r"(?:تاری\s*دید\s*ناگهانی|ناگهان\s*(?:یک\s*چشمم|چشمم)\s*تار\s*شد|کاهش\s*ناگهانی\s*بینایی)",
            re.IGNORECASE,
        ),
    ),
)

# Level 1 soft screening cues
_L1_PSYCH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "severe_depression_hopelessness",
        re.compile(
            r"(?:افسردگی\s*شدید|ناامیدی\s*(?:عمیق|شدید)|احساس\s*پوچی\s*شدید|درد\s*روحی\s*شدید"
            r"|تنهایی\s*(?:عمیق|شدید)|هیچ\s*امیدی\s*به\s*آینده\s*ندارم|دیگر\s*طاقت\s*ندارم)",
            re.IGNORECASE,
        ),
    ),
)

_L1_NEURO_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "severe_new_headache_or_vertigo",
        re.compile(
            r"(?:(?:سردرد|سرگیجه)\s*(?:خیلی\s*)?شدید\s*(?:جدید|تازه)"
            r"|تازه\s*دچار\s*(?:سردرد|سرگیجه)\s*شدید\s*شدم)",
            re.IGNORECASE,
        ),
    ),
)

_CHRONIC_RE = re.compile(
    r"(?:چند\s*(?:ماه|سال)|سال‌?هاست|قدیمی|مزمن|همیشه|تکراری|از\s*بچگی)", re.IGNORECASE
)
_OUT_OF_DOMAIN_RE = re.compile(
    r"(?:شکستگی\s*(?:دندان|پا|دست)|درد\s*زانو|پوسیدگی\s*دندان|جراحی\s*بینی|ریزش\s*مو"
    r"|عفونت\s*ادراری|سنگ\s*کلیه|جوش\s*صورت|اگزمای\s*پوست)",
    re.IGNORECASE,
)
_NEURO_HINTS = (
    "سردرد",
    "میگرن",
    "تشنج",
    "صرع",
    "سرگیجه",
    "گزگز",
    "لرزش",
    "سکته",
    "ام‌اس",
    "فلج",
    "نوروپاتی",
)
_PSYCH_HINTS = (
    "افسردگی",
    "اضطراب",
    "پانیک",
    "وسواس",
    "دوقطبی",
    "خودکشی",
    "توهم",
    "اسکیزوفرنی",
    "قرص اعصاب",
)
_PSYCHO_HINTS = (
    "مشاوره",
    "ازدواج",
    "خانواده",
    "تربیت",
    "روان‌درمانی",
    "اعتمادبه‌نفس",
    "استرس روزمره",
    "کودک",
)


def extract_deterministic_signals(raw_text: str) -> LLMClinicalSignals:
    """Extract deterministic safety & domain signals locally (used for Fail-Open & safety floor)."""
    text = clean_text(raw_text)
    is_hyperbole = bool(_HYPERBOLE_RE.search(text))

    neuro_flags: list[str] = []
    psych_flags: list[str] = []

    for code, pat in (*_L3_NEURO_PATTERNS, *_L2_NEURO_PATTERNS, *_L1_NEURO_PATTERNS):
        if pat.search(text):
            neuro_flags.append(code)

    for code, pat in (*_L3_PSYCH_PATTERNS, *_L2_PSYCH_PATTERNS, *_L1_PSYCH_PATTERNS):
        if pat.search(text):
            psych_flags.append(code)

    # Onset speed inference
    onset: str = "unspecified"
    if "thunderclap_headache" in neuro_flags:
        onset = "sudden_thunderclap"
    elif any(k in text for k in ("همین الان", "ناگهان", "یهویی", "امروز", "دیشب")):
        onset = "acute_hours_days"
    elif _CHRONIC_RE.search(text):
        onset = "chronic_months_years"

    # Domain inference
    has_neuro = any(k in text for k in _NEURO_HINTS) or bool(neuro_flags)
    has_psych = any(k in text for k in _PSYCH_HINTS) or bool(psych_flags)
    has_psycho = any(k in text for k in _PSYCHO_HINTS)

    domain: str = "mixed"
    if _OUT_OF_DOMAIN_RE.search(text) and not (has_neuro or has_psych or has_psycho):
        domain = "out_of_domain"
    elif has_neuro and not (has_psych or has_psycho):
        domain = "neurology"
    elif has_psych and not (has_neuro or has_psycho):
        domain = "psychiatry"
    elif has_psycho and not (has_neuro or has_psych):
        domain = "psychology"

    # Lightweight multi-hop clinical bridge hints (active even in Fail-Open!)
    expansions: list[str] = []
    if any(
        k in text for k in ("عدم تمرکز", "تمرکز", "حواس‌پرتی", "حواس پرتی", "۵ دقیقه", "5 دقیقه")
    ):
        expansions.extend(
            ["ADHD", "نقص توجه و بیش‌فعالی", "اختلالات دوپامینی مغز", "dopaminergic pathway"]
        )

    negated = re.findall(r"([\u0600-\u06FF\u200c]+)\s+ندارم", text)
    multi_complaint = text.count(" و ") >= 2 or "همراه با" in text

    return LLMClinicalSignals(
        complaint_domain=domain,  # type: ignore[arg-type]
        onset_speed=onset,  # type: ignore[arg-type]
        neuro_red_flags=neuro_flags,
        psych_risk_signals=psych_flags,
        is_persian_colloquial_hyperbole=is_hyperbole,
        clinical_expansion_terms=expansions,
        negated_conditions=negated[:5],
        multi_complaint=multi_complaint,
    )


def extract_signals_with_llm(
    raw_text: str,
    llm: LLMProvider,
    *,
    timeout_seconds: float = 0.75,
) -> tuple[LLMClinicalSignals, bool]:
    """Extract the 5 objective signals via online LLM with strict timeout & Fail-Open fallback.

    Returns `(signals, fail_open_triggered)`.
    """
    det = extract_deterministic_signals(raw_text)
    try:
        parsed = llm.complete_json(
            _SIGNAL_EXTRACTOR_SYSTEM_PROMPT,
            f"Patient message (Persian):\n{clean_text(raw_text)}",
            timeout_seconds=timeout_seconds,
            max_tokens=260,
            temperature=0.0,
        )
        llm_signals = LLMClinicalSignals.model_validate(parsed)
    except Exception:  # noqa: BLE001
        return det, True

    # Union high-precision deterministic safety cues with LLM signals so real emergencies are
    # never dropped while respecting LLM hyperbole discernment.
    merged_neuro = list(dict.fromkeys([*det.neuro_red_flags, *llm_signals.neuro_red_flags]))
    merged_psych = list(dict.fromkeys([*det.psych_risk_signals, *llm_signals.psych_risk_signals]))
    merged_expansions = list(
        dict.fromkeys([*det.clinical_expansion_terms, *llm_signals.clinical_expansion_terms])
    )[:8]

    is_hyperbole = (
        llm_signals.is_persian_colloquial_hyperbole or det.is_persian_colloquial_hyperbole
    )
    # If LLM explicitly detected colloquial hyperbole and deterministic L3/L2 patterns did not fire,
    # ensure hyperbole does not spuriously elevate flags.
    if is_hyperbole and not det.psych_risk_signals and not det.neuro_red_flags:
        merged_psych = [
            f
            for f in merged_psych
            if f not in {"active_self_harm_or_overdose", "suicidal_ideation_no_active_attempt"}
        ]

    merged = LLMClinicalSignals(
        complaint_domain=llm_signals.complaint_domain,
        onset_speed=(
            llm_signals.onset_speed if llm_signals.onset_speed != "unspecified" else det.onset_speed
        ),
        neuro_red_flags=merged_neuro,
        psych_risk_signals=merged_psych,
        is_persian_colloquial_hyperbole=is_hyperbole,
        clinical_expansion_terms=merged_expansions,
        negated_conditions=list(
            dict.fromkeys([*det.negated_conditions, *llm_signals.negated_conditions])
        )[:6],
        multi_complaint=llm_signals.multi_complaint or det.multi_complaint,
    )
    return merged, False
