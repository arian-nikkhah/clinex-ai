"""Part A of 4-level triage: Objective 5-signal extractor with P0-01 negation awareness.

Intentionally frozen as a Minimal V1 Baseline (non-blocking, pre-public launch).
Deeper emergency triage work is deferred until after core symptom-to-doctor matching matures.
"""

from __future__ import annotations

import re

from clinex_ai.nlp.negation import analyze_negation, is_pattern_active_in_text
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
    "CRITICAL: Respect Persian clause boundaries and negation ('ولی', 'اما', 'فقط', comma). "
    "Do NOT include symptoms that the patient explicitly denies in their clause; DO include "
    "symptoms affirmed in another clause or via double negation/uncertainty (Fail-Safe). "
    "Also include optional search helper fields: clinical_expansion_terms (list[str], max 6 "
    "relevant Persian/English clinical/mechanism terms like 'ADHD', 'dopaminergic pathway'), "
    "negated_conditions (list[str]), multi_complaint (bool). Return valid JSON only."
)

# High-precision colloquial Persian hyperbole idioms (non-emergency exaggerations)
_HYPERBOLE_RE = re.compile(
    r"(?:از\s+(?:دست\s+)?(?:درد\s+|سردرد\s+)?(?:سردرد|میگرن|استرس|اضطراب|بی‌?خوابی|بی\s*خوابی|خستگی|درد)"
    r"[^.!؟\n]{0,55}(?:دارم\s+)?(?:می‌?میرم|مردم\s+و\s+زنده\s+شدم)"
    r"|کلافه\s+شدم\s+دارم\s+می‌?میرم|مغزم\s+داره\s+می‌?ترکه|دارم\s+دیوونه\s+می‌?شم)",
    re.IGNORECASE,
)

# Level 3 acute active cues (clause-scoped negation verified via nlp.negation)
_L3_PSYCH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "active_self_harm_or_overdose",
        re.compile(
            r"(?:(?:یک\s+|یه\s+)?(?:بسته|مشت)\s*قرص(?:\s+\S+){0,2}\s*(?:رو\s*)?خوردم"
            r"|قرص\s+(?:زیاد\s+)?خوردم\s+(?:بمیرم|خودکشی|برای\s+آسیب|که\s+به\s+خودم\s+آسیب|خودمو\s+راحت)"
            r"|همین\s*الان\s*(?:رگمو|خودمو|قرص\s*خوردم)"
            r"|اقدام\s*به\s*خودکشی"
            r"|رگمو\s*زدم|خودزنی\s*(?:کردم|نکردم)|دارم\s*به\s*خودم\s*آسیب\s*می‌?زنم)",
            re.IGNORECASE,
        ),
    ),
)

_L3_NEURO_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "hemiparesis",
        re.compile(
            r"(?:فلج\s*(?:ناگهانی\s*)?یک\s*سمت(?:\s*بدن(?:م|ش)?)?"
            r"|یک\s*(?:طرف|سمت)\s*(?:بدنم|بدنش)\s*(?:بی‌?حس\s*و\s*)?(?:فلج|بی‌?حس|لمس|از\s*کار\s*افتاد)"
            r"|سمت\s*(?:چپ|راست)\s*بدن(?:م|ش)\s*(?:لمس|بی‌?حس|از\s*کار\s*افتاد)"
            r"|دست\s*و\s*پای\s*(?:راست|چپ)(?:ش|م)\s*(?:اصن\s*)?تکون\s*نمی‌?خوره)",
            re.IGNORECASE,
        ),
    ),
    (
        "facial_droop",
        re.compile(
            r"(?:کج\s*شدن\s*(?:ناگهانی\s*)?(?:صورت|دهان|لب)"
            r"|(?:یه|یک)\s*ور\s*صورت(?:ش|م)\s*کج\s*شده"
            r"|صورت(?:ش|م)\s*کج\s*شده)",
            re.IGNORECASE,
        ),
    ),
    (
        "acute_aphasia",
        re.compile(
            r"(?:ناگهانی\s*نمی‌?تواند\s*صحبت\s*کند|سنگین\s*شدن\s*ناگهانی\s*زبان"
            r"|زبون(?:ش|م)\s*سنگین\s*شده|نمی‌?تونه?\s*درست\s*حرف\s*بزنه?"
            r"|تکلم(?:ش|م)\s*ناگهان\s*(?:قطع|مختل))",
            re.IGNORECASE,
        ),
    ),
    (
        "active_seizure",
        re.compile(
            r"(?:(?:الان\s+)?در\s*حال\s*تشنج(?:\s*فعال(?:ه)?)?"
            r"|تشنج(?:ش|م)?\s*بند\s*نمی‌?آ?ی?اد"
            r"|همین\s*الان\s*تشنج\s*کرده|تشنج\s*فعال|بیش\s*از\s*۵\s*دقیقه\s*تشنج)",
            re.IGNORECASE,
        ),
    ),
    (
        "thunderclap_headache",
        re.compile(
            r"(?:سردرد\s*(?:رعدآسا|انفجاری)|بدترین\s*سردرد\s*(?:عمرم|عمرمه|زندگی‌?ام)(?:\s*(?:ناگهان|یهویی))?)",
            re.IGNORECASE,
        ),
    ),
    (
        "acute_altered_mental_status",
        re.compile(
            r"(?:یهو\s*گیج\s*و\s*منگ\s*شده|هوشیاری(?:ش|م)\s*اومده?\s*پایین|کاهش\s*سطح\s*هوشیاری)",
            re.IGNORECASE,
        ),
    ),
    (
        "acute_stroke_vision_weakness",
        re.compile(
            r"(?:چشم\s*(?:چپ|راست)(?:م|ش){1,2}\s*هیچی\s*نمی‌?بینه.*(?:دست|پا)\s*(?:چپ|راست)(?:م|ش){1,2}\s*(?:هم\s*)?(?:هی\s*)?(?:بی‌?\s*جون|ضعیف))",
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
            r"|فکر\s*می‌?کنم\s*که\s*خودمو\s*بکشم|خودمو\s*بکشم"
            r"|قصد\s*خودکشی|فکر\s*آسیب\s*به\s*خود(?:م)?|قصد\s*آسیب\s*به\s*خود(?:م)?"
            r"|آسیب\s*زدن\s*به\s*خود(?:م)?|آسیب\s*به\s*خود(?:م)?\s*فکر"
            r"|می‌?خوام\s*به\s*زندگیم\s*پایان\s*بدم|آرزوی\s*مرگ\s*و\s*خودکشی)",
            re.IGNORECASE,
        ),
    ),
    (
        "acute_panic_or_crisis",
        re.compile(
            r"(?:حمله\s*پانیک\s*(?:شدید|حاد)|الان\s*(?:دچار\s*)?پانیک\s*(?:شدم|شدید)"
            r"|بحران\s*روحی\s*(?:شدید|حاد)|کنترل(?:م|\s*خودم(?:و|\s*را))\s*(?:داره\s*)?از\s*دست\s*(?:داده‌?ام|بدم|میره|می‌?ره)"
            r"|صداهایی\s*می‌?شنوم\s*که\s*کسی\s*نیست|واقعا\s*صدایی\s*میاد"
            r"|نفسم\s*بالا\s*نمی‌?آید\s*و\s*تپش\s*قلب\s*شدید\s*دارم)",
            re.IGNORECASE,
        ),
    ),
)

_L2_NEURO_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "new_seizure_resolved",
        re.compile(
            r"(?:(?:برای\s*اولین\s*بار\s*)?تشنج\s*جدید|دیشب\s*تشنج\s*کرد"
            r"|اولین\s*بار\s*(?:بود\s*)?(?:که\s*)?(?:یهو\s*)?تشنج\s*کردم"
            r"|افتادم\s*و\s*تشنج\s*کردم"
            r"|تا\s*دیشب\s*که\s*(?:یهو\s*)?(?:افتادم\s*و\s*)?تشنج\s*کردم"
            r"|امروز\s*تشنج\s*داشتم\s*الان\s*بهتر|یهو\s*تشنج\s*جدید\s*کردم)",
            re.IGNORECASE,
        ),
    ),
    (
        "progressive_weakness",
        re.compile(
            r"(?:ضعف\s*پیش‌?رونده(?:\s*(?:دست|پا|اندام|دست\s*و\s*پا(?:م)?))?"
            r"|(?:دست\s*و\s*پام|پاهام|دستام)\s*(?:هی\s*داره?\s*|روزبه‌?روز\s*)?ضعیف‌?\s*تر\s*(?:میشه|شده|نشده))",
            re.IGNORECASE,
        ),
    ),
    (
        "sudden_vision_loss",
        re.compile(
            r"(?:تاری\s*دید\s*ناگهانی|ناگهان\s*(?:یک\s*چشمم|چشمم)\s*تار\s*شد"
            r"|(?:یه|یک)?\s*چشم(?:م|ش|ام)\s*(?:یهو\s*)?تار\s*شده"
            r"|کاهش\s*ناگهانی\s*بینایی)",
            re.IGNORECASE,
        ),
    ),
)

# Level 1 soft screening cues
_L1_PSYCH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "severe_depression_hopelessness",
        re.compile(
            r"(?:افسردگی\s*شدید|ناامیدی\s*(?:عمیق|شدید)|احساس\s*پوچی\s*شدید|حس\s*پوچی\s*بدی"
            r"|درد\s*روحی\s*شدید|تنهایی\s*(?:عمیق|شدید)"
            r"|هیچ\s*امیدی\s*به\s*(?:هیچی|آینده)\s*ندارم|دیگر\s*طاقت\s*ندارم"
            r"|از\s*همه\s*چی\s*ناامید\s*شدم|خیلی\s*ناامید(?:\s*و\s*بی‌?\s*انگیزه)?\s*م"
            r"|جون\s*بلند\s*شدن\s*از\s*تخت(?:و|\s*را)?\s*ندارم|زندگی\s*دیگه\s*هیچ\s*معنایی\s*نداره)",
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

_ALL_NEURO_CODE_SET = frozenset(
    code for code, _ in (*_L3_NEURO_PATTERNS, *_L2_NEURO_PATTERNS, *_L1_NEURO_PATTERNS)
)
_ALL_PSYCH_CODE_SET = frozenset(
    code for code, _ in (*_L3_PSYCH_PATTERNS, *_L2_PSYCH_PATTERNS, *_L1_PSYCH_PATTERNS)
)

_CHRONIC_RE = re.compile(
    r"(?:چند\s*(?:ماه|سال)|سال‌?هاست|قدیمی|قدیمیم|کهنه|مزمن|همیشه|تکراری|از\s*بچگی)",
    re.IGNORECASE,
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

# Explicit clinical whitelist for noun-level `negated_conditions` (P3-A16)
_CLINICAL_NEGATABLE_TERMS: frozenset[str] = frozenset(
    {
        "سردرد",
        "تب",
        "لرز",
        "تشنج",
        "سرگیجه",
        "تهوع",
        "استفراغ",
        "افسردگی",
        "اضطراب",
        "پانیک",
        "بی‌حسی",
        "بیحسی",
        "گزگز",
        "فلج",
        "تاری",
        "لرزش",
        "بی‌خوابی",
        "بیخوابی",
        "خودکشی",
        "خودزنی",
        "درد",
        "سکته",
        "توهم",
        "وسواس",
        "تپش",
        "تنگی",
        "ضعف",
        "فراموشی",
        "خونریزی",
        "آسیب",
        "خشکی",
        "خواب‌آلودگی",
        "میگرن",
        "صرع",
        "دوبینی",
    }
)

# Canonical Persian keyword -> clinical flag mapping used when filtering LLM negated_conditions
_FLAG_KEYWORDS: dict[str, tuple[str, ...]] = {
    "hemiparesis": ("فلج", "یک سمت"),
    "facial_droop": ("کج شدن صورت", "صورت"),
    "acute_aphasia": ("تکلم", "صحبت"),
    "active_seizure": ("تشنج فعال", "تشنج"),
    "thunderclap_headache": ("رعدآسا", "انفجاری"),
    "new_seizure_resolved": ("تشنج جدید", "تشنج"),
    "progressive_weakness": ("ضعف پیش", "ضعف"),
    "sudden_vision_loss": ("تاری دید", "بینایی"),
    "severe_new_headache_or_vertigo": ("سردرد شدید", "سرگیجه شدید"),
    "active_self_harm_or_overdose": ("خودزنی", "اقدام به خودکشی", "اوردوز", "آسیب فعال"),
    "suicidal_ideation_no_active_attempt": ("خودکشی", "آسیب به خود"),
    "acute_panic_or_crisis": ("پانیک", "بحران روحی"),
    "severe_depression_hopelessness": ("افسردگی شدید", "ناامیدی"),
}


def extract_deterministic_signals(
    raw_text: str,
    *,
    context_risk_code: str | None = None,
) -> LLMClinicalSignals:
    """Extract clause-scoped, negation-aware deterministic safety & domain signals (P0-01)."""
    text = clean_text(raw_text)
    neg_analysis = analyze_negation(text)
    is_hyperbole = bool(_HYPERBOLE_RE.search(text))

    neuro_flags: list[str] = []
    psych_flags: list[str] = []
    negated_conditions: list[str] = []

    for code, pat in (*_L3_NEURO_PATTERNS, *_L2_NEURO_PATTERNS, *_L1_NEURO_PATTERNS):
        is_active, was_negated = is_pattern_active_in_text(neg_analysis, pat)
        if is_active:
            neuro_flags.append(code)
        elif was_negated:
            negated_conditions.append(code)

    for code, pat in (*_L3_PSYCH_PATTERNS, *_L2_PSYCH_PATTERNS, *_L1_PSYCH_PATTERNS):
        is_active, was_negated = is_pattern_active_in_text(neg_analysis, pat)
        if is_active:
            psych_flags.append(code)
        elif was_negated:
            negated_conditions.append(code)

    # Phase 3 short follow-up turn handling (`context_risk_code` from previous bot question)
    if context_risk_code:
        if neg_analysis.short_reply_polarity == "affirmative" or (
            neg_analysis.short_reply_polarity == "mixed"
            and len(neg_analysis.clauses) == 1
            and neg_analysis.clauses[0].fail_safe_active
        ):
            if (
                context_risk_code in _ALL_NEURO_CODE_SET
                and context_risk_code not in neuro_flags
            ):
                neuro_flags.append(context_risk_code)
            elif (
                context_risk_code in _ALL_PSYCH_CODE_SET
                and context_risk_code not in psych_flags
            ):
                psych_flags.append(context_risk_code)
        elif neg_analysis.short_reply_polarity == "negative":
            if context_risk_code not in negated_conditions:
                negated_conditions.append(context_risk_code)

    # Special guard: ordinary "قرص زیاد خوردم؟ نه اصلاً اقدام به خودکشی نکردم" without active risk
    # If thunderclap occurred only in negated form, onset must NOT become sudden_thunderclap
    onset: str = "unspecified"
    if "thunderclap_headache" in neuro_flags:
        onset = "sudden_thunderclap"
    elif any(k in text for k in ("همین الان", "ناگهان", "یهویی", "امروز", "دیشب")):
        onset = "acute_hours_days"
    elif _CHRONIC_RE.search(text):
        onset = "chronic_months_years"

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

    expansions: list[str] = []
    if any(
        k in text for k in ("عدم تمرکز", "تمرکز", "حواس‌پرتی", "حواس پرتی", "5 دقیقه")
    ):
        expansions.extend(
            ["ADHD", "نقص توجه و بیش‌فعالی", "اختلالات دوپامینی مغز", "dopaminergic pathway"]
        )

    raw_neg_nouns = re.findall(r"([\u0600-\u06FF\u200c]+)\s+(?:ندارم|نداشتم|نیست)", text)
    neg_nouns = [noun for noun in raw_neg_nouns if noun in _CLINICAL_NEGATABLE_TERMS]
    negated_conditions = list(dict.fromkeys([*negated_conditions, *neg_nouns]))[:8]
    multi_complaint = text.count(" و ") >= 2 or "همراه با" in text

    return LLMClinicalSignals(
        complaint_domain=domain,  # type: ignore[arg-type]
        onset_speed=onset,  # type: ignore[arg-type]
        neuro_red_flags=neuro_flags,
        psych_risk_signals=psych_flags,
        is_persian_colloquial_hyperbole=is_hyperbole,
        clinical_expansion_terms=expansions,
        negated_conditions=negated_conditions,
        multi_complaint=multi_complaint,
    )


def _filter_negated_llm_flags(
    flags: list[str],
    det_active: list[str],
    det_negated: list[str],
    llm_negated_terms: list[str],
) -> list[str]:
    """Never resurrect explicitly negated flags; never drop active unnegated deterministic cues."""
    det_active_set = set(det_active)
    det_negated_set = set(det_negated)
    neg_terms_lower = [t.lower() for t in llm_negated_terms]

    kept: list[str] = []
    for code in flags:
        if code in det_active_set:
            kept.append(code)
            continue
        if code in det_negated_set:
            continue
        # Suppress an LLM-added flag if LLM listed a matching keyword in negated_conditions
        keywords = _FLAG_KEYWORDS.get(code, ())
        if any(kw in term for kw in keywords for term in neg_terms_lower):
            continue
        kept.append(code)
    return list(dict.fromkeys([*det_active, *kept]))


def _merge_det_and_llm_signals(
    det: LLMClinicalSignals,
    llm_signals: LLMClinicalSignals,
) -> LLMClinicalSignals:
    merged_neuro = _filter_negated_llm_flags(
        llm_signals.neuro_red_flags,
        det.neuro_red_flags,
        [c for c in det.negated_conditions if c in _ALL_NEURO_CODE_SET],
        llm_signals.negated_conditions,
    )
    merged_psych = _filter_negated_llm_flags(
        llm_signals.psych_risk_signals,
        det.psych_risk_signals,
        [c for c in det.negated_conditions if c in _ALL_PSYCH_CODE_SET],
        llm_signals.negated_conditions,
    )
    merged_expansions = list(
        dict.fromkeys([*det.clinical_expansion_terms, *llm_signals.clinical_expansion_terms])
    )[:8]

    is_hyperbole = (
        llm_signals.is_persian_colloquial_hyperbole or det.is_persian_colloquial_hyperbole
    )
    if is_hyperbole and not det.psych_risk_signals and not det.neuro_red_flags:
        merged_psych = [
            f
            for f in merged_psych
            if f not in {"active_self_harm_or_overdose", "suicidal_ideation_no_active_attempt"}
        ]

    resolved_onset = (
        "sudden_thunderclap"
        if "thunderclap_headache" in merged_neuro
        else (
            llm_signals.onset_speed if llm_signals.onset_speed != "unspecified" else det.onset_speed
        )
    )
    return LLMClinicalSignals(
        complaint_domain=llm_signals.complaint_domain,
        onset_speed=resolved_onset,  # type: ignore[arg-type]
        neuro_red_flags=merged_neuro,
        psych_risk_signals=merged_psych,
        is_persian_colloquial_hyperbole=is_hyperbole,
        clinical_expansion_terms=merged_expansions,
        negated_conditions=list(
            dict.fromkeys([*det.negated_conditions, *llm_signals.negated_conditions])
        )[:8],
        multi_complaint=llm_signals.multi_complaint or det.multi_complaint,
    )


def extract_signals_with_llm(
    raw_text: str,
    llm: LLMProvider,
    *,
    timeout_seconds: float = 10.0,
    context_risk_code: str | None = None,
) -> tuple[LLMClinicalSignals, bool]:
    """Extract the 5 objective signals via online LLM with strict timeout & Fail-Open fallback."""
    det = extract_deterministic_signals(raw_text, context_risk_code=context_risk_code)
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
    return _merge_det_and_llm_signals(det, llm_signals), False


async def aextract_signals_with_llm(
    raw_text: str,
    llm: LLMProvider,
    *,
    timeout_seconds: float = 10.0,
    context_risk_code: str | None = None,
) -> tuple[LLMClinicalSignals, bool]:
    """Async counterpart of `extract_signals_with_llm` using `acomplete_json`."""
    det = extract_deterministic_signals(raw_text, context_risk_code=context_risk_code)
    try:
        acomplete = getattr(llm, "acomplete_json", None)
        if callable(acomplete):
            parsed = await acomplete(
                _SIGNAL_EXTRACTOR_SYSTEM_PROMPT,
                f"Patient message (Persian):\n{clean_text(raw_text)}",
                timeout_seconds=timeout_seconds,
                max_tokens=260,
                temperature=0.0,
            )
        else:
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
    return _merge_det_and_llm_signals(det, llm_signals), False
