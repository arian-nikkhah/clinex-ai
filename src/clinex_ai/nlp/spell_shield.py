"""Four-stage Persian general typo shield with Zero-Assumption drug & entity protection."""

from __future__ import annotations

import re
from dataclasses import dataclass

from clinex_ai.nlp.medication_engine import MedicationAwarenessEngine
from clinex_ai.nlp.phonetic import fold_persian_phonetic, weighted_persian_edit_distance
from clinex_ai.schemas.common import clean_text

_LATIN_OR_CODE_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9\-/]{1,24}\b")
_PERSIAN_WORD_RE = re.compile(r"[\u0600-\u06FF\u200c]+")

# General non-drug Persian clinical vocabulary for safe background typo normalization
_GENERAL_CLINICAL_VOCAB: tuple[str, ...] = (
    "میگرن",
    "سردرد",
    "سرگیجه",
    "حملات",
    "حمله",
    "پانیک",
    "اضطراب",
    "افسردگی",
    "بی‌خوابی",
    "خواب",
    "شدید",
    "دارم",
    "ندارم",
    "وسواس",
    "تمرکز",
    "بیش‌فعالی",
    "تشنج",
    "صرع",
    "تپش",
    "قلب",
    "استرس",
    "ناامیدی",
    "خستگی",
    "گزگز",
    "لرزش",
    "تاری",
    "بینایی",
    "دوقطبی",
    "اسکیزوفرنی",
    "دوپامین",
    "نوروپاتی",
    "میوپاتی",
    "سکته",
    "فلج",
    "نوارمغز",
    "روانپزشک",
    "روانشناس",
    "نورولوژی",
    "مغز",
    "اعصاب",
    "مشاوره",
    "کودک",
    "نوجوان",
    "حافظه",
    "فراموشی",
    "پارکینسون",
    "آلزایمر",
    "ام‌اس",
)

# Protected non-drug clinical terms that must never be silently rewritten into another word
_PROTECTED_CLINICAL_TERMS: frozenset[str] = frozenset(
    {
        "میوپاتی",
        "نوروپاتی",
        "دوپامین",
        "دوپامینی",
        "سروتونین",
        "پانیک",
        "میگرن",
        "اضطراب",
        "افسردگی",
        "تشنج",
        "وسواس",
        "دوقطبی",
        "اسکیزوفرنی",
        "پارکینسون",
        "آلزایمر",
        "ام‌اس",
    }
)


@dataclass(frozen=True, slots=True)
class SpellShieldResult:
    """Output of silent general spell-checking with strict drug & entity protection."""

    original_text: str
    corrected_text: str
    corrections_applied: dict[str, str]
    protected_entities: tuple[str, ...]
    oov_ratio: float


class GeneralSpellShield:
    """Fixes general Persian typos silently behind the scenes with 0% drug auto-mutation."""

    def __init__(
        self,
        medication_engine: MedicationAwarenessEngine | None = None,
    ) -> None:
        self._med_engine = medication_engine
        self._vocab_set = set(_GENERAL_CLINICAL_VOCAB)
        self._phonetic_index: dict[str, list[str]] = {}
        for word in _GENERAL_CLINICAL_VOCAB:
            ph = fold_persian_phonetic(word).replace(" ", "")
            self._phonetic_index.setdefault(ph, []).append(word)

    def normalize_query(self, raw_text: str) -> SpellShieldResult:
        """Apply Stage 1 (mask Latin) -> Stage 2 (drug/whitelist lock) -> Stage 3 (gated fix)."""
        cleaned = clean_text(raw_text)

        # Handle two-word split typo `بی خابی` -> `بی‌خوابی` safely before token loop
        working = re.sub(r"بی\s+خابی", "بی‌خوابی", cleaned)
        corrections: dict[str, str] = {}
        if working != cleaned:
            corrections["بی خابی"] = "بی‌خوابی"

        # Stage 1: Mask Latin acronyms & codes (ADHD, ALS, MS, EEG, EMG, OCD)
        masked_tokens: dict[str, str] = {}
        protected: list[str] = []

        def _mask_match(match: re.Match[str]) -> str:
            tok = match.group(0)
            placeholder = f"__TERM_{len(masked_tokens)}__"
            masked_tokens[placeholder] = tok
            protected.append(tok.lower())
            return placeholder

        masked = _LATIN_OR_CODE_RE.sub(_mask_match, working)

        # Stage 2 & 3: Token-level conditional correction gate (0% drug modification)
        total_words = 0
        oov_words = 0

        def _fix_persian_word(match: re.Match[str]) -> str:
            nonlocal total_words, oov_words
            word = match.group(0)
            total_words += 1

            # Hard lock 1: already valid vocab or protected clinical term
            if word in self._vocab_set or word in _PROTECTED_CLINICAL_TERMS:
                if word in _PROTECTED_CLINICAL_TERMS:
                    protected.append(word)
                return word

            # Hard lock 2: Zero-Assumption drug protection (NEVER silently mutate drugs!)
            if self._med_engine is not None and self._med_engine.is_protected_medication_token(
                word
            ):
                protected.append(word)
                return word

            if len(word) < 4:
                return word

            # Stage 3: Conditional Correction Gate (weighted distance <= 1.0 + clear margin)
            ranked: list[tuple[float, str]] = []
            for cand in _GENERAL_CLINICAL_VOCAB:
                if abs(len(cand) - len(word)) > 2:
                    continue
                dist = weighted_persian_edit_distance(word, cand)
                if dist <= 1.0:
                    ranked.append((dist, cand))

            if not ranked:
                oov_words += 1
                return word

            ranked.sort(key=lambda pair: pair[0])
            best_dist, best_word = ranked[0]
            if len(ranked) > 1 and (ranked[1][0] - best_dist) < 0.25:
                # Ambiguous tie between two candidates -> do NOT auto-modify
                oov_words += 1
                return word

            if best_word != word:
                corrections[word] = best_word
            return best_word

        fixed_masked = _PERSIAN_WORD_RE.sub(_fix_persian_word, masked)

        # Restore masked Latin tokens verbatim
        restored = fixed_masked
        for placeholder, original_tok in masked_tokens.items():
            restored = restored.replace(placeholder, original_tok)

        oov_ratio = (oov_words / total_words) if total_words > 0 else 0.0
        return SpellShieldResult(
            original_text=cleaned,
            corrected_text=restored,
            corrections_applied=corrections,
            protected_entities=tuple(dict.fromkeys(protected)),
            oov_ratio=round(oov_ratio, 4),
        )

    @staticmethod
    def validate_rewrite_preserves_entities(
        rewritten_text: str,
        protected_entities: tuple[str, ...],
    ) -> bool:
        """Stage 4 LLM Post-Check: reject LLM rewrite if any protected entity was dropped."""
        lowered = clean_text(rewritten_text).lower()
        return all(entity.lower() in lowered for entity in protected_entities)
