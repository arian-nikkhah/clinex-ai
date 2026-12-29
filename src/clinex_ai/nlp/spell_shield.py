"""Four-stage Persian general typo shield with Zero-Assumption drug & entity protection."""

from __future__ import annotations

import re
from dataclasses import dataclass

from clinex_ai.nlp.medication_engine import MedicationAwarenessEngine
from clinex_ai.nlp.phonetic import (
    fold_persian_phonetic,
    normalize_colloquial_persian_with_changes,
    weighted_persian_edit_distance,
)
from clinex_ai.schemas.common import clean_text

_LATIN_OR_CODE_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9\-/]{1,24}\b")
_PERSIAN_WORD_RE = re.compile(r"[\u0600-\u06FF\u200c]+")

# General non-drug Persian clinical vocabulary for safe background typo normalization
_GENERAL_CLINICAL_VOCAB: tuple[str, ...] = (
    "میگرن",
    "میگرنی",
    "سردرد",
    "سرگیجه",
    "حملات",
    "حمله",
    "پانیک",
    "اضطراب",
    "افسردگی",
    "بی‌خوابی",
    "کم‌خوابی",
    "بدخوابی",
    "خواب‌آلودگی",
    "خواب",
    "کابوس",
    "شدید",
    "مزمن",
    "دارم",
    "ندارم",
    "وسواس",
    "فکری",
    "عملی",
    "تمرکز",
    "حواس‌پرتی",
    "تکانشگری",
    "بیش‌فعالی",
    "بیش‌فعال",
    "تشنج",
    "صرع",
    "تپش",
    "قلب",
    "استرس",
    "دلشوره",
    "ناامیدی",
    "بی‌انگیزگی",
    "بی‌حوصلگی",
    "بی‌قراری",
    "بی‌حالی",
    "خستگی",
    "پوچی",
    "تنهایی",
    "گریه",
    "گزگز",
    "بی‌حسی",
    "سوزش",
    "لرزش",
    "کندی",
    "سفتی",
    "تعادل",
    "ضعف",
    "عضلانی",
    "ضربان‌دار",
    "تهوع",
    "استفراغ",
    "بیهوشی",
    "تکلم",
    "لکنت",
    "تاری",
    "دوبینی",
    "بینایی",
    "دوقطبی",
    "شیدایی",
    "اسکیزوفرنی",
    "توهم",
    "هذیان",
    "بدبینی",
    "دوپامین",
    "نوروپاتی",
    "میوپاتی",
    "میاستنی",
    "آپنه",
    "سکته",
    "فلج",
    "نوارمغز",
    "روانپزشک",
    "روانشناس",
    "روان‌درمانی",
    "زوج‌درمانی",
    "طرحواره‌درمانی",
    "نورولوژی",
    "مغز",
    "اعصاب",
    "مشاوره",
    "ازدواج",
    "فرسودگی",
    "پرخاشگری",
    "لجبازی",
    "اوتیسم",
    "یادگیری",
    "گفتار",
    "تحصیلی",
    "کودک",
    "نوجوان",
    "بزرگسال",
    "سالمندان",
    "حافظه",
    "فراموشی",
    "شناختی",
    "دمانس",
    "پارکینسون",
    "آلزایمر",
    "دیستونی",
    "تروما",
    "اعتمادبه‌نفس",
    "ام‌اس",
)

# Protected non-drug clinical terms that must never be silently rewritten into another word
_PROTECTED_CLINICAL_TERMS: frozenset[str] = frozenset(
    {
        "میوپاتی",
        "نوروپاتی",
        "میاستنی",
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
        "دمانس",
        "دیستونی",
        "اوتیسم",
        "ام‌اس",
        "تروما",
    }
)

# Common valid Persian verbs/nouns that must never be fuzzy-rewritten into a vocab word
_COMMON_VALID_NON_CLINICAL: frozenset[str] = frozenset(
    {
        "دارد",
        "دارند",
        "داریم",
        "دارید",
        "ندارد",
        "ندارند",
        "نداریم",
        "ندارید",
        "کارم",
        "کارت",
        "کارش",
        "کاری",
        "بارم",
        "باری",
        "یاری",
        "سالم",
        "یارم",
        "سرم",
        "دستم",
        "پایم",
        "چشمم",
        "گوشم",
        "شدم",
        "شدیم",
        "شدند",
        "بودم",
        "بودیم",
        "بودند",
        "رفتم",
        "رفتیم",
        "رفتند",
        "دیدم",
        "دیدیم",
        "کردم",
        "کردیم",
        "کردند",
        "دادم",
        "دادیم",
        "گفتم",
        "گفتیم",
        "خسته",
        "هفته",
        "سال",
        "ماه",
        "بیمه",
        "قبول",
        "برم",
        "پیش",
        "زمین",
        "مادرم",
        "پدرم",
        "همسرم",
        "بچم",
        "پسرم",
        "دخترم",
        "ادامه",
        "اینکه",
        "آنکه",
        "چگونه",
        "چطور",
        "همین",
        "همون",
        "می‌شود",
        "می‌کند",
        "می‌کنم",
        "می‌کنند",
        "می‌کنیم",
        "می‌شوم",
        "می‌شویم",
        "می‌شوند",
        "می‌افتد",
        "می‌افتم",
        "می‌خواهم",
        "می‌خواهد",
        "می‌توانم",
        "می‌تواند",
        "می‌خورم",
        "می‌خورد",
        "می‌رود",
        "می‌روم",
        "می‌آید",
        "می‌زند",
        "می‌سوزد",
        "می‌لرزد",
        "می‌چرخد",
        "نمی‌شود",
        "نمی‌کند",
        "نمی‌کنم",
        "نمی‌خواهم",
        "نمی‌توانم",
        "نمی‌خورم",
        "نمی‌رود",
        "نمی‌آید",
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
    """Fixes general Persian typos & colloquial forms silently with 0% drug auto-mutation."""

    def __init__(
        self,
        medication_engine: MedicationAwarenessEngine | None = None,
    ) -> None:
        self._med_engine = medication_engine
        self._vocab_set = set(_GENERAL_CLINICAL_VOCAB)
        self._vocab_by_len: dict[int, tuple[str, ...]] = {}
        len_buckets: dict[int, list[str]] = {}
        self._phonetic_index: dict[str, list[str]] = {}
        for word in _GENERAL_CLINICAL_VOCAB:
            len_buckets.setdefault(len(word), []).append(word)
            ph = fold_persian_phonetic(word).replace(" ", "")
            self._phonetic_index.setdefault(ph, []).append(word)
        for length, words in len_buckets.items():
            self._vocab_by_len[length] = tuple(words)

    def _is_protected_non_latin(self, token: str) -> bool:
        if token in _PROTECTED_CLINICAL_TERMS:
            return True
        return self._med_engine is not None and self._med_engine.is_protected_medication_token(
            token
        )

    def _candidate_words(self, word_len: int) -> list[str]:
        cands: list[str] = []
        for delta in (-2, -1, 0, 1, 2):
            bucket = self._vocab_by_len.get(word_len + delta)
            if bucket:
                cands.extend(bucket)
        return cands

    def normalize_query(self, raw_text: str) -> SpellShieldResult:
        """Apply Latin masking -> colloquial normalization -> drug/entity lock -> gated fix."""
        cleaned = clean_text(raw_text)
        corrections: dict[str, str] = {}

        # Stage 1: Mask Latin acronyms & codes (ADHD, ALS, MS, EEG, EMG, OCD)
        masked_tokens: dict[str, str] = {}
        protected: list[str] = []

        def _mask_match(match: re.Match[str]) -> str:
            tok = match.group(0)
            placeholder = f"__TERM_{len(masked_tokens)}__"
            masked_tokens[placeholder] = tok
            protected.append(tok.lower())
            return placeholder

        masked = _LATIN_OR_CODE_RE.sub(_mask_match, cleaned)

        # Stage 1.5: Safe colloquial Iranian Persian normalization (0% drug auto-mutation)
        colloquial_text, colloquial_changes = normalize_colloquial_persian_with_changes(
            masked,
            protected_check=self._is_protected_non_latin,
        )
        corrections.update(colloquial_changes)

        # Stage 2 & 3: Token-level conditional correction gate (0% drug modification)
        total_words = 0
        oov_words = 0

        def _fix_persian_word(match: re.Match[str]) -> str:
            nonlocal total_words, oov_words
            word = match.group(0)
            total_words += 1

            # Hard lock 1: already valid vocab, protected term, or common non-clinical word
            if (
                word in self._vocab_set
                or word in _PROTECTED_CLINICAL_TERMS
                or word in _COMMON_VALID_NON_CLINICAL
            ):
                if word in _PROTECTED_CLINICAL_TERMS:
                    protected.append(word)
                return word

            # Hard lock 2: preserve natural Persian possessive suffixes on valid vocab nouns
            if (
                len(word) >= 5
                and word[-1] in {"م", "ت", "ش"}
                and word[:-1] in self._vocab_set
            ):
                return word

            # Hard lock 3: Zero-Assumption drug protection (NEVER silently mutate drugs!)
            if self._med_engine is not None and self._med_engine.is_protected_medication_token(
                word
            ):
                protected.append(word)
                return word

            if len(word) < 4:
                return word

            # Fast O(1) exact homophone match before length-bucket scan
            ph_word = fold_persian_phonetic(word).replace(" ", "")
            ph_hits = self._phonetic_index.get(ph_word)
            if ph_hits and len(ph_hits) == 1:
                best_word = ph_hits[0]
                if best_word != word:
                    corrections[word] = best_word
                return best_word

            # Skip fuzzy rewrite on mi-/nemi- ZWNJ-prefixed verbs
            if word.startswith(("می\u200c", "نمی\u200c")):
                return word

            # Stage 3: Conditional Correction Gate (weighted distance <= 1.0 + clear margin)
            ranked: list[tuple[float, str]] = []
            for cand in self._candidate_words(len(word)):
                # Prevent unrelated 4-char words from rewriting into possession verbs or 'blurry'
                if cand in {"دارم", "ندارم"} and word not in {"درام", "ندرام", "دارن"}:
                    continue
                if cand == "تاری" and word not in {"تارئ", "طاری", "تاار"}:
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

        fixed_masked = _PERSIAN_WORD_RE.sub(_fix_persian_word, colloquial_text)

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
