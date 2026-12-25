"""Persian clinical NLP, phonetic normalization, spell shield, and medication awareness."""

from clinex_ai.nlp.medication_engine import (
    LOOK_ALIKE_EXCLUSIONS,
    MedicationAwarenessEngine,
    MedicationEntry,
)
from clinex_ai.nlp.phonetic import (
    PERSIAN_STOPWORDS,
    collapse_repeated_chars,
    extract_phonetic_ngrams,
    fold_persian_phonetic,
    tokenize_clinical_text,
    weighted_persian_edit_distance,
)
from clinex_ai.nlp.spell_shield import GeneralSpellShield, SpellShieldResult

__all__ = [
    "PERSIAN_STOPWORDS",
    "collapse_repeated_chars",
    "fold_persian_phonetic",
    "tokenize_clinical_text",
    "extract_phonetic_ngrams",
    "weighted_persian_edit_distance",
    "LOOK_ALIKE_EXCLUSIONS",
    "MedicationEntry",
    "MedicationAwarenessEngine",
    "SpellShieldResult",
    "GeneralSpellShield",
]
