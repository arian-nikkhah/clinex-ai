"""Persian phonetic folding, tokenization, n-grams, and visual/keyboard edit distances."""

from __future__ import annotations

import re

from rapidfuzz.distance import DamerauLevenshtein

from clinex_ai.schemas.common import clean_text

_PHONETIC_TABLE = str.maketrans(
    {
        "ص": "س",
        "ث": "س",
        "ذ": "ز",
        "ض": "ز",
        "ظ": "ز",
        "ط": "ت",
        "غ": "ق",
        "ح": "ه",
        "آ": "ا",
        "أ": "ا",
        "إ": "ا",
        "ئ": "ی",
        "ؤ": "و",
    }
)

_REPEAT_CHAR_RE = re.compile(r"(.)\1{1,}")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_/][A-Za-z0-9]+)*|[\u0600-\u06FF\u200c]+")

# Custom Persian clinical stopword list (avoiding English-only Qdrant BM25 defaults)
PERSIAN_STOPWORDS: frozenset[str] = frozenset(
    {
        "از",
        "به",
        "با",
        "در",
        "برای",
        "بر",
        "تا",
        "که",
        "و",
        "یا",
        "اما",
        "ولی",
        "این",
        "آن",
        "هم",
        "است",
        "هست",
        "بود",
        "شد",
        "شده",
        "می",
        "را",
        "رو",
        "من",
        "تو",
        "او",
        "ما",
        "شما",
        "یک",
        "یه",
        "خیلی",
        "زیاد",
        "چند",
        "هر",
        "همه",
        "خود",
        "دارم",
        "دارد",
        "میشود",
        "میکنم",
        "کند",
        "کنند",
        "باشد",
        "روی",
        "توی",
        "مثل",
        "چون",
        "اگر",
        "باید",
    }
)

# Visual (PERTO) + Persian keyboard (ISIRI 9147 & Windows Legacy) near-neighbor pairs
_CONFUSABLE_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"ض", "ص"}),
        frozenset({"س", "ش"}),
        frozenset({"ز", "ژ"}),
        frozenset({"ز", "ر"}),
        frozenset({"ب", "ی"}),
        frozenset({"ب", "پ"}),
        frozenset({"ب", "ت"}),
        frozenset({"ت", "ث"}),
        frozenset({"ق", "ف"}),
        frozenset({"ک", "گ"}),
        frozenset({"د", "ذ"}),
        frozenset({"ع", "غ"}),
        frozenset({"ح", "خ"}),
        frozenset({"ح", "ج"}),
        frozenset({"ن", "ت"}),
    }
)


def collapse_repeated_chars(text: str) -> str:
    """Collapse accidental character elongation (e.g., `شدیید` -> `شدید`)."""
    return _REPEAT_CHAR_RE.sub(r"\1", text)


def fold_persian_phonetic(text: str) -> str:
    """Fold Persian homophones, strip ZWNJ to space, and collapse repeated characters."""
    cleaned = clean_text(text).lower().replace("\u200c", " ")
    folded = cleaned.translate(_PHONETIC_TABLE)
    return collapse_repeated_chars(" ".join(folded.split()))


def tokenize_clinical_text(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Tokenize cleaned Persian/English clinical text while preserving acronyms and ZWNJ."""
    cleaned = clean_text(text).lower()
    raw_tokens = _TOKEN_RE.findall(cleaned)
    tokens: list[str] = []
    for tok in raw_tokens:
        if len(tok) <= 1:
            continue
        if drop_stopwords and tok in PERSIAN_STOPWORDS:
            continue
        tokens.append(tok)
    return tokens


def extract_phonetic_ngrams(
    text: str,
    *,
    n_values: tuple[int, ...] = (2, 3),
) -> list[str]:
    """Generate phonetic character n-grams for fault-tolerant Qdrant sparse retrieval."""
    folded = fold_persian_phonetic(text)
    words = [w for w in _TOKEN_RE.findall(folded) if len(w) >= 2]
    ngrams: list[str] = []
    for word in words:
        padded = f"^{word}$"
        for n in n_values:
            if len(padded) < n:
                continue
            for idx in range(len(padded) - n + 1):
                ngrams.append(padded[idx : idx + n])
    return ngrams


def weighted_persian_edit_distance(raw_a: str, raw_b: str) -> float:
    """Compute Persian typo distance combining phonetic folding, transposition, and PERTO."""
    a = clean_text(raw_a).lower().replace("\u200c", "")
    b = clean_text(raw_b).lower().replace("\u200c", "")
    if a == b:
        return 0.0

    ph_a = fold_persian_phonetic(a).replace(" ", "")
    ph_b = fold_persian_phonetic(b).replace(" ", "")
    if ph_a == ph_b:
        return 0.2

    dl_ph = float(DamerauLevenshtein.distance(ph_a, ph_b))
    if dl_ph == 1.0 and len(a) == len(b):
        diffs = [(ca, cb) for ca, cb in zip(a, b, strict=True) if ca != cb]
        if len(diffs) == 1 and frozenset(diffs[0]) in _CONFUSABLE_PAIRS:
            return 0.5
    # Silent Persian 'و' omission (e.g., خواب -> خاب)
    if ph_a.replace("و", "") == ph_b.replace("و", ""):
        return 0.45
    return dl_ph
