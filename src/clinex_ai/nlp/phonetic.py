"""Persian phonetic folding, colloquial normalization, tokenization, n-grams & edit distances."""

from __future__ import annotations

import re
from collections.abc import Callable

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
_PERSIAN_TOKEN_RE = re.compile(r"[\u0600-\u06FF\u200c]+")

# Safe spoken/informal Iranian Persian token normalizations (non-drug only).
_COLLOQUIAL_TOKEN_MAP: dict[str, str] = {
    "میوفته": "می‌افتد",
    "میفته": "می‌افتد",
    "میوفتم": "می‌افتم",
    "میفتم": "می‌افتم",
    "بیفته": "بیفتد",
    "میشع": "می‌شود",
    "میشه": "می‌شود",
    "نمیشع": "نمی‌شود",
    "نمیشه": "نمی‌شود",
    "بشع": "بشود",
    "بشه": "بشود",
    "نشع": "نشود",
    "نشه": "نشود",
    "میشم": "می‌شوم",
    "نمیشم": "نمی‌شوم",
    "میشیم": "می‌شویم",
    "میشن": "می‌شوند",
    "دارع": "دارد",
    "داره": "دارد",
    "ندارع": "ندارد",
    "نداره": "ندارد",
    "دارن": "دارند",
    "ندارن": "ندارند",
    "میخام": "می‌خواهم",
    "نمیخام": "نمی‌خواهم",
    "میخوام": "می‌خواهم",
    "نمیخوام": "نمی‌خواهم",
    "میخاد": "می‌خواهد",
    "میخواد": "می‌خواهد",
    "نمیخواد": "نمی‌خواهد",
    "میخایم": "می‌خواهیم",
    "میخوان": "می‌خواهند",
    "میکنم": "می‌کنم",
    "نمیکنم": "نمی‌کنم",
    "میکنه": "می‌کند",
    "میکنع": "می‌کند",
    "نمیکنه": "نمی‌کند",
    "میکنن": "می‌کنند",
    "میکنیم": "می‌کنیم",
    "میکنی": "می‌کنی",
    "میخورم": "می‌خورم",
    "نمیخورم": "نمی‌خورم",
    "میخوره": "می‌خورد",
    "نمیخوره": "نمی‌خورد",
    "میخورن": "می‌خورند",
    "میخوریم": "می‌خوریم",
    "میاد": "می‌آید",
    "نمیاد": "نمی‌آید",
    "میام": "می‌آیم",
    "میان": "می‌آیند",
    "بیاد": "بیاید",
    "میده": "می‌دهد",
    "میدع": "می‌دهد",
    "نمیده": "نمی‌دهد",
    "میدم": "می‌دهم",
    "میدن": "می‌دهند",
    "بده": "بدهد",
    "میگیره": "می‌گیرد",
    "نمیگیره": "نمی‌گیرد",
    "میگیرم": "می‌گیرم",
    "میگیرن": "می‌گیرند",
    "میزنه": "می‌زند",
    "نمیزنه": "نمی‌زند",
    "میزنم": "می‌زنم",
    "میزنن": "می‌زنند",
    "میتونم": "می‌توانم",
    "نمیتونم": "نمی‌توانم",
    "میتونه": "می‌تواند",
    "نمیتونه": "نمی‌تواند",
    "میتونیم": "می‌توانیم",
    "نمیتونیم": "نمی‌توانیم",
    "میتونن": "می‌توانند",
    "میبره": "می‌برد",
    "نمیبره": "نمی‌برد",
    "نمیبرم": "نمی‌برم",
    "میره": "می‌رود",
    "نمیره": "نمی‌رود",
    "میرم": "می‌روم",
    "میرن": "می‌روند",
    "میبینم": "می‌بینم",
    "نمیبینم": "نمی‌بینم",
    "میبینه": "می‌بیند",
    "میبینن": "می‌بینند",
    "میخوابم": "می‌خوابم",
    "نمیخوابم": "نمی‌خوابم",
    "میخوابه": "می‌خوابد",
    "نمیخوابه": "نمی‌خوابد",
    "میدونم": "می‌دانم",
    "نمیدونم": "نمی‌دانم",
    "میدونه": "می‌داند",
    "نمیدونه": "نمی‌داند",
    "میپره": "می‌پرد",
    "میپرم": "می‌پرم",
    "میلرزه": "می‌لرزد",
    "میلرزم": "می‌لرزم",
    "میسوزه": "می‌سوزد",
    "میسوزن": "می‌سوزند",
    "میرسه": "می‌رسد",
    "میرسم": "می‌رسم",
    "میشنوم": "می‌شنوم",
    "نمیشنوم": "نمی‌شنوم",
    "میشنوه": "می‌شنود",
    "میارم": "می‌آورم",
    "میاره": "می‌آورد",
    "میچرخه": "می‌چرخد",
    "هس": "هست",
    "نیس": "نیست",
    "واسه": "برای",
    "اینا": "این‌ها",
    "اونا": "آن‌ها",
    "دیگه": "دیگر",
    "دیگ": "دیگر",
    "اصن": "اصلا",
    "عصن": "اصلا",
    "خاب": "خواب",
    "خابم": "خوابم",
    "خابیدن": "خوابیدن",
    "بیخابی": "بی‌خوابی",
    "بیخوابی": "بی‌خوابی",
    "بیخاب": "بی‌خواب",
    "کمخابی": "کم‌خوابی",
    "کمخوابی": "کم‌خوابی",
    "بدخابی": "بدخوابی",
    "بیقراری": "بی‌قراری",
    "بیحسی": "بی‌حسی",
    "بیحالی": "بی‌حالی",
    "بیانگیزگی": "بی‌انگیزگی",
    "بیحوصلگی": "بی‌حوصلگی",
    "حواسپرتی": "حواس‌پرتی",
    "وسواسفکری": "وسواس فکری",
    "پنیک": "پانیک",
    "اعتمادبنفس": "اعتمادبه‌نفس",
    "بیشفعالی": "بیش‌فعالی",
    "بیشفعال": "بیش‌فعال",
}

# Context-safe spoken phrase normalizations (body-part ezafe & split/joined clinical compounds).
_COLLOQUIAL_PHRASE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![\u0600-\u06FF])دسته\s+(چپم?|راستم?)(?![\u0600-\u06FF])"), r"دست \1"),
    (re.compile(r"(?<![\u0600-\u06FF])پایه\s+(چپم?|راستم?)(?![\u0600-\u06FF])"), r"پای \1"),
    (re.compile(r"(?<![\u0600-\u06FF])بی\s+(?:خابی|خوابی)(?![\u0600-\u06FF])"), "بی‌خوابی"),
    (re.compile(r"(?<![\u0600-\u06FF])بی\s+خاب(?![\u0600-\u06FF])"), "بی‌خواب"),
    (re.compile(r"(?<![\u0600-\u06FF])کم\s+(?:خابی|خوابی)(?![\u0600-\u06FF])"), "کم‌خوابی"),
    (re.compile(r"(?<![\u0600-\u06FF])بد\s+(?:خابی|خوابی)(?![\u0600-\u06FF])"), "بدخوابی"),
    (re.compile(r"(?<![\u0600-\u06FF])سر\s+درد(?![\u0600-\u06FF])"), "سردرد"),
    (re.compile(r"(?<![\u0600-\u06FF])سر\s+گیجه(?![\u0600-\u06FF])"), "سرگیجه"),
    (re.compile(r"(?<![\u0600-\u06FF])بیش\s+فعالی(?![\u0600-\u06FF])"), "بیش‌فعالی"),
    (re.compile(r"(?<![\u0600-\u06FF])بیش\s+فعال(?![\u0600-\u06FF])"), "بیش‌فعال"),
    (re.compile(r"(?<![\u0600-\u06FF])دو\s+قطبی(?![\u0600-\u06FF])"), "دوقطبی"),
    (re.compile(r"(?<![\u0600-\u06FF])دو\s+بینی(?![\u0600-\u06FF])"), "دوبینی"),
    (re.compile(r"(?<![\u0600-\u06FF])حواس\s+پرتی(?![\u0600-\u06FF])"), "حواس‌پرتی"),
    (re.compile(r"(?<![\u0600-\u06FF])بی\s+حسی(?![\u0600-\u06FF])"), "بی‌حسی"),
    (re.compile(r"(?<![\u0600-\u06FF])بی\s+قراری(?![\u0600-\u06FF])"), "بی‌قراری"),
    (re.compile(r"(?<![\u0600-\u06FF])بی\s+انگیزگی(?![\u0600-\u06FF])"), "بی‌انگیزگی"),
    (re.compile(r"(?<![\u0600-\u06FF])بی\s+حوصلگی(?![\u0600-\u06FF])"), "بی‌حوصلگی"),
    (re.compile(r"(?<![\u0600-\u06FF])بی\s+حالی(?![\u0600-\u06FF])"), "بی‌حالی"),
    (re.compile(r"(?<![\u0600-\u06FF])بی\s+اختیاری(?![\u0600-\u06FF])"), "بی‌اختیاری"),
    (re.compile(r"(?<![\u0600-\u06FF])کم\s+توجهی(?![\u0600-\u06FF])"), "کم‌توجهی"),
    (re.compile(r"(?<![\u0600-\u06FF])دل\s+شوره(?![\u0600-\u06FF])"), "دلشوره"),
    (re.compile(r"(?<![\u0600-\u06FF])ام\s+اس(?![\u0600-\u06FF])"), "ام‌اس"),
    (re.compile(r"(?<![\u0600-\u06FF])روان\s+پزشک(?![\u0600-\u06FF])"), "روانپزشک"),
    (re.compile(r"(?<![\u0600-\u06FF])روان\s+شناس(?![\u0600-\u06FF])"), "روانشناس"),
    (re.compile(r"(?<![\u0600-\u06FF])روان\s+درمانی(?![\u0600-\u06FF])"), "روان‌درمانی"),
    (re.compile(r"(?<![\u0600-\u06FF])زوج\s+درمانی(?![\u0600-\u06FF])"), "زوج‌درمانی"),
    (re.compile(r"(?<![\u0600-\u06FF])طرحواره\s+درمانی(?![\u0600-\u06FF])"), "طرحواره‌درمانی"),
    (re.compile(r"(?<![\u0600-\u06FF])خانواده\s+درمانی(?![\u0600-\u06FF])"), "خانواده‌درمانی"),
    (re.compile(r"(?<![\u0600-\u06FF])بازی\s+درمانی(?![\u0600-\u06FF])"), "بازی‌درمانی"),
    (re.compile(r"(?<![\u0600-\u06FF])اعتماد\s+به\s+نفس(?![\u0600-\u06FF])"), "اعتمادبه‌نفس"),
)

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
        "هس",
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
        "داره",
        "دارن",
        "میشود",
        "میشه",
        "میشن",
        "میکنم",
        "میکنه",
        "میکنن",
        "میکنیم",
        "کند",
        "کنند",
        "باشد",
        "روی",
        "توی",
        "مثل",
        "چون",
        "اگر",
        "باید",
        "واسه",
        "دیگه",
        "اینا",
        "اونا",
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
    """Collapse accidental repeated-character elongation in Persian tokens."""
    return _REPEAT_CHAR_RE.sub(r"\1", text)


def normalize_colloquial_persian_with_changes(
    text: str,
    *,
    protected_check: Callable[[str], bool] | None = None,
) -> tuple[str, dict[str, str]]:
    """Normalize informal Iranian Persian verbs, ezafe & split phrases safely.

    Skips any token rejected by ``protected_check`` (e.g. medication names) and
    never alters Latin tokens or masked placeholders. Returns ``(text, changes)``.
    """
    working = text
    changes: dict[str, str] = {}

    for pattern, replacement in _COLLOQUIAL_PHRASE_PATTERNS:

        def _replace_phrase(match: re.Match[str], repl: str = replacement) -> str:
            orig = match.group(0)
            if protected_check is not None and any(
                protected_check(part) for part in orig.split()
            ):
                return orig
            normalized = match.expand(repl)
            if normalized != orig:
                changes[orig] = normalized
            return normalized

        working = pattern.sub(_replace_phrase, working)

    def _replace_token(match: re.Match[str]) -> str:
        tok = match.group(0)
        mapped = _COLLOQUIAL_TOKEN_MAP.get(tok)
        if mapped is None or mapped == tok:
            return tok
        if protected_check is not None and protected_check(tok):
            return tok
        changes[tok] = mapped
        return mapped

    working = _PERSIAN_TOKEN_RE.sub(_replace_token, working)
    return working, changes


def normalize_colloquial_persian(
    text: str,
    *,
    protected_check: Callable[[str], bool] | None = None,
) -> str:
    """Normalize informal Iranian Persian forms into standard written Persian."""
    normalized, _ = normalize_colloquial_persian_with_changes(
        clean_text(text),
        protected_check=protected_check,
    )
    return normalized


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
    # Silent Persian 'waw' omission in informal spelling
    if ph_a.replace("و", "") == ph_b.replace("و", ""):
        return 0.45
    return dl_ph
