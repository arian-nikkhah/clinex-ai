"""Zero-Assumption Persian/Iranian medication awareness engine (Phase 2.5, Step 2).

Policy invariants:
- 0% silent auto-modification of medication names (`auto_modified_count == 0`).
- 100% mandatory patient confirmation (`requires_confirmation = True`) for EVERY detected
  medication — both `exact` and `fuzzy` / `brand_alias` matches.
- Automatic detection of missing dose and duration so the patient is explicitly asked.
- Backed on CPU by native local sources (`Iran_FDA_1400`, `medicine_ds_persian`,
  `WHO_ATC_Index`, and `PersianMedQA/dictionary/medications.xlsx`) with a fast built-in
  core neuro-psych seed for isolated unit tests.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from clinex_ai.core.config import resolve_data_dir
from clinex_ai.nlp.phonetic import fold_persian_phonetic, weighted_persian_edit_distance
from clinex_ai.schemas.clinical import MedicationCheckResult, MedicationMention
from clinex_ai.schemas.common import clean_text

_DATA_DIR = resolve_data_dir()
_RAW_SOURCES_DIR = _DATA_DIR / "raw_sources"
_LEXICON_CACHE_PATH = _DATA_DIR / "processed" / "medication_lexicon_cache.json"

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]{2,}|[\u0600-\u06FF\u200c]{3,}")
_DOSE_RE = re.compile(
    r"(?:\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|cc|میلی\s*گرم|میلی‌گرم|گرم|سی‌سی|سی\s*سی|عدد|قرص|کپسول))"
    r"|(?:نصف\s*قرص|یک\s*قرص|دو\s*قرص|دوز\s*\d+)",
    re.IGNORECASE,
)
_DURATION_RE = re.compile(
    r"(?:\d+|یک|دو|سه|چهار|پنج|شش|چند)\s*(?:روز|هفته|ماه|سال|شب)"
    r"|(?:مدتی|مدت\s*طولانی|تازه\s*شروع)",
    re.IGNORECASE,
)
_MED_CONTEXT_CUES: tuple[str, ...] = (
    "قرص",
    "کپسول",
    "دارو",
    "شربت",
    "آمپول",
    "مصرف",
    "می‌خورم",
    "میخورم",
    "می‌خوره",
    "میخوره",
    "می‌خورد",
    "می‌گیرم",
    "میگیرم",
    "استفاده",
    "تجویز",
    "نسخه",
    "تجدید",
    "دوز",
    "میلی",
    "mg",
    "قطع کردم",
    "شروع کردم",
)

# High-risk look-alike pairs that must NEVER be conflated or silently swapped
LOOK_ALIKE_EXCLUSIONS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"هومیرا", "هومالوگ"}),
        frozenset({"humira", "humalog"}),
        frozenset({"کلونازپام", "کلوزاپین"}),
        frozenset({"clonazepam", "clozapine"}),
        frozenset({"کلومیپرامین", "کلونازپام"}),
        frozenset({"کلومیپرامین", "کلوزاپین"}),
        frozenset({"آلپرازولام", "لورازپام"}),
        frozenset({"فلوکستین", "فلووکسامین"}),
        frozenset({"دولوکستین", "فلوکستین"}),
        frozenset({"duloxetine", "fluoxetine"}),
        frozenset({"ترازودون", "ترامادول"}),
        frozenset({"trazodone", "tramadol"}),
        frozenset({"پرانول", "پرازوسین"}),
        frozenset({"سوماتریپتان", "سوماتروپین"}),
        frozenset({"لاموتریژین", "لووتیروکسین"}),
        frozenset({"مدافینیل", "متیل‌فنیدات"}),
    }
)


@dataclass(frozen=True, slots=True)
class MedicationEntry:
    """Normalized medication dictionary entry."""

    display_name: str
    canonical_generic: str
    atc_code: str | None
    aliases: tuple[str, ...]
    source: str


# Core neuro-psych & high-risk medication seed (always available, incl. isolated CI tests)
_CORE_NEURO_PSYCH_SEED: tuple[MedicationEntry, ...] = (
    MedicationEntry(
        "سرترالین",
        "Sertraline",
        "N06AB06",
        ("سرترالین", "زولوفت", "آسنترا", "sertraline", "zoloft", "asentra"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "فلوکستین",
        "Fluoxetine",
        "N06AB03",
        ("فلوکستین", "پروزاک", "fluoxetine", "prozac"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "اس‌سیتالوپرام",
        "Escitalopram",
        "N06AB10",
        ("اس‌سیتالوپرام", "اس سیتالوپرام", "سیتالوپرام", "لکساپرو", "escitalopram", "citalopram"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "فلووکسامین",
        "Fluvoxamine",
        "N06AB08",
        ("فلووکسامین", "فلوکسامین", "fluvoxamine", "luvox"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "ونلافاکسین",
        "Venlafaxine",
        "N06AX16",
        ("ونلافاکسین", "آلوینتا", "venlafaxine", "alventa", "effexor"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "آلپرازولام",
        "Alprazolam",
        "N05BA12",
        ("آلپرازولام", "الپرازولام", "زاناکس", "alprazolam", "xanax"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "کلونازپام",
        "Clonazepam",
        "N03AE01",
        ("کلونازپام", "کلونازپم", "clonazepam", "rivotril"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "کلوزاپین",
        "Clozapine",
        "N05AH02",
        ("کلوزاپین", "clozapine"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "لورازپام",
        "Lorazepam",
        "N05BA06",
        ("لورازپام", "آتیوان", "lorazepam", "ativan"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "ریتالین (متیل‌فنیدات)",
        "Methylphenidate",
        "N06BA04",
        ("ریتالین", "متیل‌فنیدات", "متیل فنیدات", "کنسرتا", "ritalin", "methylphenidate"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "اتوموکستین",
        "Atomoxetine",
        "N06BA09",
        ("اتوموکستین", "استراترا", "atomoxetine", "strattera"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "دپاکین (سدیم والپروات)",
        "Valproic acid",
        "N03AG01",
        (
            "دپاکین",
            "رهاکین",
            "والپروات",
            "سدیم والپروات",
            "والپروات سدیم",
            "اورلپت",
            "depakine",
            "rahakin",
            "valproate",
        ),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "سوماتریپتان",
        "Sumatriptan",
        "N02CC01",
        ("سوماتریپتان", "ایمیگران", "sumatriptan", "imigran"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "ریزاتریپتان",
        "Rizatriptan",
        "N02CC04",
        ("ریزاتریپتان", "rizatriptan"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "پروپرانولول",
        "Propranolol",
        "C07AA05",
        ("پروپرانولول", "پرانول", "ایندرال", "propranolol", "inderal"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "ویاس (لیزدگزامفتامین)",
        "Lisdexamfetamine",
        "N06BA12",
        ("ویاس", "ویوانس", "لیزدگزامفتامین", "vyas", "vyvanse", "lisdexamfetamine"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "مدافینیل",
        "Modafinil",
        "N06BA07",
        ("مدافینیل", "مودافینیل", "modafinil", "provigil"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "کلومیپرامین",
        "Clomipramine",
        "N06AA04",
        ("کلومیپرامین", "آنافرانیل", "clomipramine", "anafranil"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "پاروکستین",
        "Paroxetine",
        "N06AB05",
        ("پاروکستین", "پاکسیل", "سروکسات", "paroxetine", "paxil", "seroxat"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "ترازودون",
        "Trazodone",
        "N06AX05",
        ("ترازودون", "trazodone"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "دولوکستین",
        "Duloxetine",
        "N06AX21",
        ("دولوکستین", "دولاکستین", "سیمبالتا", "duloxetine", "cymbalta"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "میرتازاپین",
        "Mirtazapine",
        "N06AX11",
        ("میرتازاپین", "رمرون", "mirtazapine", "remeron"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "بیپریدن",
        "Biperiden",
        "N04AA02",
        ("بیپریدن", "بی پریدن", "آکینتون", "biperiden", "akineton"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "دونپزیل",
        "Donepezil",
        "N06DA02",
        ("دونپزیل", "آریسپت", "donepezil", "aricept"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "ممانتین",
        "Memantine",
        "N06DX01",
        ("ممانتین", "ابیگزا", "memantine", "ebixa"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "آریپیپرازول",
        "Aripiprazole",
        "N05AX12",
        ("آریپیپرازول", "اریپیپرازول", "ابیلیفای", "aripiprazole", "abilify"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "دیازپام",
        "Diazepam",
        "N05BA01",
        ("دیازپام", "والیوم", "diazepam", "valium"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "بتاهیستین",
        "Betahistine",
        "N07CA01",
        ("بتاهیستین", "بتاسرک", "betahistine", "betaserc"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "باکلوفن",
        "Baclofen",
        "M03BX01",
        ("باکلوفن", "baclofen"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "لیتیوم",
        "Lithium",
        "N05AN01",
        ("لیتیوم", "کربنات لیتیوم", "lithium"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "الانزاپین",
        "Olanzapine",
        "N05AH03",
        ("الانزاپین", "اولانزاپین", "زیپرکسا", "olanzapine", "zyprexa"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "کوئتیاپین",
        "Quetiapine",
        "N05AH04",
        ("کوئتیاپین", "کوتیاپین", "سروکوئل", "quetiapine", "seroquel"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "ریسپریدون",
        "Risperidone",
        "N05AX08",
        ("ریسپریدون", "risperidone"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "گاباپنتین",
        "Gabapentin",
        "N02BF01",
        ("گاباپنتین", "نورونتین", "gabapentin", "neurontin"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "پره‌گابالین",
        "Pregabalin",
        "N02BF02",
        ("پره‌گابالین", "پره گابالین", "پریگابالین", "لیریکا", "pregabalin", "lyrica"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "کاربامازپین",
        "Carbamazepine",
        "N03AF01",
        ("کاربامازپین", "تگرتول", "carbamazepine", "tegretol"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "لوتیراستام",
        "Levetiracetam",
        "N03AX14",
        ("لوتیراستام", "لووتیراستام", "کپرا", "levetiracetam", "keppra"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "لاموتریژین",
        "Lamotrigine",
        "N03AX09",
        ("لاموتریژین", "لامیکتال", "lamotrigine", "lamictal"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "توپیرامات",
        "Topiramate",
        "N03AX11",
        ("توپیرامات", "توپاماکس", "topiramate", "topamax"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "زولپیدم",
        "Zolpidem",
        "N05CF02",
        ("زولپیدم", "استیلنوکس", "zolpidem"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "ملاتونین",
        "Melatonin",
        "N05CH01",
        ("ملاتونین", "melatonin"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "بوسپیرون",
        "Buspirone",
        "N05BE01",
        ("بوسپیرون", "buspirone"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "آمی‌تریپتیلین",
        "Amitriptyline",
        "N06AA09",
        ("آمی‌تریپتیلین", "آمی تریپتیلین", "امی تریپتیلین", "amitriptyline"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "بوپروپیون",
        "Bupropion",
        "N06AX12",
        ("بوپروپیون", "ولبان", "bupropion", "wellbutrin"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "لوودوپا",
        "Levodopa",
        "N04BA01",
        ("لوودوپا", "مادوپار", "سینمت", "levodopa", "madopar", "sinemet"),
        "core_neuro_psych+iran_fda",
    ),
    MedicationEntry(
        "هومیرا (آدالیمومب)",
        "Adalimumab",
        "L04AB04",
        ("هومیرا", "آدالیمومب", "humira", "adalimumab"),
        "core_lookalike_guard+iran_fda",
    ),
    MedicationEntry(
        "هومالوگ (انسولین لیسپرو)",
        "Insulin lispro",
        "A10AB04",
        ("هومالوگ", "humalog"),
        "core_lookalike_guard+iran_fda",
    ),
)

# Common Persian clinical non-drug words that must never be mistaken for drug names
_NON_DRUG_STOPWORDS: frozenset[str] = frozenset(
    {
        "سردرد",
        "میگرن",
        "اضطراب",
        "افسردگی",
        "پانیک",
        "تشنج",
        "سرگیجه",
        "خواب",
        "بی‌خوابی",
        "استرس",
        "وسواس",
        "تمرکز",
        "مغز",
        "اعصاب",
        "روانپزشک",
        "روانشناس",
        "دکتر",
        "پزشک",
        "بیمار",
        "درمان",
        "مشاوره",
        "حمله",
        "حملات",
        "شدید",
        "تاری",
        "بینایی",
        "درد",
        "دارم",
        "ندارم",
        "می‌میرم",
        "میمیرم",
        "سکته",
        "فلج",
        "ضعف",
        "تپش",
        "قلب",
        "ناامیدی",
        "تنهایی",
        "خودکشی",
        "قرص",
        "دارو",
        "کپسول",
        "شربت",
        "آمپول",
    }
)


def _extract_first_drug_token(raw_brand: str) -> str | None:
    cleaned = clean_text(raw_brand).lower()
    if not cleaned:
        return None
    first = cleaned.split()[0].strip("()[].,،؛:-")
    if len(first) < 4 or any(ch.isdigit() for ch in first):
        return None
    if first in _NON_DRUG_STOPWORDS:
        return None
    return first


def _build_native_lexicon_from_disk() -> list[dict[str, object]]:
    """Build compact medication lexicon from Iran_FDA_1400, medicine_ds_persian & PersianMedQA."""
    entries: dict[str, dict[str, object]] = {}

    # 1. Seed core neuro-psych entries first (highest priority)
    for item in _CORE_NEURO_PSYCH_SEED:
        for alias in item.aliases:
            key = clean_text(alias).lower()
            entries[key] = {
                "display_name": item.display_name,
                "canonical_generic": item.canonical_generic,
                "atc_code": item.atc_code,
                "source": item.source,
            }

    # 2. Load Iran_FDA_1400_Dataset (Neuro/Psych ATC 'N' + all brand/generic first tokens)
    iran_fda_dir = _RAW_SOURCES_DIR / "layer4_iran_drugs" / "iran_fda"
    if iran_fda_dir.is_dir():
        try:
            import pyarrow.parquet as pq  # type: ignore[import-untyped]

            for pq_file in sorted(iran_fda_dir.glob("*.parquet")):
                tbl = pq.read_table(
                    pq_file,
                    columns=["brand_name_fa", "generic_name_en", "substance_name_en", "atc_code"],
                )
                brands = tbl["brand_name_fa"].to_pylist()
                generics = tbl["generic_name_en"].to_pylist()
                substances = tbl["substance_name_en"].to_pylist()
                atcs = tbl["atc_code"].to_pylist()
                for b_fa, g_en, sub_en, atc in zip(brands, generics, substances, atcs, strict=True):
                    tok = _extract_first_drug_token(str(b_fa or ""))
                    if tok and tok not in entries:
                        gen = str(sub_en or g_en or tok).split(",")[0].strip()[:80]
                        entries[tok] = {
                            "display_name": tok,
                            "canonical_generic": gen,
                            "atc_code": str(atc) if atc else None,
                            "source": "iran_fda_1400",
                        }
                    if g_en:
                        en_tok = _extract_first_drug_token(str(g_en))
                        if en_tok and len(en_tok) >= 5 and en_tok not in entries:
                            entries[en_tok] = {
                                "display_name": en_tok,
                                "canonical_generic": str(sub_en or en_tok)[:80],
                                "atc_code": str(atc) if atc else None,
                                "source": "iran_fda_1400",
                            }
        except Exception:  # noqa: BLE001
            pass

    # 3. Load medicine_ds_persian
    med_ds_dir = _RAW_SOURCES_DIR / "layer4_iran_drugs" / "medicine_ds_persian"
    if med_ds_dir.is_dir():
        try:
            import pyarrow.parquet as pq  # type: ignore[import-untyped]

            for pq_file in sorted(med_ds_dir.glob("*.parquet")):
                tbl = pq.read_table(pq_file, columns=["brand_name_fa"])
                for b_fa in tbl["brand_name_fa"].to_pylist():
                    tok = _extract_first_drug_token(str(b_fa or ""))
                    if tok and tok not in entries:
                        entries[tok] = {
                            "display_name": tok,
                            "canonical_generic": tok,
                            "atc_code": None,
                            "source": "medicine_ds_persian",
                        }
        except Exception:  # noqa: BLE001
            pass

    # 4. Load PersianMedQA/dictionary/medications.xlsx
    pmqa_meds = (
        _RAW_SOURCES_DIR
        / "layer3_persian_corpora"
        / "persianmedqa"
        / "dictionary"
        / "medications.xlsx"
    )
    if pmqa_meds.is_file():
        try:
            import openpyxl  # type: ignore[import-untyped]

            wb = openpyxl.load_workbook(pmqa_meds, read_only=True)
            ws = wb.active
            if ws is not None:
                for idx, row in enumerate(ws.iter_rows(values_only=True)):
                    if idx == 0 or not row:
                        continue
                    term_fa = clean_text(str(row[0] or "")).lower()
                    term_en = str(row[1] or "").strip()
                    if (
                        term_fa
                        and len(term_fa) >= 4
                        and " " not in term_fa
                        and term_fa not in _NON_DRUG_STOPWORDS
                        and term_fa not in entries
                    ):
                        entries[term_fa] = {
                            "display_name": term_fa,
                            "canonical_generic": term_en or term_fa,
                            "atc_code": None,
                            "source": "persianmedqa_medications",
                        }
            wb.close()
        except Exception:  # noqa: BLE001
            pass

    return [{"key": k, **v} for k, v in entries.items()]


class MedicationAwarenessEngine:
    """Zero-Assumption medication scanner enforcing 0% silent mutation & 100% confirmation."""

    def __init__(self, *, load_native_disk_sources: bool = True) -> None:
        self._exact_map: dict[str, dict[str, object]] = {}
        self._phonetic_map: dict[str, list[str]] = {}
        self._fuzzy_keys: list[str] = []
        self._fuzzy_by_prefix: dict[str, list[str]] = {}
        self._fuzzy_by_prefix_len: dict[tuple[str, int], list[tuple[str, str]]] = {}
        self._load_lexicon(load_native_disk_sources=load_native_disk_sources)

    def _load_lexicon(self, *, load_native_disk_sources: bool) -> None:
        records: list[dict[str, object]] = []
        if load_native_disk_sources:
            if _LEXICON_CACHE_PATH.is_file():
                try:
                    records = json.loads(_LEXICON_CACHE_PATH.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    records = []
            if not records:
                records = _build_native_lexicon_from_disk()
                if len(records) > 100:
                    try:
                        _LEXICON_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
                        _LEXICON_CACHE_PATH.write_text(
                            json.dumps(records, ensure_ascii=False),
                            encoding="utf-8",
                        )
                    except OSError:
                        pass
        else:
            for item in _CORE_NEURO_PSYCH_SEED:
                for alias in item.aliases:
                    records.append(
                        {
                            "key": clean_text(alias).lower(),
                            "display_name": item.display_name,
                            "canonical_generic": item.canonical_generic,
                            "atc_code": item.atc_code,
                            "source": item.source,
                        }
                    )

        for rec in records:
            key = str(rec["key"]).strip().lower()
            if not key or key in _NON_DRUG_STOPWORDS:
                continue
            self._exact_map[key] = rec
            ph = fold_persian_phonetic(key).replace(" ", "")
            self._phonetic_map.setdefault(ph, []).append(key)

        # Keep core neuro-psych keys + multi-char tokens for fast fuzzy matching
        core_keys = {
            clean_text(alias).lower() for item in _CORE_NEURO_PSYCH_SEED for alias in item.aliases
        }
        self._fuzzy_keys = sorted(core_keys)
        for key in self._fuzzy_keys:
            ph_key = fold_persian_phonetic(key).replace(" ", "")
            if ph_key:
                self._fuzzy_by_prefix.setdefault(ph_key[0], []).append(key)
                self._fuzzy_by_prefix_len.setdefault((ph_key[0], len(ph_key)), []).append(
                    (key, ph_key)
                )

    @property
    def vocabulary_size(self) -> int:
        return len(self._exact_map)

    def is_protected_medication_token(self, token: str) -> bool:
        """Return True if token is a known or near-known drug name (blocks silent spell-fix)."""
        cleaned = clean_text(token).lower()
        if cleaned in self._exact_map:
            return True
        if len(cleaned) >= 5 and cleaned not in _NON_DRUG_STOPWORDS:
            ph = fold_persian_phonetic(cleaned).replace(" ", "")
            if not ph:
                return False
            first_ch = ph[0]
            ph_len = len(ph)
            for delta in (-2, -1, 0, 1, 2):
                for key, ph_key in self._fuzzy_by_prefix_len.get((first_ch, ph_len + delta), ()):
                    if ph == ph_key:
                        return True
                    # Quick cheap length/Damerau-Levenshtein check before weighted call
                    if abs(len(key) - len(cleaned)) <= 2 and (
                        weighted_persian_edit_distance(cleaned, key) <= 1.2
                    ):
                        return True
        return False

    def _extract_local_dose_duration(
        self,
        cleaned: str,
        start: int,
        end: int,
        prev_end: int,
        next_start: int,
    ) -> tuple[str | None, str | None]:
        """Extract dose and duration strictly scoped to the mention's local clause (P1-A09).

        Prevents multi-drug bleed such as assigning Sertraline's `'50 میلی‌گرم'` / `'3 ماه'`
        to a neighboring un-dosed `'ملاتونین'`.
        """
        right_slice = cleaned[end:next_start]
        # Stop at clause delimiters or coordinating conjunctions separating another medication
        right_stop = re.search(r"(?:[،,;؛.\n]|\s+(?:ولی|اما|همراه\s+با|و)\s+)", right_slice)
        right_window = right_slice[: right_stop.start()] if right_stop else right_slice

        left_slice = cleaned[prev_end:start]
        left_splits = list(re.finditer(r"(?:[،,;؛.\n]|\s+(?:ولی|اما|همراه\s+با|و)\s+)", left_slice))
        left_window = left_slice[left_splits[-1].end() :] if left_splits else left_slice

        dose_match = _DOSE_RE.search(right_window) or _DOSE_RE.search(left_window)
        duration_match = _DURATION_RE.search(right_window) or _DURATION_RE.search(left_window)
        return (
            dose_match.group(0).strip() if dose_match else None,
            duration_match.group(0).strip() if duration_match else None,
        )

    def scan(self, text: str) -> MedicationCheckResult:
        """Detect medication mentions without ever silently mutating user text."""
        cleaned = clean_text(text)
        lowered = cleaned.lower()
        has_med_context = any(cue in lowered for cue in _MED_CONTEXT_CUES)

        raw_tokens = list(_WORD_RE.finditer(lowered))
        # Build non-overlapping candidate spans prioritizing 2-word exact phrases
        candidates: list[tuple[int, int, str]] = []
        skip_next = False
        for idx, tok_match in enumerate(raw_tokens):
            if skip_next:
                skip_next = False
                continue
            tok = tok_match.group(0)
            if idx + 1 < len(raw_tokens):
                next_match = raw_tokens[idx + 1]
                between = lowered[tok_match.end() : next_match.start()]
                if between.strip() == "":
                    bigram = f"{tok} {next_match.group(0)}"
                    if bigram in self._exact_map:
                        candidates.append((tok_match.start(), next_match.end(), bigram))
                        skip_next = True
                        continue
            candidates.append((tok_match.start(), tok_match.end(), tok))

        resolved_hits: list[tuple[int, int, str, dict[str, object], str, float]] = []
        seen_canonicals: set[str] = set()
        has_ambiguous = False

        for start, end, tok in candidates:
            if tok in _NON_DRUG_STOPWORDS or len(tok) < 4:
                continue

            matched_rec: dict[str, object] | None = None
            match_type: str = "exact"
            confidence = 1.0

            if tok in self._exact_map:
                matched_rec = self._exact_map[tok]
                src = str(matched_rec.get("source", ""))
                if "core_" not in src and not has_med_context:
                    continue
                match_type = "exact"
                confidence = 1.0
            elif has_med_context and len(tok) >= 5:
                best_key: str | None = None
                best_dist = 99.0
                best_ratio = 0.0
                for key in self._fuzzy_keys:
                    if abs(len(key) - len(tok)) > 2:
                        continue
                    if frozenset({tok, key}) in LOOK_ALIKE_EXCLUSIONS:
                        continue
                    dist = weighted_persian_edit_distance(tok, key)
                    ratio = fuzz.ratio(tok, key) / 100.0
                    if dist <= 1.2 and ratio >= 0.78 and dist < best_dist:
                        best_dist = dist
                        best_ratio = ratio
                        best_key = key
                if best_key is not None:
                    matched_rec = self._exact_map[best_key]
                    match_type = "fuzzy"
                    confidence = round(min(0.95, best_ratio), 3)
                    has_ambiguous = True

            if matched_rec is None:
                continue

            canonical = str(matched_rec.get("canonical_generic") or matched_rec["display_name"])
            if canonical in seen_canonicals:
                continue
            seen_canonicals.add(canonical)
            resolved_hits.append((start, end, tok, matched_rec, match_type, confidence))

        mentions: list[MedicationMention] = []
        for idx, (start, end, tok, matched_rec, match_type, confidence) in enumerate(resolved_hits):
            prev_end = resolved_hits[idx - 1][1] if idx > 0 else 0
            next_start = resolved_hits[idx + 1][0] if idx + 1 < len(resolved_hits) else len(cleaned)
            dose_text, duration_text = self._extract_local_dose_duration(
                cleaned, start, end, prev_end, next_start
            )

            canonical = str(matched_rec.get("canonical_generic") or matched_rec["display_name"])
            display_name = str(matched_rec["display_name"])
            dose_needed = dose_text is None
            duration_needed = duration_text is None

            missing_parts: list[str] = []
            if dose_needed:
                missing_parts.append("دوز مصرفی")
            if duration_needed:
                missing_parts.append("مدت زمان مصرف")

            if missing_parts:
                followup = " و ".join(missing_parts)
                prompt_fa = (
                    f"آیا منظور شما داروی «{display_name}» است؟ لطفاً نام دقیق دارو را تایید کرده "
                    f"و {followup} آن را هم ذکر کنید تا فقط پس از تایید شما ثبت شود."
                )
            else:
                prompt_fa = (
                    f"آیا مصرف داروی «{display_name}» (دوز: {dose_text}، مدت: {duration_text}) "
                    "را تایید می‌کنید تا در پرونده پیش از ویزیت ثبت شود؟"
                )

            mentions.append(
                MedicationMention(
                    raw_text=tok,
                    matched_name=display_name,
                    canonical_generic=canonical,
                    atc_code=str(matched_rec["atc_code"]) if matched_rec.get("atc_code") else None,
                    match_type="fuzzy" if match_type == "fuzzy" else "exact",
                    confidence=confidence,
                    requires_confirmation=True,
                    confirmed_by_patient=False,
                    dose_mentioned=dose_text,
                    duration_mentioned=duration_text,
                    dose_needed=dose_needed,
                    duration_needed=duration_needed,
                    confirmation_prompt_fa=prompt_fa,
                    source_provenance=str(matched_rec.get("source", "iran_fda_1400")),
                )
            )

        return MedicationCheckResult(
            mentions=mentions,
            has_ambiguous_medication=has_ambiguous,
            auto_modified_count=0,
        )


def _atc_to_specialty_weights(atc_code: str) -> dict[str, float]:
    """Map a normalized uppercase WHO ATC code to clinical specialty affinity weights."""
    atc = atc_code.strip().upper()
    if not atc:
        return {}
    if atc.startswith("N06BA"):
        return {"psychiatry": 0.88, "neurology": 0.55}
    if atc.startswith("N06DA") or atc.startswith("N06DX01"):
        return {"neurology": 0.90, "psychiatry": 0.65}
    if atc.startswith("N06AX21"):
        return {"psychiatry": 0.82, "neurology": 0.58}
    if atc.startswith("N06AA09"):
        return {"neurology": 0.72, "psychiatry": 0.72}
    if atc.startswith("N06AA04"):
        return {"psychiatry": 0.92, "psychology": 0.35}
    if atc.startswith("N06"):
        return {"psychiatry": 0.90, "psychology": 0.35}
    if atc.startswith("N05CH01"):
        return {"psychiatry": 0.65, "neurology": 0.55}
    if atc.startswith("N05"):
        return {"psychiatry": 0.92, "neurology": 0.25}
    if atc.startswith("N03AE01"):
        return {"neurology": 0.75, "psychiatry": 0.75}
    if atc.startswith("N03AG01"):
        return {"neurology": 0.82, "psychiatry": 0.75}
    if atc.startswith("N03AX09"):
        return {"neurology": 0.82, "psychiatry": 0.72}
    if atc.startswith("N03AX11"):
        return {"neurology": 0.90, "psychiatry": 0.30}
    if atc.startswith("N03"):
        return {"neurology": 0.92, "psychiatry": 0.25}
    if atc.startswith("N04AA02"):
        return {"neurology": 0.78, "psychiatry": 0.58}
    if atc.startswith("N04"):
        return {"neurology": 0.95}
    if atc.startswith("N02CC"):
        return {"neurology": 0.95}
    if atc.startswith("N02BF"):
        return {"neurology": 0.85, "psychiatry": 0.50}
    if atc.startswith("N07CA01"):
        return {"neurology": 0.85}
    if atc.startswith("M03BX01"):
        return {"neurology": 0.80}
    if atc.startswith("C07AA05"):
        return {"psychiatry": 0.50, "neurology": 0.50}
    if atc.startswith("N02"):
        return {"neurology": 0.45}
    return {}


def infer_medication_specialty_clues(
    med_result: MedicationCheckResult,
) -> dict[str, float]:
    """Infer dynamic specialty affinity clues in [0.0, 1.0] from detected medications.

    Uses WHO ATC prefixes and combines multiple mentions with ``max`` per specialty,
    weighted by mention confidence (exact=1.0, fuzzy<1.0). Never raises when
    ``atc_code`` is ``None`` or unrecognized.
    """
    clues: dict[str, float] = {}
    for mention in med_result.mentions:
        if not mention.atc_code:
            continue
        weights = _atc_to_specialty_weights(mention.atc_code)
        if not weights:
            continue
        conf = max(0.0, min(1.0, float(mention.confidence)))
        for specialty_slug, base_weight in weights.items():
            score = round(max(0.0, min(1.0, base_weight * conf)), 4)
            if score > clues.get(specialty_slug, 0.0):
                clues[specialty_slug] = score
    return clues
