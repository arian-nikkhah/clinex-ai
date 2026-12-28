"""Curated Neuro-Psych clinical bridge cards and graph-ready SQL seeder (Phase 2.5)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from clinex_ai.core.config import resolve_data_dir
from clinex_ai.db.models import ClinicalEdge, ClinicalNode
from clinex_ai.schemas.clinical import ClinicalBridgeCard

_DEFAULT_BRIDGES_PATH = resolve_data_dir() / "clinical_bridges.json"

DEFAULT_CLINICAL_BRIDGES: tuple[dict[str, object], ...] = (
    {
        "bridge_id": "icd11_6A05_adhd_dopamine",
        "icd11_code": "6A05",
        "mesh_ids": ["D001289", "D004298", "D056344"],
        "concept_en": "Attention Deficit Hyperactivity Disorder (ADHD) & Executive Dysfunction",
        "concept_fa": "اختلال نقص توجه و بیش‌فعالی (ADHD) و اختلال کارکرد اجرایی",
        "lay_expressions_fa": [
            "عدم تمرکز شدید",
            "نمی‌توانم بیشتر از ۵ دقیقه روی یک موضوع تمرکز کنم",
            "حواس‌پرتی مداوم",
            "کارهایم را نصفه رها می‌کنم",
            "بی‌قراری و تکانشگری",
            "بیش‌فعالی کودک و بزرگسال",
        ],
        "neurobiology_mechanisms": [
            "dopaminergic pathway dysfunction",
            "اختلالات دوپامینی مغز",
            "prefrontal cortex executive dysfunction",
            "norepinephrine dysregulation",
            "reward circuit imbalance",
        ],
        "specialty_routing_weights": {"psychiatry": 0.95, "psychology": 0.90, "neurology": 0.78},
        "red_flag_triggers": [],
        "source_provenance": "WHO-ICD11-6A05+MeSH-D001289+PrimeKG+DSM5TR+KaplanSadock",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
    {
        "bridge_id": "icd11_8A80_migraine_headache",
        "icd11_code": "8A80",
        "mesh_ids": ["D008881", "D006261", "D018781"],
        "concept_en": "Migraine, Tension-Type, Cluster, and Thunderclap Headaches",
        "concept_fa": "میگرن، سردرد تنشی، سردرد خوشه‌ای و سردرد ناگهانی شدید",
        "lay_expressions_fa": [
            "سردرد ضربان‌دار یک‌طرفه",
            "سردرد شدید و حالت تهوع و حساسیت به نور",
            "میگرن مزمن تکراری",
            "سردرد ناگهانی انفجاری رعدآسا",
            "سرگیجه همراه با سردرد",
        ],
        "neurobiology_mechanisms": [
            "trigeminovascular pathway",
            "CGRP neuropeptide release",
            "cortical spreading depression",
            "serotonergic headache modulation",
        ],
        "specialty_routing_weights": {"neurology": 0.98, "psychiatry": 0.25, "psychology": 0.15},
        "red_flag_triggers": ["thunderclap_headache", "sudden_severe_new_headache"],
        "source_provenance": "WHO-ICD11-8A80+MeSH-D008881+AdamsVictor+BradleyDaroff",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
    {
        "bridge_id": "icd11_8A60_epilepsy_seizure",
        "icd11_code": "8A60",
        "mesh_ids": ["D004827", "D012640", "D004569"],
        "concept_en": "Epilepsy and Seizure Disorders",
        "concept_fa": "صرع و اختلالات تشنجی",
        "lay_expressions_fa": [
            "تشنج ناگهانی",
            "قفل شدن فک و لرزش کل بدن",
            "بیهوشی لحظه‌ای و خیره‌شدن",
            "صرع مقاوم به درمان",
            "نوار مغز EEG",
        ],
        "neurobiology_mechanisms": [
            "cortical hyperexcitability",
            "GABAergic inhibition deficit",
            "glutamatergic excitotoxicity",
            "ion channelopathy",
        ],
        "specialty_routing_weights": {"neurology": 0.99, "psychiatry": 0.20, "psychology": 0.10},
        "red_flag_triggers": ["active_seizure", "new_seizure_resolved"],
        "source_provenance": "WHO-ICD11-8A60+MeSH-D004827+AdamsVictor+PrimeKG",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
    {
        "bridge_id": "icd11_8A40_ms_demyelinating",
        "icd11_code": "8A40",
        "mesh_ids": ["D009103", "D003711", "D009901"],
        "concept_en": "Multiple Sclerosis & Demyelinating CNS Disorders",
        "concept_fa": "بیماری ام‌اس (MS) و اختلالات دمیلینه‌کننده سیستم عصبی",
        "lay_expressions_fa": [
            "تاری دید ناگهانی یک چشم",
            "گزگز و بی‌حسی دست و پا",
            "دوبینی و اختلال تعادل",
            "ام‌اس و پلاک مغزی در ام‌آر‌آی",
            "ضعف پیش‌رونده اندام‌ها",
        ],
        "neurobiology_mechanisms": [
            "autoimmune CNS demyelination",
            "optic neuritis",
            "white matter plaques",
            "neuroinflammation",
        ],
        "specialty_routing_weights": {"neurology": 0.99, "psychiatry": 0.15, "psychology": 0.10},
        "red_flag_triggers": ["sudden_vision_loss", "progressive_weakness"],
        "source_provenance": "WHO-ICD11-8A40+MeSH-D009103+AdamsVictor+BradleyDaroff",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
    {
        "bridge_id": "icd11_8A00_parkinson_movement_dopamine",
        "icd11_code": "8A00",
        "mesh_ids": ["D010300", "D009069", "D004298"],
        "concept_en": "Parkinson Disease, Tremor & Dopaminergic Movement Disorders",
        "concept_fa": "بیماری پارکینسون، لرزش دست و اختلالات حرکتی دوپامینی",
        "lay_expressions_fa": [
            "لرزش دست در حالت استراحت",
            "کندی حرکت و سفتی عضلات",
            "پارکینسون و اختلال راه رفتن",
            "تیک حرکتی و دیستونی",
        ],
        "neurobiology_mechanisms": [
            "nigrostriatal dopaminergic degeneration",
            "اختلالات دوپامینی مغز",
            "basal ganglia motor circuit",
            "alpha-synucleinopathy",
        ],
        "specialty_routing_weights": {"neurology": 0.98, "psychiatry": 0.25, "psychology": 0.10},
        "red_flag_triggers": [],
        "source_provenance": "WHO-ICD11-8A00+MeSH-D010300+PrimeKG+AdamsVictor",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
    {
        "bridge_id": "icd11_8B11_stroke_tia_acute",
        "icd11_code": "8B11",
        "mesh_ids": ["D020521", "D002546", "D006429"],
        "concept_en": "Acute Cerebrovascular Stroke & Transient Ischemic Attack (TIA)",
        "concept_fa": "سکته مغزی حاد و حمله ایسکمیک گذرا",
        "lay_expressions_fa": [
            "فلج ناگهانی یک سمت بدن",
            "کج شدن ناگهانی صورت و دهان",
            "سنگین شدن زبان و اختلال تکلم ناگهانی",
            "بی‌حسی یک‌طرفه ناگهانی دست و پا",
        ],
        "neurobiology_mechanisms": [
            "acute cerebral ischemia",
            "intracranial hemorrhage",
            "focal neurological deficit",
        ],
        "specialty_routing_weights": {"neurology": 1.0, "psychiatry": 0.05, "psychology": 0.05},
        "red_flag_triggers": ["hemiparesis", "facial_droop", "acute_aphasia"],
        "source_provenance": "WHO-ICD11-8B11+MeSH-D020521+AdamsVictor+BradleyDaroff",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
    {
        "bridge_id": "icd11_8C00_neuropathy_myopathy_als",
        "icd11_code": "8C00",
        "mesh_ids": ["D010523", "D009135", "D000690"],
        "concept_en": "Peripheral Neuropathy, Myopathy, Neuromuscular & Motor Neuron Disease (ALS)",
        "concept_fa": "نوروپاتی محیطی، میوپاتی، بیماری‌های عصبی‌عضلانی و ALS",
        "lay_expressions_fa": [
            "ضعف عضلانی پیش‌رونده و تحلیل عضلات",
            "سوزش و گزگز کف پا و دست",
            "نوار عصب و عضله EMG",
            "میوپاتی و ALS و میاستنی گراویس",
        ],
        "neurobiology_mechanisms": [
            "motor neuron degeneration",
            "peripheral nerve axonal demyelination",
            "neuromuscular junction disorder",
        ],
        "specialty_routing_weights": {"neurology": 0.99, "psychiatry": 0.05, "psychology": 0.05},
        "red_flag_triggers": ["progressive_weakness"],
        "source_provenance": "WHO-ICD11-8C00+MeSH-D010523+AdamsVictor+BradleyDaroff",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
    {
        "bridge_id": "icd11_MB48_vertigo_vestibular",
        "icd11_code": "MB48",
        "mesh_ids": ["D014717", "D004244"],
        "concept_en": "Vertigo, Dizziness & Vestibular Balance Disorders",
        "concept_fa": "سرگیجه چرخشی، عدم تعادل و اختلالات وستیبولار",
        "lay_expressions_fa": [
            "احساس چرخش اتاق و سرگیجه شدید",
            "عدم تعادل هنگام راه رفتن",
            "سیاهی رفتن چشم و سرگیجه ناگهانی",
        ],
        "neurobiology_mechanisms": [
            "vestibular pathway dysfunction",
            "cerebellar balance circuit",
            "brainstem ischemia differential",
        ],
        "specialty_routing_weights": {"neurology": 0.95, "psychiatry": 0.20, "psychology": 0.10},
        "red_flag_triggers": ["sudden_severe_new_vertigo"],
        "source_provenance": "WHO-ICD11-MB48+MeSH-D014717+AdamsVictor",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
    {
        "bridge_id": "icd11_7A00_sleep_insomnia",
        "icd11_code": "7A00",
        "mesh_ids": ["D007319", "D012893"],
        "concept_en": "Insomnia, Circadian & Neuro-Psychiatric Sleep Disorders",
        "concept_fa": "بی‌خوابی مزمن و اختلالات خواب عصبی-روانی",
        "lay_expressions_fa": [
            "شب‌ها خوابم نمی‌برد و بی‌خوابی شدید دارم",
            "بیدار شدن مکرر وسط شب با استرس",
            "کابوس شبانه و خستگی روزانه",
            "آپنه خواب و سندرم پای بی‌قرار",
        ],
        "neurobiology_mechanisms": [
            "hyperarousal HPA axis",
            "melatonin circadian dysregulation",
            "GABAergic sleep architecture",
            "dopaminergic restless legs",
        ],
        "specialty_routing_weights": {"psychiatry": 0.90, "neurology": 0.80, "psychology": 0.75},
        "red_flag_triggers": [],
        "source_provenance": "WHO-ICD11-7A00+MeSH-D007319+DSM5TR+AdamsVictor",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
    {
        "bridge_id": "icd11_6A70_major_depression_suicide",
        "icd11_code": "6A70",
        "mesh_ids": ["D003865", "D013405", "D012701"],
        "concept_en": "Major Depressive Disorder, Hopelessness & Suicidal Risk",
        "concept_fa": "افسردگی شدید، ناامیدی عمیق و ریسک آسیب به خود",
        "lay_expressions_fa": [
            "افسردگی شدید و بی‌انگیزگی کامل",
            "احساس پوچی و ناامیدی عمیق و تنهایی",
            "گریه مداوم و درد روحی شدید",
            "افکار خودکشی و تمام کردن زندگی",
            "مصرف عمدی قرص برای آسیب به خود",
        ],
        "neurobiology_mechanisms": [
            "serotonergic and noradrenergic dysregulation",
            "mesolimbic dopaminergic anhedonia",
            "HPA axis stress hyperactivity",
        ],
        "specialty_routing_weights": {"psychiatry": 0.98, "psychology": 0.90, "neurology": 0.15},
        "red_flag_triggers": [
            "active_self_harm_or_overdose",
            "suicidal_ideation_no_active_attempt",
            "severe_depression_hopelessness",
        ],
        "source_provenance": "WHO-ICD11-6A70+MeSH-D003865+DSM5TR+KaplanSadock",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
    {
        "bridge_id": "icd11_6A60_bipolar_mood",
        "icd11_code": "6A60",
        "mesh_ids": ["D001714", "D019964"],
        "concept_en": "Bipolar Disorder & Severe Mood Swings",
        "concept_fa": "اختلال دوقطبی و نوسانات شدید خلقی",
        "lay_expressions_fa": [
            "نوسانات شدید خلق بین افسردگی و انرژی بیش‌ازحد",
            "بی‌خوابی چندروزه همراه با پرحرفی و خرج کردن بی‌رویه",
            "اختلال دوقطبی و شیدایی",
        ],
        "neurobiology_mechanisms": [
            "catecholamine mood cycling",
            "dopaminergic hyperactivation in mania",
            "circadian rhythm instability",
        ],
        "specialty_routing_weights": {"psychiatry": 0.99, "psychology": 0.65, "neurology": 0.20},
        "red_flag_triggers": ["acute_mania_or_crisis"],
        "source_provenance": "WHO-ICD11-6A60+MeSH-D001714+DSM5TR+KaplanSadock",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
    {
        "bridge_id": "icd11_6B01_panic_anxiety",
        "icd11_code": "6B01",
        "mesh_ids": ["D016584", "D001008"],
        "concept_en": "Panic Disorder & Generalized Anxiety Disorder",
        "concept_fa": "حملات پانیک و اختلال اضطراب فراگیر",
        "lay_expressions_fa": [
            "حملات پانیک و تپش قلب ناگهانی",
            "تنگی نفس عصبی و ترس از مرگ ناگهانی",
            "اضطراب شدید و دلشوره مداوم",
            "استرس و نگرانی همیشگی",
        ],
        "neurobiology_mechanisms": [
            "amygdala hyperreactivity",
            "autonomic sympathetic surge",
            "GABAergic and serotonergic anxiety pathway",
        ],
        "specialty_routing_weights": {"psychiatry": 0.94, "psychology": 0.92, "neurology": 0.25},
        "red_flag_triggers": ["acute_panic_or_crisis"],
        "source_provenance": "WHO-ICD11-6B01+MeSH-D016584+DSM5TR+KaplanSadock",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
    {
        "bridge_id": "icd11_6B20_ocd_obsessive",
        "icd11_code": "6B20",
        "mesh_ids": ["D009771"],
        "concept_en": "Obsessive-Compulsive Disorder (OCD)",
        "concept_fa": "اختلال وسواس فکری و عملی (OCD)",
        "lay_expressions_fa": [
            "وسواس فکری شدید و افکار مزاحم تکراری",
            "شستشوی مداوم دست و چک کردن چندباره قفل و گاز",
            "وسواس نجاست و پاکی",
        ],
        "neurobiology_mechanisms": [
            "cortico-striato-thalamo-cortical (CSTC) loop",
            "serotonergic modulation",
        ],
        "specialty_routing_weights": {"psychiatry": 0.96, "psychology": 0.93, "neurology": 0.20},
        "red_flag_triggers": [],
        "source_provenance": "WHO-ICD11-6B20+MeSH-D009771+DSM5TR+KaplanSadock",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
    {
        "bridge_id": "icd11_6B40_ptsd_trauma",
        "icd11_code": "6B40",
        "mesh_ids": ["D013313"],
        "concept_en": "Post-Traumatic Stress Disorder (PTSD) & Trauma",
        "concept_fa": "اختلال استرس پس از سانحه (PTSD) و تروما",
        "lay_expressions_fa": [
            "یادآوری مکرر خاطرات تلخ و حادثه",
            "کابوس و گوش‌به‌زنگی شدید پس از تصادف یا سوگ",
            "تروما و شوک روحی",
        ],
        "neurobiology_mechanisms": [
            "amygdala-hippocampal fear conditioning",
            "noradrenergic hyperarousal",
        ],
        "specialty_routing_weights": {"psychology": 0.95, "psychiatry": 0.90, "neurology": 0.15},
        "red_flag_triggers": [],
        "source_provenance": "WHO-ICD11-6B40+MeSH-D013313+DSM5TR+KaplanSadock",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
    {
        "bridge_id": "icd11_6A20_psychosis_schizophrenia",
        "icd11_code": "6A20",
        "mesh_ids": ["D011618", "D012559", "D004298"],
        "concept_en": "Psychotic Disorders, Hallucinations & Delusions",
        "concept_fa": "اختلالات سایکوتیک، توهم، هذیان و اسکیزوفرنی",
        "lay_expressions_fa": [
            "شنیدن صداهایی که دیگران نمی‌شنوند",
            "بدبینی شدید و احساس تحت تعقیب بودن",
            "توهم و هذیان و اسکیزوفرنی",
        ],
        "neurobiology_mechanisms": [
            "mesolimbic dopaminergic hyperactivity",
            "اختلالات دوپامینی مغز",
            "NMDA glutamatergic hypofunction",
        ],
        "specialty_routing_weights": {"psychiatry": 0.99, "neurology": 0.35, "psychology": 0.40},
        "red_flag_triggers": ["acute_psychosis_or_crisis"],
        "source_provenance": "WHO-ICD11-6A20+MeSH-D011618+DSM5TR+KaplanSadock+PrimeKG",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
    {
        "bridge_id": "icd11_6A02_child_neurodev",
        "icd11_code": "6A02",
        "mesh_ids": ["D001321", "D002653"],
        "concept_en": "Child & Adolescent Neurodevelopmental, Learning & Behavioral Disorders",
        "concept_fa": "اختلالات رشدی، یادگیری، رفتاری کودک و نوجوان و اوتیسم",
        "lay_expressions_fa": [
            "بیش‌فعالی و افت تحصیلی کودک",
            "اختلال یادگیری و تاخیر گفتار کودک",
            "پرخاشگری و لجبازی نوجوان",
            "طیف اوتیسم و ارتباط اجتماعی کودک",
        ],
        "neurobiology_mechanisms": [
            "neurodevelopmental synaptic pruning",
            "executive function maturation",
        ],
        "specialty_routing_weights": {"psychology": 0.95, "psychiatry": 0.88, "neurology": 0.65},
        "red_flag_triggers": [],
        "source_provenance": "WHO-ICD11-6A02+MeSH-D001321+DSM5TR",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
    {
        "bridge_id": "icd11_6D70_memory_dementia",
        "icd11_code": "6D70",
        "mesh_ids": ["D000544", "D003704"],
        "concept_en": "Cognitive Decline, Memory Loss & Dementia (Alzheimer)",
        "concept_fa": "اختلال حافظه، فراموشی پیش‌رونده، دمانس و آلزایمر",
        "lay_expressions_fa": [
            "فراموشی شدید و گم کردن وسایل و مسیرها",
            "آلزایمر و افت حافظه سالمندان",
            "اختلال شناختی و گیجی",
        ],
        "neurobiology_mechanisms": [
            "cholinergic deficit",
            "amyloid-beta and tau neurodegeneration",
            "hippocampal atrophy",
        ],
        "specialty_routing_weights": {"neurology": 0.96, "psychiatry": 0.78, "psychology": 0.50},
        "red_flag_triggers": [],
        "source_provenance": "WHO-ICD11-6D70+MeSH-D000544+AdamsVictor+DSM5TR",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
    {
        "bridge_id": "icd11_QD85_burnout_couples_psychotherapy",
        "icd11_code": "QD85",
        "mesh_ids": ["D011613", "D013315"],
        "concept_en": "Everyday Stress, Burnout, Couples & Psychotherapy",
        "concept_fa": "استرس روزمره، فرسودگی شغلی، تعارضات زوجی و روان‌درمانی",
        "lay_expressions_fa": [
            "استرس روزمره و فشار کاری",
            "مشکلات ارتباطی و مشاوره ازدواج و خانواده",
            "عدم اعتمادبه‌نفس و مدیریت خشم",
            "روان‌درمانی فردی و طرحواره‌درمانی",
        ],
        "neurobiology_mechanisms": ["chronic stress adaptation"],
        "specialty_routing_weights": {"psychology": 0.98, "psychiatry": 0.45, "neurology": 0.05},
        "red_flag_triggers": [],
        "source_provenance": "WHO-ICD11-QD85+MeSH-D011613+DSM5TR",
        "license_tag": "research_sandbox_mixed_provenance",
        "review_status": "pending_clinical_review",
    },
)


def load_clinical_bridges(path: Path | None = None) -> list[ClinicalBridgeCard]:
    """Load validated clinical bridge cards from JSON file (creating default seed if absent)."""
    target = path or _DEFAULT_BRIDGES_PATH
    if target.is_file():
        raw = json.loads(target.read_text(encoding="utf-8"))
        return [ClinicalBridgeCard.model_validate(item) for item in raw]
    return [ClinicalBridgeCard.model_validate(item) for item in DEFAULT_CLINICAL_BRIDGES]


def save_default_clinical_bridges(path: Path | None = None) -> Path:
    """Persist the default curated clinical bridge cards JSON file."""
    target = path or _DEFAULT_BRIDGES_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    cards = [ClinicalBridgeCard.model_validate(item) for item in DEFAULT_CLINICAL_BRIDGES]
    target.write_text(
        json.dumps([c.model_dump() for c in cards], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target


def build_bridge_passage(card: ClinicalBridgeCard) -> str:
    """Format a compact, high-signal bridge card passage for Qdrant indexing."""
    parts = [
        f"مفهوم بالینی: {card.concept_fa} ({card.concept_en})",
        "علائم عامیانه: " + "، ".join(card.lay_expressions_fa),
        "مسیرها و سازوکارها: " + "، ".join(card.neurobiology_mechanisms),
    ]
    if card.icd11_code:
        parts.append(f"ICD-11: {card.icd11_code}")
    return " | ".join(parts)


def seed_clinical_graph_to_sql(
    db: Session,
    cards: Sequence[ClinicalBridgeCard],
) -> tuple[int, int]:
    """Populate graph-ready `clinical_nodes` and `clinical_edges` idempotently from bridge cards."""
    existing_nodes = {
        n.node_key: n for n in db.execute(select(ClinicalNode)).scalars().all()
    }
    existing_edges = {
        (e.source_node_id, e.target_node_id, e.relation_type)
        for e in db.execute(select(ClinicalEdge)).scalars().all()
    }

    created_nodes = 0
    created_edges = 0

    def _get_or_create_node(
        node_key: str,
        node_type: str,
        label_en: str,
        label_fa: str | None,
        canonical_ids: dict[str, str],
        provenance: str,
        license_tag: str,
    ) -> ClinicalNode:
        nonlocal created_nodes
        if node_key in existing_nodes:
            return existing_nodes[node_key]
        node = ClinicalNode(
            node_key=node_key,
            node_type=node_type,
            label_en=label_en,
            label_fa=label_fa,
            canonical_ids_json=canonical_ids,
            source_provenance=provenance,
            license_tag=license_tag,
            review_status="pending_clinical_review",
        )
        db.add(node)
        db.flush()
        existing_nodes[node_key] = node
        created_nodes += 1
        return node

    def _ensure_edge(
        src_node: ClinicalNode,
        tgt_node: ClinicalNode,
        relation_type: str,
        weight: float,
        provenance: str,
        license_tag: str,
    ) -> None:
        nonlocal created_edges
        key = (src_node.id, tgt_node.id, relation_type)
        if key in existing_edges:
            return
        db.add(
            ClinicalEdge(
                source_node_id=src_node.id,
                target_node_id=tgt_node.id,
                relation_type=relation_type,
                weight=weight,
                source_provenance=provenance,
                license_tag=license_tag,
                review_status="pending_clinical_review",
            )
        )
        existing_edges.add(key)
        created_edges += 1

    for card in cards:
        canonical: dict[str, str] = {}
        if card.icd11_code:
            canonical["icd11"] = card.icd11_code
        if card.mesh_ids:
            canonical["mesh"] = ",".join(card.mesh_ids)

        disorder_node = _get_or_create_node(
            node_key=card.bridge_id,
            node_type="disorder",
            label_en=card.concept_en,
            label_fa=card.concept_fa,
            canonical_ids=canonical,
            provenance=card.source_provenance,
            license_tag=card.license_tag,
        )

        for mech in card.neurobiology_mechanisms:
            mech_key = "mech_" + "_".join(mech.lower().split())[:80]
            mech_node = _get_or_create_node(
                node_key=mech_key,
                node_type="mechanism",
                label_en=mech,
                label_fa=None,
                canonical_ids={},
                provenance=card.source_provenance,
                license_tag=card.license_tag,
            )
            _ensure_edge(
                disorder_node,
                mech_node,
                "involves_mechanism",
                0.9,
                card.source_provenance,
                card.license_tag,
            )

        for spec_slug, weight in card.specialty_routing_weights.items():
            spec_node = _get_or_create_node(
                node_key=f"specialty_{spec_slug}",
                node_type="specialty",
                label_en=spec_slug,
                label_fa=None,
                canonical_ids={"specialty_slug": spec_slug},
                provenance=card.source_provenance,
                license_tag=card.license_tag,
            )
            _ensure_edge(
                disorder_node,
                spec_node,
                "routed_to_specialty",
                weight,
                card.source_provenance,
                card.license_tag,
            )

    db.commit()
    return created_nodes, created_edges
