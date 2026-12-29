"""Pydantic v2 contracts for Phase 2.5 clinical cards, medication awareness, and 4-level triage."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from clinex_ai.schemas.common import BaseSchema

ReviewStatus = Literal["pending_clinical_review", "clinician_approved"]
EmergencyLevel = Literal[0, 1, 2, 3]


class CleanClinicalCard(BaseSchema):
    """Structured clinical summary separated from administrative/contact noise."""

    specialty_slug: str = Field(min_length=2, max_length=64)
    subspecialties: list[str] = Field(default_factory=list)
    clinical_focus: list[str] = Field(default_factory=list)
    conditions_treated: list[str] = Field(default_factory=list)
    procedures: list[str] = Field(default_factory=list)
    academic_credentials: list[str] = Field(default_factory=list)
    publications_summary: list[str] = Field(default_factory=list)
    admin_metadata: dict[str, object] = Field(
        default_factory=dict,
        description="Non-searchable contact/office metadata excluded from vector embeddings.",
    )


class DoctorClinicalEnrichment(BaseSchema):
    """Offline clinical bridge enrichment anchored to standard biomedical ontologies."""

    doctor_id: int = Field(ge=1)
    clean_card: CleanClinicalCard
    clinical_bio_clean: str = Field(
        min_length=5,
        description="Doctor bio stripped of phone numbers, office addresses, and admin noise.",
    )
    icd11_codes: list[str] = Field(default_factory=list)
    mesh_terms: list[str] = Field(default_factory=list)
    clinical_concepts_fa: list[str] = Field(default_factory=list)
    clinical_concepts_en: list[str] = Field(default_factory=list)
    neurobiology_mechanisms: list[str] = Field(default_factory=list)
    colloquial_complaints_fa: list[str] = Field(default_factory=list)
    source_provenance: str = Field(default="snappdoctor_bio+offline_llm_enrichment")
    license_tag: str = Field(default="research_sandbox_internal")
    enrichment_model: str = Field(default="gpt-6.1-terra")
    review_status: ReviewStatus = "pending_clinical_review"


class ClinicalNodeSchema(BaseSchema):
    """Graph-ready clinical entity node (portable to Neo4j without schema rewrite)."""

    node_key: str = Field(min_length=2, max_length=128)
    node_type: Literal["symptom", "disorder", "mechanism", "medication", "specialty", "procedure"]
    label_en: str = Field(min_length=1, max_length=255)
    label_fa: str | None = Field(default=None, max_length=255)
    canonical_ids: dict[str, str] = Field(
        default_factory=dict,
        description="External ontology identifiers (icd11, mesh, umls_cui, hpo, atc).",
    )
    source_provenance: str
    license_tag: str
    review_status: ReviewStatus = "pending_clinical_review"


class ClinicalEdgeSchema(BaseSchema):
    """Graph-ready directed clinical relationship between two ClinicalNodeSchema entities."""

    source_key: str = Field(min_length=2, max_length=128)
    target_key: str = Field(min_length=2, max_length=128)
    relation_type: str = Field(min_length=2, max_length=64)
    weight: float = Field(default=1.0, ge=0.0, le=1.0)
    source_provenance: str
    license_tag: str
    review_status: ReviewStatus = "pending_clinical_review"


class ClinicalBridgeCard(BaseSchema):
    """Atomic clinical bridge card indexed in Qdrant (`clinex_bridges_active`)."""

    bridge_id: str = Field(min_length=2, max_length=128)
    icd11_code: str | None = None
    mesh_ids: list[str] = Field(default_factory=list)
    concept_en: str = Field(min_length=2, max_length=255)
    concept_fa: str = Field(min_length=2, max_length=255)
    lay_expressions_fa: list[str] = Field(default_factory=list)
    neurobiology_mechanisms: list[str] = Field(default_factory=list)
    specialty_routing_weights: dict[str, float] = Field(default_factory=dict)
    red_flag_triggers: list[str] = Field(default_factory=list)
    source_provenance: str
    license_tag: str
    review_status: ReviewStatus = "pending_clinical_review"


class MedicationMention(BaseSchema):
    """Zero-Assumption medication detection payload requiring 100% patient confirmation."""

    raw_text: str = Field(min_length=1, max_length=128)
    matched_name: str = Field(min_length=1, max_length=200)
    canonical_generic: str | None = None
    atc_code: str | None = None
    match_type: Literal["exact", "fuzzy", "brand_alias"]
    confidence: float = Field(ge=0.0, le=1.0)
    requires_confirmation: Literal[True] = True
    confirmed_by_patient: bool = False
    dose_mentioned: str | None = None
    duration_mentioned: str | None = None
    dose_needed: bool = True
    duration_needed: bool = True
    confirmation_prompt_fa: str
    source_provenance: str = Field(default="iran_fda_1400+medicine_ds_persian+persianmedqa")


class MedicationCheckResult(BaseSchema):
    """Aggregate result of Zero-Assumption medication awareness scan."""

    mentions: list[MedicationMention] = Field(default_factory=list)
    has_ambiguous_medication: bool = False
    auto_modified_count: Literal[0] = 0


class LLMClinicalSignals(BaseSchema):
    """Five objective signals extracted by the online LLM (never assigns emergency level)."""

    complaint_domain: Literal["neurology", "psychiatry", "psychology", "mixed", "out_of_domain"] = (
        "mixed"
    )
    onset_speed: Literal[
        "sudden_thunderclap",
        "acute_hours_days",
        "subacute_weeks",
        "chronic_months_years",
        "unspecified",
    ] = "unspecified"
    neuro_red_flags: list[str] = Field(default_factory=list)
    psych_risk_signals: list[str] = Field(default_factory=list)
    is_persian_colloquial_hyperbole: bool = False
    clinical_expansion_terms: list[str] = Field(default_factory=list)
    negated_conditions: list[str] = Field(default_factory=list)
    multi_complaint: bool = False


class EmergencyAlertBox(BaseSchema):
    """Lightweight non-blocking Level 3 emergency guidance banner (115 / 123)."""

    show_banner: bool = True
    emergency_numbers: list[str] = Field(default_factory=lambda: ["115", "123"])
    blocks_user_flow: Literal[False] = False
    message_fa: str = Field(
        default=(
            "علائم گزارش‌شده می‌تواند نشانه وضعیت اورژانسی باشد. لطفاً در صورت تشدید یا خطر "
            "فوری بلافاصله با اورژانس ۱۱۵ یا اورژانس اجتماعی ۱۲۳ تماس بگیرید."
        )
    )


class TriageDecision(BaseSchema):
    """Deterministic Python 4-level triage decision with pending_clinical_review provenance."""

    emergency_level: EmergencyLevel
    online_priority_flipped: bool = False
    triggered_rules: list[str] = Field(default_factory=list)
    soft_screening_questions_fa: list[str] = Field(default_factory=list)
    emergency_alert: EmergencyAlertBox | None = None
    signals: LLMClinicalSignals
    rule_status: ReviewStatus = "pending_clinical_review"
    triage_engine_mode: Literal["minimal_baseline_v1"] = "minimal_baseline_v1"
    needs_future_semantic_review: bool = False
    source_references: list[str] = Field(
        default_factory=lambda: [
            "DSM-5-TR (pending_clinical_review)",
            "Kaplan & Sadock 9th Ed (pending_clinical_review)",
            "Adams & Victor Neurology (pending_clinical_review)",
        ]
    )


class ConfidenceGateResult(BaseSchema):
    """Deterministic 5-condition Confidence Gate evaluation metadata."""

    escalate_to_llm: bool = False
    triggered_conditions: list[str] = Field(default_factory=list)
    initial_top_score: float = Field(default=0.0, ge=0.0, le=1.0)
    specialty_margin: float | None = None
