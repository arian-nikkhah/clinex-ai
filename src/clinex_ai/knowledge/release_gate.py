"""Commercial license filter gate and read-only clinician sign-off pack builder."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from clinex_ai.schemas.clinical import ClinicalBridgeCard, DoctorClinicalEnrichment

T = TypeVar("T")

COMMERCIAL_ALLOWED_LICENSES: frozenset[str] = frozenset(
    {
        "clinex_proprietary_clean",
        "commercial_cleared",
        "public_domain_cc0",
    }
)

SANDBOX_ONLY_LICENSES: frozenset[str] = frozenset(
    {
        "research_sandbox_internal",
        "research_sandbox_mixed_provenance",
    }
)


@dataclass(frozen=True, slots=True)
class CommercialReleaseReport:
    """Summary of commercial licensing and clinician approval readiness."""

    ready_for_commercial_release: bool
    bridge_cards_total: int
    bridge_cards_approved: int
    bridge_cards_commercial_licensed: int
    bridge_cards_blocked_ids: tuple[str, ...]
    medication_entries_total: int
    medication_entries_commercial_licensed: int
    doctor_enrichments_total: int
    doctor_enrichments_approved: int
    doctor_enrichments_commercial_licensed: int
    blocking_reasons: tuple[str, ...]


def _extract_attr_or_key(item: Any, name: str) -> Any:
    if isinstance(item, dict):
        return item.get(name)
    return getattr(item, name, None)


def _is_commercial_cleared(item: Any) -> bool:
    """Return True only when an item has an allowed commercial license and clinician sign-off."""
    license_tag = _extract_attr_or_key(item, "license_tag")
    if not isinstance(license_tag, str) or license_tag not in COMMERCIAL_ALLOWED_LICENSES:
        return False
    review_status = _extract_attr_or_key(item, "review_status")
    if review_status is not None and review_status != "clinician_approved":
        return False
    return True


def evaluate_commercial_release_readiness(
    cards: Sequence[ClinicalBridgeCard],
    *,
    medication_entries: Sequence[Any] | None = None,
    doctor_enrichments: Sequence[DoctorClinicalEnrichment] | None = None,
) -> CommercialReleaseReport:
    """Evaluate whether clinical assets pass commercial licensing and clinician sign-off."""
    blocking: list[str] = []

    bridge_total = len(cards)
    bridge_approved = 0
    bridge_licensed = 0
    blocked_ids: list[str] = []
    for card in cards:
        is_approved = card.review_status == "clinician_approved"
        is_licensed = card.license_tag in COMMERCIAL_ALLOWED_LICENSES
        if is_approved:
            bridge_approved += 1
        if is_licensed:
            bridge_licensed += 1
        if not (is_approved and is_licensed):
            blocked_ids.append(card.bridge_id)

    if bridge_total == 0:
        blocking.append("no_clinical_bridge_cards")
    elif blocked_ids:
        unapproved = bridge_total - bridge_approved
        unlicensed = bridge_total - bridge_licensed
        if unapproved > 0:
            blocking.append(f"bridge_cards_pending_clinical_review:{unapproved}")
        if unlicensed > 0:
            blocking.append(f"bridge_cards_sandbox_or_unlicensed:{unlicensed}")

    meds = tuple(medication_entries) if medication_entries is not None else ()
    med_total = len(meds)
    med_licensed = sum(
        1
        for entry in meds
        if isinstance(_extract_attr_or_key(entry, "license_tag"), str)
        and _extract_attr_or_key(entry, "license_tag") in COMMERCIAL_ALLOWED_LICENSES
    )
    if med_total > 0 and med_licensed < med_total:
        blocking.append(f"medication_entries_unlicensed:{med_total - med_licensed}")

    enrichments = tuple(doctor_enrichments) if doctor_enrichments is not None else ()
    doc_total = len(enrichments)
    doc_approved = sum(1 for enr in enrichments if enr.review_status == "clinician_approved")
    doc_licensed = sum(
        1 for enr in enrichments if enr.license_tag in COMMERCIAL_ALLOWED_LICENSES
    )
    if doc_total > 0:
        if doc_approved < doc_total:
            blocking.append(f"doctor_enrichments_pending_review:{doc_total - doc_approved}")
        if doc_licensed < doc_total:
            blocking.append(f"doctor_enrichments_unlicensed:{doc_total - doc_licensed}")

    return CommercialReleaseReport(
        ready_for_commercial_release=len(blocking) == 0,
        bridge_cards_total=bridge_total,
        bridge_cards_approved=bridge_approved,
        bridge_cards_commercial_licensed=bridge_licensed,
        bridge_cards_blocked_ids=tuple(blocked_ids),
        medication_entries_total=med_total,
        medication_entries_commercial_licensed=med_licensed,
        doctor_enrichments_total=doc_total,
        doctor_enrichments_approved=doc_approved,
        doctor_enrichments_commercial_licensed=doc_licensed,
        blocking_reasons=tuple(blocking),
    )


def filter_commercial_assets(
    items: Sequence[T],
    *,
    commercial_release_mode: bool = False,
) -> list[T]:
    """Filter assets strictly to commercially cleared, clinician-approved items when enabled."""
    if not commercial_release_mode:
        return list(items)
    return [item for item in items if _is_commercial_cleared(item)]


def build_clinician_review_pack(
    cards: Sequence[ClinicalBridgeCard],
    *,
    medication_seed: Sequence[Any] | None = None,
    doctor_cards: Sequence[DoctorClinicalEnrichment] | None = None,
) -> dict[str, Any]:
    """Build a read-only structured review pack for Iranian neurologist/psychiatrist sign-off.

    Never mutates input records or upgrades ``review_status``.
    """
    bridge_items = [
        {
            "bridge_id": card.bridge_id,
            "icd11_code": card.icd11_code,
            "concept_fa": card.concept_fa,
            "concept_en": card.concept_en,
            "lay_expressions_fa": list(card.lay_expressions_fa),
            "specialty_routing_weights": dict(card.specialty_routing_weights),
            "source_provenance": card.source_provenance,
            "license_tag": card.license_tag,
            "review_status": card.review_status,
            "clinician_decision": None,
            "clinician_notes": "",
        }
        for card in cards
    ]

    med_items: list[dict[str, Any]] = []
    for entry in medication_seed or ():
        med_items.append(
            {
                "display_name": _extract_attr_or_key(entry, "display_name"),
                "canonical_generic": _extract_attr_or_key(entry, "canonical_generic"),
                "atc_code": _extract_attr_or_key(entry, "atc_code"),
                "aliases": list(_extract_attr_or_key(entry, "aliases") or ()),
                "source": _extract_attr_or_key(entry, "source"),
                "license_tag": _extract_attr_or_key(entry, "license_tag")
                or "research_sandbox_mixed_provenance",
                "review_status": _extract_attr_or_key(entry, "review_status")
                or "pending_clinical_review",
                "clinician_decision": None,
            }
        )

    doc_items: list[dict[str, Any]] = []
    for enr in doctor_cards or ():
        doc_items.append(
            {
                "doctor_id": enr.doctor_id,
                "specialty_slug": enr.clean_card.specialty_slug,
                "subspecialties": list(enr.clean_card.subspecialties),
                "clinical_focus": list(enr.clean_card.clinical_focus),
                "clinical_bio_clean": enr.clinical_bio_clean,
                "source_provenance": enr.source_provenance,
                "license_tag": enr.license_tag,
                "review_status": enr.review_status,
                "clinician_decision": None,
            }
        )

    return {
        "schema_version": "1.0",
        "purpose": "pre_pilot_iranian_neurologist_and_psychiatrist_signoff",
        "review_status_summary": {
            "bridge_cards_total": len(bridge_items),
            "bridge_cards_pending": sum(
                1 for b in bridge_items if b["review_status"] != "clinician_approved"
            ),
            "medications_total": len(med_items),
            "doctor_cards_total": len(doc_items),
        },
        "bridge_cards_for_review": bridge_items,
        "medication_seed_for_review": med_items,
        "doctor_cards_for_review": doc_items,
        "signoff_checklist": [
            "Verify Persian colloquial expressions map safely to clinical concepts.",
            "Verify specialty routing weights match Iranian neurology/psychiatry/psychology care.",
            "Verify WHO ATC codes and look-alike exclusions on medication entries.",
            "Confirm doctor clean_card evidence contains zero diagnostic/prescriptive claims.",
            "Confirm commercial license_tag clearance before switching commercial_release_mode.",
        ],
    }
