"""Idempotent incremental SQL-to-Qdrant doctor & clinical bridge indexing (Phase 2 & 2.5)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from pydantic import Field
from qdrant_client import models
from sqlalchemy import select
from sqlalchemy.orm import Session

from clinex_ai.db.models import Doctor
from clinex_ai.etl.clinical_enrichment import (
    build_deterministic_enrichment,
    build_enriched_bridge_passage,
    strip_admin_noise,
)
from clinex_ai.etl.pipeline import compute_passage_hash
from clinex_ai.knowledge.bridges import build_bridge_passage
from clinex_ai.schemas.clinical import ClinicalBridgeCard, DoctorClinicalEnrichment
from clinex_ai.schemas.common import BaseSchema
from clinex_ai.search.embedder import EmbedderProtocol, build_doctor_passage
from clinex_ai.search.sparse_encoders import (
    encode_persian_bm25_sparse,
    encode_phonetic_ngram_sparse,
)
from clinex_ai.search.vector_store import QdrantVectorStore


class IndexRunReport(BaseSchema):
    """Structured report of a SQL-to-Qdrant vector indexing run."""

    model_name: str
    vector_dimension: int = Field(ge=1)
    total_sql_doctors: int = Field(ge=0)
    indexed_count: int = Field(ge=0)
    skipped_already_indexed: int = Field(ge=0)
    pruned_stale_count: int = Field(ge=0)
    total_qdrant_points: int = Field(ge=0)


def sync_doctors_to_qdrant(
    db: Session,
    vector_store: QdrantVectorStore,
    embedder: EmbedderProtocol,
    *,
    force: bool = False,
    batch_size: int = 32,
) -> IndexRunReport:
    """Synchronize SQL doctor profiles into a single-vector Qdrant collection (Phase 2 compat)."""
    dim = embedder.dimension
    vector_store.ensure_collection(dim, recreate_on_mismatch=force)

    doctors = list(db.execute(select(Doctor).order_by(Doctor.id.asc())).scalars().all())
    valid_ids = {doc.id for doc in doctors}
    existing_qdrant_ids = vector_store.list_point_ids()

    to_index: list[tuple[Doctor, str]] = []
    skipped = 0
    for doc in doctors:
        expected_hash = compute_passage_hash(doc.specialty_slug, doc.bio, doc.metadata_json)
        needs_embed = (
            force
            or doc.embedded_at is None
            or doc.bio_hash != expected_hash
            or doc.id not in existing_qdrant_ids
        )
        if needs_embed:
            to_index.append((doc, expected_hash))
        else:
            skipped += 1

    now = datetime.now(UTC)
    for start in range(0, len(to_index), batch_size):
        batch_pairs = to_index[start : start + batch_size]
        passages = [build_doctor_passage(doc) for doc, _ in batch_pairs]
        vectors = embedder.embed_passages(passages)
        points: list[models.PointStruct] = []
        for (doc, expected_hash), vec in zip(batch_pairs, vectors, strict=True):
            doc.bio_hash = expected_hash
            points.append(
                models.PointStruct(
                    id=doc.id,
                    vector=vec,
                    payload={
                        "doctor_id": doc.id,
                        "external_id": doc.external_id,
                        "source_platform": doc.source_platform,
                        "specialty_id": doc.specialty_id,
                        "specialty_slug": doc.specialty_slug,
                        "bio_hash": expected_hash,
                    },
                )
            )
        vector_store.upsert_points(points)
        for doc, _ in batch_pairs:
            doc.embedded_at = now

    db.commit()
    stale_ids = sorted(existing_qdrant_ids - valid_ids)
    pruned = vector_store.delete_ids(stale_ids)

    return IndexRunReport(
        model_name=embedder.model_name,
        vector_dimension=dim,
        total_sql_doctors=len(doctors),
        indexed_count=len(to_index),
        skipped_already_indexed=skipped,
        pruned_stale_count=pruned,
        total_qdrant_points=vector_store.count(),
    )


def sync_doctors_hybrid_v2(
    db: Session,
    vector_store: QdrantVectorStore,
    embedder: EmbedderProtocol,
    *,
    physical_collection: str = "clinex_doctors_v2",
    alias_name: str = "clinex_doctors_active",
    force: bool = False,
    batch_size: int = 16,
) -> IndexRunReport:
    """Sync cleaned & enriched doctors to 4-leg hybrid Qdrant collection behind an Alias."""
    dim = embedder.dimension
    vector_store.ensure_hybrid_collection(
        dim,
        collection_name=physical_collection,
        recreate_on_mismatch=force,
    )

    doctors = list(db.execute(select(Doctor).order_by(Doctor.id.asc())).scalars().all())
    valid_ids = {doc.id for doc in doctors}
    existing_qdrant_ids = vector_store.list_point_ids(collection_name=physical_collection)

    to_index: list[tuple[Doctor, DoctorClinicalEnrichment, str]] = []
    skipped = 0
    for doc in doctors:
        if doc.clinical_card_json:
            enrichment = DoctorClinicalEnrichment.model_validate(doc.clinical_card_json)
        else:
            enrichment = build_deterministic_enrichment(doc)

        expected_hash = compute_passage_hash(
            doc.specialty_slug,
            enrichment.clinical_bio_clean,
            {
                **(doc.metadata_json or {}),
                "enrichment_version": doc.enrichment_version or "none",
                "bridge_concepts": enrichment.clinical_concepts_fa,
            },
        )
        needs_embed = (
            force
            or doc.embedded_at is None
            or doc.bio_hash != expected_hash
            or doc.id not in existing_qdrant_ids
        )
        if needs_embed:
            to_index.append((doc, enrichment, expected_hash))
        else:
            skipped += 1

    now = datetime.now(UTC)
    for start in range(0, len(to_index), batch_size):
        batch = to_index[start : start + batch_size]
        bio_texts: list[str] = []
        bridge_texts: list[str] = []
        for doc, enr, _ in batch:
            clean_bio, _ = strip_admin_noise(enr.clinical_bio_clean)
            spec_hdr = (
                f"تخصص: {doc.specialty.name_fa} ({doc.specialty.name_en}) | "
                if doc.specialty is not None
                else ""
            )
            bio_texts.append(f"{spec_hdr}{clean_bio}")
            bridge_texts.append(build_enriched_bridge_passage(doc, enr))

        bio_vecs = embedder.embed_passages(bio_texts)
        bridge_vecs = embedder.embed_passages(bridge_texts)

        points: list[models.PointStruct] = []
        for (doc, enr, expected_hash), b_vec, br_vec, b_txt, br_txt in zip(
            batch, bio_vecs, bridge_vecs, bio_texts, bridge_texts, strict=True
        ):
            combined_sparse_text = f"{b_txt} {br_txt}"
            doc.bio_hash = expected_hash
            points.append(
                models.PointStruct(
                    id=doc.id,
                    vector={
                        "bio_dense": b_vec,
                        "bridge_dense": br_vec,
                        "lexical_bm25": encode_persian_bm25_sparse(combined_sparse_text),
                        "phonetic_ngram": encode_phonetic_ngram_sparse(combined_sparse_text),
                    },
                    payload={
                        "doctor_id": doc.id,
                        "external_id": doc.external_id,
                        "source_platform": doc.source_platform,
                        "specialty_id": doc.specialty_id,
                        "specialty_slug": doc.specialty_slug,
                        "bio_hash": expected_hash,
                        "review_status": enr.review_status,
                        "source_provenance": enr.source_provenance,
                        "license_tag": enr.license_tag,
                        "clinical_focus": enr.clean_card.clinical_focus,
                        "subspecialties": enr.clean_card.subspecialties,
                        "publications_summary": enr.clean_card.publications_summary,
                        # Non-searchable admin metadata stored strictly in Payload
                        "admin_metadata": enr.clean_card.admin_metadata,
                    },
                )
            )
        vector_store.upsert_points(points, collection_name=physical_collection)
        for doc, _, _ in batch:
            doc.embedded_at = now

    db.commit()
    stale_ids = sorted(existing_qdrant_ids - valid_ids)
    pruned = vector_store.delete_ids(stale_ids, collection_name=physical_collection)
    vector_store.set_alias(alias_name, physical_collection)

    return IndexRunReport(
        model_name=embedder.model_name,
        vector_dimension=dim,
        total_sql_doctors=len(doctors),
        indexed_count=len(to_index),
        skipped_already_indexed=skipped,
        pruned_stale_count=pruned,
        total_qdrant_points=vector_store.count(collection_name=physical_collection),
    )


def sync_clinical_bridges_to_qdrant(
    cards: Sequence[ClinicalBridgeCard],
    vector_store: QdrantVectorStore,
    embedder: EmbedderProtocol,
    *,
    physical_collection: str = "clinex_bridges_v1",
    alias_name: str = "clinex_bridges_active",
    force: bool = False,
) -> int:
    """Index atomic clinical bridge cards into Qdrant behind `clinex_bridges_active`."""
    dim = embedder.dimension
    vector_store.ensure_collection(
        dim,
        recreate_on_mismatch=force,
        collection_name=physical_collection,
    )
    passages = [build_bridge_passage(card) for card in cards]
    vectors = embedder.embed_passages(passages)
    points = [
        models.PointStruct(
            id=idx + 1,
            vector=vec,
            payload=card.model_dump(),
        )
        for idx, (card, vec) in enumerate(zip(cards, vectors, strict=True))
    ]
    vector_store.upsert_points(points, collection_name=physical_collection)
    vector_store.set_alias(alias_name, physical_collection)
    return len(points)
