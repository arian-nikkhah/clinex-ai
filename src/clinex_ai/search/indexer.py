"""Idempotent incremental SQL-to-Qdrant doctor indexing pipeline (Phase 2, Step 2)."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import Field
from qdrant_client import models
from sqlalchemy import select
from sqlalchemy.orm import Session

from clinex_ai.db.models import Doctor
from clinex_ai.etl.pipeline import compute_bio_hash
from clinex_ai.schemas.common import BaseSchema
from clinex_ai.search.embedder import EmbedderProtocol, build_doctor_passage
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
    """Synchronize SQL doctor profiles into Qdrant incrementally and idempotently.

    - Embeds doctors with `embedded_at IS NULL`, missing from Qdrant, or when `force=True`.
    - Updates `Doctor.bio_hash` and `Doctor.embedded_at` in SQL after Qdrant upsert succeeds.
    - Prunes stale Qdrant points that no longer exist in SQL so SQL and Qdrant stay 1-to-1.
    """
    dim = embedder.dimension
    vector_store.ensure_collection(dim)

    doctors = list(db.execute(select(Doctor).order_by(Doctor.id.asc())).scalars().all())
    valid_ids = {doc.id for doc in doctors}
    existing_qdrant_ids = vector_store.list_point_ids()

    to_index: list[Doctor] = []
    skipped = 0
    for doc in doctors:
        needs_embed = force or doc.embedded_at is None or doc.id not in existing_qdrant_ids
        if needs_embed:
            to_index.append(doc)
        else:
            skipped += 1

    now = datetime.now(UTC)
    for start in range(0, len(to_index), batch_size):
        batch = to_index[start : start + batch_size]
        passages = [build_doctor_passage(doc) for doc in batch]
        vectors = embedder.embed_passages(passages)
        points: list[models.PointStruct] = []
        for doc, vec in zip(batch, vectors, strict=True):
            bio_hash = doc.bio_hash or compute_bio_hash(doc.bio)
            doc.bio_hash = bio_hash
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
                        "is_available": doc.is_available,
                        "bio_hash": bio_hash,
                    },
                )
            )
        vector_store.upsert_points(points)
        for doc in batch:
            doc.embedded_at = now

    db.commit()
    pruned = vector_store.prune_stale_ids(valid_ids)

    return IndexRunReport(
        model_name=embedder.model_name,
        vector_dimension=dim,
        total_sql_doctors=len(doctors),
        indexed_count=len(to_index),
        skipped_already_indexed=skipped,
        pruned_stale_count=pruned,
        total_qdrant_points=vector_store.count(),
    )
