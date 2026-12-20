"""Idempotent incremental SQL-to-Qdrant doctor indexing pipeline (Phase 2, Step 2)."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import Field
from qdrant_client import models
from sqlalchemy import select
from sqlalchemy.orm import Session

from clinex_ai.db.models import Doctor
from clinex_ai.etl.pipeline import compute_passage_hash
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

    - Embeds doctors with `embedded_at IS NULL`, passage-hash drift, missing from Qdrant,
      or when `force=True`.
    - Recreates the collection cleanly if `force=True` and the embedding dimension changed.
    - Updates `Doctor.bio_hash` and `Doctor.embedded_at` in SQL after Qdrant upsert succeeds.
    - Prunes stale Qdrant points that no longer exist in SQL using a single ID scan.
    """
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
