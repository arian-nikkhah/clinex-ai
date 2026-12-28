"""Zero-cost migration from local SQLite + QdrantLocal to PostgreSQL 16 + Qdrant Server.

Strictly performs ZERO LLM or embedding API calls: all enriched doctor cards and 4-leg
precomputed vectors (`bio_dense`, `bridge_dense`, `lexical_bm25`, `phonetic_ngram`) are
copied verbatim from disk, and native Qdrant Server aliases are atomically activated.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models
from sqlalchemy import func, select, text
from sqlalchemy.engine import Engine

from clinex_ai.core.config import Settings, resolve_project_root
from clinex_ai.db.models import ClinicalEdge, ClinicalNode, Doctor, Specialty
from clinex_ai.db.session import create_db_engine, get_session_factory

_PROJECT_ROOT = resolve_project_root()


def _reset_pg_sequence(engine: Engine, table_name: str, pk_col: str = "id") -> None:
    """Synchronize PostgreSQL serial/identity sequence after explicit-ID backfill."""
    if engine.dialect.name != "postgresql":
        return
    with engine.begin() as conn:
        seq = conn.execute(
            text("SELECT pg_get_serial_sequence(:tbl, :col)"),
            {"tbl": table_name, "col": pk_col},
        ).scalar_one_or_none()
        if seq:
            conn.execute(
                text(
                    f"SELECT setval(:seq, COALESCE((SELECT MAX({pk_col}) FROM {table_name}), 1), "
                    f"(SELECT COUNT(*) > 0 FROM {table_name}))"
                ),
                {"seq": seq},
            )


def migrate_sql_data(source_sqlite_path: Path, target_db_url: str) -> dict[str, int]:
    """Copy specialties, doctors, clinical nodes, and edges idempotently preserving IDs."""
    if not source_sqlite_path.is_file():
        raise FileNotFoundError(f"Source SQLite DB not found: {source_sqlite_path}")

    src_engine = create_db_engine(f"sqlite:///{source_sqlite_path.as_posix()}", echo=False)
    dst_engine = create_db_engine(target_db_url, echo=False)
    src_sf = get_session_factory(src_engine)
    dst_sf = get_session_factory(dst_engine)

    try:
        with src_sf() as src_db:
            specialties = list(
                src_db.execute(select(Specialty).order_by(Specialty.id.asc())).scalars().all()
            )
            doctors = list(
                src_db.execute(select(Doctor).order_by(Doctor.id.asc())).scalars().all()
            )
            nodes = list(
                src_db.execute(select(ClinicalNode).order_by(ClinicalNode.id.asc())).scalars().all()
            )
            edges = list(
                src_db.execute(select(ClinicalEdge).order_by(ClinicalEdge.id.asc())).scalars().all()
            )

        with dst_sf() as dst_db:
            for sp in specialties:
                dst_db.merge(
                    Specialty(
                        id=sp.id,
                        slug=sp.slug,
                        name_fa=sp.name_fa,
                        name_en=sp.name_en,
                        category=sp.category,
                        description=sp.description,
                        created_at=sp.created_at,
                        updated_at=sp.updated_at,
                    )
                )
            dst_db.flush()

            for doc in doctors:
                dst_db.merge(
                    Doctor(
                        id=doc.id,
                        external_id=doc.external_id,
                        full_name=doc.full_name,
                        specialty_id=doc.specialty_id,
                        bio=doc.bio,
                        rating=doc.rating,
                        review_count=doc.review_count,
                        is_available=doc.is_available,
                        is_online=doc.is_online,
                        source_platform=doc.source_platform,
                        profile_url=doc.profile_url,
                        metadata_json=doc.metadata_json,
                        clinical_card_json=doc.clinical_card_json,
                        enrichment_version=doc.enrichment_version,
                        bio_hash=doc.bio_hash,
                        embedded_at=doc.embedded_at,
                        created_at=doc.created_at,
                        updated_at=doc.updated_at,
                    )
                )
            dst_db.flush()

            for node in nodes:
                dst_db.merge(
                    ClinicalNode(
                        id=node.id,
                        node_key=node.node_key,
                        node_type=node.node_type,
                        label_en=node.label_en,
                        label_fa=node.label_fa,
                        canonical_ids_json=node.canonical_ids_json,
                        source_provenance=node.source_provenance,
                        license_tag=node.license_tag,
                        review_status=node.review_status,
                        created_at=node.created_at,
                    )
                )
            dst_db.flush()

            for edge in edges:
                dst_db.merge(
                    ClinicalEdge(
                        id=edge.id,
                        source_node_id=edge.source_node_id,
                        target_node_id=edge.target_node_id,
                        relation_type=edge.relation_type,
                        weight=edge.weight,
                        source_provenance=edge.source_provenance,
                        license_tag=edge.license_tag,
                        review_status=edge.review_status,
                        created_at=edge.created_at,
                    )
                )
            dst_db.commit()

        for table in ("specialties", "doctors", "clinical_nodes", "clinical_edges"):
            _reset_pg_sequence(dst_engine, table)

        with dst_sf() as dst_db:
            return {
                "specialties": int(dst_db.execute(select(func.count(Specialty.id))).scalar_one()),
                "doctors": int(dst_db.execute(select(func.count(Doctor.id))).scalar_one()),
                "clinical_nodes": int(
                    dst_db.execute(select(func.count(ClinicalNode.id))).scalar_one()
                ),
                "clinical_edges": int(
                    dst_db.execute(select(func.count(ClinicalEdge.id))).scalar_one()
                ),
            }
    finally:
        src_engine.dispose()
        dst_engine.dispose()


def _set_server_alias_safely(
    remote_client: QdrantClient,
    alias_name: str,
    physical_collection: str,
) -> None:
    """Create or atomically switch a native alias on Qdrant Server."""
    existing_aliases = {a.alias_name for a in remote_client.get_aliases().aliases}
    ops: list[models.AliasOperations] = []
    if alias_name in existing_aliases:
        ops.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias_name)))
    ops.append(
        models.CreateAliasOperation(
            create_alias=models.CreateAlias(
                collection_name=physical_collection,
                alias_name=alias_name,
            )
        )
    )
    remote_client.update_collection_aliases(change_aliases_operations=ops)


def _normalize_remote_vector(raw_vec: Any) -> Any:
    """Convert retrieved QdrantLocal vector representation into PointStruct-ready format."""
    if isinstance(raw_vec, dict):
        converted: dict[str, Any] = {}
        for k, v in raw_vec.items():
            if isinstance(v, models.SparseVector):
                converted[k] = v
            elif isinstance(v, dict) and "indices" in v and "values" in v:
                converted[k] = models.SparseVector(
                    indices=list(v["indices"]), values=list(v["values"])
                )
            else:
                converted[k] = list(v)
        return converted
    return list(raw_vec)


def migrate_qdrant_vectors(
    local_qdrant_path: Path,
    target_qdrant_url: str,
    *,
    doctors_collection: str = "clinex_doctors_v2",
    doctors_alias: str = "clinex_doctors_active",
    bridges_collection: str = "clinex_bridges_v1",
    bridges_alias: str = "clinex_bridges_active",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Copy precomputed local Qdrant collections verbatim to Qdrant Server with native aliases."""
    if not local_qdrant_path.is_dir():
        raise FileNotFoundError(f"Local Qdrant directory not found: {local_qdrant_path}")

    local_client = QdrantClient(path=str(local_qdrant_path))
    remote_client = QdrantClient(url=target_qdrant_url, timeout=60)
    results: dict[str, Any] = {}

    try:
        specs = (
            (doctors_collection, doctors_alias, True),
            (bridges_collection, bridges_alias, False),
        )
        for col_name, alias_name, is_hybrid in specs:
            if not local_client.collection_exists(col_name):
                raise RuntimeError(f"Expected local collection '{col_name}' not found.")
            info = local_client.get_collection(col_name)
            vec_cfg = info.config.params.vectors
            sparse_cfg = info.config.params.sparse_vectors

            if not remote_client.collection_exists(col_name):
                remote_client.create_collection(
                    collection_name=col_name,
                    vectors_config=vec_cfg,  # type: ignore[arg-type]
                    sparse_vectors_config=sparse_cfg,
                )
                if is_hybrid:
                    remote_client.create_payload_index(
                        collection_name=col_name,
                        field_name="specialty_slug",
                        field_schema=models.PayloadSchemaType.KEYWORD,
                    )

            copied = 0
            next_offset: Any = None
            while True:
                records, next_offset = local_client.scroll(
                    collection_name=col_name,
                    limit=batch_size,
                    offset=next_offset,
                    with_payload=True,
                    with_vectors=True,
                )
                if not records:
                    break
                points = [
                    models.PointStruct(
                        id=rec.id,
                        vector=_normalize_remote_vector(rec.vector),
                        payload=dict(rec.payload) if isinstance(rec.payload, dict) else {},
                    )
                    for rec in records
                ]
                remote_client.upsert(collection_name=col_name, points=points, wait=True)
                copied += len(points)
                if next_offset is None:
                    break

            _set_server_alias_safely(remote_client, alias_name, col_name)
            remote_count = int(remote_client.count(collection_name=col_name, exact=True).count)
            results[col_name] = {
                "copied_points": copied,
                "remote_exact_count": remote_count,
                "alias": alias_name,
            }
        return results
    finally:
        local_client.close()
        remote_client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-cost migration from SQLite + QdrantLocal to PostgreSQL 16 + Qdrant Server"
    )
    parser.add_argument(
        "--sqlite-path",
        default=str(_PROJECT_ROOT / "data" / "processed" / "clinex_ai.db"),
    )
    parser.add_argument(
        "--qdrant-local-path",
        default=str(_PROJECT_ROOT / "data" / "processed" / "qdrant_db"),
    )
    parser.add_argument("--target-db-url", default=None)
    parser.add_argument("--target-qdrant-url", default="http://localhost:6333")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    target_db_url = args.target_db_url or settings.sync_database_url
    if not target_db_url.startswith("postgresql"):
        print(
            "ERROR: Target DB URL must point to PostgreSQL (pass --target-db-url or update .env).",
            file=sys.stderr,
        )
        return 1

    sql_counts = migrate_sql_data(Path(args.sqlite_path), target_db_url)
    qdrant_counts = migrate_qdrant_vectors(
        Path(args.qdrant_local_path),
        args.target_qdrant_url,
        doctors_alias=settings.qdrant_doctors_alias,
        bridges_alias=settings.qdrant_bridges_alias,
    )
    report = {
        "api_calls_made": 0,
        "estimated_api_cost_usd": 0.0,
        "postgresql_counts": sql_counts,
        "qdrant_server": qdrant_counts,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
