"""CLI runner for Phase 2.5 offline doctor enrichment, graph seeding, and Qdrant v2 sync."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from clinex_ai.core.config import Settings
from clinex_ai.db import (
    create_db_engine,
    get_session_factory,
    migrate_phase_2_5_schema,
)
from clinex_ai.etl.clinical_enrichment import run_offline_enrichment_pipeline
from clinex_ai.knowledge.bridges import (
    load_clinical_bridges,
    save_default_clinical_bridges,
    seed_clinical_graph_to_sql,
)
from clinex_ai.nlp.medication_engine import MedicationAwarenessEngine
from clinex_ai.providers.gapgpt import GapGPTEmbeddingProvider, GapGPTLLMProvider
from clinex_ai.search.indexer import sync_clinical_bridges_to_qdrant, sync_doctors_hybrid_v2
from clinex_ai.search.vector_store import QdrantVectorStore

_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    settings = Settings.from_env()
    if not settings.gapgpt_api_key:
        print("ERROR: GAPGPT_API_KEY is not set in local .env.", file=sys.stderr)
        return 1

    engine = create_db_engine(settings.database_url, echo=False)
    migrate_phase_2_5_schema(engine)
    session_factory = get_session_factory(engine)

    # 1. Seed curated clinical bridge cards & graph-ready SQL tables
    bridges_path = save_default_clinical_bridges()
    cards = load_clinical_bridges(bridges_path)
    with session_factory() as db:
        nodes_created, edges_created = seed_clinical_graph_to_sql(db, cards)
    print(
        f"[GRAPH] Seeded clinical bridges ({len(cards)} cards) -> "
        f"nodes_created={nodes_created}, edges_created={edges_created}",
        flush=True,
    )

    # 2. Warm CPU native medication lexicon cache (Iran_FDA_1400 + medicine_ds + PersianMedQA)
    med_engine = MedicationAwarenessEngine(load_native_disk_sources=True)
    print(
        f"[MEDS] Built CPU medication lexicon vocabulary_size={med_engine.vocabulary_size}",
        flush=True,
    )

    # 3. Offline doctor cleaning & clinical bridge enrichment via LLM_OFFLINE_MODEL
    offline_llm = GapGPTLLMProvider(
        api_key=settings.gapgpt_api_key,
        model_name=settings.llm_offline_model,
        base_url=settings.gapgpt_base_url,
        default_timeout_seconds=30.0,
    )
    cache_path = _PROJECT_ROOT / "data" / "processed" / "doctors_enriched.json"
    print(
        f"[ENRICH] Starting offline enrichment of 291 doctors with {settings.llm_offline_model}...",
        flush=True,
    )
    with session_factory() as db:
        enrich_stats = run_offline_enrichment_pipeline(
            db,
            offline_llm,
            cache_path=cache_path,
            max_workers=4,
            force=False,
        )
    print("[ENRICH] Stats:", json.dumps(enrich_stats, ensure_ascii=False), flush=True)

    # 4. Sync 4-leg hybrid doctors (`clinex_doctors_v2` -> `clinex_doctors_active`)
    #    and clinical bridges (`clinex_bridges_v1` -> `clinex_bridges_active`) via GapGPT
    embedder = GapGPTEmbeddingProvider(
        api_key=settings.gapgpt_api_key,
        model_name=settings.embedding_model,
        base_url=settings.gapgpt_base_url,
        batch_size=16,
        timeout_seconds=45.0,
    )
    vector_store = QdrantVectorStore(
        collection_name=settings.qdrant_doctors_alias,
        url=None if settings.qdrant_path is not None else settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        path=settings.qdrant_path,
    )
    try:
        with session_factory() as db:
            doc_report = sync_doctors_hybrid_v2(
                db,
                vector_store,
                embedder,
                physical_collection="clinex_doctors_v2",
                alias_name=settings.qdrant_doctors_alias,
                force=True,
                batch_size=16,
            )
        bridge_count = sync_clinical_bridges_to_qdrant(
            cards,
            vector_store,
            embedder,
            physical_collection="clinex_bridges_v1",
            alias_name=settings.qdrant_bridges_alias,
            force=True,
        )
        print(
            "[QDRANT] Doctors synced:",
            json.dumps(doc_report.model_dump(), ensure_ascii=False),
            flush=True,
        )
        print(
            f"[QDRANT] Bridges synced: {bridge_count} points behind alias "
            f"'{settings.qdrant_bridges_alias}'",
            flush=True,
        )
    finally:
        vector_store.close()
        engine.dispose()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
