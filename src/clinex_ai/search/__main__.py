"""CLI entrypoint for incremental SQL-to-Qdrant doctor vector indexing."""

from __future__ import annotations

import argparse
import json
import sys

from clinex_ai.core.config import get_settings
from clinex_ai.db.session import create_db_engine, get_session_factory, init_db
from clinex_ai.search.embedder import FastEmbedder
from clinex_ai.search.indexer import sync_doctors_to_qdrant
from clinex_ai.search.vector_store import QdrantVectorStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Index Clinex AI SQL doctor profiles into Qdrant incrementally."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-embed and upsert all doctors regardless of `embedded_at`.",
    )
    parser.add_argument(
        "--database-url",
        type=str,
        default=None,
        help="Optional SQLAlchemy database URL overriding `.env`.",
    )
    parser.add_argument(
        "--qdrant-path",
        type=str,
        default=None,
        help="Optional local Qdrant storage directory (or `:memory:`).",
    )
    parser.add_argument(
        "--qdrant-url",
        type=str,
        default=None,
        help="Optional remote Qdrant URL.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Optional FastEmbed multilingual model identifier.",
    )
    args = parser.parse_args(argv)

    if args.qdrant_path is not None and args.qdrant_url is not None:
        print(
            "Cannot specify both --qdrant-path and --qdrant-url simultaneously.",
            file=sys.stderr,
        )
        return 2

    settings = get_settings()
    engine = (
        create_db_engine(args.database_url, echo=False)
        if args.database_url is not None
        else create_db_engine(settings.database_url, echo=settings.db_echo)
    )
    init_db(engine)

    if args.qdrant_url is not None:
        qdrant_path = None
        qdrant_url = args.qdrant_url
    elif args.qdrant_path is not None:
        qdrant_path = args.qdrant_path
        qdrant_url = None
    else:
        qdrant_path = settings.qdrant_path
        qdrant_url = settings.qdrant_url
    model_name = args.model_name or settings.embedding_model_name

    vector_store = QdrantVectorStore(
        collection_name=settings.qdrant_collection_name,
        url=None if qdrant_path is not None else qdrant_url,
        api_key=settings.qdrant_api_key,
        path=qdrant_path,
    )
    embedder = FastEmbedder(model_name=model_name)

    try:
        with get_session_factory(engine)() as db:
            report = sync_doctors_to_qdrant(db, vector_store, embedder, force=args.force)
    except Exception as exc:  # noqa: BLE001
        print(f"Vector indexing failed: {exc}", file=sys.stderr)
        return 1
    finally:
        vector_store.close()
        engine.dispose()

    print(json.dumps(report.model_dump(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
