"""CLI entrypoint for running the idempotent Clinex AI ETL pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from clinex_ai.db.session import create_db_engine, get_session_factory, init_db
from clinex_ai.etl.loader import load_specialties_from_json, run_etl_from_files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the idempotent Clinex AI doctor & specialty ETL pipeline."
    )
    parser.add_argument(
        "--specialties-file",
        type=Path,
        default=Path("data/specialties.json"),
        help="Path to JSON array of dynamic SpecialtyCreate definitions.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing raw doctor JSON files (`*.json`).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Output directory for cleaned records, rejected rows, and ETL summary.",
    )
    parser.add_argument(
        "--database-url",
        type=str,
        default=None,
        help="Optional SQLAlchemy database URL overriding `.env`.",
    )
    args = parser.parse_args(argv)

    specialties = load_specialties_from_json(args.specialties_file)
    raw_files = sorted(args.raw_dir.glob("*.json"))
    if not raw_files:
        print(f"No raw JSON files found in {args.raw_dir}", file=sys.stderr)
        return 1

    engine = create_db_engine(args.database_url)
    init_db(engine)
    session_factory = get_session_factory(engine)
    try:
        with session_factory() as db:
            report = run_etl_from_files(
                db,
                raw_files,
                specialties,
                processed_dir=args.processed_dir,
            )
    finally:
        engine.dispose()

    print(json.dumps(report.model_dump(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
