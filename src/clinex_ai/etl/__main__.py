"""CLI entrypoint for running the idempotent Clinex AI ETL pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from clinex_ai.core.config import resolve_data_dir, resolve_project_root
from clinex_ai.db.session import create_db_engine, get_session_factory, init_db
from clinex_ai.etl.loader import load_specialties_from_json, run_etl_from_files

_PROJECT_ROOT = resolve_project_root()


def _resolve_path(path: Path) -> Path:
    if path.is_absolute() or path.exists():
        return path
    if path.parts and path.parts[0] == "data":
        data_candidate = resolve_data_dir().joinpath(*path.parts[1:])
        if data_candidate.exists():
            return data_candidate
    root_candidate = _PROJECT_ROOT / path
    return root_candidate if root_candidate.exists() else path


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

    specialties_file = _resolve_path(args.specialties_file)
    raw_dir = _resolve_path(args.raw_dir)
    if args.processed_dir.is_absolute() or args.raw_dir.exists():
        processed_dir = args.processed_dir
    elif args.processed_dir.parts and args.processed_dir.parts[0] == "data":
        processed_dir = resolve_data_dir().joinpath(*args.processed_dir.parts[1:])
    else:
        processed_dir = _PROJECT_ROOT / args.processed_dir

    try:
        specialties = load_specialties_from_json(specialties_file)
    except (OSError, ValueError) as exc:
        print(f"Failed to load specialties from {specialties_file}: {exc}", file=sys.stderr)
        return 1

    raw_files = sorted(raw_dir.glob("*.json"))
    if not raw_files:
        print(f"No raw JSON files found in {raw_dir}", file=sys.stderr)
        return 1

    engine = (
        create_db_engine(args.database_url, echo=False)
        if args.database_url is not None
        else create_db_engine()
    )
    init_db(engine)
    session_factory = get_session_factory(engine)
    try:
        with session_factory() as db:
            report = run_etl_from_files(
                db,
                raw_files,
                specialties,
                processed_dir=processed_dir,
            )
    except (OSError, ValueError) as exc:
        print(f"ETL failed: {exc}", file=sys.stderr)
        return 1
    finally:
        engine.dispose()

    print(json.dumps(report.model_dump(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
