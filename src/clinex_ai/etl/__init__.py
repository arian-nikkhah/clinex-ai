"""ETL pipeline package exports (Phase 1, Step 3)."""

from clinex_ai.etl.loader import (
    ETLRunReport,
    load_specialties_from_json,
    run_etl_from_files,
    upsert_doctors,
    upsert_specialties,
)
from clinex_ai.etl.pipeline import (
    compute_bio_hash,
    compute_passage_hash,
    extract_deduped_subspecialties,
    normalize_snappdoctor_record,
    validate_doctor_batch,
)

__all__ = [
    "ETLRunReport",
    "compute_bio_hash",
    "compute_passage_hash",
    "extract_deduped_subspecialties",
    "normalize_snappdoctor_record",
    "validate_doctor_batch",
    "load_specialties_from_json",
    "upsert_specialties",
    "upsert_doctors",
    "run_etl_from_files",
]
