"""Baseline lock manifest and engineering documentation drift-gate checks."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote
from uuid import uuid4

import pytest
from pydantic import BaseModel, ValidationError

import clinex_ai.db.models  # noqa: F401 — ensure all ORM models register on Base.metadata
import clinex_ai.schemas as schemas
from clinex_ai.db.base import Base
from clinex_ai.main import app

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "docs" / "LOCK_MANIFEST.json"
AGENTS_PATH = REPO_ROOT / "AGENTS.md"
README_PATH = REPO_ROOT / "README.md"
GOVERNANCE_PATH = REPO_ROOT / "docs" / "GOVERNANCE.md"
INDEX_PATH = REPO_ROOT / "docs" / "INDEX.md"
ARCHITECTURE_BASELINE_PATH = REPO_ROOT / "docs" / "ARCHITECTURE_BASELINE.md"
ADR_LOG_PATH = REPO_ROOT / "docs" / "ADR_LOG.md"
UPGRADE_PLAN_PATH = REPO_ROOT / "docs" / "archive" / "ARCHITECTURE_UPGRADE_PLAN.md"

IGNORED_MARKDOWN_DOCS: frozenset[str] = frozenset({"docs/PERSONAL_GUIDE_FA.md"})
REQUIRED_MARKDOWN_DOCS: frozenset[str] = frozenset(
    {
        "AGENTS.md",
        "README.md",
        "docs/INDEX.md",
        "docs/GOVERNANCE.md",
        "docs/ARCHITECTURE_BASELINE.md",
        "docs/ADR_LOG.md",
        "docs/PHASE_2_5_CONTRACT.md",
        "docs/PHASE_A_CONTRACT.md",
        "docs/archive/ARCHITECTURE_UPGRADE_PLAN.md",
    }
)
DOCS_TO_CHECK_LINKS: tuple[Path, ...] | None = None

# (module_attr_name, line_limit, inclusive)
DOC_LINE_BUDGET_SPECS: tuple[tuple[str, int, bool], ...] = (
    ("AGENTS_PATH", 80, True),
    ("GOVERNANCE_PATH", 80, True),
    ("INDEX_PATH", 120, False),
    ("ARCHITECTURE_BASELINE_PATH", 180, False),
)

EXPECTED_SCHEMA_VERSION = "1.0"
EXPECTED_HASH_MODE = "sha256_lf_normalized"
EXPECTED_BASELINE_COMMIT = "26c6095"

REQUIRED_HARD_LOCK: frozenset[str] = frozenset(
    {
        "eval/holdout_test_set.json",
        "eval/holdout_benchmark_report.json",
        "tests/fixtures/persian_negation_triage_cases.json",
        "src/clinex_ai/nlp/negation.py",
        "src/clinex_ai/triage/signal_extractor.py",
        "alembic/versions/0001_phase_a_initial_schema.py",
        "alembic/versions/0002_phase_a_updated_at_triggers.py",
    }
)

REQUIRED_CONTRACT_LOCK: frozenset[str] = frozenset(
    {
        "docs/PHASE_2_5_CONTRACT.md",
        "docs/PHASE_A_CONTRACT.md",
        "docs/ARCHITECTURE_BASELINE.md",
        "docs/ADR_LOG.md",
    }
)

CLINICAL_RED_LINE_FIELDS: tuple[str, ...] = (
    "is_diagnosis",
    "is_prescription",
    "requires_confirmation",
    "confirmed_by_patient",
    "patient_approved",
    "blocks_user_flow",
    "auto_modified_count",
)

_HTTP_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE"})
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_FENCED_CODE_RE = re.compile(r"(```|~~~).*?\1", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_EXTERNAL_SCHEME_RE = re.compile(r"^(?:https?|mailto|tel|ftp|data):", re.IGNORECASE)
_TABLE_SEP_CELL_RE = re.compile(r"^:?-{3,}:?$")
_SQL_IDENT_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")


def _sha256_lf_normalized(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _load_manifest() -> dict[str, Any]:
    assert MANIFEST_PATH.is_file(), f"Missing lock manifest: {MANIFEST_PATH}"
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), "LOCK_MANIFEST.json root must be a JSON object."
    return raw


def _discover_alembic_migrations(repo_root: Path) -> set[str]:
    versions_dir = repo_root / "alembic" / "versions"
    assert versions_dir.is_dir(), f"Missing Alembic versions directory: {versions_dir}"
    return {
        migration.relative_to(repo_root).as_posix()
        for migration in versions_dir.glob("*.py")
        if migration.name != "__init__.py"
    }


def _collect_markdown_docs_for_links(repo_root: Path) -> list[Path]:
    if DOCS_TO_CHECK_LINKS is not None:
        return list(DOCS_TO_CHECK_LINKS)

    docs_dir = repo_root / "docs"
    assert docs_dir.is_dir(), f"Missing docs directory: {docs_dir}"

    collected: list[Path] = [repo_root / "AGENTS.md", repo_root / "README.md"]
    for md_path in sorted(docs_dir.rglob("*.md")):
        rel_posix = md_path.relative_to(repo_root).as_posix()
        if rel_posix in IGNORED_MARKDOWN_DOCS:
            continue
        collected.append(md_path)

    collected_rel = {
        path.relative_to(repo_root).as_posix()
        for path in collected
        if path.is_file()
    }
    missing_required = sorted(REQUIRED_MARKDOWN_DOCS - collected_rel)
    assert not missing_required, (
        f"Missing required Markdown docs for link validation: {missing_required}"
    )
    return collected


def _extract_relative_link_targets(markdown_text: str) -> list[str]:
    without_fences = _FENCED_CODE_RE.sub("", markdown_text)
    without_inline_code = _INLINE_CODE_RE.sub("", without_fences)
    targets: list[str] = []
    for match in _MARKDOWN_LINK_RE.finditer(without_inline_code):
        raw_target = match.group(1).strip()
        if not raw_target or raw_target.startswith("#"):
            continue
        if _EXTERNAL_SCHEME_RE.match(raw_target):
            continue
        if raw_target.startswith("<") and ">" in raw_target:
            target_part = raw_target[1 : raw_target.index(">")]
        else:
            target_part = raw_target.split(maxsplit=1)[0]
        path_only = unquote(target_part.split("#", 1)[0].split("?", 1)[0]).strip()
        if path_only:
            targets.append(path_only)
    return targets


def _extract_markdown_section_lines(markdown_text: str, heading_prefix: str) -> list[str]:
    lines = markdown_text.splitlines()
    collecting = False
    section_lines: list[str] = []
    for line in lines:
        if not collecting:
            if line.startswith(heading_prefix):
                collecting = True
            continue
        if line.startswith("## "):
            break
        section_lines.append(line)
    assert collecting, f"Section starting with {heading_prefix!r} not found in baseline doc."
    return section_lines


def _parse_markdown_table_rows(section_lines: list[str]) -> list[list[str]]:
    table_lines: list[str] = []
    for line in section_lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            table_lines.append(stripped)
        elif table_lines:
            break

    assert len(table_lines) >= 3, "Expected a Markdown table with header, separator, and data rows."

    data_rows: list[list[str]] = []
    for row_line in table_lines[1:]:
        inner = row_line[1:-1]
        cells = [cell.strip() for cell in _UNESCAPED_PIPE_RE.split(inner)]
        if all(_TABLE_SEP_CELL_RE.match(cell) for cell in cells):
            continue
        data_rows.append(cells)
    return data_rows


def _strip_code_ticks(cell: str) -> str:
    return cell.strip().strip("`").strip()


def _parse_documented_api_v1_routes(baseline_text: str) -> set[tuple[str, str]]:
    section_lines = _extract_markdown_section_lines(baseline_text, "## 2.")
    rows = _parse_markdown_table_rows(section_lines)
    documented: set[tuple[str, str]] = set()
    for row in rows:
        assert len(row) >= 2, f"Malformed Section 2 route table row: {row!r}"
        method = _strip_code_ticks(row[0]).upper()
        route_path = _strip_code_ticks(row[1])
        assert method in _HTTP_METHODS, f"Invalid HTTP method in Section 2 table: {method!r}"
        assert route_path.startswith("/api/v1"), (
            f"Expected /api/v1 route in Section 2 table, got: {route_path!r}"
        )
        documented.add((method, route_path))
    return documented


def _collect_live_api_v1_routes() -> set[tuple[str, str]]:
    live_routes: set[tuple[str, str]] = set()
    openapi_paths = app.openapi().get("paths", {})
    for route_path, path_item in openapi_paths.items():
        if not isinstance(route_path, str) or not route_path.startswith("/api/v1"):
            continue
        if not isinstance(path_item, dict):
            continue
        for method in path_item:
            method_upper = method.upper()
            if method_upper in _HTTP_METHODS:
                live_routes.add((method_upper, route_path))
    return live_routes


def _parse_documented_sql_tables(baseline_text: str) -> set[str]:
    section_lines = _extract_markdown_section_lines(baseline_text, "## 3.")
    rows = _parse_markdown_table_rows(section_lines)
    documented: set[str] = set()
    for row in rows:
        assert len(row) >= 1, f"Malformed Section 3 SQL table row: {row!r}"
        table_name = _strip_code_ticks(row[0])
        assert _SQL_IDENT_RE.match(table_name), (
            f"Invalid SQL table identifier in Section 3 table: {table_name!r}"
        )
        documented.add(table_name)
    return documented


def test_lock_manifest_schema_and_hashes() -> None:
    """Check (1): manifest schema, canonical paths, and LF-normalized SHA-256 hashes match."""
    manifest = _load_manifest()
    repo_root_resolved = REPO_ROOT.resolve()

    assert manifest.get("schema_version") == EXPECTED_SCHEMA_VERSION
    assert manifest.get("hash_mode") == EXPECTED_HASH_MODE
    assert manifest.get("baseline_commit") == EXPECTED_BASELINE_COMMIT

    entries = manifest.get("entries")
    assert isinstance(entries, list) and len(entries) > 0, "Manifest 'entries' must be non-empty."

    seen_paths: set[str] = set()
    mismatches: list[str] = []
    missing_files: list[str] = []

    for idx, entry in enumerate(entries):
        assert isinstance(entry, dict), f"Entry #{idx} must be an object."
        rel_path = entry.get("path")
        lock_level = entry.get("lock_level")
        expected_hash = entry.get("sha256")
        reason = entry.get("reason")

        assert isinstance(rel_path, str) and rel_path, f"Entry #{idx} missing valid 'path'."
        assert not rel_path.startswith("/") and "\\" not in rel_path, (
            f"Entry '{rel_path}' must be a POSIX relative path."
        )
        assert ".." not in Path(rel_path).parts, f"Entry '{rel_path}' must not traverse parents."
        assert rel_path != "." and rel_path == Path(rel_path).as_posix(), (
            f"Entry '{rel_path}' must use canonical POSIX relative path form."
        )
        assert rel_path not in seen_paths, f"Duplicate manifest entry: {rel_path}"
        seen_paths.add(rel_path)

        assert lock_level in {"HARD_LOCK", "CONTRACT_LOCK"}, (
            f"Entry '{rel_path}' has invalid lock_level: {lock_level!r}"
        )
        assert isinstance(expected_hash, str) and _SHA256_HEX_RE.match(expected_hash), (
            f"Entry '{rel_path}' has invalid sha256 digest: {expected_hash!r}"
        )
        assert isinstance(reason, str) and reason.strip(), (
            f"Entry '{rel_path}' must include a non-empty 'reason'."
        )

        file_path = REPO_ROOT / rel_path
        assert file_path.resolve().is_relative_to(repo_root_resolved), (
            f"Entry '{rel_path}' resolves outside repository root."
        )
        if not file_path.is_file():
            missing_files.append(rel_path)
            continue

        actual_hash = _sha256_lf_normalized(file_path)
        if actual_hash != expected_hash:
            mismatches.append(f"{rel_path}: expected={expected_hash} actual={actual_hash}")

    assert not missing_files, f"Locked files missing from repo: {missing_files}"
    assert not mismatches, "LOCK_MANIFEST.json hash drift detected:\n" + "\n".join(mismatches)


def test_lock_manifest_registers_required_entries() -> None:
    """Check (2): all required HARD_LOCK, Alembic migrations, and CONTRACT_LOCK are registered."""
    manifest = _load_manifest()
    entries = manifest.get("entries")
    assert isinstance(entries, list), "Manifest 'entries' must be a list."

    by_level: dict[str, set[str]] = {"HARD_LOCK": set(), "CONTRACT_LOCK": set()}
    for entry in entries:
        if isinstance(entry, dict):
            path = entry.get("path")
            level = entry.get("lock_level")
            if isinstance(path, str) and level in by_level:
                by_level[level].add(path)

    alembic_migrations = _discover_alembic_migrations(REPO_ROOT)
    assert alembic_migrations, "Expected at least one Alembic migration under alembic/versions/."

    required_hard = set(REQUIRED_HARD_LOCK) | alembic_migrations
    missing_hard = sorted(required_hard - by_level["HARD_LOCK"])
    missing_contract = sorted(REQUIRED_CONTRACT_LOCK - by_level["CONTRACT_LOCK"])

    assert not missing_hard, f"Missing required HARD_LOCK entries: {missing_hard}"
    assert not missing_contract, f"Missing required CONTRACT_LOCK entries: {missing_contract}"


def test_live_api_v1_routes_bidirectional_parity() -> None:
    """Check (3): live FastAPI /api/v1 routes equal Section 2 table in baseline doc."""
    assert ARCHITECTURE_BASELINE_PATH.is_file(), f"Missing {ARCHITECTURE_BASELINE_PATH}"
    baseline_text = ARCHITECTURE_BASELINE_PATH.read_text(encoding="utf-8")

    live_routes = _collect_live_api_v1_routes()
    assert live_routes, "Expected at least one live /api/v1 FastAPI route."

    documented_routes = _parse_documented_api_v1_routes(baseline_text)
    undocumented = sorted(live_routes - documented_routes)
    ghost_documented = sorted(documented_routes - live_routes)

    assert not undocumented, (
        "Undocumented live /api/v1 routes missing from Section 2 table:\n"
        + "\n".join(f"{method} {path}" for method, path in undocumented)
    )
    assert not ghost_documented, (
        "Ghost documented /api/v1 routes absent from live FastAPI app:\n"
        + "\n".join(f"{method} {path}" for method, path in ghost_documented)
    )


def test_sql_tables_bidirectional_parity() -> None:
    """Check (4): SQLAlchemy Base.metadata.tables equals Section 3 table in baseline doc."""
    assert ARCHITECTURE_BASELINE_PATH.is_file(), f"Missing {ARCHITECTURE_BASELINE_PATH}"
    baseline_text = ARCHITECTURE_BASELINE_PATH.read_text(encoding="utf-8")

    live_tables = set(Base.metadata.tables.keys())
    assert live_tables, "Expected at least one SQLAlchemy table in Base.metadata."

    documented_tables = _parse_documented_sql_tables(baseline_text)
    undocumented = sorted(live_tables - documented_tables)
    ghost_documented = sorted(documented_tables - live_tables)

    assert not undocumented, (
        f"Undocumented live SQL tables missing from Section 3 table: {undocumented}"
    )
    assert not ghost_documented, (
        f"Ghost documented SQL tables absent from Base.metadata: {ghost_documented}"
    )


def test_upgrade_plan_has_no_stale_frozen_header() -> None:
    """Check (5): archived upgrade plan has no active 'Implementation Frozen' header."""
    assert UPGRADE_PLAN_PATH.is_file(), f"Missing {UPGRADE_PLAN_PATH}"
    header_lines = UPGRADE_PLAN_PATH.read_text(encoding="utf-8").splitlines()[:10]
    header_text = "\n".join(header_lines).lower()

    assert "implementation frozen" not in header_text, (
        "Stale active 'Implementation Frozen' status header found in "
        "docs/archive/ARCHITECTURE_UPGRADE_PLAN.md."
    )
    assert "superseded" in header_text, (
        "Expected docs/archive/ARCHITECTURE_UPGRADE_PLAN.md header to mark it as superseded."
    )


def test_relative_markdown_links_resolve() -> None:
    """Check (6): relative links in AGENTS.md, README.md & tracked docs/** resolve in repo."""
    repo_root_resolved = REPO_ROOT.resolve()
    broken_links: list[str] = []

    for doc_path in _collect_markdown_docs_for_links(REPO_ROOT):
        assert doc_path.is_file(), f"Missing required doc: {doc_path}"
        content = doc_path.read_text(encoding="utf-8")
        doc_rel = doc_path.relative_to(REPO_ROOT).as_posix()
        for target in _extract_relative_link_targets(content):
            resolved = (doc_path.parent / target).resolve()
            if not resolved.is_relative_to(repo_root_resolved):
                broken_links.append(f"{doc_rel} -> {target} (escapes repo root)")
            elif not resolved.exists():
                broken_links.append(f"{doc_rel} -> {target} (not found)")

    assert not broken_links, "Broken relative Markdown links detected:\n" + "\n".join(
        broken_links
    )


def test_doc_line_budgets() -> None:
    """Check (7): AGENTS.md, GOVERNANCE.md, INDEX.md, and ARCHITECTURE_BASELINE.md fit budgets."""
    current_module = sys.modules[__name__]
    violations: list[str] = []

    for attr_name, limit, inclusive in DOC_LINE_BUDGET_SPECS:
        doc_path = getattr(current_module, attr_name)
        assert isinstance(doc_path, Path) and doc_path.is_file(), (
            f"Missing required doc for {attr_name}: {doc_path}"
        )
        line_count = len(doc_path.read_text(encoding="utf-8").splitlines())
        within_budget = line_count <= limit if inclusive else line_count < limit
        if not within_budget:
            op = "<=" if inclusive else "<"
            violations.append(f"{doc_path.name}: {line_count} lines (budget {op} {limit})")

    assert not violations, "Documentation line-budget overflow detected:\n" + "\n".join(
        violations
    )


def test_adr_log_records_rejected_pure_regex_path() -> None:
    """Check (8): docs/ADR_LOG.md records ADR-007R with Rejected status for pure-regex triage."""
    assert ADR_LOG_PATH.is_file(), f"Missing {ADR_LOG_PATH}"
    adr_text = ADR_LOG_PATH.read_text(encoding="utf-8")

    assert re.search(r"\bADR-007R\b", adr_text) is not None, (
        "docs/ADR_LOG.md must record ADR-007R for the halted pure-regex triage path."
    )
    assert re.search(r"ADR-007R[^\n]*\bRejected\b", adr_text, re.IGNORECASE) is not None, (
        "docs/ADR_LOG.md must explicitly mark ADR-007R with Rejected status."
    )
    assert re.search(r"ADR-007R[^\n]*pure[- ]regex", adr_text, re.IGNORECASE) is not None, (
        "docs/ADR_LOG.md must document that ADR-007R covers the pure-regex triage path."
    )


def test_clinical_red_line_invariants_in_schemas_and_baseline() -> None:
    """Check (7): all 7 clinical red-line fields exist in clinex_ai.schemas and baseline doc."""
    assert ARCHITECTURE_BASELINE_PATH.is_file(), f"Missing {ARCHITECTURE_BASELINE_PATH}"
    baseline_text = ARCHITECTURE_BASELINE_PATH.read_text(encoding="utf-8")

    schema_fields: set[str] = set()
    for name in getattr(schemas, "__all__", dir(schemas)):
        obj = getattr(schemas, name, None)
        if inspect.isclass(obj) and issubclass(obj, BaseModel):
            schema_fields.update(obj.model_fields.keys())

    missing_in_schemas = [field for field in CLINICAL_RED_LINE_FIELDS if field not in schema_fields]
    missing_in_doc = [
        field
        for field in CLINICAL_RED_LINE_FIELDS
        if re.search(rf"\b{re.escape(field)}\b", baseline_text) is None
    ]

    assert not missing_in_schemas, (
        f"Clinical red-line fields missing from clinex_ai.schemas: {missing_in_schemas}"
    )
    assert not missing_in_doc, (
        "Clinical red-line fields missing from docs/ARCHITECTURE_BASELINE.md: "
        f"{missing_in_doc}"
    )


def test_clinical_red_line_runtime_validation_enforcement() -> None:
    """Check (8): Pydantic v2 rejects every clinical red-line violation at runtime."""
    # 1. SafetyDisclaimer non-diagnostic & non-prescriptive red lines
    disclaimer = schemas.SafetyDisclaimer()
    assert disclaimer.is_diagnosis is False
    assert disclaimer.is_prescription is False

    with pytest.raises(ValidationError) as exc_diag:
        schemas.SafetyDisclaimer.model_validate({"is_diagnosis": True})
    assert any(err["loc"] == ("is_diagnosis",) for err in exc_diag.value.errors())

    with pytest.raises(ValidationError) as exc_rx:
        schemas.SafetyDisclaimer.model_validate({"is_prescription": True})
    assert any(err["loc"] == ("is_prescription",) for err in exc_rx.value.errors())

    # 2. ConfirmedMedicationItem mandatory confirmation & patient confirmation
    valid_confirmed = schemas.ConfirmedMedicationItem(
        canonical_generic="sertraline",
        matched_name="sertraline",
    )
    assert valid_confirmed.requires_confirmation is True
    assert valid_confirmed.confirmed_by_patient is True

    with pytest.raises(ValidationError) as exc_med_req:
        schemas.ConfirmedMedicationItem.model_validate(
            {
                "canonical_generic": "sertraline",
                "matched_name": "sertraline",
                "requires_confirmation": False,
            }
        )
    assert any(err["loc"] == ("requires_confirmation",) for err in exc_med_req.value.errors())

    with pytest.raises(ValidationError) as exc_med_conf:
        schemas.ConfirmedMedicationItem.model_validate(
            {
                "canonical_generic": "sertraline",
                "matched_name": "sertraline",
                "confirmed_by_patient": False,
            }
        )
    assert any(err["loc"] == ("confirmed_by_patient",) for err in exc_med_conf.value.errors())

    # 3. MedicationMention mandatory confirmation
    with pytest.raises(ValidationError) as exc_mention:
        schemas.MedicationMention.model_validate(
            {
                "raw_text": "sertraline",
                "matched_name": "sertraline",
                "match_type": "exact",
                "confidence": 0.9,
                "confirmation_prompt_fa": "Confirm medication usage?",
                "requires_confirmation": False,
            }
        )
    assert any(err["loc"] == ("requires_confirmation",) for err in exc_mention.value.errors())

    # 4. MedicationCheckResult zero auto-mutation
    valid_check = schemas.MedicationCheckResult()
    assert valid_check.auto_modified_count == 0

    with pytest.raises(ValidationError) as exc_auto_mod:
        schemas.MedicationCheckResult.model_validate({"auto_modified_count": 1})
    assert any(err["loc"] == ("auto_modified_count",) for err in exc_auto_mod.value.errors())

    # 5. RedFlagAlert non-blocking + severity/triggered consistency validator
    valid_alert = schemas.RedFlagAlert(triggered=True, severity="emergency")
    assert valid_alert.blocks_user_flow is False

    with pytest.raises(ValidationError) as exc_rf_block:
        schemas.RedFlagAlert.model_validate({"blocks_user_flow": True})
    assert any(err["loc"] == ("blocks_user_flow",) for err in exc_rf_block.value.errors())

    for bad_alert_payload in (
        {"triggered": True, "severity": "none"},
        {"triggered": True, "severity": "soft_screening"},
        {"triggered": False, "severity": "urgent"},
        {"triggered": False, "severity": "emergency"},
    ):
        with pytest.raises(ValidationError, match="triggered"):
            schemas.RedFlagAlert.model_validate(bad_alert_payload)

    # 6. EmergencyAlertBox non-blocking
    valid_box = schemas.EmergencyAlertBox()
    assert valid_box.blocks_user_flow is False

    with pytest.raises(ValidationError) as exc_box_block:
        schemas.EmergencyAlertBox.model_validate({"blocks_user_flow": True})
    assert any(err["loc"] == ("blocks_user_flow",) for err in exc_box_block.value.errors())

    # 7. IntakeSummaryDraft (extra='forbid') & IntakeSummaryRecord approval consistency validator
    base_summary: dict[str, Any] = {
        "session_id": uuid4(),
        "chief_complaint": "Severe headache",
        "symptom_summary": "Patient reports unilateral throbbing headache for three days.",
    }
    valid_draft = schemas.IntakeSummaryDraft.model_validate(base_summary)
    assert valid_draft.patient_approved is False

    with pytest.raises(ValidationError) as exc_draft_extra:
        schemas.IntakeSummaryDraft.model_validate(
            {**base_summary, "approved_at": datetime.now(UTC)}
        )
    assert any(err["loc"] == ("approved_at",) for err in exc_draft_extra.value.errors())

    with pytest.raises(ValidationError, match="approved_at"):
        schemas.IntakeSummaryRecord.model_validate(
            {**base_summary, "patient_approved": True, "approved_at": None}
        )

    with pytest.raises(ValidationError, match="approved_at"):
        schemas.IntakeSummaryRecord.model_validate(
            {**base_summary, "patient_approved": False, "approved_at": datetime.now(UTC)}
        )

    approved_now = datetime.now(UTC)
    valid_record = schemas.IntakeSummaryRecord.model_validate(
        {**base_summary, "patient_approved": True, "approved_at": approved_now}
    )
    assert valid_record.patient_approved is True
    assert valid_record.approved_at == approved_now


# ---------------------------------------------------------------------------
# Self-contained negative / mutation-proof tests (tmp_path + monkeypatch only)
# ---------------------------------------------------------------------------


def _write_manifest(manifest_path: Path, entries: list[dict[str, Any]]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": EXPECTED_SCHEMA_VERSION,
        "hash_mode": EXPECTED_HASH_MODE,
        "baseline_commit": EXPECTED_BASELINE_COMMIT,
        "entries": entries,
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_mutation_proof_locked_file_tamper_and_crlf_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (a): 1-byte tamper and non-canonical paths fail; CRLF vs LF passes."""
    locked_file = tmp_path / "docs" / "sample.md"
    locked_file.parent.mkdir(parents=True, exist_ok=True)
    locked_file.write_bytes(b"line1\nline2\n")

    digest = _sha256_lf_normalized(locked_file)
    manifest_path = tmp_path / "docs" / "LOCK_MANIFEST.json"
    _write_manifest(
        manifest_path,
        [
            {
                "path": "docs/sample.md",
                "lock_level": "CONTRACT_LOCK",
                "sha256": digest,
                "reason": "Temporary lock fixture.",
            }
        ],
    )

    current_module = sys.modules[__name__]
    monkeypatch.setattr(current_module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(current_module, "MANIFEST_PATH", manifest_path)

    # Positive control (LF) and CRLF invariance
    test_lock_manifest_schema_and_hashes()
    locked_file.write_bytes(b"line1\r\nline2\r\n")
    test_lock_manifest_schema_and_hashes()

    # 1-byte content tamper must fail
    locked_file.write_bytes(b"line1\nline3\n")
    with pytest.raises(AssertionError, match="hash drift detected"):
        test_lock_manifest_schema_and_hashes()

    # Non-canonical path ("./docs/sample.md") must fail even when hash matches
    locked_file.write_bytes(b"line1\nline2\n")
    _write_manifest(
        manifest_path,
        [
            {
                "path": "./docs/sample.md",
                "lock_level": "CONTRACT_LOCK",
                "sha256": digest,
                "reason": "Non-canonical path test.",
            }
        ],
    )
    with pytest.raises(AssertionError, match="canonical POSIX relative path"):
        test_lock_manifest_schema_and_hashes()


def test_mutation_proof_missing_or_downgraded_hard_lock_and_unregistered_alembic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (b): missing/downgraded HARD_LOCK or unregistered migration fails."""
    all_required_entries: list[dict[str, Any]] = []
    dummy_hash = "0" * 64
    for rel_path in sorted(REQUIRED_HARD_LOCK):
        full = tmp_path / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text("# fixture\n", encoding="utf-8")
        all_required_entries.append(
            {
                "path": rel_path,
                "lock_level": "HARD_LOCK",
                "sha256": dummy_hash,
                "reason": "Hard lock fixture.",
            }
        )
    for rel_path in sorted(REQUIRED_CONTRACT_LOCK):
        full = tmp_path / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text("# fixture\n", encoding="utf-8")
        all_required_entries.append(
            {
                "path": rel_path,
                "lock_level": "CONTRACT_LOCK",
                "sha256": dummy_hash,
                "reason": "Contract lock fixture.",
            }
        )

    manifest_path = tmp_path / "docs" / "LOCK_MANIFEST.json"
    _write_manifest(manifest_path, all_required_entries)

    current_module = sys.modules[__name__]
    monkeypatch.setattr(current_module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(current_module, "MANIFEST_PATH", manifest_path)

    # Positive control passes
    test_lock_manifest_registers_required_entries()

    # Case 1: missing required HARD_LOCK entry fails
    missing_one = [e for e in all_required_entries if e["path"] != "src/clinex_ai/nlp/negation.py"]
    _write_manifest(manifest_path, missing_one)
    with pytest.raises(AssertionError, match="Missing required HARD_LOCK entries"):
        test_lock_manifest_registers_required_entries()

    # Case 2: downgrading HARD_LOCK -> CONTRACT_LOCK fails
    downgraded = [
        {**e, "lock_level": "CONTRACT_LOCK"}
        if e["path"] == "src/clinex_ai/nlp/negation.py"
        else e
        for e in all_required_entries
    ]
    _write_manifest(manifest_path, downgraded)
    with pytest.raises(AssertionError, match="Missing required HARD_LOCK entries"):
        test_lock_manifest_registers_required_entries()

    # Case 3: new unregistered Alembic migration fails dynamically
    _write_manifest(manifest_path, all_required_entries)
    unregistered = tmp_path / "alembic" / "versions" / "0003_unregistered_test.py"
    unregistered.write_text("# new migration\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="0003_unregistered_test.py"):
        test_lock_manifest_registers_required_entries()


def test_mutation_proof_stale_frozen_header_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (c): re-introducing 'Implementation Frozen' fails header hygiene check."""
    fake_plan = tmp_path / "ARCHITECTURE_UPGRADE_PLAN.md"
    fake_plan.write_text(
        "# Plan\n\n> Status: Implementation Frozen (Superseded)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys.modules[__name__], "UPGRADE_PLAN_PATH", fake_plan)

    with pytest.raises(AssertionError, match="Implementation Frozen"):
        test_upgrade_plan_has_no_stale_frozen_header()


def test_mutation_proof_broken_and_escaping_markdown_links_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (d): broken relative links and repo-escaping links fail link check."""
    readme = tmp_path / "README.md"
    readme.write_text("See [Broken](docs/missing_file.md).\n", encoding="utf-8")

    current_module = sys.modules[__name__]
    monkeypatch.setattr(current_module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(current_module, "DOCS_TO_CHECK_LINKS", (readme,))

    with pytest.raises(AssertionError, match="not found"):
        test_relative_markdown_links_resolve()

    readme.write_text("See [Escape](../../outside_repo.md).\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="escapes repo root"):
        test_relative_markdown_links_resolve()


def test_mutation_proof_api_v1_route_drift_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (e): undocumented live route or ghost documented route fails parity."""
    original_baseline = ARCHITECTURE_BASELINE_PATH.read_text(encoding="utf-8")
    temp_baseline = tmp_path / "ARCHITECTURE_BASELINE.md"
    monkeypatch.setattr(sys.modules[__name__], "ARCHITECTURE_BASELINE_PATH", temp_baseline)

    # Case 1: drop GET /api/v1/health from Section 2 table (even if mentioned in Section 1 prose)
    missing_route_text = (
        "\n".join(
            line
            for line in original_baseline.splitlines()
            if "| `GET` | `/api/v1/health` |" not in line
        )
        + "\n\nProse note outside Section 2: GET /api/v1/health\n"
    )
    temp_baseline.write_text(missing_route_text, encoding="utf-8")
    with pytest.raises(AssertionError, match="Undocumented live /api/v1 routes"):
        test_live_api_v1_routes_bidirectional_parity()

    # Case 2: inject a ghost documented route into Section 2 table
    doctor_detail_row = "| `GET` | `/api/v1/doctors/{doctor_id}` |"
    ghost_lines: list[str] = []
    for line in original_baseline.splitlines():
        ghost_lines.append(line)
        if line.startswith(doctor_detail_row):
            ghost_lines.append("| `DELETE` | `/api/v1/ghost` | `None` | Ghost route fixture |")
    temp_baseline.write_text("\n".join(ghost_lines) + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="Ghost documented /api/v1 routes"):
        test_live_api_v1_routes_bidirectional_parity()


def test_mutation_proof_sql_table_drift_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (f): undocumented live SQL table or ghost documented table fails parity."""
    original_baseline = ARCHITECTURE_BASELINE_PATH.read_text(encoding="utf-8")
    temp_baseline = tmp_path / "ARCHITECTURE_BASELINE.md"
    monkeypatch.setattr(sys.modules[__name__], "ARCHITECTURE_BASELINE_PATH", temp_baseline)

    # Case 1: drop telemetry_events from Section 3 table
    missing_table_text = "\n".join(
        line
        for line in original_baseline.splitlines()
        if not line.startswith("| `telemetry_events` |")
    )
    temp_baseline.write_text(missing_table_text, encoding="utf-8")
    with pytest.raises(AssertionError, match="Undocumented live SQL tables"):
        test_sql_tables_bidirectional_parity()

    # Case 2: inject a ghost SQL table into Section 3 table
    ghost_table_lines: list[str] = []
    for line in original_baseline.splitlines():
        if line.startswith("| `telemetry_events` |"):
            ghost_table_lines.append("| `ghost_table` | PK `id` | Non-existent ghost table |")
        ghost_table_lines.append(line)
    temp_baseline.write_text("\n".join(ghost_table_lines) + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="Ghost documented SQL tables"):
        test_sql_tables_bidirectional_parity()


def _write_n_lines(path: Path, count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(f"line {i}" for i in range(1, count + 1)) + "\n", encoding="utf-8")


def test_mutation_proof_doc_line_budgets_and_agents_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (g): AGENTS.md > 80 and doc line-budget overflows fail; boundary passes."""
    current_module = sys.modules[__name__]
    agents_file = tmp_path / "AGENTS.md"
    gov_file = tmp_path / "docs" / "GOVERNANCE.md"
    index_file = tmp_path / "docs" / "INDEX.md"
    baseline_file = tmp_path / "docs" / "ARCHITECTURE_BASELINE.md"

    monkeypatch.setattr(current_module, "AGENTS_PATH", agents_file)
    monkeypatch.setattr(current_module, "GOVERNANCE_PATH", gov_file)
    monkeypatch.setattr(current_module, "INDEX_PATH", index_file)
    monkeypatch.setattr(current_module, "ARCHITECTURE_BASELINE_PATH", baseline_file)

    # Exact upper-bound positive control passes
    _write_n_lines(agents_file, 80)
    _write_n_lines(gov_file, 80)
    _write_n_lines(index_file, 119)
    _write_n_lines(baseline_file, 179)
    test_doc_line_budgets()

    # Overflow on each budgeted doc must fail
    for target_file, bad_count, good_count in (
        (agents_file, 81, 80),
        (gov_file, 81, 80),
        (index_file, 120, 119),
        (baseline_file, 180, 179),
    ):
        _write_n_lines(target_file, bad_count)
        with pytest.raises(AssertionError, match=re.escape(target_file.name)):
            test_doc_line_budgets()
        _write_n_lines(target_file, good_count)


def test_mutation_proof_agents_and_governance_links_and_ci_ignore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (h): broken/escaping links in AGENTS & GOVERNANCE fail; CI ignore safe."""
    current_module = sys.modules[__name__]
    monkeypatch.setattr(current_module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(current_module, "DOCS_TO_CHECK_LINKS", None)

    for rel_path in REQUIRED_MARKDOWN_DOCS:
        doc = tmp_path / rel_path
        doc.parent.mkdir(parents=True, exist_ok=True)
        doc.write_text("# Clean Doc\n", encoding="utf-8")

    # Positive control: gitignored docs/PERSONAL_GUIDE_FA.md absent (CI scenario) still passes
    test_relative_markdown_links_resolve()

    # Broken link in AGENTS.md fails
    agents = tmp_path / "AGENTS.md"
    agents.write_text("See [Missing](docs/does_not_exist.md).\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="AGENTS.md -> docs/does_not_exist.md"):
        test_relative_markdown_links_resolve()

    # Escaping link in AGENTS.md fails
    agents.write_text("See [Escape](../outside.md).\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="escapes repo root"):
        test_relative_markdown_links_resolve()
    agents.write_text("# Clean Doc\n", encoding="utf-8")

    # Broken and escaping links in docs/GOVERNANCE.md fail
    gov = tmp_path / "docs" / "GOVERNANCE.md"
    gov.write_text("See [Missing](missing_target.md).\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="docs/GOVERNANCE.md -> missing_target.md"):
        test_relative_markdown_links_resolve()

    gov.write_text("See [Escape](../../outside.md).\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="escapes repo root"):
        test_relative_markdown_links_resolve()


def test_mutation_proof_adr_rejected_traceability_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (i): removing ADR-007R or Rejected status from ADR_LOG.md fails."""
    fake_adr = tmp_path / "ADR_LOG.md"
    monkeypatch.setattr(sys.modules[__name__], "ADR_LOG_PATH", fake_adr)

    # Positive control passes
    fake_adr.write_text(
        "| `ADR-007R` | Pure-Regex Triage Expansion | **Rejected** | "
        "[PHASE_A_CONTRACT.md](PHASE_A_CONTRACT.md) |\n",
        encoding="utf-8",
    )
    test_adr_log_records_rejected_pure_regex_path()

    # Case 1: remove ADR-007R completely
    fake_adr.write_text(
        "| `ADR-002R` | Neo4j | **Rejected** | "
        "[ARCHITECTURE_BASELINE.md](ARCHITECTURE_BASELINE.md) |\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="ADR-007R"):
        test_adr_log_records_rejected_pure_regex_path()

    # Case 2: ADR-007R present but status changed away from Rejected
    fake_adr.write_text(
        "| `ADR-007R` | Pure-Regex Triage Expansion | Accepted | "
        "[PHASE_A_CONTRACT.md](PHASE_A_CONTRACT.md) |\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="Rejected"):
        test_adr_log_records_rejected_pure_regex_path()
