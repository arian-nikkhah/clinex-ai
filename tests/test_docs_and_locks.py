"""Baseline lock manifest and engineering documentation drift-gate checks."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import re
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import unquote
from uuid import uuid4

import pytest
from pydantic import BaseModel, ValidationError

import clinex_ai.db.models  # noqa: F401 — ensure all ORM models register on Base.metadata
import clinex_ai.knowledge.bridges as bridges_mod
import clinex_ai.knowledge.release_gate as release_gate_mod
import clinex_ai.nlp.medication_engine as medication_mod
import clinex_ai.nlp.pii_scrubber as pii_scrubber_mod
import clinex_ai.schemas as schemas
import clinex_ai.search.confidence_gate as confidence_gate_mod
import clinex_ai.search.ranking as ranking_mod
from clinex_ai.db.base import Base
from clinex_ai.main import app

REPO_ROOT = Path(__file__).resolve().parent.parent
GITIGNORE_PATH = REPO_ROOT / ".gitignore"
MANIFEST_PATH = REPO_ROOT / "docs" / "PROTECTED_FILES_LOCK.json"
AGENTS_PATH = REPO_ROOT / "AGENTS.md"
README_PATH = REPO_ROOT / "README.md"
TEAM_RULES_PATH = REPO_ROOT / "docs" / "TEAM_RULES_AND_WORKFLOW.md"
DOC_MAP_PATH = REPO_ROOT / "docs" / "DOCUMENTATION_MAP.md"
SYSTEM_ARCH_PATH = REPO_ROOT / "docs" / "SYSTEM_ARCHITECTURE.md"
DECISIONS_PATH = REPO_ROOT / "docs" / "ARCHITECTURE_DECISIONS.md"
UPGRADE_PLAN_PATH = REPO_ROOT / "docs" / "archive" / "LEGACY_ARCHITECTURE_UPGRADE_PLAN.md"

IGNORED_MARKDOWN_DOCS: frozenset[str] = frozenset({"docs/PERSONAL_GUIDE_FA.md"})
IGNORED_DOC_PREFIXES: tuple[str, ...] = ("docs/executive_reports/",)
REQUIRED_GITIGNORE_RULES: tuple[str, ...] = (
    ".env",
    "data/raw_sources/",
    "docs/PERSONAL_GUIDE_FA.md",
    "docs/executive_reports/",
)
MATCHING_CORE_SYMBOLS: tuple[tuple[Any, str], ...] = (
    (bridges_mod, "LocalClinicalBridgeMatcher"),
    (medication_mod, "infer_medication_specialty_clues"),
    (ranking_mod, "blend_retrieval_scores"),
    (ranking_mod, "apply_mmr_rerank"),
    (confidence_gate_mod, "evaluate_confidence_gate"),
)
PRE_PILOT_GUARD_SYMBOLS: tuple[tuple[Any, str], ...] = (
    (pii_scrubber_mod, "scrub_patient_pii"),
    (release_gate_mod, "evaluate_commercial_release_readiness"),
    (release_gate_mod, "filter_commercial_assets"),
    (release_gate_mod, "build_clinician_review_pack"),
)
ACTIVE_ENGLISH_DOC_ATTRS: tuple[str, ...] = (
    "AGENTS_PATH",
    "README_PATH",
    "TEAM_RULES_PATH",
    "DOC_MAP_PATH",
    "SYSTEM_ARCH_PATH",
    "DECISIONS_PATH",
)
_PERSIAN_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
REQUIRED_MARKDOWN_DOCS: frozenset[str] = frozenset(
    {
        "AGENTS.md",
        "README.md",
        "docs/DOCUMENTATION_MAP.md",
        "docs/TEAM_RULES_AND_WORKFLOW.md",
        "docs/SYSTEM_ARCHITECTURE.md",
        "docs/ARCHITECTURE_DECISIONS.md",
        "docs/contracts/CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md",
        "docs/contracts/PRODUCTION_INFRASTRUCTURE_CONTRACT.md",
        "docs/archive/LEGACY_ARCHITECTURE_UPGRADE_PLAN.md",
    }
)
DOCS_TO_CHECK_LINKS: tuple[Path, ...] | None = None

# (module_attr_name, line_limit, inclusive)
DOC_LINE_BUDGET_SPECS: tuple[tuple[str, int, bool], ...] = (
    ("AGENTS_PATH", 80, True),
    ("README_PATH", 55, True),
    ("TEAM_RULES_PATH", 95, True),
    ("DOC_MAP_PATH", 120, False),
    ("SYSTEM_ARCH_PATH", 180, False),
)

EXPECTED_SCHEMA_VERSION = "1.0"
EXPECTED_HASH_MODE = "sha256_lf_normalized"
EXPECTED_BASELINE_COMMIT = "26c6095"
MAX_WAIVER_DAYS = 14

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

WAIVABLE_HARD_LOCK: frozenset[str] = frozenset(
    {
        "src/clinex_ai/nlp/negation.py",
        "src/clinex_ai/triage/signal_extractor.py",
    }
)

REQUIRED_CONTRACT_LOCK: frozenset[str] = frozenset(
    {
        "docs/contracts/CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md",
        "docs/contracts/PRODUCTION_INFRASTRUCTURE_CONTRACT.md",
    }
)

LIVING_DOCS_NOT_BYTE_LOCKED: frozenset[str] = frozenset(
    {
        "docs/SYSTEM_ARCHITECTURE.md",
        "docs/ARCHITECTURE_DECISIONS.md",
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
_CRYPTIC_DOC_NAME_RE = re.compile(
    r"(?:^|[_-])(?:phase[_-]?(?:a|b|c|\d+(?:[_-]\d+)?)|p\d+|adr)(?:[_-]|$)",
    re.IGNORECASE,
)


def _sha256_lf_normalized(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _load_manifest() -> dict[str, Any]:
    assert MANIFEST_PATH.is_file(), f"Missing lock manifest: {MANIFEST_PATH}"
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), "PROTECTED_FILES_LOCK.json root must be a JSON object."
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
        if rel_posix in IGNORED_MARKDOWN_DOCS or rel_posix.startswith(IGNORED_DOC_PREFIXES):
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
    assert collecting, f"Section starting with {heading_prefix!r} not found in architecture doc."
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


def _parse_iso_date(value: Any, field_name: str, waiver_id: str) -> date:
    assert isinstance(value, str) and value, (
        f"Waiver '{waiver_id}' missing valid ISO date '{field_name}'."
    )
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise AssertionError(
            f"Waiver '{waiver_id}' has invalid ISO date for '{field_name}': {value!r}"
        ) from exc


def _validate_waivers(manifest: dict[str, Any], *, today: date | None = None) -> list[str]:
    raw_waivers = manifest.get("waivers")
    if raw_waivers is None:
        return []
    assert isinstance(raw_waivers, list), "Manifest 'waivers' must be a list when present."

    effective_today = today if today is not None else date.today()
    seen_ids: set[str] = set()
    waiver_ids: list[str] = []

    for idx, waiver in enumerate(raw_waivers):
        assert isinstance(waiver, dict), f"Waiver #{idx} must be a JSON object."
        waiver_id = waiver.get("waiver_id")
        assert isinstance(waiver_id, str) and waiver_id.strip(), (
            f"Waiver #{idx} missing non-empty 'waiver_id'."
        )
        assert waiver_id not in seen_ids, f"Duplicate waiver_id: {waiver_id}"
        seen_ids.add(waiver_id)
        waiver_ids.append(waiver_id)

        paths = waiver.get("paths")
        assert isinstance(paths, list) and len(paths) > 0, (
            f"Waiver '{waiver_id}' must specify a non-empty 'paths' list."
        )
        for path in paths:
            assert isinstance(path, str) and path, (
                f"Waiver '{waiver_id}' contains an invalid path entry: {path!r}"
            )
            assert path in WAIVABLE_HARD_LOCK, (
                f"Waiver '{waiver_id}' targets non-waivable path: {path}"
            )

        for required_text_field in ("decision_ref", "owner", "exit_criteria"):
            val = waiver.get(required_text_field)
            assert isinstance(val, str) and val.strip(), (
                f"Waiver '{waiver_id}' missing non-empty '{required_text_field}'."
            )

        created_on = _parse_iso_date(waiver.get("created_on"), "created_on", waiver_id)
        expires_on = _parse_iso_date(waiver.get("expires_on"), "expires_on", waiver_id)
        window_days = (expires_on - created_on).days
        assert 0 <= window_days <= MAX_WAIVER_DAYS, (
            f"Waiver '{waiver_id}' window must be between 0 and {MAX_WAIVER_DAYS} days "
            f"(got {window_days})."
        )
        assert expires_on >= effective_today, (
            f"Waiver '{waiver_id}' expired on {expires_on.isoformat()} "
            f"(today is {effective_today.isoformat()})."
        )

    return waiver_ids


def _find_fragile_parent_index_lookups(src_root: Path) -> list[str]:
    assert src_root.is_dir(), f"Missing source directory: {src_root}"
    violations: list[str] = []

    for py_file in sorted(src_root.rglob("*.py")):
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Subscript):
                continue
            if not (isinstance(node.value, ast.Attribute) and node.value.attr == "parents"):
                continue
            slice_node = node.slice
            if (
                isinstance(slice_node, ast.Constant)
                and isinstance(slice_node.value, int)
                and not isinstance(slice_node.value, bool)
                and slice_node.value >= 2
            ):
                rel = py_file.relative_to(src_root).as_posix()
                violations.append(f"{rel}:{node.lineno}: .parents[{slice_node.value}]")

    return violations


def _find_cryptic_doc_filenames(repo_root: Path) -> list[str]:
    docs_dir = repo_root / "docs"
    assert docs_dir.is_dir(), f"Missing docs directory: {docs_dir}"
    violations: list[str] = []

    for doc_path in sorted(docs_dir.rglob("*")):
        if not doc_path.is_file():
            continue
        rel_posix = doc_path.relative_to(repo_root).as_posix()
        if (
            rel_posix in IGNORED_MARKDOWN_DOCS
            or rel_posix.startswith("docs/archive/")
            or rel_posix.startswith(IGNORED_DOC_PREFIXES)
        ):
            continue
        if _CRYPTIC_DOC_NAME_RE.search(doc_path.stem):
            violations.append(rel_posix)

    return violations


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
    assert not mismatches, "PROTECTED_FILES_LOCK.json hash drift detected:\n" + "\n".join(
        mismatches
    )


def test_lock_manifest_registers_required_entries() -> None:
    """Check (2): HARD_LOCK, Alembic, and 2 frozen contracts registered; living docs unlocked."""
    manifest = _load_manifest()
    entries = manifest.get("entries")
    assert isinstance(entries, list), "Manifest 'entries' must be a list."

    all_paths: set[str] = set()
    by_level: dict[str, set[str]] = {"HARD_LOCK": set(), "CONTRACT_LOCK": set()}
    for entry in entries:
        if isinstance(entry, dict):
            path = entry.get("path")
            level = entry.get("lock_level")
            if isinstance(path, str):
                all_paths.add(path)
                if level in by_level:
                    by_level[level].add(path)

    alembic_migrations = _discover_alembic_migrations(REPO_ROOT)
    assert alembic_migrations, "Expected at least one Alembic migration under alembic/versions/."

    required_hard = set(REQUIRED_HARD_LOCK) | alembic_migrations
    missing_hard = sorted(required_hard - by_level["HARD_LOCK"])
    missing_contract = sorted(REQUIRED_CONTRACT_LOCK - by_level["CONTRACT_LOCK"])
    unexpected_living_locks = sorted(LIVING_DOCS_NOT_BYTE_LOCKED & all_paths)

    assert not missing_hard, f"Missing required HARD_LOCK entries: {missing_hard}"
    assert not missing_contract, f"Missing required CONTRACT_LOCK entries: {missing_contract}"
    assert not unexpected_living_locks, (
        "Living docs must not be byte-locked in PROTECTED_FILES_LOCK.json: "
        f"{unexpected_living_locks}"
    )


def test_lock_manifest_waivers_are_valid_and_bounded() -> None:
    """Check (3): manifest waivers pass governance checks and zero active waivers remain."""
    manifest = _load_manifest()
    waiver_ids = _validate_waivers(manifest)
    assert waiver_ids == [], (
        f"Expected zero active waivers while emergency triage scope is frozen, got: {waiver_ids}"
    )


def test_emergency_triage_scope_freeze_documented() -> None:
    """Check (14): AGENTS.md and ARCHITECTURE_DECISIONS.md record Decision 09 scope freeze."""
    assert AGENTS_PATH.is_file(), f"Missing {AGENTS_PATH}"
    assert DECISIONS_PATH.is_file(), f"Missing {DECISIONS_PATH}"

    agents_text = AGENTS_PATH.read_text(encoding="utf-8")
    decisions_text = DECISIONS_PATH.read_text(encoding="utf-8")

    assert "EMERGENCY TRIAGE SCOPE FREEZE" in agents_text, (
        "AGENTS.md must prominently state 'EMERGENCY TRIAGE SCOPE FREEZE'."
    )
    assert "Decision 09" in decisions_text, (
        "docs/ARCHITECTURE_DECISIONS.md must record 'Decision 09'."
    )


def test_gitignore_protects_local_only_artifacts() -> None:
    """Check (15): .gitignore blocks secrets, raw corpora, personal guide & executive reports."""
    assert GITIGNORE_PATH.is_file(), f"Missing {GITIGNORE_PATH}"
    active_rules = {
        line.strip()
        for line in GITIGNORE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    missing_rules = [rule for rule in REQUIRED_GITIGNORE_RULES if rule not in active_rules]
    assert not missing_rules, (
        f".gitignore missing required local-only ignore rules: {missing_rules}"
    )


def test_colloquial_matching_decision_and_invariants_documented() -> None:
    """Check (16): Decision 10, Decision 08 resolution & core matching symbols stay synced."""
    assert DECISIONS_PATH.is_file(), f"Missing {DECISIONS_PATH}"
    assert SYSTEM_ARCH_PATH.is_file(), f"Missing {SYSTEM_ARCH_PATH}"

    decisions_text = DECISIONS_PATH.read_text(encoding="utf-8")
    arch_text = SYSTEM_ARCH_PATH.read_text(encoding="utf-8")

    assert re.search(r"^## Decision 10:", decisions_text, re.MULTILINE) is not None, (
        "docs/ARCHITECTURE_DECISIONS.md must record '## Decision 10:'."
    )
    assert re.search(r"Decision 08 \(Rejected\)", decisions_text) is not None, (
        "docs/ARCHITECTURE_DECISIONS.md must preserve 'Decision 08 (Rejected)'."
    )
    assert "docs/executive_reports/" in arch_text, (
        "docs/SYSTEM_ARCHITECTURE.md must note that 'docs/executive_reports/' is gitignored."
    )

    missing_code_symbols: list[str] = []
    missing_doc_symbols: list[str] = []
    for mod, symbol_name in MATCHING_CORE_SYMBOLS:
        if not hasattr(mod, symbol_name):
            missing_code_symbols.append(f"{mod.__name__}.{symbol_name}")
        if re.search(rf"\b{re.escape(symbol_name)}\b", arch_text) is None:
            missing_doc_symbols.append(symbol_name)

    assert not missing_code_symbols, (
        f"Expected Sprint 1 matching symbols missing from code: {missing_code_symbols}"
    )
    assert not missing_doc_symbols, (
        f"Expected Sprint 1 matching symbols missing from SYSTEM_ARCHITECTURE.md: "
        f"{missing_doc_symbols}"
    )


def test_active_english_docs_contain_no_persian_prose() -> None:
    """Check (17): active living Markdown docs stay 100% English (0 Persian characters)."""
    current_module = sys.modules[__name__]
    violations: list[str] = []
    for attr_name in ACTIVE_ENGLISH_DOC_ATTRS:
        doc_path = getattr(current_module, attr_name)
        assert isinstance(doc_path, Path) and doc_path.is_file(), (
            f"Missing required doc for {attr_name}: {doc_path}"
        )
        text = doc_path.read_text(encoding="utf-8")
        if _PERSIAN_CHAR_RE.search(text):
            violations.append(doc_path.name)

    assert not violations, (
        f"Unexpected Persian character(s) found in active English docs: {violations}"
    )


def test_pii_scrubber_and_release_gate_decision_and_symbols_synced() -> None:
    """Check (18): Decision 11, col_neuro_08 rejected floor, disjoint licenses & symbols sync."""
    assert DECISIONS_PATH.is_file(), f"Missing {DECISIONS_PATH}"
    assert SYSTEM_ARCH_PATH.is_file(), f"Missing {SYSTEM_ARCH_PATH}"

    decisions_text = DECISIONS_PATH.read_text(encoding="utf-8")
    arch_text = SYSTEM_ARCH_PATH.read_text(encoding="utf-8")

    assert re.search(r"^## Decision 11:", decisions_text, re.MULTILINE) is not None, (
        "docs/ARCHITECTURE_DECISIONS.md must record '## Decision 11:'."
    )
    assert "col_neuro_08" in decisions_text, (
        "docs/ARCHITECTURE_DECISIONS.md must preserve the col_neuro_08 anti-regression note."
    )

    overlap = (
        release_gate_mod.COMMERCIAL_ALLOWED_LICENSES & release_gate_mod.SANDBOX_ONLY_LICENSES
    )
    assert not overlap, (
        f"COMMERCIAL_ALLOWED_LICENSES and SANDBOX_ONLY_LICENSES must be disjoint, got: {overlap}"
    )

    missing_code_symbols: list[str] = []
    missing_doc_symbols: list[str] = []
    for mod, symbol_name in PRE_PILOT_GUARD_SYMBOLS:
        if not hasattr(mod, symbol_name):
            missing_code_symbols.append(f"{mod.__name__}.{symbol_name}")
        if re.search(rf"\b{re.escape(symbol_name)}\b", arch_text) is None:
            missing_doc_symbols.append(symbol_name)

    assert not missing_code_symbols, (
        f"Expected Sprint 2 pre-pilot guard symbols missing from code: {missing_code_symbols}"
    )
    assert not missing_doc_symbols, (
        f"Expected Sprint 2 pre-pilot guard symbols missing from SYSTEM_ARCHITECTURE.md: "
        f"{missing_doc_symbols}"
    )


def test_live_api_v1_routes_bidirectional_parity() -> None:
    """Check (4): live FastAPI /api/v1 routes equal Section 2 table in SYSTEM_ARCHITECTURE.md."""
    assert SYSTEM_ARCH_PATH.is_file(), f"Missing {SYSTEM_ARCH_PATH}"
    baseline_text = SYSTEM_ARCH_PATH.read_text(encoding="utf-8")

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
    """Check (5): SQLAlchemy Base.metadata.tables equals Section 3 table in architecture doc."""
    assert SYSTEM_ARCH_PATH.is_file(), f"Missing {SYSTEM_ARCH_PATH}"
    baseline_text = SYSTEM_ARCH_PATH.read_text(encoding="utf-8")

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
    """Check (6): archived upgrade plan has no active 'Implementation Frozen' header."""
    assert UPGRADE_PLAN_PATH.is_file(), f"Missing {UPGRADE_PLAN_PATH}"
    header_lines = UPGRADE_PLAN_PATH.read_text(encoding="utf-8").splitlines()[:10]
    header_text = "\n".join(header_lines).lower()

    assert "implementation frozen" not in header_text, (
        "Stale active 'Implementation Frozen' status header found in "
        "docs/archive/LEGACY_ARCHITECTURE_UPGRADE_PLAN.md."
    )
    assert "superseded" in header_text, (
        "Expected docs/archive/LEGACY_ARCHITECTURE_UPGRADE_PLAN.md header to mark it superseded."
    )


def test_relative_markdown_links_resolve() -> None:
    """Check (7): relative links in AGENTS.md, README.md & tracked docs/** resolve in repo."""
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
    """Check (8): AGENTS, README, TEAM_RULES, DOCUMENTATION_MAP & SYSTEM_ARCHITECTURE fit caps."""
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


def test_decisions_doc_records_rejected_pure_regex_path() -> None:
    """Check (9): ARCHITECTURE_DECISIONS.md records Decision 07 (Rejected) for pure-regex."""
    assert DECISIONS_PATH.is_file(), f"Missing {DECISIONS_PATH}"
    decisions_text = DECISIONS_PATH.read_text(encoding="utf-8")

    assert re.search(r"Decision 07 \(Rejected\)", decisions_text) is not None, (
        "docs/ARCHITECTURE_DECISIONS.md must record 'Decision 07 (Rejected)' "
        "for the halted pure-regex triage path."
    )
    assert re.search(r"Decision 07 \(Rejected\)[^\n]*\bRejected\b", decisions_text) is not None, (
        "docs/ARCHITECTURE_DECISIONS.md must explicitly mark Decision 07 (Rejected) with Rejected."
    )
    assert (
        re.search(r"Decision 07 \(Rejected\)[^\n]*pure[- ]regex", decisions_text, re.IGNORECASE)
        is not None
    ), (
        "docs/ARCHITECTURE_DECISIONS.md must document that Decision 07 (Rejected) "
        "covers the pure-regex triage path."
    )


def test_src_has_no_fragile_parent_index_lookups() -> None:
    """Check (10): src/ contains no fragile .parents[n] lookups where n >= 2."""
    violations = _find_fragile_parent_index_lookups(REPO_ROOT / "src")
    assert not violations, (
        "Fragile .parents[n] (n >= 2) lookup(s) found in src/:\n" + "\n".join(violations)
    )


def test_docs_follow_human_readable_naming_standard() -> None:
    """Check (11): active docs/ filenames contain no cryptic phase/priority/ADR codes."""
    violations = _find_cryptic_doc_filenames(REPO_ROOT)
    assert not violations, (
        "Non-human-readable doc filename(s) violating naming standard:\n" + "\n".join(violations)
    )


def test_clinical_red_line_invariants_in_schemas_and_baseline() -> None:
    """Check (12): all 7 clinical red-line fields exist in clinex_ai.schemas & architecture doc."""
    assert SYSTEM_ARCH_PATH.is_file(), f"Missing {SYSTEM_ARCH_PATH}"
    baseline_text = SYSTEM_ARCH_PATH.read_text(encoding="utf-8")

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
        "Clinical red-line fields missing from docs/SYSTEM_ARCHITECTURE.md: "
        f"{missing_in_doc}"
    )


def test_clinical_red_line_runtime_validation_enforcement() -> None:
    """Check (13): Pydantic v2 rejects every clinical red-line violation at runtime."""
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


def _write_manifest(
    manifest_path: Path,
    entries: list[dict[str, Any]],
    *,
    waivers: list[dict[str, Any]] | None = None,
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": EXPECTED_SCHEMA_VERSION,
        "hash_mode": EXPECTED_HASH_MODE,
        "baseline_commit": EXPECTED_BASELINE_COMMIT,
        "entries": entries,
    }
    if waivers is not None:
        payload["waivers"] = waivers
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_mutation_proof_locked_file_tamper_and_crlf_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (a): 1-byte tamper and non-canonical paths fail; CRLF vs LF passes."""
    locked_file = tmp_path / "docs" / "sample.md"
    locked_file.parent.mkdir(parents=True, exist_ok=True)
    locked_file.write_bytes(b"line1\nline2\n")

    digest = _sha256_lf_normalized(locked_file)
    manifest_path = tmp_path / "docs" / "PROTECTED_FILES_LOCK.json"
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


def test_mutation_proof_missing_downgraded_alembic_and_living_doc_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (b): missing/downgraded lock, new migration, or byte-locked living doc."""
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

    manifest_path = tmp_path / "docs" / "PROTECTED_FILES_LOCK.json"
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
    unregistered.unlink()

    # Case 4: anti-golden-cage check rejects byte-locking living docs
    for living_doc in sorted(LIVING_DOCS_NOT_BYTE_LOCKED):
        with_living = [
            *all_required_entries,
            {
                "path": living_doc,
                "lock_level": "CONTRACT_LOCK",
                "sha256": dummy_hash,
                "reason": "Should be rejected by anti-golden-cage rule.",
            },
        ]
        _write_manifest(manifest_path, with_living)
        with pytest.raises(AssertionError, match="must not be byte-locked"):
            test_lock_manifest_registers_required_entries()


def test_mutation_proof_waiver_governance_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (c): non-waivable target, >14 day window, and expired waivers fail."""
    today = date.today()
    manifest_path = tmp_path / "docs" / "PROTECTED_FILES_LOCK.json"
    monkeypatch.setattr(sys.modules[__name__], "MANIFEST_PATH", manifest_path)

    base_waiver: dict[str, Any] = {
        "waiver_id": "test-valid-waiver",
        "paths": ["src/clinex_ai/nlp/negation.py"],
        "decision_ref": "Decision 07 (legacy ref: ADR-007)",
        "owner": "Role 3",
        "created_on": today.isoformat(),
        "expires_on": (today + timedelta(days=14)).isoformat(),
        "exit_criteria": "0 missed emergencies and re-locked hashes.",
    }

    # Positive control passes
    _write_manifest(manifest_path, [], waivers=[base_waiver])
    assert _validate_waivers(_load_manifest(), today=today) == ["test-valid-waiver"]

    # Case 1: non-waivable permanent lock path must fail
    non_waivable = {**base_waiver, "paths": ["eval/holdout_test_set.json"]}
    _write_manifest(manifest_path, [], waivers=[non_waivable])
    with pytest.raises(AssertionError, match="non-waivable path"):
        _validate_waivers(_load_manifest(), today=today)

    # Case 2: window > 14 days must fail
    too_long = {**base_waiver, "expires_on": (today + timedelta(days=15)).isoformat()}
    _write_manifest(manifest_path, [], waivers=[too_long])
    with pytest.raises(AssertionError, match="14 days"):
        _validate_waivers(_load_manifest(), today=today)

    # Case 3: expired waiver must fail
    expired = {
        **base_waiver,
        "created_on": (today - timedelta(days=10)).isoformat(),
        "expires_on": (today - timedelta(days=1)).isoformat(),
    }
    _write_manifest(manifest_path, [], waivers=[expired])
    with pytest.raises(AssertionError, match="expired"):
        _validate_waivers(_load_manifest(), today=today)


def test_mutation_proof_stale_frozen_header_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (d): re-introducing 'Implementation Frozen' fails header hygiene check."""
    fake_plan = tmp_path / "LEGACY_ARCHITECTURE_UPGRADE_PLAN.md"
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
    """Mutation proof (e): broken relative links and repo-escaping links fail link check."""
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
    """Mutation proof (f): undocumented live route or ghost documented route fails parity."""
    original_baseline = SYSTEM_ARCH_PATH.read_text(encoding="utf-8")
    temp_baseline = tmp_path / "SYSTEM_ARCHITECTURE.md"
    monkeypatch.setattr(sys.modules[__name__], "SYSTEM_ARCH_PATH", temp_baseline)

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
    """Mutation proof (g): undocumented live SQL table or ghost documented table fails parity."""
    original_baseline = SYSTEM_ARCH_PATH.read_text(encoding="utf-8")
    temp_baseline = tmp_path / "SYSTEM_ARCHITECTURE.md"
    monkeypatch.setattr(sys.modules[__name__], "SYSTEM_ARCH_PATH", temp_baseline)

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
    """Mutation proof (h): AGENTS.md > 80 and doc line-budget overflows fail; boundary passes."""
    current_module = sys.modules[__name__]
    agents_file = tmp_path / "AGENTS.md"
    readme_file = tmp_path / "README.md"
    rules_file = tmp_path / "docs" / "TEAM_RULES_AND_WORKFLOW.md"
    doc_map_file = tmp_path / "docs" / "DOCUMENTATION_MAP.md"
    system_arch_file = tmp_path / "docs" / "SYSTEM_ARCHITECTURE.md"

    monkeypatch.setattr(current_module, "AGENTS_PATH", agents_file)
    monkeypatch.setattr(current_module, "README_PATH", readme_file)
    monkeypatch.setattr(current_module, "TEAM_RULES_PATH", rules_file)
    monkeypatch.setattr(current_module, "DOC_MAP_PATH", doc_map_file)
    monkeypatch.setattr(current_module, "SYSTEM_ARCH_PATH", system_arch_file)

    # Exact upper-bound positive control passes
    _write_n_lines(agents_file, 80)
    _write_n_lines(readme_file, 55)
    _write_n_lines(rules_file, 95)
    _write_n_lines(doc_map_file, 119)
    _write_n_lines(system_arch_file, 179)
    test_doc_line_budgets()

    # Overflow on each budgeted doc must fail
    for target_file, bad_count, good_count in (
        (agents_file, 81, 80),
        (readme_file, 56, 55),
        (rules_file, 96, 95),
        (doc_map_file, 120, 119),
        (system_arch_file, 180, 179),
    ):
        _write_n_lines(target_file, bad_count)
        with pytest.raises(AssertionError, match=re.escape(target_file.name)):
            test_doc_line_budgets()
        _write_n_lines(target_file, good_count)


def test_mutation_proof_agents_and_rules_links_and_ci_ignore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (i): broken/escaping links in AGENTS & TEAM_RULES fail; CI ignore safe."""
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

    # Broken and escaping links in docs/TEAM_RULES_AND_WORKFLOW.md fail
    rules = tmp_path / "docs" / "TEAM_RULES_AND_WORKFLOW.md"
    rules.write_text("See [Missing](missing_target.md).\n", encoding="utf-8")
    with pytest.raises(
        AssertionError, match="docs/TEAM_RULES_AND_WORKFLOW.md -> missing_target.md"
    ):
        test_relative_markdown_links_resolve()

    rules.write_text("See [Escape](../../outside.md).\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="escapes repo root"):
        test_relative_markdown_links_resolve()


def test_mutation_proof_decisions_rejected_traceability_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (j): removing Decision 07 (Rejected) or pure-regex note fails."""
    fake_decisions = tmp_path / "ARCHITECTURE_DECISIONS.md"
    monkeypatch.setattr(sys.modules[__name__], "DECISIONS_PATH", fake_decisions)

    # Positive control passes
    fake_decisions.write_text(
        "- **`Decision 07 (Rejected)`: Pure-Regex Clinical Triage Expansion "
        "(`legacy ref: ADR-007R`, `Status: Rejected`):** Halted.\n",
        encoding="utf-8",
    )
    test_decisions_doc_records_rejected_pure_regex_path()

    # Case 1: remove Decision 07 (Rejected) completely
    fake_decisions.write_text(
        "- **`Decision 02 (Rejected)`: Dedicated Neo4j Cluster (`Status: Rejected`):** Replaced.\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match=r"Decision 07 \(Rejected\)"):
        test_decisions_doc_records_rejected_pure_regex_path()

    # Case 2: Decision 07 (Rejected) missing pure-regex note
    fake_decisions.write_text(
        "- **`Decision 07 (Rejected)`: Something Else (`Status: Rejected`):** Halted.\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="pure-regex"):
        test_decisions_doc_records_rejected_pure_regex_path()


def test_mutation_proof_ast_parent_index_guardrail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (k): .parents[2] and .parents[3] fail; iteration and .parents[1] pass."""
    fake_src = tmp_path / "src" / "pkg"
    fake_src.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)

    # Safe usage passes (0% false positives)
    sample = fake_src / "safe_paths.py"
    sample.write_text(
        "from pathlib import Path\n"
        "here = Path(__file__).resolve()\n"
        "parent = here.parents[1]\n"
        "for candidate in here.parents:\n"
        "    if (candidate / 'pyproject.toml').is_file():\n"
        "        break\n",
        encoding="utf-8",
    )
    test_src_has_no_fragile_parent_index_lookups()

    # Fragile usages fail
    for bad_expr in ("root = here.parents[2]", "root = Path(__file__).resolve().parents[3]"):
        sample.write_text(
            f"from pathlib import Path\nhere = Path(__file__).resolve()\n{bad_expr}\n",
            encoding="utf-8",
        )
        with pytest.raises(AssertionError, match=r"\.parents\["):
            test_src_has_no_fragile_parent_index_lookups()


def test_mutation_proof_human_readable_doc_naming_guardrail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (l): cryptic doc names fail outside archive/; valid & archive/ pass."""
    docs_dir = tmp_path / "docs"
    archive_dir = docs_dir / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)

    # Positive controls: clean names and archived historical file pass
    (docs_dir / "CLINICAL_SAFETY_GUIDE.md").write_text("# Valid\n", encoding="utf-8")
    (docs_dir / "PRODUCTION_SETUP.md").write_text("# Valid\n", encoding="utf-8")
    (archive_dir / "PHASE_A_ARCHIVE_NOTE.md").write_text("# Archived\n", encoding="utf-8")
    test_docs_follow_human_readable_naming_standard()

    for bad_name in (
        "PHASE_A_NOTES.md",
        "phase_2_5_spec.md",
        "p0_checklist.md",
        "p1_audit.md",
        "ADR_LOG.md",
    ):
        bad_file = docs_dir / bad_name
        bad_file.write_text("# Bad\n", encoding="utf-8")
        with pytest.raises(AssertionError, match=re.escape(bad_name)):
            test_docs_follow_human_readable_naming_standard()
        bad_file.unlink()


def test_mutation_proof_emergency_triage_scope_freeze_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (m): removing scope freeze notice or Decision 09 fails check (14)."""
    fake_agents = tmp_path / "AGENTS.md"
    fake_decisions = tmp_path / "ARCHITECTURE_DECISIONS.md"
    monkeypatch.setattr(sys.modules[__name__], "AGENTS_PATH", fake_agents)
    monkeypatch.setattr(sys.modules[__name__], "DECISIONS_PATH", fake_decisions)

    # Positive control passes
    fake_agents.write_text("- **EMERGENCY TRIAGE SCOPE FREEZE:** Locked.\n", encoding="utf-8")
    fake_decisions.write_text("## Decision 09: Scope Freeze\n", encoding="utf-8")
    test_emergency_triage_scope_freeze_documented()

    # Case 1: missing freeze line in AGENTS.md fails
    fake_agents.write_text("# Agents\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="EMERGENCY TRIAGE SCOPE FREEZE"):
        test_emergency_triage_scope_freeze_documented()

    # Case 2: missing Decision 09 in ARCHITECTURE_DECISIONS.md fails
    fake_agents.write_text("- **EMERGENCY TRIAGE SCOPE FREEZE:** Locked.\n", encoding="utf-8")
    fake_decisions.write_text("# Decisions\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="Decision 09"):
        test_emergency_triage_scope_freeze_documented()


def test_mutation_proof_gitignore_and_executive_reports_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (n): removing docs/executive_reports/ fails; local reports don't trip lint."""
    fake_gitignore = tmp_path / ".gitignore"
    monkeypatch.setattr(sys.modules[__name__], "GITIGNORE_PATH", fake_gitignore)
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)

    # Positive control passes
    fake_gitignore.write_text("\n".join(REQUIRED_GITIGNORE_RULES) + "\n", encoding="utf-8")
    test_gitignore_protects_local_only_artifacts()

    # Dropping docs/executive_reports/ must fail
    fake_gitignore.write_text(
        "\n".join(r for r in REQUIRED_GITIGNORE_RULES if r != "docs/executive_reports/") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match=r"docs/executive_reports/"):
        test_gitignore_protects_local_only_artifacts()

    # Local gitignored files under docs/executive_reports/ must not cause naming false positives
    exec_dir = tmp_path / "docs" / "executive_reports"
    exec_dir.mkdir(parents=True, exist_ok=True)
    (exec_dir / "phase_1_p0_executive_report.html").write_text("<html></html>\n", encoding="utf-8")
    test_docs_follow_human_readable_naming_standard()


def test_mutation_proof_decision_10_and_matching_symbol_drift_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (o): dropping Decision 10 or a core matching symbol fails check (16)."""
    fake_decisions = tmp_path / "ARCHITECTURE_DECISIONS.md"
    fake_arch = tmp_path / "SYSTEM_ARCHITECTURE.md"
    monkeypatch.setattr(sys.modules[__name__], "DECISIONS_PATH", fake_decisions)
    monkeypatch.setattr(sys.modules[__name__], "SYSTEM_ARCH_PATH", fake_arch)

    valid_decisions = "## Decision 10: Local Matching\n- Decision 08 (Rejected)\n"
    valid_arch = (
        "docs/executive_reports/ LocalClinicalBridgeMatcher "
        "infer_medication_specialty_clues blend_retrieval_scores apply_mmr_rerank "
        "evaluate_confidence_gate\n"
    )
    fake_decisions.write_text(valid_decisions, encoding="utf-8")
    fake_arch.write_text(valid_arch, encoding="utf-8")
    test_colloquial_matching_decision_and_invariants_documented()

    # Missing Decision 10 heading fails
    fake_decisions.write_text(
        "## Decision 09: Freeze\n- Decision 08 (Rejected)\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="Decision 10"):
        test_colloquial_matching_decision_and_invariants_documented()

    # Missing documented core matching symbol fails
    fake_decisions.write_text(valid_decisions, encoding="utf-8")
    fake_arch.write_text(valid_arch.replace("apply_mmr_rerank", ""), encoding="utf-8")
    with pytest.raises(AssertionError, match="apply_mmr_rerank"):
        test_colloquial_matching_decision_and_invariants_documented()


def test_mutation_proof_active_english_docs_reject_persian_chars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (p): introducing Persian text into an active English doc fails check (17)."""
    current_module = sys.modules[__name__]
    created: dict[str, Path] = {}
    for attr_name in ACTIVE_ENGLISH_DOC_ATTRS:
        p = tmp_path / f"{attr_name.lower()}.md"
        p.write_text("# Clean English Doc\n", encoding="utf-8")
        monkeypatch.setattr(current_module, attr_name, p)
        created[attr_name] = p

    test_active_english_docs_contain_no_persian_prose()

    created["SYSTEM_ARCH_PATH"].write_text("# Doc with \u0648\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="system_arch_path.md"):
        test_active_english_docs_contain_no_persian_prose()


def test_mutation_proof_decision_11_and_pre_pilot_symbol_drift_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation proof (q): dropping Decision 11, col_neuro_08 note, or guard symbol fails (18)."""
    fake_decisions = tmp_path / "ARCHITECTURE_DECISIONS.md"
    fake_arch = tmp_path / "SYSTEM_ARCHITECTURE.md"
    monkeypatch.setattr(sys.modules[__name__], "DECISIONS_PATH", fake_decisions)
    monkeypatch.setattr(sys.modules[__name__], "SYSTEM_ARCH_PATH", fake_arch)

    valid_decisions = "## Decision 11: PII & Release Gate\n- Rejected 0.45 floor (col_neuro_08)\n"
    valid_arch = (
        "scrub_patient_pii evaluate_commercial_release_readiness "
        "filter_commercial_assets build_clinician_review_pack\n"
    )
    fake_decisions.write_text(valid_decisions, encoding="utf-8")
    fake_arch.write_text(valid_arch, encoding="utf-8")
    test_pii_scrubber_and_release_gate_decision_and_symbols_synced()

    # Missing Decision 11 fails
    fake_decisions.write_text("- Rejected 0.45 floor (col_neuro_08)\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="Decision 11"):
        test_pii_scrubber_and_release_gate_decision_and_symbols_synced()

    # Missing col_neuro_08 anti-regression note fails
    fake_decisions.write_text("## Decision 11: PII & Release Gate\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="col_neuro_08"):
        test_pii_scrubber_and_release_gate_decision_and_symbols_synced()

    # Missing documented pre-pilot symbol fails
    fake_decisions.write_text(valid_decisions, encoding="utf-8")
    fake_arch.write_text(valid_arch.replace("scrub_patient_pii", ""), encoding="utf-8")
    with pytest.raises(AssertionError, match="scrub_patient_pii"):
        test_pii_scrubber_and_release_gate_decision_and_symbols_synced()
