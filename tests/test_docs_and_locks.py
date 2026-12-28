"""Baseline lock manifest and engineering documentation drift-gate checks."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from pydantic import BaseModel

import clinex_ai.schemas as schemas
from clinex_ai.main import app

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "docs" / "LOCK_MANIFEST.json"
ARCHITECTURE_BASELINE_PATH = REPO_ROOT / "docs" / "ARCHITECTURE_BASELINE.md"
UPGRADE_PLAN_PATH = REPO_ROOT / "docs" / "ARCHITECTURE_UPGRADE_PLAN.md"
DOCS_TO_CHECK_LINKS: tuple[Path, ...] = (
    REPO_ROOT / "docs" / "INDEX.md",
    REPO_ROOT / "docs" / "ARCHITECTURE_BASELINE.md",
    REPO_ROOT / "docs" / "ADR_LOG.md",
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
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_FENCED_CODE_RE = re.compile(r"(```|~~~).*?\1", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_EXTERNAL_SCHEME_RE = re.compile(r"^(?:https?|mailto|tel|ftp|data):", re.IGNORECASE)


def _sha256_lf_normalized(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _load_manifest() -> dict[str, Any]:
    assert MANIFEST_PATH.is_file(), f"Missing lock manifest: {MANIFEST_PATH}"
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), "LOCK_MANIFEST.json root must be a JSON object."
    return raw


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


def test_lock_manifest_schema_and_hashes() -> None:
    """Check (1): manifest schema is valid and every LF-normalized SHA-256 hash matches."""
    manifest = _load_manifest()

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
        if not file_path.is_file():
            missing_files.append(rel_path)
            continue

        actual_hash = _sha256_lf_normalized(file_path)
        if actual_hash != expected_hash:
            mismatches.append(f"{rel_path}: expected={expected_hash} actual={actual_hash}")

    assert not missing_files, f"Locked files missing from repo: {missing_files}"
    assert not mismatches, "LOCK_MANIFEST.json hash drift detected:\n" + "\n".join(mismatches)


def test_lock_manifest_registers_required_entries() -> None:
    """Check (2): all required HARD_LOCK and CONTRACT_LOCK files are registered."""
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

    missing_hard = sorted(REQUIRED_HARD_LOCK - by_level["HARD_LOCK"])
    missing_contract = sorted(REQUIRED_CONTRACT_LOCK - by_level["CONTRACT_LOCK"])

    assert not missing_hard, f"Missing required HARD_LOCK entries: {missing_hard}"
    assert not missing_contract, f"Missing required CONTRACT_LOCK entries: {missing_contract}"


def test_live_api_v1_routes_documented_in_baseline() -> None:
    """Check (3): every live FastAPI /api/v1 method+path is documented in baseline."""
    assert ARCHITECTURE_BASELINE_PATH.is_file(), f"Missing {ARCHITECTURE_BASELINE_PATH}"
    baseline_lines = ARCHITECTURE_BASELINE_PATH.read_text(encoding="utf-8").splitlines()

    live_routes: set[tuple[str, str]] = set()
    openapi_paths = app.openapi().get("paths", {})
    for route_path, path_item in openapi_paths.items():
        if not isinstance(route_path, str) or not route_path.startswith("/api/v1"):
            continue
        if not isinstance(path_item, dict):
            continue
        for method in path_item:
            method_upper = method.upper()
            if method_upper in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
                live_routes.add((method_upper, route_path))

    assert live_routes, "Expected at least one live /api/v1 FastAPI route."

    undocumented: list[str] = []
    for method, route_path in sorted(live_routes):
        method_re = re.compile(rf"\b{re.escape(method)}\b")
        path_re = re.compile(rf"(?<![\w/{{}}-]){re.escape(route_path)}(?![\w/{{}}-])")
        matched = any(method_re.search(line) and path_re.search(line) for line in baseline_lines)
        if not matched:
            undocumented.append(f"{method} {route_path}")

    assert not undocumented, (
        "Live /api/v1 routes missing from docs/ARCHITECTURE_BASELINE.md:\n"
        + "\n".join(undocumented)
    )


def test_upgrade_plan_has_no_stale_frozen_header() -> None:
    """Check (4): docs/ARCHITECTURE_UPGRADE_PLAN.md has no active 'Implementation Frozen' header."""
    assert UPGRADE_PLAN_PATH.is_file(), f"Missing {UPGRADE_PLAN_PATH}"
    header_lines = UPGRADE_PLAN_PATH.read_text(encoding="utf-8").splitlines()[:10]
    header_text = "\n".join(header_lines).lower()

    assert "implementation frozen" not in header_text, (
        "Stale active 'Implementation Frozen' status header found in "
        "docs/ARCHITECTURE_UPGRADE_PLAN.md."
    )
    assert "superseded" in header_text, (
        "Expected docs/ARCHITECTURE_UPGRADE_PLAN.md header to mark it as superseded."
    )


def test_relative_markdown_links_resolve() -> None:
    """Check (5): relative Markdown links in core docs resolve to existing repo files."""
    repo_root_resolved = REPO_ROOT.resolve()
    broken_links: list[str] = []

    for doc_path in DOCS_TO_CHECK_LINKS:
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


def test_clinical_red_line_invariants_in_schemas_and_baseline() -> None:
    """Check (6): core clinical red-line fields exist in clinex_ai.schemas and baseline doc."""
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

    disclaimer = schemas.SafetyDisclaimer()
    assert disclaimer.is_diagnosis is False
    assert disclaimer.is_prescription is False
