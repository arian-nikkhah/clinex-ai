# Clinex AI — Engineering Documentation Index

> **Baseline Commit:** `26c6095` (`docs/root-baseline-lock`)  
> **Scope:** Authoritative root navigation hub for Clinex AI (Phases 1, 2, 2.5 & Phase A complete).  
> **Safety Boundary:** Strictly non-diagnostic and non-prescriptive (`is_diagnosis = False`, `is_prescription = False`).

---

## 1. Document Registry

| Document | Authority & Scope | Lock Level | Status |
| :--- | :--- | :---: | :---: |
| [INDEX.md](INDEX.md) | Root documentation map, reading paths & lock governance | Unlocked | Active |
| [ARCHITECTURE_BASELINE.md](ARCHITECTURE_BASELINE.md) | Single source of truth: live `/api/v1` routes, 8-table schema, Qdrant/Redis topology, clinical red lines & verified metrics | `CONTRACT_LOCK` | Active |
| [ADR_LOG.md](ADR_LOG.md) | Accepted architectural decision records (`ADR-001`..`ADR-007`) | `CONTRACT_LOCK` | Active |
| [PHASE_2_5_CONTRACT.md](PHASE_2_5_CONTRACT.md) | Phase 2.5 4-role model split, offline enrichment, medication awareness, 4-level triage & hold-out benchmark | `CONTRACT_LOCK` | Active |
| [PHASE_A_CONTRACT.md](PHASE_A_CONTRACT.md) | Phase A Docker stack, Alembic migrations, `$0.0` backfill, Redis cache, `P0-01/02/03`, hardening & V2 guardrails ADR | `CONTRACT_LOCK` | Active |
| [LOCK_MANIFEST.json](LOCK_MANIFEST.json) | LF-normalized SHA-256 baseline lock manifest (`schema_version = 1.0`) | Drift-Gate Root | Active |
| [ARCHITECTURE_UPGRADE_PLAN.md](ARCHITECTURE_UPGRADE_PLAN.md) | Original Phase 0.5 architectural blueprint | Unlocked | Historical |
| [README.md](../README.md) | Repository overview, project tree & local quick start | Unlocked | Active |

---

## 2. Reading Paths by Engineering Task

| If you are working on... | Start Here | Follow-Up References |
| :--- | :--- | :--- |
| API integration & clinical safety contracts | [ARCHITECTURE_BASELINE.md](ARCHITECTURE_BASELINE.md) | [PHASE_2_5_CONTRACT.md](PHASE_2_5_CONTRACT.md), [schemas/__init__.py](../src/clinex_ai/schemas/__init__.py) |
| Architectural rationale & trade-offs | [ADR_LOG.md](ADR_LOG.md) | [ARCHITECTURE_UPGRADE_PLAN.md](ARCHITECTURE_UPGRADE_PLAN.md) (historical context) |
| Docker stack, PostgreSQL, Qdrant & Redis | [PHASE_A_CONTRACT.md](PHASE_A_CONTRACT.md) | [docker-compose.yml](../docker-compose.yml), [Dockerfile](../Dockerfile), [alembic.ini](../alembic.ini) |
| Evaluation benchmarks & triage baselines | [LOCK_MANIFEST.json](LOCK_MANIFEST.json) | [holdout_benchmark_report.json](../eval/holdout_benchmark_report.json), [persian_negation_triage_cases.json](../tests/fixtures/persian_negation_triage_cases.json) |
| Drift-gate verification & baseline governance | [test_docs_and_locks.py](../tests/test_docs_and_locks.py) | [LOCK_MANIFEST.json](LOCK_MANIFEST.json), [pyproject.toml](../pyproject.toml) |

---

## 3. Baseline Lock Governance

Baseline integrity is enforced by [LOCK_MANIFEST.json](LOCK_MANIFEST.json) (`hash_mode = "sha256_lf_normalized"`, `baseline_commit = "26c6095"`) and verified automatically in CI by [test_docs_and_locks.py](../tests/test_docs_and_locks.py):

| Lock Level | Registered Artifacts | Change Policy |
| :--- | :--- | :--- |
| **`HARD_LOCK`** (7 files) | [holdout_test_set.json](../eval/holdout_test_set.json), [holdout_benchmark_report.json](../eval/holdout_benchmark_report.json), [persian_negation_triage_cases.json](../tests/fixtures/persian_negation_triage_cases.json), [negation.py](../src/clinex_ai/nlp/negation.py), [signal_extractor.py](../src/clinex_ai/triage/signal_extractor.py), [0001_phase_a_initial_schema.py](../alembic/versions/0001_phase_a_initial_schema.py), [0002_phase_a_updated_at_triggers.py](../alembic/versions/0002_phase_a_updated_at_triggers.py) | Immutable baseline; requires explicit ADR update & manifest re-hash approval |
| **`CONTRACT_LOCK`** (4 files) | [PHASE_2_5_CONTRACT.md](PHASE_2_5_CONTRACT.md), [PHASE_A_CONTRACT.md](PHASE_A_CONTRACT.md), [ARCHITECTURE_BASELINE.md](ARCHITECTURE_BASELINE.md), [ADR_LOG.md](ADR_LOG.md) | Contract-controlled; any edit requires synchronized manifest re-hash |

### Automated Drift-Gate Checks ([test_docs_and_locks.py](../tests/test_docs_and_locks.py) — 14 checks)

1. **Manifest Integrity:** Validates `schema_version`, `hash_mode`, `baseline_commit`, canonical repo-contained POSIX paths, and exact LF-normalized SHA-256 digests for all entries.
2. **Lock & Alembic Coverage:** Verifies all 7 `HARD_LOCK` files, every `alembic/versions/*.py` migration (excluding `__init__.py`), and all 4 `CONTRACT_LOCK` files are registered at their required lock level.
3. **Bidirectional API Route Parity:** Asserts exact equality between live FastAPI `/api/v1` routes (`app.openapi()`) and [ARCHITECTURE_BASELINE.md](ARCHITECTURE_BASELINE.md) Section 2 table.
4. **Bidirectional SQL Table Parity:** Asserts exact equality between SQLAlchemy `Base.metadata.tables` (8 tables) and [ARCHITECTURE_BASELINE.md](ARCHITECTURE_BASELINE.md) Section 3 table.
5. **Historical Plan Hygiene:** Rejects any stale active `"Implementation Frozen"` header in [ARCHITECTURE_UPGRADE_PLAN.md](ARCHITECTURE_UPGRADE_PLAN.md).
6. **Link Integrity:** Resolves every relative Markdown link in [README.md](../README.md), [INDEX.md](INDEX.md), [ARCHITECTURE_BASELINE.md](ARCHITECTURE_BASELINE.md), and [ADR_LOG.md](ADR_LOG.md).
7. **Clinical Red-Line Parity & Runtime Enforcement:** Verifies all 7 red-line fields exist in `clinex_ai.schemas` and [ARCHITECTURE_BASELINE.md](ARCHITECTURE_BASELINE.md), and enforces Pydantic `ValidationError` rejection of invalid payloads across `SafetyDisclaimer`, `ConfirmedMedicationItem`, `MedicationMention`, `MedicationCheckResult`, `RedFlagAlert`, `EmergencyAlertBox`, `IntakeSummaryDraft`, and `IntakeSummaryRecord`.
8. **Self-Contained Mutation Proofs (6 tests):** Uses `tmp_path` + `monkeypatch` (zero repo edits) to prove failure on 1-byte tamper, missing/downgraded `HARD_LOCK` or unregistered Alembic migration, stale `"Implementation Frozen"` header, broken/escaping Markdown links, and undocumented/ghost `/api/v1` routes or SQL tables.

---

## 4. Contract Errata & Non-Tracked Notes

- **Authoritative Parity:** Where immutable historical contracts differ from live runtime defaults, [ARCHITECTURE_BASELINE.md](ARCHITECTURE_BASELINE.md) governs:
  - [PHASE_2_5_CONTRACT.md](PHASE_2_5_CONTRACT.md) header mentions `750ms` Fail-Open, whereas cloud runtime defaults to `ONLINE_LLM_TIMEOUT_MS=10000` (documented in Sec. 1 & 3.4 of the same contract).
  - `LLMClinicalSignals` in [clinical.py](../src/clinex_ai/schemas/clinical.py) defines 8 fields (5 triage signals + `clinical_expansion_terms`, `negated_conditions`, `multi_complaint`).
  - Phase A degraded sparse search uses `_DEGRADED_SPARSE_URGENT_FLOOR = 0.30` (normal `URGENT_ONLINE_QUALITY_FLOOR = 0.50`).
- **Private / Ignored Artifacts:** Local personal notes (`docs/PERSONAL_GUIDE_FA.md`), secrets (`.env`), and offline raw clinical corpora (`data/raw_sources/`) are gitignored and intentionally omitted from repository links.
