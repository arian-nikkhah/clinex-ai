# Clinex AI — Engineering Documentation Index

> **Owner:** Governance & Clean-Room Auditor | **Last Verified:** 2026-12-29  
> **Baseline Branch / Commit:** `feat/p0-phase-a` (`3efbfed`+)  
> **Scope:** Authoritative root navigation hub for Clinex AI (Phases 1, 2, 2.5 & Phase A complete).  
> **Safety Boundary:** Strictly non-diagnostic and non-prescriptive (`is_diagnosis = False`, `is_prescription = False`).

---

## 1. Document Registry

| Document | Authority & Scope | Lock Level | Status |
| :--- | :--- | :---: | :--- |
| [AGENTS.md](../AGENTS.md) | Root AI operating contract, red lines, 6+2 ownership & CI parity commands | Unlocked | Active |
| [INDEX.md](INDEX.md) | Root documentation map, reading paths & lock governance | Unlocked | Active |
| [GOVERNANCE.md](GOVERNANCE.md) | 5-part PM protocol, `HARD_LOCK` waiver policy, pruning & anti-theater metrics | Unlocked | Active |
| [ARCHITECTURE_BASELINE.md](ARCHITECTURE_BASELINE.md) | Single source of truth: `/api/v1` routes, 8-table schema, Qdrant/Redis, sovereignty & red lines | `CONTRACT_LOCK` | Active |
| [ADR_LOG.md](ADR_LOG.md) | Accepted & Rejected architectural decision records (`ADR-001`..`ADR-008R`) | `CONTRACT_LOCK` | Active |
| [PHASE_2_5_CONTRACT.md](PHASE_2_5_CONTRACT.md) | Phase 2.5 4-role model split, offline enrichment, 4-level triage & hold-out metrics | `CONTRACT_LOCK` | Snapshot |
| [PHASE_A_CONTRACT.md](PHASE_A_CONTRACT.md) | Phase A Docker stack, Alembic migrations, `$0.0` backfill, Redis cache & hardening | `CONTRACT_LOCK` | Snapshot |
| [LOCK_MANIFEST.json](LOCK_MANIFEST.json) | LF-normalized SHA-256 baseline lock & waiver manifest (`schema_version = 1.0`) | Drift-Gate Root | Active |
| [ARCHITECTURE_UPGRADE_PLAN.md](archive/ARCHITECTURE_UPGRADE_PLAN.md) | Original Phase 0.5 architectural blueprint | Unlocked | Historical |
| [README.md](../README.md) | Concise Diataxis project router & local quick start | Unlocked | Active |

---

## 2. Reading Paths by Engineering Task

| If you are working on... | Start Here | Follow-Up References |
| :--- | :--- | :--- |
| Agent rules, team ownership & CI gates | [AGENTS.md](../AGENTS.md) | [GOVERNANCE.md](GOVERNANCE.md), [ci.yml](../.github/workflows/ci.yml) |
| API integration & clinical safety contracts | [ARCHITECTURE_BASELINE.md](ARCHITECTURE_BASELINE.md) | [PHASE_2_5_CONTRACT.md](PHASE_2_5_CONTRACT.md), [schemas/__init__.py](../src/clinex_ai/schemas/__init__.py) |
| Architectural rationale & rejected paths | [ADR_LOG.md](ADR_LOG.md) | [archive/ARCHITECTURE_UPGRADE_PLAN.md](archive/ARCHITECTURE_UPGRADE_PLAN.md) (historical) |
| Docker stack, PostgreSQL, Qdrant & Redis | [PHASE_A_CONTRACT.md](PHASE_A_CONTRACT.md) | [docker-compose.yml](../docker-compose.yml), [Dockerfile](../Dockerfile), [alembic.ini](../alembic.ini) |
| Evaluation benchmarks & triage baselines | [LOCK_MANIFEST.json](LOCK_MANIFEST.json) | [holdout_benchmark_report.json](../eval/holdout_benchmark_report.json), [persian_negation_triage_cases.json](../tests/fixtures/persian_negation_triage_cases.json) |
| Drift-gate verification, waivers & pruning | [GOVERNANCE.md](GOVERNANCE.md) | [test_docs_and_locks.py](../tests/test_docs_and_locks.py), [pyproject.toml](../pyproject.toml) |

---

## 3. Baseline Lock Governance & Pruning

Baseline integrity is enforced by [LOCK_MANIFEST.json](LOCK_MANIFEST.json) (`hash_mode = "sha256_lf_normalized"`) and verified in CI (`.github/workflows/ci.yml`) via [test_docs_and_locks.py](../tests/test_docs_and_locks.py):

| Lock Level | Registered Artifacts | Change Policy |
| :--- | :--- | :--- |
| **`HARD_LOCK`** (7 files) | [holdout_test_set.json](../eval/holdout_test_set.json), [holdout_benchmark_report.json](../eval/holdout_benchmark_report.json), [persian_negation_triage_cases.json](../tests/fixtures/persian_negation_triage_cases.json), [negation.py](../src/clinex_ai/nlp/negation.py), [signal_extractor.py](../src/clinex_ai/triage/signal_extractor.py), [0001_phase_a_initial_schema.py](../alembic/versions/0001_phase_a_initial_schema.py), [0002_phase_a_updated_at_triggers.py](../alembic/versions/0002_phase_a_updated_at_triggers.py) | Immutable baseline; `holdout_*`, `persian_negation_triage_cases.json`, and `alembic/versions/*` are non-waivable; `negation.py` & `signal_extractor.py` require a time-boxed Waiver per [GOVERNANCE.md](GOVERNANCE.md) |
| **`CONTRACT_LOCK`** (4 files) | [PHASE_2_5_CONTRACT.md](PHASE_2_5_CONTRACT.md), [PHASE_A_CONTRACT.md](PHASE_A_CONTRACT.md), [ARCHITECTURE_BASELINE.md](ARCHITECTURE_BASELINE.md), [ADR_LOG.md](ADR_LOG.md) | Contract-controlled; structural parity enforced continuously via `test_docs_and_locks.py` |

- **Automated Drift Gates (`test_docs_and_locks.py`):** Manifest integrity, `HARD_LOCK`/Alembic/contract registration, bidirectional `/api/v1` route parity, bidirectional 8-table SQL parity, archived upgrade-plan header hygiene, relative link resolution, Pydantic v2 clinical red-line enforcement, and self-contained mutation proofs.
- **Biweekly Pruning & Anti-Theater Metrics:** Scheduled every 14 days per [GOVERNANCE.md](GOVERNANCE.md).

---

## 4. Contract Errata & Non-Tracked Notes

- **Authoritative Parity:** Where immutable historical contracts differ from live runtime defaults, [ARCHITECTURE_BASELINE.md](ARCHITECTURE_BASELINE.md) governs:
  - [PHASE_2_5_CONTRACT.md](PHASE_2_5_CONTRACT.md) header mentions `750ms` Fail-Open, whereas cloud runtime defaults to `ONLINE_LLM_TIMEOUT_MS=10000` (documented in Sec. 1 & 3.4).
  - `LLMClinicalSignals` in [clinical.py](../src/clinex_ai/schemas/clinical.py) defines 8 fields (5 triage signals + `clinical_expansion_terms`, `negated_conditions`, `multi_complaint`).
  - Phase A degraded sparse search uses `_DEGRADED_SPARSE_URGENT_FLOOR = 0.30` (normal `URGENT_ONLINE_QUALITY_FLOOR = 0.50`).
- **Private / Ignored Artifacts:** Local personal notes (`docs/PERSONAL_GUIDE_FA.md`), secrets (`.env`), and offline raw clinical corpora (`data/raw_sources/`) are gitignored and omitted from repository links.
