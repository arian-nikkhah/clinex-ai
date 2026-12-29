# Clinex AI — Documentation Map

> **Owner:** Governance & Clean-Room Auditor | **Last Verified:** 2026-12-29  
> **Active Branch / Baseline:** `feature/improve-colloquial-patient-matching` (on `feature/production-infra-and-triage-safety`, `3efbfed`+)  
> **Scope:** Authoritative root navigation hub for Clinex AI (baseline clinical search, triage safety, and production infrastructure).  
> **Safety Boundary:** Strictly non-diagnostic and non-prescriptive (`is_diagnosis = False`, `is_prescription = False`).

---

## 1. Document Registry

| Document | Authority & Scope | Lock Level | Status |
| :--- | :--- | :---: | :--- |
| [AGENTS.md](../AGENTS.md) | Root AI operating contract, red lines, 6+2 ownership & CI parity commands | Unlocked | Active |
| [DOCUMENTATION_MAP.md](DOCUMENTATION_MAP.md) | Root documentation map, reading paths, glossary & lock governance | Unlocked | Active |
| [TEAM_RULES_AND_WORKFLOW.md](TEAM_RULES_AND_WORKFLOW.md) | 5-part PM protocol, `HARD_LOCK` waiver policy, naming standard & pruning | Unlocked | Active |
| [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) | Living architecture reference: `/api/v1` routes, 8-table schema, Qdrant/Redis & red lines | Structural Gate | Active |
| [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md) | Accepted & Rejected architectural decisions (Decisions 01–11) | Structural Gate | Active |
| [CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md](contracts/CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md) | Frozen contract: 4-role model split, offline enrichment, triage & hold-out metrics | `CONTRACT_LOCK` | Snapshot |
| [PRODUCTION_INFRASTRUCTURE_CONTRACT.md](contracts/PRODUCTION_INFRASTRUCTURE_CONTRACT.md) | Frozen contract: Docker stack, Alembic migrations, `$0.0` backfill, Redis cache & hardening | `CONTRACT_LOCK` | Snapshot |
| [PROTECTED_FILES_LOCK.json](PROTECTED_FILES_LOCK.json) | LF-normalized SHA-256 baseline lock & waiver manifest (`schema_version = 1.0`) | Drift-Gate Root | Active |
| [LEGACY_ARCHITECTURE_UPGRADE_PLAN.md](archive/LEGACY_ARCHITECTURE_UPGRADE_PLAN.md) | Original Phase 0.5 architectural blueprint | Unlocked | Historical |
| [README.md](../README.md) | Concise project router & local quick start | Unlocked | Active |

---

## 2. Reading Paths by Engineering Task

| If you are working on... | Start Here | Follow-Up References |
| :--- | :--- | :--- |
| Agent rules, naming standard & CI gates | [AGENTS.md](../AGENTS.md) | [TEAM_RULES_AND_WORKFLOW.md](TEAM_RULES_AND_WORKFLOW.md), [ci.yml](../.github/workflows/ci.yml) |
| API integration & clinical safety contracts | [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) | [CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md](contracts/CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md), [schemas/__init__.py](../src/clinex_ai/schemas/__init__.py) |
| Architectural rationale & rejected paths | [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md) | [LEGACY_ARCHITECTURE_UPGRADE_PLAN.md](archive/LEGACY_ARCHITECTURE_UPGRADE_PLAN.md) (historical) |
| Docker stack, PostgreSQL, Qdrant & Redis | [PRODUCTION_INFRASTRUCTURE_CONTRACT.md](contracts/PRODUCTION_INFRASTRUCTURE_CONTRACT.md) | [docker-compose.yml](../docker-compose.yml), [Dockerfile](../Dockerfile), [alembic.ini](../alembic.ini) |
| Evaluation benchmarks & triage baselines | [PROTECTED_FILES_LOCK.json](PROTECTED_FILES_LOCK.json) | [holdout_benchmark_report.json](../eval/holdout_benchmark_report.json), [persian_negation_triage_cases.json](../tests/fixtures/persian_negation_triage_cases.json) |
| Drift-gate verification, waivers & pruning | [TEAM_RULES_AND_WORKFLOW.md](TEAM_RULES_AND_WORKFLOW.md) | [test_docs_and_locks.py](../tests/test_docs_and_locks.py), [pyproject.toml](../pyproject.toml) |

---

## 3. Baseline Lock Governance & Pruning

Baseline integrity is enforced by [PROTECTED_FILES_LOCK.json](PROTECTED_FILES_LOCK.json) (`hash_mode = "sha256_lf_normalized"`) and verified in CI (`.github/workflows/ci.yml`) via [test_docs_and_locks.py](../tests/test_docs_and_locks.py):

| Lock Level | Registered Artifacts | Change Policy |
| :--- | :--- | :--- |
| **`HARD_LOCK`** (7 files) | [holdout_test_set.json](../eval/holdout_test_set.json), [holdout_benchmark_report.json](../eval/holdout_benchmark_report.json), [persian_negation_triage_cases.json](../tests/fixtures/persian_negation_triage_cases.json), [negation.py](../src/clinex_ai/nlp/negation.py), [signal_extractor.py](../src/clinex_ai/triage/signal_extractor.py), [0001_phase_a_initial_schema.py](../alembic/versions/0001_phase_a_initial_schema.py), [0002_phase_a_updated_at_triggers.py](../alembic/versions/0002_phase_a_updated_at_triggers.py) | Immutable baseline; `holdout_*`, `persian_negation_triage_cases.json`, and `alembic/versions/*` are non-waivable; `negation.py` & `signal_extractor.py` require a time-boxed Waiver per [TEAM_RULES_AND_WORKFLOW.md](TEAM_RULES_AND_WORKFLOW.md) |
| **`CONTRACT_LOCK`** (2 files) | [CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md](contracts/CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md), [PRODUCTION_INFRASTRUCTURE_CONTRACT.md](contracts/PRODUCTION_INFRASTRUCTURE_CONTRACT.md) | Frozen historical contracts under `docs/contracts/` only; byte-locked via SHA-256 |
| **Structural Drift Gate** (living docs) | [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md), [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md) | Intentionally NOT byte-locked; protected by structural drift gates in `test_docs_and_locks.py` (route/table/red-line parity & rejected-decision checks) |

- **Automated Drift Gates (`test_docs_and_locks.py`):** Manifest integrity, waiver bounds (`<= 14` days, waivable paths only), `HARD_LOCK`/Alembic/contract registration, anti-golden-cage living-doc check, bidirectional `/api/v1` route & 8-table SQL parity, doc naming standard, AST `.parents[n]` guard, `.gitignore` local-artifact guard, English-only active docs guard, `Decision 10`/`11` & symbol drift gates, relative link resolution, line budgets, Pydantic v2 red lines, and isolated mutation proofs.

---

## 4. Plain-English Glossary

| Term | Plain-English Meaning |
| :--- | :--- |
| **Triage Level 0-3** | Urgency scale from `0` (routine) and `1` (monitoring) to `2` (urgent) and `3` (emergency, showing non-blocking `115`/`123` alerts). |
| **RAG** | Retrieval-Augmented Generation: grounding responses in retrieved specialist profiles and curated clinical cards rather than guessing. |
| **CI** | Continuous Integration: automated checks (`ruff`, `mypy`, `pytest`) run on every push and pull request before merging. |
| **PII** | Personally Identifiable Information: names, phone numbers, national IDs, or other details that can identify a patient. |
| **Fail-Open** | Safe degradation when an optional helper (like Redis or cloud embeddings) is down, keeping search running instead of crashing. |
| **Fail-Safe** | Precautionary safety response when a risk keyword is active and the LLM judge fails, displaying a non-blocking `115` alert. |
| **RRF** | Reciprocal Rank Fusion: combining multiple search rankings by rank position so both exact and semantic hits contribute fairly. |
| **MMR** | Maximal Marginal Relevance: balancing relevance with diversity so search results do not show near-duplicate profiles only. |
| **ETL** | Extract, Transform, Load: offline scripts that clean, enrich, migrate, and index doctor data into SQL and Qdrant. |
| **Waiver** | A time-boxed (`<= 14` days) manifest exception permitting controlled updates to a waivable `HARD_LOCK` file with clear exit criteria. |

---

## 5. Contract Errata & Non-Tracked Notes

- **Authoritative Parity:** Where immutable historical contracts differ from live runtime defaults, [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) governs:
  - [CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md](contracts/CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md) header mentions `750ms` Fail-Open, whereas cloud runtime defaults to `ONLINE_LLM_TIMEOUT_MS=10000` (documented in Sec. 1 & 3.4).
  - `LLMClinicalSignals` in [clinical.py](../src/clinex_ai/schemas/clinical.py) defines 8 fields (5 triage signals + `clinical_expansion_terms`, `negated_conditions`, `multi_complaint`).
  - Degraded sparse search uses `_DEGRADED_SPARSE_URGENT_FLOOR = 0.30` (normal `URGENT_ONLINE_QUALITY_FLOOR = 0.50`).
- **Private / Ignored Artifacts:** Local personal notes (`docs/PERSONAL_GUIDE_FA.md`), local interactive HTML executive reports (`docs/executive_reports/`), secrets (`.env`), and offline raw clinical corpora (`data/raw_sources/`) are gitignored and omitted from repository links.
