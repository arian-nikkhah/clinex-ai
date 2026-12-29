# Clinex AI — Agent Operating Contract

> **Owner:** Governance & Clean-Room Auditor | **Last Verified:** 2026-12-29

## 1. Non-Negotiable Red Lines

- **EMERGENCY TRIAGE SCOPE FREEZE:** Minimal baseline is complete and locked. Do NOT propose, plan, or implement deeper emergency/red-flag triage work until explicit product-manager unfreeze. Focus 100% on core symptom-to-doctor matching accuracy and speed.
- **Clinical Safety (`clinex_ai.schemas`):** `is_diagnosis = False`, `is_prescription = False`, `blocks_user_flow = False` on `115`/`123` banners, `auto_modified_count == 0`, `requires_confirmation = True`, `confirmed_by_patient = True` on saved intake meds, and `patient_approved = True` to finalize intake summaries.
- **Privacy & Secrets:** `0` PII/secrets committed or logged (`telemetry_events` hashes only). Never read, print, or commit `.env`, `data/raw_sources/`, or `docs/PERSONAL_GUIDE_FA.md`; keep `docs/executive_reports/` local-only (gitignored).
- **Cost & Locks:** `$0.0` extra paid API calls on the `291` doctors; keep tests 100% offline. Obey `Decision 07` & `Decision 09` (`legacy ref: ADR-007`, no pure-regex triage expansion; `HARD_LOCK` frozen with zero active waivers) and `docs/PROTECTED_FILES_LOCK.json` (`HARD_LOCK` files immutable without an approved Waiver).
- **Language:** `100%` English in source, tests, docs, CI, and PRs (`0` Persian outside clinical test fixtures/prompts).

### Exact Verification Commands (CI Parity)

```bash
ruff check src tests eval
mypy src tests eval
pytest tests/test_docs_and_locks.py -q
pytest -q
```

## 2. Disjoint 6+2 Agent Ownership Boundaries

| Role | Mode | Exclusive Write Scope |
| :--- | :---: | :--- |
| **1. Infra, Data & API** | Active | `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `.env.example`, `alembic*`, `requirements*.txt`, `main.py`, `core/`, `cache/`, `db/`, `api/`, `services/`, `providers/`, `etl/`, `schemas/{__init__,common,doctor,specialty}.py`, `data/specialties.json`, `tests/test_{api_v1,config,db_schema,etl,health}.py` |
| **2. Knowledge, RAG & Ranking** | Active | `knowledge/`, `search/`, `schemas/search.py`, `data/clinical_bridges.json`, `tests/test_phase2_search.py` |
| **3. Clinical Safety, NLP & Med-Guard** | Active | `nlp/`, `triage/`, `schemas/{safety,clinical}.py`, `tests/test_{phase2_5_clinical,phase_a_p0_fixes,phase_a_hardening,schemas}.py`, `tests/fixtures/` |
| **4. Conversational & Intake** | Active | `src/clinex_ai/agent/`, `schemas/session.py`, `tests/test_agent_*.py` |
| **5. AI Eval & Adversarial QA** | Active | `eval/build_and_run_benchmark.py`, `eval/validation_set.json`, `eval/blind_*.json`, `tests/test_adversarial_*.py` *(never edit `eval/holdout_*`)* |
| **6. Governance & Clean-Room Auditor** | Active | `AGENTS.md`, `README.md`, `pyproject.toml`, `.gitignore`, `.github/`, `docs/`, `tests/test_docs_and_locks.py` |
| **7. Local ML & Data Flywheel** | Staged | `src/clinex_ai/ml/`, `scripts/ml/`, `tests/test_ml_*.py` |
| **8. Compliance / Danesh-Bonyan** | Read-Only | `0` write scope; audit-only across `docs/`, `schemas/`, `eval/`, `data/clinical_bridges.json` |

### Human-Readable Naming Standard

- Branches use `<category>/<plain-english-goal>` and commits use `<type>(<plain-scope>): <clear summary>`; docs use self-explanatory plain-English names.
- Never put cryptic codes (`phase-a`, `phase-2-5`, `p0`, `p1`, `adr_`) in branch names, commit subject lines, or active doc filenames (see [docs/TEAM_RULES_AND_WORKFLOW.md](docs/TEAM_RULES_AND_WORKFLOW.md)).

### Authoritative Documentation & PM Protocol

- **Map:** [docs/DOCUMENTATION_MAP.md](docs/DOCUMENTATION_MAP.md) | **Architecture:** [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md) | **Decisions:** [docs/ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md)
- **Locks:** [docs/PROTECTED_FILES_LOCK.json](docs/PROTECTED_FILES_LOCK.json) | **Team Rules & PM Protocol:** [docs/TEAM_RULES_AND_WORKFLOW.md](docs/TEAM_RULES_AND_WORKFLOW.md)
- **No-Black-Box PM Reporting:** User-facing PM updates must end with the 5-part plain-Persian station report (`Station`, `What Changed`, `Why It Matters`, `Offline Proof`, `Next & Need`) and trigger the `2-Strike Rule` after 2 failed attempts (see [docs/TEAM_RULES_AND_WORKFLOW.md](docs/TEAM_RULES_AND_WORKFLOW.md)).

## 3. Mandatory Task-Closing Gate & Waiver Policy

1. Stay strictly inside your assigned Role write scope; coordinate cross-file edits via Governance or API owners.
2. Run all 4 CI parity commands (`ruff`, `mypy`, `test_docs_and_locks.py`, `pytest`) and confirm `0` errors before handoff.
3. Add a regression test or static lock for every fixed bug class; log abandoned approaches as `Status: Rejected` in [docs/ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md).
4. **`HARD_LOCK` Reopening Policy:** Never modify `HARD_LOCK` files directly. Transitionable files (`negation.py`, `signal_extractor.py`) require a time-boxed Waiver in `PROTECTED_FILES_LOCK.json` (`waiver_id`, `paths`, `decision_ref`, `owner`, `created_on`, `expires_on`, `exit_criteria`); permanent baselines (`eval/holdout_*`, `persian_negation_triage_cases.json`, `alembic/versions/*`) are non-waivable (see [docs/TEAM_RULES_AND_WORKFLOW.md](docs/TEAM_RULES_AND_WORKFLOW.md)).
