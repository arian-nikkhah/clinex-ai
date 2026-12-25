# Clinex AI — Neuro-Psych Triage & Doctor Matching Copilot

Clinex AI is a standalone **Backend Microservice / API Plugin** designed to integrate with online medical consultation platforms. It structures patient intake, detects emergency red flags, matches patients to the most relevant specialists across overlapping fields (**Neurology**, **Psychiatry**, and **Psychology** in the MVP), and generates a patient-approved pre-visit summary.

> **Clinical Safety Boundary:** Clinex AI never provides definitive medical diagnoses, prescriptions, or treatment interventions. Its outputs are strictly limited to specialty/doctor routing, emergency red-flag alerts, and structured pre-visit intake summaries.

## Project Structure (Phases 1, 2 & 2.5 Complete)

```text
clinex-ai/
├── .env.example              # Environment configuration template (incl. GapGPT 4-role split)
├── .gitignore                # Git ignore rules (.env, data/raw_sources/, docs/PERSONAL_GUIDE_FA.md)
├── pyproject.toml            # Packaging, dependencies, Ruff, Mypy & Pytest config
├── requirements.txt          # Runtime pip dependencies (incl. openai, rapidfuzz, qdrant-client)
├── requirements-dev.txt      # Development, testing & static analysis dependencies
├── docs/
│   └── PHASE_2_5_CONTRACT.md # Official English Phase 2.5 specification & Hold-out benchmark metrics
├── eval/
│   ├── build_and_run_benchmark.py   # 70/30 PerMedCQA + synthetic Silver-Standard benchmark runner
│   ├── validation_set.json          # Validation split (28 cases)
│   ├── holdout_test_set.json        # Locked Hold-out Test split (27 cases)
│   └── holdout_benchmark_report.json # Official Phase 2.5 Hold-out evaluation report
├── data/
│   ├── specialties.json      # Dynamic specialty seed definitions (loaded via ETL)
│   ├── clinical_bridges.json # Curated clinical bridge cards (pending_clinical_review)
│   ├── raw/                  # Raw extracted public doctor profiles (ignored by Git)
│   ├── raw_sources/          # 4-layer offline clinical vault, ~4.12 GB (ignored by Git)
│   └── processed/            # Cleaned ETL outputs, SQLite DB, enriched JSON & Qdrant v2 (ignored)
├── src/clinex_ai/
│   ├── main.py               # FastAPI application entrypoint + graceful lifespan cleanup
│   ├── core/                 # Settings (Pydantic v2) & structured logging
│   ├── api/v1/               # Central router, DI providers, health, specialties & doctors endpoints
│   ├── providers/            # Replaceable Adapter Pattern (LLM, Embedding, Reranker + GapGPT)
│   ├── schemas/              # Pydantic v2 schemas (common, specialty, doctor, search, clinical, safety)
│   ├── db/                   # SQLAlchemy ORM models (incl. is_online & graph tables) & migrations
│   ├── knowledge/            # Curated clinical bridge cards & SQL graph seeding
│   ├── nlp/                  # Zero-Assumption medication engine (5,975 native drugs) & spell shield
│   ├── triage/               # Two-part 4-level emergency triage (LLM signal extractor + Python rules)
│   ├── services/             # Repository protocol & SQLAlchemyDoctorRepository
│   ├── etl/                  # SnappDoctor ETL + offline clinical enrichment (`run_phase2_5_sync`)
│   └── search/               # 4-leg hybrid Qdrant v2 (Aliases), Confidence Gate, ranking & fixtures
└── tests/                    # 44 unit & integration tests (incl. test_phase2_5_clinical.py)
```

## Quick Start (Local Development)

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

# 2. Install dependencies in editable mode
pip install -e ".[dev]"

# 3. Configure local environment variables
cp .env.example .env

# 4. Run Phase 1 idempotent ETL once raw JSON dumps are in data/raw/
python -m clinex_ai.etl --raw-dir data/raw --processed-dir data/processed

# 5. Run Phase 2 incremental SQL-to-Qdrant vector indexing
python -m clinex_ai.search

# 6. Run tests and static checks
pytest -v
ruff check src tests
mypy src tests

# 7. Start the FastAPI server
uvicorn clinex_ai.main:app --reload
```

## Implementation Sequence

1. **Phase 1:** Data Engineering & Core API *(Complete — 291 real unique SnappDoctor profiles loaded idempotently across 3 specialties, Persian ZWNJ restored, FastAPI operational endpoints verified)*
2. **Phase 2:** Semantic Search Engine & Hybrid Ranking *(Complete — Qdrant 1-to-1 indexed with 291 doctors, Bayesian Hybrid Ranking Score, `POST /api/v1/doctors/search`)*
3. **Phase 2.5:** Clinical Intelligence, Zero-Assumption Medication Safety & 4-Level Emergency Triage *(Complete — GapGPT 4-role Adapter Pattern, 291/291 LLM-enriched profiles with 0% admin-noise leakage, 3072-dim `gemini-embedding-2` 4-leg Qdrant v2 behind mandatory Aliases, 5,975-entry native medication lexicon with 0% auto-mutation / 100% patient confirmation, Two-Part 4-Level Triage with live SQL `is_online` priority flip, 5-Condition Confidence Gate with `750ms` Fail-Open, 44/44 tests passing, Hold-out Test `85.19%` Top-1 specialty / `92.59%` 4-level emergency accuracy — see [docs/PHASE_2_5_CONTRACT.md](docs/PHASE_2_5_CONTRACT.md))*
4. **Phase 3:** Multi-Turn Conversational Agent (`LangGraph`), Red-Flag Guardrails & Intake Summarizer *(Pending User Sign-off)*
5. **Phase 4:** Containerization (`Docker Compose`), Automated Testing (`Pytest`) & Production Hardening
