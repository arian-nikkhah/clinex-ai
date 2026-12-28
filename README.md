# Clinex AI — Neuro-Psych Triage & Doctor Matching Copilot

Clinex AI is a standalone **Backend Microservice / API Plugin** designed to integrate with online medical consultation platforms. It structures patient intake, detects emergency red flags, matches patients to the most relevant specialists across overlapping fields (**Neurology**, **Psychiatry**, and **Psychology** in the MVP), and generates a patient-approved pre-visit summary.

> **Clinical Safety Boundary:** Clinex AI never provides definitive medical diagnoses, prescriptions, or treatment interventions. Its outputs are strictly limited to specialty/doctor routing, emergency red-flag alerts, and structured pre-visit intake summaries.

For full engineering documentation, architecture baseline, ADRs, and baseline lock governance, see [docs/INDEX.md](docs/INDEX.md).

## Project Structure (Phases 1, 2, 2.5 & Phase A Infrastructure Complete)

```text
clinex-ai/
├── .env.example              # Environment template (GapGPT 4-role split, Redis, timeouts)
├── .dockerignore             # Clean Docker build exclusions
├── Dockerfile                # Container image for FastAPI microservice
├── docker-compose.yml        # PostgreSQL 16, Qdrant Server (6333), Redis 7 + optional API profile
├── alembic.ini               # Alembic migration configuration
├── alembic/                  # Versioned PostgreSQL migrations (`0001_phase_a_initial`)
├── .gitignore                # Git ignore rules (.env, data/raw_sources/, docs/PERSONAL_GUIDE_FA.md)
├── pyproject.toml            # Packaging, async deps, Ruff, Mypy & Pytest config
├── requirements.txt          # Runtime pip dependencies (incl. asyncpg, aiosqlite, redis, alembic)
├── requirements-dev.txt      # Development, testing & static analysis dependencies
├── docs/
│   ├── INDEX.md                  # Root engineering documentation hub & governance index
│   ├── ARCHITECTURE_BASELINE.md  # Implemented /api/v1 surface, schema, Qdrant/Redis & clinical red lines
│   ├── ADR_LOG.md                # Accepted architectural decision records (ADR-001..ADR-007)
│   ├── LOCK_MANIFEST.json        # LF-normalized SHA-256 HARD_LOCK & CONTRACT_LOCK baseline manifest
│   ├── PHASE_2_5_CONTRACT.md     # Official English Phase 2.5 specification & Hold-out metrics
│   └── PHASE_A_CONTRACT.md       # Official English Phase A Docker, cache, P0-01/02/03 & smoke-test contract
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
│   ├── main.py               # FastAPI 100% async entrypoint + startup warmup & graceful shutdown
│   ├── core/                 # Settings (Pydantic v2, async/sync DB URLs, Redis/retry settings)
│   ├── cache/                # Exact versioned Redis hash cache (Fail-Open, no live SQL flag caching)
│   ├── api/v1/               # Central router, async DI providers, health, specialties & doctors routes
│   ├── providers/            # Replaceable Adapter Pattern (async LLM, resilient Embedding, Reranker)
│   ├── schemas/              # Pydantic v2 schemas (incl. ConfirmedMedicationItem, degraded metadata)
│   ├── db/                   # Async/sync SQLAlchemy ORM models (4-level checks, PII-free telemetry)
│   ├── knowledge/            # Curated clinical bridge cards & SQL graph seeding
│   ├── nlp/                  # Clause-boundary Persian negation (P0-01), drug engine & spell shield
│   ├── triage/               # Two-part 4-level emergency triage (anti-resurrection + Python rules)
│   ├── services/             # Async/sync repository protocols & SQLAlchemy repositories
│   ├── etl/                  # SnappDoctor ETL, enrichment & zero-cost Phase A migration script
│   └── search/               # Async 4-leg hybrid Qdrant v2 (Aliases), Fail-Open sparse fallback & ranking
└── tests/                    # 125 tests (incl. 54 NEON-approved P0-01 cases, hardening & 79% coverage)
```

## Quick Start (Local Development)

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

# 2. Install dependencies in editable mode
pip install -e ".[dev]"

# 3. Start commercial infrastructure (PostgreSQL 16, Qdrant Server, Redis 7)
docker compose up -d
alembic upgrade head

# 4. Run zero-cost migration from local SQLite/QdrantLocal (if present)
python -m clinex_ai.etl.migrate_to_phase_a

# 5. Run tests and static checks
pytest -v
ruff check src tests eval
mypy src tests

# 6. Start the FastAPI server
uvicorn clinex_ai.main:app --reload
```

## Implementation Sequence

1. **Phase 1:** Data Engineering & Core API *(Complete — 291 real unique SnappDoctor profiles loaded idempotently across 3 specialties, Persian ZWNJ restored, FastAPI operational endpoints verified)*
2. **Phase 2:** Semantic Search Engine & Hybrid Ranking *(Complete — Qdrant 1-to-1 indexed with 291 doctors, Bayesian Hybrid Ranking Score, `POST /api/v1/doctors/search`)*
3. **Phase 2.5:** Clinical Intelligence, Zero-Assumption Medication Safety & 4-Level Emergency Triage *(Complete — GapGPT 4-role Adapter Pattern, 291/291 enriched profiles, 3072-dim `gemini-embedding-2` 4-leg Qdrant v2 behind Aliases, 5,975-entry native medication lexicon, Two-Part 4-Level Triage — see [docs/PHASE_2_5_CONTRACT.md](docs/PHASE_2_5_CONTRACT.md))*
4. **Phase A (P0-01 / P0-02 / P0-03 & Pre-Merge Hardening):** Commercial Docker Stack & Clinical Resilience *(Hardened on `feat/p0-phase-a` — PostgreSQL 16 + Qdrant Server `v1.20.4` + Redis 7, non-root `clinex` API container with `CLINEX_DATA_DIR`, `127.0.0.1` port binding, `/api/v1/health/ready`, Alembic `0001_phase_a_initial` + `0002_phase_a_triggers`, zero-cost `$0.0` backfill, 100% async FastAPI with exact versioned hash cache + 30s circuit breaker, TTL alias refresh, PII-free background telemetry, Embedding outage sparse Fail-Open (`0%` HTTP 500), multi-drug local dose scoping, and `P0-A01..A03` V2 Hybrid Safety Guardrails ADR — see [docs/PHASE_A_CONTRACT.md](docs/PHASE_A_CONTRACT.md))*
5. **Next Independent Task & Phase B / C / 3:** Hybrid Safety Guardrails (`P0-A01..A03` V2: Layer-1 risk-root trigger + Layer-2 `LLMClinicalSignals` + Layer-3 Fail-Safe), Retrieval Tuning (`clinex_bridges_active`, Reranker, MMR, 20+ dynamic specialties), Expanded Benchmark & Multi-Turn Conversational Agent (`LangGraph`) *(Pending User Sign-off)*
