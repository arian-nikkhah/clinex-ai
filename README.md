# Clinex AI — Neuro-Psych Triage & Doctor Matching Copilot

Clinex AI is a standalone **Backend Microservice / API Plugin** designed to integrate with online medical consultation platforms. It structures patient intake, detects emergency red flags, matches patients to the most relevant specialists across overlapping fields (**Neurology**, **Psychiatry**, and **Psychology** in the MVP), and generates a patient-approved pre-visit summary.

> **Clinical Safety Boundary:** Clinex AI never provides definitive medical diagnoses, prescriptions, or treatment interventions. Its outputs are strictly limited to specialty/doctor routing, emergency red-flag alerts, and structured pre-visit intake summaries.

## Project Structure (Phases 1 & 2 Complete)

```text
clinex-ai/
├── .env.example              # Environment configuration template
├── .gitignore                # Git ignore rules
├── pyproject.toml            # Packaging, dependencies, Ruff, Mypy & Pytest config
├── requirements.txt          # Runtime pip dependencies (incl. qdrant-client & fastembed)
├── requirements-dev.txt      # Development, testing & static analysis dependencies
├── data/
│   ├── specialties.json      # Dynamic specialty seed definitions (loaded via ETL)
│   ├── raw/                  # Raw extracted public doctor profiles (ignored by Git)
│   └── processed/            # Cleaned ETL outputs, local SQLite DB & local Qdrant DB (ignored by Git)
├── src/clinex_ai/
│   ├── main.py               # FastAPI application entrypoint + graceful lifespan cleanup
│   ├── core/
│   │   ├── config.py         # Pydantic v2 environment settings & hybrid weight validation
│   │   └── logging.py        # Structured logging configuration
│   ├── api/v1/
│   │   ├── router.py         # Central API v1 router
│   │   ├── deps.py           # Shared DI providers (settings, DB repo, hybrid search service)
│   │   ├── health.py         # GET /api/v1/health
│   │   ├── specialties.py    # GET /api/v1/specialties (dynamic from DB)
│   │   └── doctors.py        # GET /api/v1/doctors, GET /{id}, POST /api/v1/doctors/search
│   ├── schemas/
│   │   ├── common.py         # BaseSchema, Persian ZWNJ orthography & clean_text, pagination
│   │   ├── specialty.py      # Dynamic specialty schemas (no hardcoded specialties)
│   │   ├── doctor.py         # Doctor ingestion, public profile & filter schemas
│   │   ├── search.py         # Semantic/hybrid search request, score breakdown & response schemas
│   │   ├── session.py        # Intake session & patient-approved summary schemas
│   │   └── safety.py         # Non-blocking Red-Flag alert & safety contract schemas
│   ├── db/
│   │   ├── base.py           # SQLAlchemy DeclarativeBase & naming conventions
│   │   ├── models.py         # Relational ORM models (specialties, doctors, sessions, messages, summaries)
│   │   ├── session.py        # Database engine, session factory & init_db helpers
│   │   └── schema.sql        # PostgreSQL 15+ DDL script
│   ├── services/
│   │   └── doctor_service.py # Repository protocol & SQLAlchemyDoctorRepository
│   ├── etl/
│   │   ├── pipeline.py       # SnappDoctor normalization, batch validation & bio hashing
│   │   ├── loader.py         # Idempotent specialty/doctor upsert loader
│   │   └── __main__.py       # CLI entrypoint (`python -m clinex_ai.etl`)
│   └── search/
│       ├── embedder.py       # ONNX multilingual FastEmbedder & doctor passage formatter
│       ├── vector_store.py   # QdrantVectorStore (remote HTTP, local disk, or :memory:)
│       ├── ranking.py        # Bayesian rating & configurable Hybrid Ranking Score math
│       ├── indexer.py        # Incremental 1-to-1 SQL-to-Qdrant sync & stale pruning
│       ├── service.py        # HybridDoctorSearchService (Qdrant + live SQL signals)
│       └── __main__.py       # CLI entrypoint (`python -m clinex_ai.search`)
└── tests/
    ├── test_config.py        # Settings, `.env` & hybrid weight validation tests
    ├── test_schemas.py       # Pydantic v2 validation, ZWNJ normalization & safety tests
    ├── test_db_schema.py     # Relational schema, constraint, index & ORM tests
    ├── test_etl.py           # Idempotent ETL & bio_hash invalidation tests
    ├── test_api_v1.py        # Phase 1 FastAPI HTTP endpoint integration tests
    ├── test_phase2_search.py # Phase 2 Qdrant indexing, Bayesian ranking & search API tests
    └── test_health.py        # FastAPI HTTP health endpoint tests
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
2. **Phase 2:** Semantic Search Engine & Hybrid Ranking *(Complete — Qdrant 1-to-1 indexed with 291 doctors via ONNX multilingual FastEmbed with token-aware sliding-window chunking for 0% bio truncation, conservative Bayesian Hybrid Ranking Score, `POST /api/v1/doctors/search` verified at ~19.4 ms warm latency)*
3. **Phase 3:** Multi-Turn Conversational Agent (`LangGraph`), Red-Flag Guardrails & Intake Summarizer *(Next)*
4. **Phase 4:** Containerization (`Docker Compose`), Automated Testing (`Pytest`) & 30-Scenario Benchmark
