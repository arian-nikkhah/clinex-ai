# Clinex AI — Neuro-Psych Triage & Doctor Matching Copilot

Clinex AI is a standalone **Backend Microservice / API Plugin** designed to integrate with online medical consultation platforms. It structures patient intake, detects emergency red flags, matches patients to the most relevant specialists across overlapping fields (**Neurology**, **Psychiatry**, and **Psychology** in the MVP), and generates a patient-approved pre-visit summary.

> **Clinical Safety Boundary:** Clinex AI never provides definitive medical diagnoses, prescriptions, or treatment interventions. Its outputs are strictly limited to specialty/doctor routing, emergency red-flag alerts, and structured pre-visit intake summaries.

## Project Structure (Phase 1 — Step 1)

```text
clinex-ai/
├── .env.example              # Environment configuration template
├── .gitignore                # Git ignore rules
├── pyproject.toml            # Packaging, dependencies, Ruff & Pytest config
├── requirements.txt          # Pip dependency list
├── data/
│   ├── raw/                  # Raw extracted public doctor profiles (ignored by Git)
│   └── processed/            # Cleaned & validated ETL outputs (ignored by Git)
├── src/clinex_ai/
│   ├── main.py               # FastAPI application entrypoint
│   ├── core/
│   │   ├── config.py         # Pydantic v2 environment settings loader
│   │   └── logging.py        # Structured logging configuration
│   ├── api/v1/
│   │   ├── router.py         # Central API v1 router
│   │   └── health.py         # Service health check endpoint
│   ├── schemas/
│   │   ├── common.py         # Shared base models, pagination & health schemas
│   │   ├── specialty.py      # Dynamic specialty schemas (no hardcoded specialties)
│   │   ├── doctor.py         # Doctor ingestion, public profile & filter schemas
│   │   ├── session.py        # Intake session & patient-approved summary schemas
│   │   └── safety.py         # Non-blocking Red-Flag alert & safety contract schemas
│   ├── db/
│   │   └── session.py        # Database engine/session interface (implemented in Step 2)
│   ├── services/
│   │   └── doctor_service.py # Business logic layer interface (implemented in Steps 2–4)
│   └── etl/
│       └── pipeline.py       # Idempotent ETL pipeline contract (implemented in Step 3)
└── tests/
    ├── test_config.py        # Settings & `.env` validation tests
    ├── test_schemas.py       # Pydantic v2 validation & safety contract tests
    └── test_health.py        # FastAPI health endpoint tests
```

## Quick Start (Local Development)

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies in editable mode
pip install -e ".[dev]"

# 3. Configure local environment variables
cp .env.example .env

# 4. Run tests
pytest -v

# 5. Start the FastAPI server
uvicorn clinex_ai.main:app --reload
```

## Push to GitHub

```bash
git init -b main
git add .
git commit -m "chore: initialize Clinex AI modular repository structure (Phase 1, Step 1)"
git remote add origin https://github.com/<your-username>/clinex-ai.git
git push -u origin main
```

## Implementation Sequence

1. **Phase 1:** Data Engineering & Core API *(Current — Step 1 complete)*
2. **Phase 2:** Semantic Search Engine & Hybrid Ranking (`Qdrant` + Multilingual Embeddings)
3. **Phase 3:** Multi-Turn Conversational Agent (`LangGraph`), Red-Flag Guardrails & Intake Summarizer
4. **Phase 4:** Containerization (`Docker Compose`), Automated Testing (`Pytest`) & 30-Scenario Benchmark
