# Clinex AI — Neuro-Psych Triage & Doctor Matching Copilot

Clinex AI is a standalone **Backend Microservice / API Plugin** for medical consultation platforms. It structures patient intake, detects emergency red flags, matches patients to specialists across overlapping neuro-psych fields, and generates patient-approved pre-visit summaries.

> **Clinical Safety Boundary:** Clinex AI never provides definitive medical diagnoses, prescriptions, or treatment interventions (`is_diagnosis = False`, `is_prescription = False`).

## Documentation & Agent Governance

- **Agent Operating Contract:** [AGENTS.md](AGENTS.md) *(red lines, 6+2 ownership boundaries, closing gates)*
- **Documentation Map:** [docs/DOCUMENTATION_MAP.md](docs/DOCUMENTATION_MAP.md) *(reading paths, glossary, lock governance)*
- **System Architecture:** [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md)
- **Architecture Decisions:** [docs/ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md)
- **Team Rules & Waivers:** [docs/TEAM_RULES_AND_WORKFLOW.md](docs/TEAM_RULES_AND_WORKFLOW.md)

## Local Quick Start

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

# 2. Install editable package and dev tools
pip install -e ".[dev]"

# 3. Start infrastructure (PostgreSQL 16, Qdrant Server, Redis 7) & apply migrations
docker compose up -d
alembic upgrade head

# 4. Run zero-cost local migration (when local SQLite/Qdrant artifacts exist)
python -m clinex_ai.etl.migrate_to_phase_a

# 5. Run the FastAPI service
uvicorn clinex_ai.main:app --reload
```

## Verification (CI Parity)

```bash
ruff check src tests eval
mypy src tests eval
pytest tests/test_docs_and_locks.py -q
pytest -q
```
