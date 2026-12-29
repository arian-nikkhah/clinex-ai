# Clinex AI — Phase A Commercial Infrastructure & P0 Fixes Contract

> **Branch:** `feat/p0-phase-a` (branched from `main` at `0ce79b6`)
> **Status:** Complete and locally verified — pending user review before merge/push
> **Clinical Red Lines:** Non-diagnostic (`is_diagnosis=False`), non-prescriptive (`is_prescription=False`), `0%` medication auto-mutation, `100%` patient confirmation (`requires_confirmation=True`, `confirmed_by_patient=True`), and `patient_approved=True` required for finalized intake summaries.

---

## 1. Infrastructure Stack (Docker Compose — 3 Services + API Image)

- **`docker-compose.yml`** & **`Dockerfile`** provide a reproducible, persistent production-style backend stack free of Windows `portalocker` file locks:
  - **`clinex-postgres`** (`postgres:16-alpine`, port `127.0.0.1:5432`) — primary relational store with persistent volume and healthcheck.
  - **`clinex-qdrant`** (`qdrant/qdrant:v1.20.4`, ports `127.0.0.1:6333`/`6334`) — vector database matched to `qdrant-client 1.20.1` (`0` version warnings, native MMR/RRF/Alias support).
  - **`clinex-redis`** (`redis:7-alpine`, port `127.0.0.1:6379`) — exact versioned hash cache with `0.25s` timeout & `30s` circuit breaker.
  - **`api` profile** (`profiles: ["app"]`) — hardened non-root (`USER clinex`), `ENV CLINEX_DATA_DIR=/app/data`, includes `data/processed/medication_lexicon_cache.json` (5,975 entries), `HEALTHCHECK` against `/api/v1/health/ready`, binds `127.0.0.1:8000`.
- **Migrations:** `0001_phase_a_initial` + `0002_phase_a_triggers` (adds PostgreSQL `clinex_set_updated_at()` function and 4 `BEFORE UPDATE` triggers matching `db/schema.sql`; no-op on SQLite).
- **Readiness Probe:** `GET /api/v1/health/ready` checks live DB, Qdrant, and Redis (`503 not_ready` if DB or Qdrant down; `200 degraded` if only Fail-Open Redis is down).

---

## 2. Database Schema & `P0-02` Root Fix (Alembic `0001_phase_a_initial`)

- Versioned schema management via **Alembic** (`alembic.ini`, `alembic/env.py`, `alembic/versions/0001_phase_a_initial_schema.py`).
- Upgrades `triage_sessions` to enforce full 4-level emergency consistency (`emergency_level` `0..3` paired with `red_flag_severity` in `{'none', 'soft_screening', 'urgent', 'emergency'}` and `red_flag_triggered`), plus Phase 3 memory columns (`clinical_signals_json`, `medications_state_json`).
- Adds `confirmed_medications_json` to `intake_summaries` validated by `ConfirmedMedicationItem` (`requires_confirmation: Literal[True] = True`, `confirmed_by_patient: Literal[True] = True`).
- Adds `ix_doctors_is_online` index for live online-priority flips without re-indexing Qdrant.
- Adds PII-free **`telemetry_events`** table (Data Flywheel foundation): stores `query_hash` (64-char SHA-256), `query_length`, gate triggers, `fail_open_triggered`, `degraded_mode`, `degraded_reason`, cache hit flags, stage latencies, model/enrichment/alias versions — **zero raw query text or PII**.

---

## 3. Zero-Cost Migration (`$0.0`, 0 Paid API Calls)

- Script: `src/clinex_ai/etl/migrate_to_phase_a.py`
- Physical pre-migration backup verified outside Git at `D:\clinex-backups\0ce79b6\BACKUP_MANIFEST.json` (`clinex_ai.db`, `.env`, full `qdrant_db/` tree).
- Migrated verbatim with **0 API calls / `$0.0` cost**:
  - **PostgreSQL 16:** `specialties=3`, `doctors=291`, `clinical_nodes=75`, `clinical_edges=110` (sequences reset).
  - **Qdrant Server (`http://localhost:6333`):** `clinex_doctors_v2=291` behind native alias `clinex_doctors_active`; `clinex_bridges_v1=18` behind native alias `clinex_bridges_active`.

---

## 4. 100% Async Stack & Exact Versioned Redis Hash Cache

- Async database (`asyncpg` / `aiosqlite`), async Qdrant (`AsyncQdrantVectorStore`), async Redis (`redis.asyncio`), and async OpenAI/GapGPT clients (`AsyncOpenAI`) wired end-to-end with FastAPI `_lifespan` warmup and graceful shutdown.
- Module: `src/clinex_ai/cache/redis_cache.py`
  - **Exact hash key:** SHA-256 of `(namespace, normalized_query, model_name, alias_target, enrichment_version)`.
  - **`alias_target` resolution:** `_lifespan` calls `AsyncQdrantVectorStore.resolve_alias_target(...)` to resolve `clinex_doctors_active -> clinex_doctors_v2` so Blue-Green alias swaps automatically bust stale cache entries.
  - **Strict exclusions:** **No** speculative semantic caching; live operational SQL fields (`is_online`, `is_available`, `rating`, `review_count`) and final ranked lists are **never** cached.
  - **Strict Fail-Open:** Any Redis error/outage degrades silently with zero impact on search availability.
- Event-loop safety: `aget_hybrid_search_service` attaches its `asyncio.Lock` per running event loop on `request.app.state`.

---

## 5. `P0-03` Root Fix — Embedding Resilience & Fail-Open (`0%` HTTP 500)

- `src/clinex_ai/providers/base.py` defines `EmbeddingProviderError`; `GapGPTEmbeddingProvider` applies explicit timeout + bounded transient retry (timeout/connection/5xx only).
- `HybridDoctorSearchService.search` / `asearch`:
  - **Primary outage:** Automatically degrades to local Qdrant sparse RRF (`lexical_bm25` + `phonetic_ngram`) returning `HTTP 200`, `fail_open_triggered=True`, `degraded_mode=True`, `degraded_reason="embedding_fallback_sparse"`.
  - **Expansion outage:** Preserves base retrieval hits intact with `degraded_mode=True`, `degraded_reason="expansion_embedding_skipped"`.

---

## 6. `P0-01` Root Fix — Clause-Boundary Persian Negation & External Judge Loop

- Reusable analyzer: `src/clinex_ai/nlp/negation.py` integrated with `src/clinex_ai/triage/signal_extractor.py` and `src/clinex_ai/triage/rules_engine.py`:
  - Splits clauses along punctuation, newlines, and Persian contrastive conjunctions (`ولی`, `اما`, `ولی خب`, `فقط`, `البته`, `به‌جز`, `تا دیشب که`, etc.) so negation never leaks across clauses.
  - Handles colloquial Persian (`نیس`, `ندارمم`, `اصن`, `نمیاد`), correlative negation (`نه ... نه ...`), pre-nominal negation (`بدون ...`), negative-polarity symptom idioms (`جون بلند شدن از تختو ندارم`, `هیچ معنایی نداره`, `تشنجش بند نمیاد`), and anti-resurrection filtering against hallucinated LLM flags.
  - Strict **Fail-Safe**: double negation, hedging/uncertainty, temporal reversals, and ambiguous short Phase 3 follow-ups (`نمیدونم شاید` with `context_risk_code`) keep risk active.
- **External Judge Verification (`Gemini Neon · High` via Google Doc):**
  - Dataset: `tests/fixtures/persian_negation_triage_cases.json` (**54 cases**, `0` overlap with `eval/*.json`; `neurology=24`, `psychiatry=18`, `psychology=12`; levels `0:21 / 1:6 / 2:16 / 3:11`).
  - Shared Google Doc: `Clinex AI — P0-01 Persian Negation Triage Test Cases` (`1QA0DUXogo9gOZrYDK4JkzoUH0oqVzr10AZMBfjVmVR4`, private to owner).
  - **Round 1:** `17 PASS`, `24 REVISE`, `4 REJECT` → `NEEDS REVISION` (caught critical safety upgrade `NEG-B2-06` Level 2 → Level 3 + 115, removed regex-bait/translated terms, added 9 gap scenarios).
  - **Round 2:** **`ALL PASS / GO`** (100% clinical safety & Fail-Safe approval; applied final 2 non-blocking polish edits on `NEG-B5-08` and `NEG-B6-11`).

---

## 7. Live Docker Smoke Test & Quality Gate Results

| Check | Result |
| :--- | :--- |
| `GET /api/v1/health` (Docker stack) | `200 ok` |
| Qdrant alias resolution at warmup | `clinex_doctors_active -> clinex_doctors_v2` |
| `POST /api/v1/doctors/search` — Cold miss | `200 OK`, `3438.7 ms`, `total=120`, `embedding_hit=False`, `degraded=False` |
| `POST /api/v1/doctors/search` — Redis exact hash hit | `200 OK`, **`446.7 ms` (`7.7x` speedup)**, `total=120`, `embedding_hit=True`, `degraded=False` |
| Live SQL `is_online` toggle during cache hit | Reflected immediately (`False -> True`), then restored (`False`) |
| Live Embedding outage against Qdrant Server | `200 OK`, `total=120`, `fail_open=True`, `degraded=True`, `degraded_reason="embedding_fallback_sparse"` (`0%` HTTP 500) |
| PostgreSQL `telemetry_events` privacy check | `total_rows=5`, `latest_hash_len=64`, **`pii_leak=False`** |
| `docker compose --profile app build api` | Exit `0` (`Image clinex-ai-api Built`) |
| `GET /api/v1/health/ready` (inside `clinex-api`) | `200 ready` (`database: ok`, `qdrant: ok`, `redis: ok`) |
| Container user (`whoami`) & ports | `clinex` (non-root); all 4 services bound to `127.0.0.1` |
| In-container medication lexicon (`CLINEX_DATA_DIR=/app/data`) | `5,975` entries loaded (`0%` loss) |
| Qdrant Server `v1.20.4` counts & warnings | `clinex_doctors_v2=291`, `clinex_bridges_v1=18`, `MMR_PROBE_OK=3`, `0` version warnings |
| PostgreSQL 16 + Alembic `0002_phase_a_triggers (head)` | `doctors=291`, `specialties=3`, `nodes=75`, `edges=110`, `4` `updated_at` triggers active |
| In-container Fail-Open (`degraded_mode`) search | `200 OK`, `total=120`, `returned=5`, `top_specialty=neurology`, `fail_open=True`, `degraded=True` (`0%` HTTP 500) |
| `ruff check src tests eval` | `All checks passed!` (`0` errors) |
| `mypy src tests eval` | `Success: no issues found in 71 source files` (`0` errors) |
| `pytest --cov=src/clinex_ai` | **`125 passed`**, **`79%` total coverage** (`0` Qdrant warnings) |

---

## 8. Architectural Hardening Updates (Pre-Merge Sprint — Option 3)

- **`P0-A04` (Container Data Paths):** Added `clinex_data_dir`, `resolve_project_root()`, and `resolve_data_dir()` in `core/config.py`; replaced all 8 fragile `parents[3]` references; un-ignored and copied `data/processed/medication_lexicon_cache.json` (`5,975` entries) in `.dockerignore`/`Dockerfile`.
- **`P1-A06` (Live Blue-Green Alias Refresh):** Added `30s` TTL cache on `AsyncQdrantVectorStore.resolve_alias_target` and `is_hybrid_collection`, refreshed at `asearch(...)`.
- **`P1-A07` (Cascade Timeout, 429 Retry, Redis Circuit Breaker & Sparse Floor):** Added `RateLimitError` (`HTTP 429`) to transient retries, `0.25s` timeout + `30s` circuit breaker in `RedisHashCache`, shared-gateway outage check skipping redundant `online_llm` calls during primary embedding failure, and `urgent_quality_floor=0.30` in `degraded_mode`.
- **`P1-A09` (Multi-Drug Dose Scoping):** Scoped dose/duration extraction locally per medication mention clause (`auto_modified_count=0`, `requires_confirmation=True` preserved) plus `OSError` guard on lexicon cache writes.
- **`P2-A12` / `P2-A13` / `P3-A16`:** Wired `aget_hybrid_search_service`, per-loop async DB lock, non-blocking `BackgroundTasks` telemetry, `GapGPTRerankerProvider.arerank`, 4-level `RedFlagAlert.severity` (`none | soft_screening | urgent | emergency`), Alembic `0002_phase_a_triggers`, `mssql` URL detection in `alembic/env.py`, and clinical whitelist on `negated_conditions`.

---

## 9. ADR: `P0-A01..A03` V2 — Hybrid Safety Guardrails (Next Independent Task)

- **Decision:** Decouple Phase A infrastructure hardening from unconstrained Persian triage redesign. `nlp/negation.py` and `triage/signal_extractor.py` regex rules are **reverted/frozen at the NEON-approved `54/54` baseline** (`b76816a`) on `feat/p0-phase-a` (with only the non-regex `P3-A16` clinical noun whitelist added to `negated_conditions`). Further pure-regex patching (Option 2) is rejected.
- **Empirical Evidence (Why Pure Regex Was Stopped):** Two independent blind adversarial test sets (generated without reading source code or tests) proved a hard lexical ceiling on unconstrained colloquial Persian, metaphors, and multi-turn replies:
  - **Strike 1 (Blind Set `B01..B15`):** `7/15` passed, **`3` missed Level 3 emergencies** (`B01`, `B10`, `B13`). One structural pass lifted Set B to `14/15` (`0` missed L3).
  - **Strike 2 (Blind Set `C01..C15`):** `5/15` passed, **`5` missed Level 3 emergencies** (`C01`, `C02`, `C09`, `C13`, `C15`).
  - Further regex expansion risks hidden overfitting while silently missing real emergencies.
- **Approved Architecture for Next Independent Task (Option 1 — 3-Layer Hybrid Safety Guardrails):**
  1. **Layer 1 (`negation.py` + `signal_extractor.py`):** Fast explicit safety floor (`<1ms`) + word-order-independent **high-recall risk-root trigger** (no brittle phrase-order regexes).
  2. **Layer 2 (`LLMClinicalSignals`):** Online semantic judge invoked **only** for the ~10–15% ambiguous/risky messages flagged by Layer 1 (evaluated end-to-end as Layer 1 + Layer 2 targeting **`0` missed L3** on fresh blind sets; replaceable later with a compact local classifier).
  3. **Layer 3 (`rules_engine.py` + Fail-Safe):** Deterministic 4-level policy; if the LLM API fails while a Layer-1 risk root is active, display a general precautionary `115` emergency banner (`blocks_user_flow=False`).
