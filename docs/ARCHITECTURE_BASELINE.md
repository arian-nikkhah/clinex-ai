# Clinex AI — Architecture Baseline

> **Baseline Commit:** `26c6095` (`docs/root-baseline-lock`) | **Lock:** `CONTRACT_LOCK` ([LOCK_MANIFEST.json](LOCK_MANIFEST.json))  
> **Scope:** Code-verified runtime architecture for Phases 1, 2, 2.5 & Phase A. Detailed phase contracts live in [PHASE_2_5_CONTRACT.md](PHASE_2_5_CONTRACT.md) and [PHASE_A_CONTRACT.md](PHASE_A_CONTRACT.md); rationale lives in [ADR_LOG.md](ADR_LOG.md).

---

## 1. Runtime Stack & Service Topology

| Component | Runtime / Implementation | Configuration & Key Guarantees |
| :--- | :--- | :--- |
| **API Service** | FastAPI 100% async ([main.py](../src/clinex_ai/main.py)), non-root `clinex` container | Binds `127.0.0.1:8000`; `CLINEX_DATA_DIR=/app/data`; `_lifespan` warms Qdrant alias & closes clients cleanly |
| **Relational DB** | PostgreSQL 16 (`asyncpg`) / SQLite (`aiosqlite` dev/test) | `127.0.0.1:5432`; 8 ORM tables ([models.py](../src/clinex_ai/db/models.py)); Alembic head `0002_phase_a_triggers` |
| **Vector Store** | Qdrant Server `v1.20.4` (`AsyncQdrantVectorStore`) | `127.0.0.1:6333`/`6334`; native aliases + `30.0s` async TTL refresh; `0` client version warnings |
| **Cache Layer** | Redis 7 (`redis.asyncio`, [redis_cache.py](../src/clinex_ai/cache/redis_cache.py)) | `127.0.0.1:6379`; exact SHA-256 hash cache; `0.25s` timeout, `30.0s` circuit breaker, strict Fail-Open |
| **Model Providers** | Replaceable Protocols ([providers/base.py](../src/clinex_ai/providers/base.py)) | 4-role cross-family GapGPT adapters (`gpt-6.1-terra`, `gpt-6-luna`, `gemini-3.5-flash-lite`, `gemini-embedding-2`) |

---

## 2. Live `/api/v1` API Surface

Mounted under prefix `/api/v1` via [router.py](../src/clinex_ai/api/v1/router.py):

| Method | Path | Response Schema | Key Request Parameters & Behavior |
| :---: | :--- | :--- | :--- |
| `GET` | `/api/v1/health` | `HealthResponse` | Liveness probe ([health.py](../src/clinex_ai/api/v1/health.py)) |
| `GET` | `/api/v1/health/ready` | `ReadinessResponse` | Live DB, Qdrant & Redis check (`503 not_ready` if DB/Qdrant fails; `200 degraded` if Redis fails) |
| `GET` | `/api/v1/specialties` | `list[SpecialtyPublic]` | Active hierarchical specialty registry ([specialties.py](../src/clinex_ai/api/v1/specialties.py)) |
| `GET` | `/api/v1/doctors` | `PaginatedResponse[DoctorPublic]` | `DoctorFilterParams`: supports `available_only` and `online_only` ([doctors.py](../src/clinex_ai/api/v1/doctors.py)) |
| `POST` | `/api/v1/doctors/search` | `DoctorSemanticSearchResponse` | `DoctorSemanticSearchRequest`: `available_only` only (no `online_only`); 4-leg hybrid search, triage, drug check & async telemetry |
| `GET` | `/api/v1/doctors/{doctor_id}` | `DoctorPublic` | Path param `doctor_id >= 1`; returns `404` when not found |

---

## 3. Relational Schema, Migrations & Triggers

Defined in [models.py](../src/clinex_ai/db/models.py) and managed by Alembic ([alembic.ini](../alembic.ini)):

| Table | Primary / Unique Keys | Core Columns, Foreign Keys & Constraints |
| :--- | :--- | :--- |
| `specialties` | PK `id`, UQ `slug` | `category` (default `'neuro_psych'`); dynamic specialty registry |
| `doctors` | PK `id`, UQ `(source_platform, external_id)` | FK `specialty_id -> specialties.id` (`NO ACTION`); `is_online`, `clinical_card_json`, `enrichment_version`, `bio_hash`, `embedded_at`; CKs `rating_range`, `review_count_non_negative`; indexes `ix_doctors_rating`, `ix_doctors_filter_composite`, `ix_doctors_is_online` |
| `triage_sessions` | UUID PK `id` | FK `recommended_specialty_id -> specialties.id` (`SET NULL`); `clinical_signals_json`, `medications_state_json`; CKs `valid_status`, `valid_emergency_level` (`0..3`), `valid_red_flag_severity` (`none\|soft_screening\|urgent\|emergency`), `red_flag_consistency` |
| `triage_messages` | PK `id`, UQ `(session_id, turn_index)` | FK `session_id -> triage_sessions.id` (`CASCADE`); CKs `turn_index_non_negative`, `valid_role` |
| `intake_summaries` | PK `id`, UQ FK `session_id` (`CASCADE`) | `confirmed_medications_json`, `red_flag_noted`, `edited_by_patient`, `patient_approved`, `approved_at`; CK `approval_consistency` |
| `clinical_nodes` | PK `id`, UQ `node_key` | Indexed `node_type`; `review_status` (default `'pending_clinical_review'`) |
| `clinical_edges` | PK `id`, UQ `(source_node_id, target_node_id, relation_type)` | FKs `source_node_id` (`CASCADE`), `target_node_id` (`NO ACTION`); CK `edge_weight_range` (`0..1`) |
| `telemetry_events` | PK `id` | PII-free flywheel: `query_hash` (SHA-256), `query_length`, `specialty_filter`, `emergency_level`, gate/fail-open/degraded/cache flags, `top_score`, `specialty_margin`, latencies, model/enrichment/alias versions; 4 CKs |

- **Alembic Revisions:**
  1. [0001_phase_a_initial_schema.py](../alembic/versions/0001_phase_a_initial_schema.py) (`revision = 0001_phase_a_initial`, `down_revision = None`) — creates all 8 tables, checks, and indexes.
  2. [0002_phase_a_updated_at_triggers.py](../alembic/versions/0002_phase_a_updated_at_triggers.py) (`revision = 0002_phase_a_triggers`, `down_revision = 0001_phase_a_initial`) — PostgreSQL-only (SQLite no-op) function `clinex_set_updated_at()` and 4 `BEFORE UPDATE` triggers: `trg_specialties_updated_at`, `trg_doctors_updated_at`, `trg_triage_sessions_updated_at`, `trg_intake_summaries_updated_at`.

---

## 4. Qdrant Retrieval & Redis Cache Architecture

### Qdrant Aliases & 4-Leg Hybrid Retrieval ([vector_store.py](../src/clinex_ai/search/vector_store.py))

| Alias | Physical Collection | Points | Vector / Retrieval Spec |
| :--- | :--- | :---: | :--- |
| `clinex_doctors_active` | `clinex_doctors_v2` | `291` | 4-leg hybrid: dense `COSINE` (`bio_dense`, `bridge_dense`, `3072-dim`) + sparse `Modifier.IDF` (`lexical_bm25`, `phonetic_ngram`); `Prefetch(limit=max(limit,40))` + `Fusion.RRF`; blended score `0.80 * max(cos_bio, cos_br) + 0.20 * rrf_norm`; payload index `specialty_slug` (`KEYWORD`) |
| `clinex_bridges_active` | `clinex_bridges_v1` | `18` | Single-vector cosine atomic curated clinical bridge cards (`pending_clinical_review`) |

- **Alias TTL & Outage Resilience:** `AsyncQdrantVectorStore` caches `resolve_alias_target` and `is_hybrid_collection` with a `30.0s` TTL refreshed in `asearch`. Primary embedding failure degrades to local sparse RRF (`lexical_bm25` + `phonetic_ngram`) with `0%` HTTP 500, `degraded_mode = True`, `degraded_reason = "embedding_fallback_sparse"`, and urgent online floor `_DEGRADED_SPARSE_URGENT_FLOOR = 0.30` (normal `URGENT_ONLINE_QUALITY_FLOOR = 0.50`). Legacy default `qdrant_collection_name` remains `clinex_doctors`.

### Redis Exact Versioned Hash Cache ([redis_cache.py](../src/clinex_ai/cache/redis_cache.py))

| Property | Specification |
| :--- | :--- |
| **Key Format** | `clinex:{namespace}:v1:{sha256}` hashing compact sorted JSON `{"ns", "q", "model", "alias", "enr"}` |
| **Namespaces & TTLs** | `"emb"` (`86400s`, primary & expansion embeddings), `"llm"` (`3600s`, `LLMClinicalSignals`); `ENRICHMENT_VERSION = "phase2_5_v1"` |
| **Resilience & Exclusions** | `0.25s` socket timeout, `30.0s` circuit breaker, strict Fail-Open. **Never** caches live SQL fields (`is_online`, `is_available`, `rating`, `review_count`) or final ranked doctor lists; no speculative semantic caching. |

---

## 5. Clinical Red-Line Invariants (`clinex_ai.schemas`)

All safety boundaries are enforced at Pydantic v2 schema level and audited by [test_docs_and_locks.py](../tests/test_docs_and_locks.py):

| Red-Line Field | Schema Model(s) | Module | Type / Enforcement |
| :--- | :--- | :--- | :--- |
| `is_diagnosis` | `SafetyDisclaimer` | [safety.py](../src/clinex_ai/schemas/safety.py) | `Literal[False] = False` (non-diagnostic boundary) |
| `is_prescription` | `SafetyDisclaimer` | [safety.py](../src/clinex_ai/schemas/safety.py) | `Literal[False] = False` (non-prescriptive boundary) |
| `requires_confirmation` | `MedicationMention`, `ConfirmedMedicationItem` | [clinical.py](../src/clinex_ai/schemas/clinical.py), [session.py](../src/clinex_ai/schemas/session.py) | `Literal[True] = True` (`100%` mandatory patient confirmation) |
| `confirmed_by_patient` | `MedicationMention`, `ConfirmedMedicationItem` | [clinical.py](../src/clinex_ai/schemas/clinical.py), [session.py](../src/clinex_ai/schemas/session.py) | `bool = False` on detected mention; `Literal[True] = True` required on persisted intake |
| `patient_approved` | `IntakeSummaryDraft`, `IntakeSummaryRecord` | [session.py](../src/clinex_ai/schemas/session.py) | `bool = False`; `IntakeSummaryRecord` enforces `approved_at` consistency validator |
| `blocks_user_flow` | `RedFlagAlert`, `EmergencyAlertBox` | [safety.py](../src/clinex_ai/schemas/safety.py), [clinical.py](../src/clinex_ai/schemas/clinical.py) | `Literal[False] = False` (non-blocking `115`/`123` banners) |
| `auto_modified_count` | `MedicationCheckResult` | [clinical.py](../src/clinex_ai/schemas/clinical.py) | `Literal[0] = 0` (`0%` silent medication auto-mutation) |
| `review_status` / `rule_status` | Enrichments, KG nodes/edges, Bridges, Triage | [clinical.py](../src/clinex_ai/schemas/clinical.py) | `ReviewStatus` default `"pending_clinical_review"` |

---

## 6. Verified Baseline Metrics & Quality Gates

| Dimension | Verified Baseline Value | Source / Evidence |
| :--- | :--- | :--- |
| **Dataset & Knowledge Graph** | `291` doctors, `3` specialties, `75` SQL nodes, `110` SQL edges, `18` bridge cards, `5,975` CPU medication lexicon entries | [specialties.json](../data/specialties.json), [clinical_bridges.json](../data/clinical_bridges.json), [PHASE_A_CONTRACT.md](PHASE_A_CONTRACT.md) |
| **Eval & Safety Fixtures** | `55` eval cases (`28` val / `27` locked hold-out: `18` real + `9` synthetic); `54` NEON-approved Persian negation triage cases (`0` overlap) | [holdout_test_set.json](../eval/holdout_test_set.json), [persian_negation_triage_cases.json](../tests/fixtures/persian_negation_triage_cases.json) |
| **Hold-Out Benchmark (`10000ms` run)** | Top-1 `77.78%` (`85.19%` at `750ms` baseline), Top-2 `85.19%`, 4-level triage `92.59%`, hyperbole false-urgent `0.0%`, online flip `PASS`, drug auto-mutation `0.0%`, drug confirmation `100.0%`, non-diagnostic violations `0`, dual-family agreement `83.64%` | [holdout_benchmark_report.json](../eval/holdout_benchmark_report.json), [PHASE_2_5_CONTRACT.md](PHASE_2_5_CONTRACT.md) |
| **Phase A Operational Smoke** | `$0.0` backfill; Redis cache hit `446.7 ms` vs cold `3438.7 ms` (`7.7x`); live `is_online` toggle reflected during hit; `0%` HTTP 500 on embedding outage; `pii_leak = False` | [PHASE_A_CONTRACT.md](PHASE_A_CONTRACT.md) |
| **Test & Static Gates** | `125` baseline tests (`79%` coverage) at `26c6095` + `14` drift-gate & mutation-proof checks (`139` total); `ruff` & `mypy` `0` errors | [PHASE_A_CONTRACT.md](PHASE_A_CONTRACT.md), [test_docs_and_locks.py](../tests/test_docs_and_locks.py) |
