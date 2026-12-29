# Clinex AI — System Architecture

> **Owner:** Governance & Clean-Room Auditor | **Last Verified:** 2026-12-29  
> **Active Branch / Baseline:** `feature/improve-colloquial-patient-matching` (on `feature/production-infra-and-triage-safety`, `3efbfed`+) | **Lock:** Protected by structural drift gates in `tests/test_docs_and_locks.py` ([PROTECTED_FILES_LOCK.json](PROTECTED_FILES_LOCK.json))  
> **Scope:** Code-verified runtime reference for colloquial Persian matching, clinical search, triage safety, and production infrastructure. Frozen snapshots live in [CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md](contracts/CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md) and [PRODUCTION_INFRASTRUCTURE_CONTRACT.md](contracts/PRODUCTION_INFRASTRUCTURE_CONTRACT.md); rationale lives in [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md). Local interactive HTML executive reports under `docs/executive_reports/` are gitignored and never committed.

---

## 1. Runtime Stack & Service Topology

| Component | Runtime / Implementation | Configuration & Key Guarantees |
| :--- | :--- | :--- |
| **API Service** | FastAPI 100% async ([main.py](../src/clinex_ai/main.py)), non-root `clinex` container | Binds `127.0.0.1:8000`; `CLINEX_DATA_DIR=/app/data`; `_lifespan` warms Qdrant alias & closes clients cleanly |
| **Relational DB** | PostgreSQL 16 (`asyncpg`) / SQLite (`aiosqlite` dev/test) | `127.0.0.1:5432`; 8 ORM tables ([models.py](../src/clinex_ai/db/models.py)); Alembic head `0002_phase_a_triggers` |
| **Vector Store** | Qdrant Server `v1.20.4` (`AsyncQdrantVectorStore`) | `127.0.0.1:6333`/`6334`; native aliases + `30.0s` async TTL refresh; `0` client version warnings |
| **Cache Layer** | Redis 7 (`redis.asyncio`, [redis_cache.py](../src/clinex_ai/cache/redis_cache.py)) | `127.0.0.1:6379`; exact SHA-256 hash cache; `0.25s` timeout, `30.0s` circuit breaker, strict Fail-Open |
| **Model Providers** | Replaceable Protocols ([providers/base.py](../src/clinex_ai/providers/base.py)) | 4-role cross-family adapters (`gpt-6.1-terra`, `gpt-6-luna`, `gemini-3.5-flash-lite`, `gemini-embedding-2`) |

---

## 2. Live `/api/v1` API Surface

Mounted under prefix `/api/v1` via [router.py](../src/clinex_ai/api/v1/router.py):

| Method | Path | Response Schema | Key Request Parameters & Behavior |
| :---: | :--- | :--- | :--- |
| `GET` | `/api/v1/health` | `HealthResponse` | Liveness probe ([health.py](../src/clinex_ai/api/v1/health.py)) |
| `GET` | `/api/v1/health/ready` | `ReadinessResponse` | Live DB, Qdrant & Redis check (`503 not_ready` if DB/Qdrant fails; `200 degraded` if Redis fails) |
| `GET` | `/api/v1/specialties` | `list[SpecialtyPublic]` | Active hierarchical specialty registry ([specialties.py](../src/clinex_ai/api/v1/specialties.py)) |
| `GET` | `/api/v1/doctors` | `PaginatedResponse[DoctorPublic]` | `DoctorFilterParams`: supports `available_only` and `online_only` ([doctors.py](../src/clinex_ai/api/v1/doctors.py)) |
| `POST` | `/api/v1/doctors/search` | `DoctorSemanticSearchResponse` | `DoctorSemanticSearchRequest`: `available_only` only (no `online_only`); colloquial normalization, CPU bridge + ATC clues, 4-leg hybrid search, `0.70/0.30` blending, MMR, triage & async telemetry |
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
| `clinical_nodes` | PK `id`, UQ `node_key` | Indexed `node_type`; `source_provenance`, `license_tag`, `review_status` (default `'pending_clinical_review'`) |
| `clinical_edges` | PK `id`, UQ `(source_node_id, target_node_id, relation_type)` | FKs `source_node_id` (`CASCADE`), `target_node_id` (`NO ACTION`); `source_provenance`, `license_tag`, `review_status` (default `'pending_clinical_review'`); CK `edge_weight_range` (`0..1`) |
| `telemetry_events` | PK `id` | PII-free flywheel: `query_hash` (SHA-256), `query_length`, `specialty_filter`, `emergency_level`, gate/fail-open/degraded/cache flags, `top_score`, `specialty_margin`, latencies, model/enrichment/alias versions; 4 CKs |

- **Alembic Revisions:** `0001_phase_a_initial` (all 8 tables, checks, indexes) -> `0002_phase_a_triggers` (PostgreSQL `clinex_set_updated_at()` + 4 `BEFORE UPDATE` triggers; SQLite no-op).

---

## 4. Qdrant Retrieval & Redis Cache Architecture

### Qdrant Aliases & 4-Leg Hybrid Retrieval ([vector_store.py](../src/clinex_ai/search/vector_store.py))

| Alias | Physical Collection | Points | Vector / Retrieval Spec |
| :--- | :--- | :---: | :--- |
| `clinex_doctors_active` | `clinex_doctors_v2` | `291` | 4-leg hybrid: dense `COSINE` (`bio_dense`, `bridge_dense`, `3072-dim`) + sparse `Modifier.IDF` (`lexical_bm25`, `phonetic_ngram`); `Prefetch(limit=max(limit,40))` + `Fusion.RRF`; calibrated dual-dense `_blend_dual_dense_cosines` (`0.70 * max + 0.30 * min`) + `0.20 * rrf_norm`; payload index `specialty_slug` (`KEYWORD`) |
| `clinex_bridges_active` | `clinex_bridges_v1` | `18` | Single-vector cosine atomic curated clinical bridge cards (`pending_clinical_review`; `188` lay expressions synced with `data/clinical_bridges.json`) |

- **Colloquial Normalization, Local Bridge & ATC Clues (CPU, `<15ms` total):** `normalize_colloquial_persian` ([phonetic.py](../src/clinex_ai/nlp/phonetic.py)) + `GeneralSpellShield` ([spell_shield.py](../src/clinex_ai/nlp/spell_shield.py), `<8ms`, `0%` drug auto-mutation via `is_protected_medication_token`, Latin acronym masking, possessive & vowel-insertion typo handling) feed thread-safe `LocalClinicalBridgeMatcher` ([bridges.py](../src/clinex_ai/knowledge/bridges.py), `<5ms`, `min_score=0.26`, IDF/bigram/phrase/3-gram matching excluding pure digits, generic duration/quantifiers, and ultra-generic standalone words, returning dynamic `specialty_prior_scores` & `specialty_margin`) and WHO ATC `infer_medication_specialty_clues` ([medication_engine.py](../src/clinex_ai/nlp/medication_engine.py), `47` verified Iranian neuro-psych seeds with neurology-prioritized `N06DA`/`N06DX` dementia clues & `16` LASA exclusions).
- **Calibrated Blending, Gated Affinity, MMR & Confidence Gate (`Decision 10`, resolving `Decision 08`):** `service.py` keeps base retrieval clean, runs a separate concise Persian-only sparse bridge expansion (`<= 4` terms) in degraded fallback when `base_top < 0.72` or `< 8` hits (`limit=60`), merges via `blend_retrieval_scores` (`0.70 * base + 0.30 * expanded`, `0.60` expanded-only, `0.50` sparse bridge expanded-only in [ranking.py](../src/clinex_ai/search/ranking.py)), gates local bridge specialty affinity strictly at `>= 0.28` (`0.0` below `_BRIDGE_CONFIDENCE_FLOOR = 0.28`, ramping smoothly to `1.0` at `0.60`, keeping WHO ATC clues full strength) with mode-differentiated weights (`0.15` dense hybrid / `0.22` degraded sparse, respecting explicit `specialty_slug`), and reranks via `apply_mmr_rerank` (`lambda_mult=0.80`, token/focus Jaccard diversity, strictly partitioning Level 2/3 qualified online specialists per `Decision 05`). `evaluate_confidence_gate` ([confidence_gate.py](../src/clinex_ai/search/confidence_gate.py)) distinguishes clinical/contrastive negation (`_has_clinical_negation`) from everyday non-clinical prose and resolves high-confidence (`>= 0.65`) ties when `local_bridge_top_specialty` / `medication_top_specialty` agrees with `top1_specialty`, while never suppressing clinical negation, red flags, hyperbole, ambiguous medications, or unresolved low scores. ALL outbound cloud calls & Redis cache keys (primary embeddings, `emb_key`, online LLM, `llm_key`, and outbound expansion) are scrubbed via `scrub_patient_pii` in both `search()` and `asearch()`, and `_build_profile_evidence_rationale` prioritizes overlapping profile fields strictly non-diagnostically.
- **Alias TTL, Outage Resilience & Specialty Debt:** `30.0s` async TTL refresh in `asearch`. Embedding outages fail-open to local sparse RRF (`0%` HTTP 500, `degraded_mode = True`, `_DEGRADED_SPARSE_URGENT_FLOOR = 0.30`). Registry (`specialties`), Qdrant `specialty_slug` filter, and `LocalClinicalBridgeMatcher` are dynamic (`20+` specialties ready), while frozen triage (`Decision 09`) retains documented 3-specialty debt inside `HARD_LOCK`ed [signal_extractor.py](../src/clinex_ai/triage/signal_extractor.py) and [clinical.py](../src/clinex_ai/schemas/clinical.py).

### Redis Exact Versioned Hash Cache ([redis_cache.py](../src/clinex_ai/cache/redis_cache.py))

- **Key:** `clinex:{namespace}:v1:{sha256}` over sorted JSON `{"ns", "q", "model", "alias", "enr"}` (`emb` `86400s`, `llm` `3600s`, `ENRICHMENT_VERSION = "phase2_5_v1"`, `0.25s` timeout, `30.0s` circuit breaker, strict Fail-Open). Never caches live SQL fields (`is_online`, `is_available`, `rating`, `review_count`) or ranked lists; no semantic cache.

---

## 5. Clinical Red-Line Invariants (`clinex_ai.schemas`) & Sovereignty

| Red-Line Field | Schema Model(s) | Module | Type / Enforcement |
| :--- | :--- | :--- | :--- |
| `is_diagnosis` | `SafetyDisclaimer` | [safety.py](../src/clinex_ai/schemas/safety.py) | `Literal[False] = False` (non-diagnostic boundary) |
| `is_prescription` | `SafetyDisclaimer` | [safety.py](../src/clinex_ai/schemas/safety.py) | `Literal[False] = False` (non-prescriptive boundary) |
| `requires_confirmation` | `MedicationMention`, `ConfirmedMedicationItem` | [clinical.py](../src/clinex_ai/schemas/clinical.py), [session.py](../src/clinex_ai/schemas/session.py) | `Literal[True] = True` (`100%` mandatory patient confirmation) |
| `confirmed_by_patient` | `MedicationMention`, `ConfirmedMedicationItem` | [clinical.py](../src/clinex_ai/schemas/clinical.py), [session.py](../src/clinex_ai/schemas/session.py) | `bool = False` on mention; `Literal[True] = True` on persisted intake |
| `patient_approved` | `IntakeSummaryDraft`, `IntakeSummaryRecord` | [session.py](../src/clinex_ai/schemas/session.py) | `bool = False`; `IntakeSummaryRecord` validates `approved_at` consistency |
| `blocks_user_flow` | `RedFlagAlert`, `EmergencyAlertBox` | [safety.py](../src/clinex_ai/schemas/safety.py), [clinical.py](../src/clinex_ai/schemas/clinical.py) | `Literal[False] = False` (non-blocking `115`/`123` banners) |
| `auto_modified_count` | `MedicationCheckResult` | [clinical.py](../src/clinex_ai/schemas/clinical.py) | `Literal[0] = 0` (`0%` silent medication auto-mutation) |
| `review_status` / `rule_status` | Enrichments, KG nodes/edges, Bridges, Triage | [clinical.py](../src/clinex_ai/schemas/clinical.py) | `ReviewStatus` default `"pending_clinical_review"` |

- **Pre-Pilot PII Scrubbing & Commercial Release Gate (`Decision 11` — Implemented / Pre-Pilot Ready):** Every KG/bridge/enrichment record tags `source_provenance` and `license_tag` (`research_sandbox_internal`, `research_sandbox_mixed_provenance`). **`scrub_patient_pii`** ([pii_scrubber.py](../src/clinex_ai/nlp/pii_scrubber.py), `<2ms` CPU, never storing raw PII) masks Iranian phones, mod-11/labeled national IDs, 16-digit cards, emails, handles/URLs, and conservative self-ID names while preserving clinical terms, doses, and ages — wired in `service.py` across ALL outbound cloud calls & Redis cache keys (primary `embed_query`/`aembed_query`, `emb_key`, online `LLMProvider`, `llm_key`, and outbound `expansion_text`, while keeping local CPU passes intact; also reusable on future `triage_messages`/`intake_summaries` persistence). The **`license_tag` commercial release filter gate** ([release_gate.py](../src/clinex_ai/knowledge/release_gate.py): `evaluate_commercial_release_readiness`, `filter_commercial_assets`, `build_clinician_review_pack`) separates `COMMERCIAL_ALLOWED_LICENSES` from `SANDBOX_ONLY_LICENSES` and enforces `clinician_approved` sign-off when `commercial_release_mode=True`.
- **Clinical Review & Spot-Audit Protocol:** `pending_clinical_review` artifacts require formal clinician sign-off (`clinician_approved`, via `build_clinician_review_pack`) plus a `30-50` profile clinician spot-audit before public commercial deployment.
- **Anti-API-Wrapper Sovereignty (Danesh-Bonyan):** Core IP resides in proprietary in-process CPU pipelines (`phonetic.py` colloquial normalizer + `spell_shield.py` `<8ms`, `pii_scrubber.py` `<2ms`, `LocalClinicalBridgeMatcher` `<5ms`, `release_gate.py`, `negation.py`, 5,975-entry `medication_engine.py` + WHO ATC specialty clues, `rules_engine.py`, `confidence_gate.py`, 4-leg RRF + `0.70/0.30` blending + gated affinity + `apply_mmr_rerank` + Level 2/3 priority flip, Lite-KG), replaceable `Protocol` adapters enabling zero-rewrite self-hosted open-weights GPU migration, and the PII-free `telemetry_events` Reranker flywheel.
- **Emergency Triage Status & Current Priority:** Emergency triage is finalized and frozen at **Minimal V1 Baseline (Frozen / Post-V1 Upgrade)** (`triage_engine_mode = "minimal_baseline_v1"`, `FutureSemanticTriageHook` seam, `waivers = []`, `Decision 09`). **Priority #1** for the next milestone is **Core Symptom-to-Doctor Matching Accuracy & Speed** (non-blocking for merge to `main`).

---

## 6. Verified Baseline Metrics & Quality Gates

| Dimension | Verified Baseline Value | Source / Evidence |
| :--- | :--- | :--- |
| **Dataset & Knowledge Graph** | `291` doctors, `3` specialties, `75` SQL nodes, `110` SQL edges, `18` bridge cards (`188` colloquial expressions), `5,975` CPU medication lexicon entries (`47` core seeds, `16` LASA pairs) | [specialties.json](../data/specialties.json), [clinical_bridges.json](../data/clinical_bridges.json), [PRODUCTION_INFRASTRUCTURE_CONTRACT.md](contracts/PRODUCTION_INFRASTRUCTURE_CONTRACT.md) |
| **Eval & Safety Fixtures** | `55` core cases (`28` val / `27` locked hold-out), `42` fresh colloquial cases (`0` exact/`0` 4-gram overlap vs val & hold-out), `54` NEON-approved Persian negation cases (`0` overlap) | [holdout_test_set.json](../eval/holdout_test_set.json), [colloquial_matching_eval_set.json](../eval/colloquial_matching_eval_set.json), [persian_negation_triage_cases.json](../tests/fixtures/persian_negation_triage_cases.json) |
| **Offline Validation Benchmark (`$0.0`, sparse-only, Sprint 3)** | `validation_set` (n=27, excl `real_39075`): Top-1 `44.44% -> 51.85%`, Top-2 `62.96% -> 66.67%`, MRR `0.6056 -> 0.6543`, Escalation `70.37% -> 55.56%`; `colloquial_matching_eval_set` (n=42): Top-1 `45.24% -> 47.62%`, MRR `0.6008 -> 0.6079`, Escalation `61.90% -> 38.10%` (`-38.4%` rel), MMR FocusDiv `+25.0%`, Drug Top-2 `83.33% -> 100.00%` (strict `>= 0.28` bridge gate protects dense winners) | [validation_matching_benchmark.py](../eval/validation_matching_benchmark.py), [colloquial_matching_eval_set.json](../eval/colloquial_matching_eval_set.json) |
| **Live Validation Benchmark (`validation_set` n=27, Sprint 1.0)** | Real `gemini-embedding-2` + `gpt-6-luna`: Hybrid Dense Top-1 `81.48% -> 88.89%`, FocusDiv `0.2628 -> 0.3685`; Hybrid + LLM Top-1 `77.78% -> 92.59%`, Top-2 `96.30% -> 100.00%`, AvgMs `9701.7 -> 6513.4` (`-32.9%`) | [validation_matching_benchmark.py](../eval/validation_matching_benchmark.py) |
| **Hold-Out Benchmark (`10000ms`)** | Top-1 `77.78%` (`85.19%` @ `750ms`), Top-2 `85.19%`, 4-level triage `92.59%`, hyperbole false-urgent `0.0%`, online flip `PASS`, drug auto-mutation `0.0%`, confirmation `100.0%`, dual-family agreement `83.64%` | [holdout_benchmark_report.json](../eval/holdout_benchmark_report.json), [CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md](contracts/CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md) |
| **Infrastructure Operational Smoke** | `$0.0` backfill; Redis cache hit `446.7 ms` vs cold `3438.7 ms` (`7.7x`); live `is_online` toggle reflected; `0%` HTTP 500 on embedding outage; `pii_leak = False` | [PRODUCTION_INFRASTRUCTURE_CONTRACT.md](contracts/PRODUCTION_INFRASTRUCTURE_CONTRACT.md) |
| **Test & Static Gates** | Offline suite + colloquial/ranking/PII/release-gate/drift-gate suites (`ruff check src tests eval` & `mypy src tests eval` `0` errors; AST `.parents[n]`, doc naming, `.gitignore`, English-only active docs, `Decision 10`/`11` & symbol drift gates) | [test_docs_and_locks.py](../tests/test_docs_and_locks.py), [test_colloquial_persian_matching.py](../tests/test_colloquial_persian_matching.py), [test_pii_and_release_gate.py](../tests/test_pii_and_release_gate.py), [test_phase2_search.py](../tests/test_phase2_search.py) |
