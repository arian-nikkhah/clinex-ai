# Clinex AI — Architecture Decisions

> **Owner:** Governance & Clean-Room Auditor | **Last Verified:** 2026-12-29  
> **Baseline Branch / Commit:** `feature/production-infra-and-triage-safety` (`3efbfed`+) | **Lock:** Protected by structural drift gates in `tests/test_docs_and_locks.py` ([PROTECTED_FILES_LOCK.json](PROTECTED_FILES_LOCK.json))  
> **Navigation:** [DOCUMENTATION_MAP.md](DOCUMENTATION_MAP.md) | [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) | [CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md](contracts/CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md) | [PRODUCTION_INFRASTRUCTURE_CONTRACT.md](contracts/PRODUCTION_INFRASTRUCTURE_CONTRACT.md) | [TEAM_RULES_AND_WORKFLOW.md](TEAM_RULES_AND_WORKFLOW.md)

---

## Summary Index

| Decision | Title | Status | Primary Reference |
| :--- | :--- | :---: | :--- |
| `Decision 01` | Research Sandbox & Provenance Tagging (`legacy ref: ADR-001`) | Accepted | [CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md](contracts/CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md) |
| `Decision 02` | Graph-Ready Lightweight Knowledge Graph & Scalability Contracts (`legacy ref: ADR-002`) | Accepted | [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) |
| `Decision 02 (Rejected)` | Dedicated Neo4j Cluster in MVP (`legacy ref: ADR-002R`) | **Rejected** | [LEGACY_ARCHITECTURE_UPGRADE_PLAN.md](archive/LEGACY_ARCHITECTURE_UPGRADE_PLAN.md) |
| `Decision 03` | Four-Role Cross-Family Model Split & Adapter Pattern (`legacy ref: ADR-003`) | Accepted | [CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md](contracts/CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md) |
| `Decision 04` | Mandatory Qdrant Aliases & Four-Leg Hybrid Retrieval (`legacy ref: ADR-004`) | Accepted | [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) |
| `Decision 04 (Rejected)` | Raw Textbook Chunking & Excluded Models (`legacy ref: ADR-004R`) | **Rejected** | [LEGACY_ARCHITECTURE_UPGRADE_PLAN.md](archive/LEGACY_ARCHITECTURE_UPGRADE_PLAN.md) |
| `Decision 05` | Monotonic Urgent Online Priority Flip Formula (`legacy ref: ADR-005`) | Accepted | [CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md](contracts/CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md) |
| `Decision 06` | Exact Versioned SHA-256 Redis Hash Cache (`legacy ref: ADR-006`) | Accepted | [PRODUCTION_INFRASTRUCTURE_CONTRACT.md](contracts/PRODUCTION_INFRASTRUCTURE_CONTRACT.md) |
| `Decision 06 (Rejected)` | Speculative Semantic Caching for Clinical Search (`legacy ref: ADR-006R`) | **Rejected** | [PRODUCTION_INFRASTRUCTURE_CONTRACT.md](contracts/PRODUCTION_INFRASTRUCTURE_CONTRACT.md) |
| `Decision 07` | Three-Layer Hybrid Clinical Triage Guardrails & Regex Baseline Freeze (`legacy ref: ADR-007`) | Accepted (Deferred — Post-V1) | [PRODUCTION_INFRASTRUCTURE_CONTRACT.md](contracts/PRODUCTION_INFRASTRUCTURE_CONTRACT.md) |
| `Decision 07 (Rejected)` | Pure-Regex Clinical Triage Expansion (`legacy ref: ADR-007R`) | **Rejected** | [PRODUCTION_INFRASTRUCTURE_CONTRACT.md](contracts/PRODUCTION_INFRASTRUCTURE_CONTRACT.md) |
| `Decision 08 (Rejected)` | Unweighted Max Retrieval Score Blending (`legacy ref: ADR-008R`) | **Rejected** | [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) |
| Decision 09 | Minimal Emergency Triage Baseline & Scope Freeze Until Post-V1 Core Matching | Accepted | [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) |

---

## Decision 01: Research Sandbox & Provenance Tagging (legacy ref: ADR-001)

- **Context:** Bridging colloquial Persian complaints to specialist profiles requires authoritative clinical ontologies, textbooks, Persian medical corpora, and Iranian drug registries while keeping future commercial licensing auditable and avoiding vector topic dilution.
- **Decision:** Retain authoritative references in a gitignored offline vault (`data/raw_sources/`) strictly for offline synthesis. Enforce `source_provenance`, `license_tag`, and `review_status = "pending_clinical_review"` on every extracted bridge card, node, edge, and enrichment record. Prohibit raw textbook chunking into Qdrant.
- **Consequences:** Deterministic future license filtering; `0` raw textbook paragraphs in Qdrant; `18` curated bridge cards (`75` nodes, `110` edges) and `5,975` medication lexicon entries cleanly tracked.
- **References:** [LEGACY_ARCHITECTURE_UPGRADE_PLAN.md](archive/LEGACY_ARCHITECTURE_UPGRADE_PLAN.md), [CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md](contracts/CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md).

---

## Decision 02: Graph-Ready Lightweight Knowledge Graph & Scalability Contracts (legacy ref: ADR-002)

- **Context:** Deploying a dedicated Neo4j / full GraphRAG cluster for `291` doctors introduces ~`2.3x` latency and operational overhead, yet hardcoding 3 specialties or flat tables would force rewrites at `20+` specialties and `10,000+` physicians.
- **Decision:** Persist graph-ready `clinical_nodes` and `clinical_edges` in SQL ([models.py](../src/clinex_ai/db/models.py)) using canonical external IDs (`umls_cui`, `icd11_code`, `mesh_id`, `hpo_id`, `atc_code`) and enforce 5 Day-1 scalability contracts: (1) Graph-Ready Lite-KG, (2) Protocol/Adapter decoupling, (3) Qdrant Collection Aliases, (4) DB-backed Dynamic Hierarchical Specialty Registry, and (5) PII-free `telemetry_events` flywheel logging.
- **Consequences:** Zero Neo4j overhead today; single-script future Neo4j export; zero hardcoded specialty routing; verified `pii_leak = False` on `telemetry_events`.
- **References:** [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md), [0001_phase_a_initial_schema.py](../alembic/versions/0001_phase_a_initial_schema.py).

---

## Decision 03: Four-Role Cross-Family Model Split & Adapter Pattern (legacy ref: ADR-003)

- **Context:** Coupling routers to a single vendor SDK or evaluating an LLM with the same model family causes vendor lock-in and circular self-grading bias.
- **Decision:** Define strict Python `Protocol` interfaces (`LLMProvider`, `EmbeddingProvider`, `RerankerProvider`) in [providers/base.py](../src/clinex_ai/providers/base.py) and split workloads across 4 distinct model roles: offline enrichment (`gpt-6.1-terra`), online signal extraction (`gpt-6-luna`), independent Silver-Standard judging (`gemini-3.5-flash-lite`, distinct Google family), and dense retrieval embeddings (`gemini-embedding-2`, `3072-dim`).
- **Consequences:** Zero-rewrite migration path to self-hosted GPU models (`Ollama`/`vLLM`/local embeddings); `83.64%` dual-family Silver-Standard agreement on `55` benchmark cases; `291/291` profiles enriched with `0` fallback failures.
- **References:** [CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md](contracts/CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md), [providers/base.py](../src/clinex_ai/providers/base.py).

---

## Decision 04: Mandatory Qdrant Aliases & Four-Leg Hybrid Retrieval (legacy ref: ADR-004)

- **Context:** Single-vector dense retrieval (`MiniLM`) suffered a `73%–90%` score drop on Persian typos and failed 2-hop clinical queries (`0.2033`), while direct collection references cause downtime during embedding or dimension upgrades.
- **Decision:** Route all search queries through Qdrant aliases (`clinex_doctors_active -> clinex_doctors_v2`, `clinex_bridges_active -> clinex_bridges_v1`) with `30.0s` async TTL refresh in [vector_store.py](../src/clinex_ai/search/vector_store.py). Index 4 parallel retrieval legs (`bio_dense`, `bridge_dense`, `lexical_bm25`, `phonetic_ngram`) fused via `Prefetch` + `Fusion.RRF` and blended `0.80 * max(cos_bio, cos_br) + 0.20 * rrf_norm`, with automatic sparse-only Fail-Open (`lexical_bm25` + `phonetic_ngram`) on embedding outages.
- **Consequences:** Zero-downtime Blue-Green swaps; typo score drop reduced to `0.0%`; multi-hop ADHD-dopamine Top-1 match rose `>3.1x` (`0.2033 -> 0.6306`); `0%` HTTP 500 during live embedding outages.
- **References:** [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md), [vector_store.py](../src/clinex_ai/search/vector_store.py).

---

## Decision 05: Monotonic Urgent Online Priority Flip Formula (legacy ref: ADR-005)

- **Context:** Urgent (Level 2) and Acute (Level 3) patients need an immediately available online specialist, whereas Routine (Level 0) patients need pure clinical relevance—without ever letting an irrelevant online doctor outrank a relevant offline specialist or re-indexing Qdrant when online status changes.
- **Decision:** Query live SQL `doctors.is_online` (`ix_doctors_is_online`) at request time. Preserve pure clinical relevance at Level 0, and apply `0.65 * semantic + (0.35 if is_online and semantic >= floor else 0.0)` at Levels 2 and 3, with `floor = 0.50` normally (`0.30` in `degraded_mode` sparse fallback). Pair Level 3 with a non-blocking `115`/`123` alert (`blocks_user_flow = False`).
- **Consequences:** Online `0.70` doctor (`0.805`) outranks offline `0.90` doctor (`0.585`), while sub-floor online doctor (`0.45 -> 0.2925`) cannot overtake above-floor specialists; live `is_online` flips take effect immediately even on Redis cache hits.
- **References:** [CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md](contracts/CLINICAL_SEARCH_AND_SAFETY_CONTRACT.md), [PRODUCTION_INFRASTRUCTURE_CONTRACT.md](contracts/PRODUCTION_INFRASTRUCTURE_CONTRACT.md).

---

## Decision 06: Exact Versioned SHA-256 Redis Hash Cache (legacy ref: ADR-006)

- **Context:** Uncached cloud embeddings and LLM signal extraction add multi-second latency, but speculative semantic caching risks clinical safety collisions (e.g., conflating negated vs. affirmed red flags or distinct symptoms with high cosine similarity).
- **Decision:** Implement an exact versioned SHA-256 Redis hash cache ([redis_cache.py](../src/clinex_ai/cache/redis_cache.py)) keyed as `clinex:{namespace}:v1:{sha256}` over compact sorted JSON `{"ns", "q", "model", "alias", "enr"}` (`emb` TTL `86400s`, `llm` TTL `3600s`, `0.25s` timeout, `30.0s` circuit breaker, Fail-Open). Never cache live SQL fields (`is_online`, `is_available`, `rating`, `review_count`) or final ranked doctor lists.
- **Consequences:** `7.7x` verified latency speedup (`3438.7 ms -> 446.7 ms`); automatic cache invalidation on model, enrichment version, or Qdrant alias swap; zero stale availability leaks; zero search downtime if Redis is unavailable.
- **References:** [PRODUCTION_INFRASTRUCTURE_CONTRACT.md](contracts/PRODUCTION_INFRASTRUCTURE_CONTRACT.md), [redis_cache.py](../src/clinex_ai/cache/redis_cache.py).

---

## Decision 07: Three-Layer Hybrid Clinical Triage Guardrails & Regex Baseline Freeze (legacy ref: ADR-007)

- **Context:** While clause-boundary Persian negation passed `54/54` external-judge cases (`b76816a`), two independent blind adversarial sets proved a hard lexical ceiling for pure regex on unconstrained colloquial Persian, metaphors, and multi-turn replies (`Decision 07 (Rejected)`).
- **Decision:** Freeze [negation.py](../src/clinex_ai/nlp/negation.py) and [signal_extractor.py](../src/clinex_ai/triage/signal_extractor.py) at the NEON-approved `54/54` baseline (plus clinical noun whitelist) under `HARD_LOCK` in [PROTECTED_FILES_LOCK.json](PROTECTED_FILES_LOCK.json), unlockable only via a time-boxed Waiver ([TEAM_RULES_AND_WORKFLOW.md](TEAM_RULES_AND_WORKFLOW.md)). Target architecture specifies three-layer hybrid guardrails: (1) `<1ms` Layer-1 safety floor + word-order-independent high-recall risk-root trigger, (2) selective Layer-2 `LLMClinicalSignals` semantic judge for ~`10–15%` flagged inputs, and (3) deterministic Layer-3 `rules_engine.py` policy with a non-blocking precautionary `115` Fail-Safe banner if the LLM API fails while a risk root is active. Deeper implementation is **deferred per `Decision 09`** until post-V1 core matching matures; `HARD_LOCK` currently carries zero active waivers.
- **Consequences:** Protects the verified baseline from hidden regex overfitting while defining an auditable architecture targeting `0` missed Level 3 emergencies on fresh blind sets.
- **References:** [PRODUCTION_INFRASTRUCTURE_CONTRACT.md](contracts/PRODUCTION_INFRASTRUCTURE_CONTRACT.md), [persian_negation_triage_cases.json](../tests/fixtures/persian_negation_triage_cases.json).

---

## Decision 09: Minimal Emergency Triage Baseline & Scope Freeze Until Post-V1 Core Matching

- **Context:** System is pre-public launch; product priority is 100% on core symptom-to-doctor matching accuracy and speed rather than open-ended edge-case triage work.
- **Decision:** Finalize `minimal_baseline_v1` offline (`blocks_user_flow = False`, `54/54` fixture preserved, clean `FutureSemanticTriageHook` / `NoOpSemanticTriageHook` seam on `TriageDecision`), close waiver `hybrid-clinical-triage-guardrails-upgrade` (`waivers = []`), re-lock `negation.py` and `signal_extractor.py` under `HARD_LOCK`, and **defer** deep implementation of `Decision 07` until explicit PM unfreeze post-V1.
- **Consequences:** Zero extra API cost; clean future extension seam without breaking APIs; current branch unblocked for clean merge to `main` and 100% focus on core symptom-to-doctor matching.
- **References:** [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md), [PROTECTED_FILES_LOCK.json](PROTECTED_FILES_LOCK.json), [rules_engine.py](../src/clinex_ai/triage/rules_engine.py).

---

## Rejected Decisions & Anti-Regression Log

- **`Decision 07 (Rejected)`: Pure-Regex Clinical Triage Expansion (`legacy ref: ADR-007R`, `Status: Rejected`):** Halted under the 2-Strike Rule after two unguided blind sets hit a lexical ceiling: **Blind Set B** `7/15` (`3` missed L3) and **Blind Set C** `5/15` (`5` missed L3). Superseded by Decision 07 three-layer hybrid guardrails.
- **`Decision 02 (Rejected)`: Dedicated Neo4j Cluster in MVP (`legacy ref: ADR-002R`, `Status: Rejected`):** Introduces ~`2.3x` query latency and cluster overhead for `291` doctors; replaced by SQL Lite-KG (`clinical_nodes`/`clinical_edges`).
- **`Decision 04 (Rejected)`: Raw Textbook Chunking & Excluded Models (`legacy ref: ADR-004R`, `Status: Rejected`):** Raw textbook chunking causes vector topic dilution; `MCINext/Hakim` (closed weights/discontinued API), `SPLADE++` (English-biased fixed vocab), `Dorna2` (`34.87%` accuracy on `PersianMedQA`), and `Late Chunking` on raw noisy bios (70% admin noise) are explicitly excluded.
- **`Decision 06 (Rejected)`: Speculative Semantic Caching for Clinical Search (`legacy ref: ADR-006R`, `Status: Rejected`):** Risks merging affirmed vs. negated clinical red flags with high embedding similarity; replaced by Decision 06 exact versioned SHA-256 hash cache.
- **`Decision 08 (Rejected)`: Unweighted Max Retrieval Score Blending (`legacy ref: ADR-008R`, `Status: Rejected`):** Lets noisy query-expansion matches override exact base symptom hits; next-phase calibration uses `0.7 * base + 0.3 * expanded` blending.
