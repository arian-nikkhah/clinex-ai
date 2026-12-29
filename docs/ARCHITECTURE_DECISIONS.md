# Clinex AI — Architecture Decisions

> **Owner:** Governance & Clean-Room Auditor | **Last Verified:** 2026-12-29  
> **Active Branch / Baseline:** `feature/improve-colloquial-patient-matching` (on `feature/production-infra-and-triage-safety`, `3efbfed`+) | **Lock:** Protected by structural drift gates in `tests/test_docs_and_locks.py` ([PROTECTED_FILES_LOCK.json](PROTECTED_FILES_LOCK.json))  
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
| `Decision 08 (Rejected)` | Unweighted Max Retrieval Score Blending (`legacy ref: ADR-008R`; resolved by `Decision 10`) | **Rejected** | [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) |
| `Decision 09` | Minimal Emergency Triage Baseline & Scope Freeze Until Post-V1 Core Matching | Accepted | [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) |
| `Decision 10` | Local Colloquial Persian Normalization, Clinical Bridge Matcher & Calibrated Hybrid Ranking | Accepted | [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) |
| `Decision 10 (Rejected)` | Verbose Bridge Concatenation, `0.55` Sparse Cutoff & Un-Gated `0.45` Bridge Affinity Floor | **Rejected** | [service.py](../src/clinex_ai/search/service.py) |
| `Decision 11` | Deterministic Iranian Patient PII Scrubber & Commercial License Release Filter Gate | Accepted | [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) |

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

## Decision 10: Local Colloquial Persian Normalization, Clinical Bridge Matcher & Calibrated Hybrid Ranking

- **Context:** Offline evaluation on colloquial Iranian Persian complaints exposed three matching bottlenecks under `Decision 09` (core matching Priority #1): informal spoken forms (spoken verb/suffix contractions and split clinical compounds) weakened sparse recall, unweighted `max` score merging (`Decision 08 (Rejected)`) let noisy expansions overwrite strong exact hits, and routine Persian conjunction ("va") storytelling triggered excessive cloud LLM Confidence Gate escalations (`61.9%–70.4%`).
- **Decision:** Build an in-process CPU matching stack (`$0.0` extra API calls) without modifying `HARD_LOCK`ed triage files:
  1. **Colloquial Normalization (`<8ms`):** Add `normalize_colloquial_persian` in [phonetic.py](../src/clinex_ai/nlp/phonetic.py) + expanded `_GENERAL_CLINICAL_VOCAB` & possessive preservation in [spell_shield.py](../src/clinex_ai/nlp/spell_shield.py) while enforcing `0%` drug auto-mutation (`is_protected_medication_token`) and Latin acronym masking.
  2. **Iranian Brand Lexicon & ATC Specialty Clues:** Expand `_CORE_NEURO_PSYCH_SEED` (`47` verified seeds, including neurology-prioritized `N06DA`/`N06DX` dementia drugs) and `LOOK_ALIKE_EXCLUSIONS` (`16` LASA pairs) in [medication_engine.py](../src/clinex_ai/nlp/medication_engine.py) and add `infer_medication_specialty_clues` mapping WHO ATC prefixes to dynamic `[0.0, 1.0]` specialty affinities (`auto_modified_count == 0`, `requires_confirmation = True`).
  3. **Local Clinical Bridge Matcher (`<5ms`):** Enrich all `18` curated bridge cards (`188` colloquial expressions, synced between [clinical_bridges.json](../data/clinical_bridges.json) and `DEFAULT_CLINICAL_BRIDGES`, preserving `source_provenance`, `license_tag`, `review_status = "pending_clinical_review"`) and add thread-safe `LocalClinicalBridgeMatcher` in [bridges.py](../src/clinex_ai/knowledge/bridges.py) (`min_score=0.26`) with pure-digit, generic duration/quantifier, and ultra-generic standalone token filtering (`_PURE_DIGITS_RE` & `_BRIDGE_EXTRA_STOPWORDS`, preventing both 5-minute seizure ADHD bleed and generic-word depression false hits).
  4. **Calibrated `0.70/0.30` Blending, Gated Affinity, MMR & Confidence Gate:** Resolve `Decision 08 (Rejected)` via `_blend_dual_dense_cosines` (`0.70 * max + 0.30 * min` in [vector_store.py](../src/clinex_ai/search/vector_store.py)) and `blend_retrieval_scores` (`0.70 * base + 0.30 * expanded`, `0.60` expanded-only, `0.50` sparse bridge expanded-only in [ranking.py](../src/clinex_ai/search/ranking.py)). Gate bridge specialty affinity strictly at `_BRIDGE_CONFIDENCE_FLOOR = 0.28` (`0.0` below `0.28`, ramping smoothly to `1.0` at `0.60`, keeping WHO ATC clues full strength) with mode-differentiated calibration weights (`0.15` dense hybrid / `0.22` degraded sparse, `_SPARSE_BRIDGE_FALLBACK_TOP_THRESHOLD = 0.72`, `limit=60`). Add `apply_mmr_rerank` (`lambda_mult=0.80`) strictly preserving `Decision 05` Level 2/3 online priority flip tiers, calibrate `evaluate_confidence_gate` ([confidence_gate.py](../src/clinex_ai/search/confidence_gate.py)) with `_has_clinical_negation` and high-confidence (`>= 0.65`) top-1 agreement tie resolution while never suppressing safety/clinical-negation/hyperbole/ambiguous-med checks, and ground `match_rationale_fa` in overlapping doctor profile fields ([service.py](../src/clinex_ai/search/service.py)).
- **Consequences & Enforcement Locks:** Offline sparse-only Sprint 3 benchmark (`$0.0`, [validation_matching_benchmark.py](../eval/validation_matching_benchmark.py)) achieved `validation_set` (n=27) Top-1 `44.44% -> 51.85%`, Top-2 `62.96% -> 66.67%`, MRR `0.6056 -> 0.6543`, Escalation `70.37% -> 55.56%`, and `colloquial_matching_eval_set` (n=42) Top-1 `45.24% -> 47.62%`, MRR `0.6008 -> 0.6079`, Escalation `61.90% -> 38.10%` (`-38.4%` rel), MMR FocusDiv `+25.0%`, Drug Top-2 `83.33% -> 100.00%` (eliminating `col_neuro_08` weak-bridge hijack while keeping dense mode protected). Live Sprint 1.0 `validation_set` (n=27, real `gemini-embedding-2` + `gpt-6-luna`) improved Hybrid + LLM Top-1 `77.78% -> 92.59%`, Top-2 `96.30% -> 100.00%`, AvgMs `-32.9%`. Enforced by Level-2 CI tests ([test_colloquial_persian_matching.py](../tests/test_colloquial_persian_matching.py), [test_phase2_search.py](../tests/test_phase2_search.py), [test_docs_and_locks.py](../tests/test_docs_and_locks.py)).
- **References:** [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md), [bridges.py](../src/clinex_ai/knowledge/bridges.py), [ranking.py](../src/clinex_ai/search/ranking.py), [confidence_gate.py](../src/clinex_ai/search/confidence_gate.py), [service.py](../src/clinex_ai/search/service.py).

---

## Decision 11: Deterministic Iranian Patient PII Scrubber & Commercial License Release Filter Gate

- **Context:** Before moving to conversational intake and commercial pilot deployment, two non-blocking governance gates remained from `Decision 01` and `SYSTEM_ARCHITECTURE.md`: (1) free-text patient queries routed to outbound cloud LLM/embedder endpoints could contain raw Iranian phone numbers, national IDs, bank cards, emails, handles, or self-identified names, and (2) research-sandbox clinical assets (`research_sandbox_mixed_provenance`, `pending_clinical_review`) needed a deterministic commercial release filter and auditable clinician review export without modifying `HARD_LOCK`ed `signal_extractor.py`.
- **Decision:**
  1. **Iranian Patient PII Scrubber (`<2ms` CPU):** Implement `scrub_patient_pii` (`PIIScrubResult`, `PIIRedaction` — never storing raw PII values) in [pii_scrubber.py](../src/clinex_ai/nlp/pii_scrubber.py) to redact Iranian mobile/landline numbers (Latin/Persian/Arabic digits), mod-11/labeled 10-digit national IDs, 16-digit cards, emails, URLs/handles, and conservative self-ID names while preserving clinical symptoms, drug names, doses, and ages. Wire `scrub_patient_pii` right after `spell_shield` in both `search()` and `asearch()` in [service.py](../src/clinex_ai/search/service.py) across **ALL outbound cloud calls & Redis cache keys** (primary `embed_query`/`aembed_query`, `emb_key`, `extract_signals_with_llm`/`aextract_signals_with_llm`, `llm_key`, and outbound `expansion_text`) while keeping local CPU medication/bridge/signal passes intact (`0` edits to `HARD_LOCK`ed `signal_extractor.py`).
  2. **Commercial License Release Gate & Clinician Pack:** Implement `COMMERCIAL_ALLOWED_LICENSES` vs disjoint `SANDBOX_ONLY_LICENSES`, `evaluate_commercial_release_readiness`, `filter_commercial_assets`, and read-only `build_clinician_review_pack` in [release_gate.py](../src/clinex_ai/knowledge/release_gate.py) so `commercial_release_mode=True` strictly blocks unapproved or sandbox-licensed records while sandbox mode (`False`) continues uninterrupted.
- **Consequences & Enforcement Locks:** Zero raw PII leaves the server to either primary cloud embeddings (`gemini-embedding-2`) or online cloud LLMs (`gpt-6-luna`), improving Redis embedding cache reuse (`~0.06ms` avg CPU overhead); all `18/18` sandbox bridge cards are deterministically gated from commercial release until Iranian neurologist/psychiatrist review (`clinician_approved`) and clean commercial license assignment. Enforced by Level-2 CI tests ([test_pii_and_release_gate.py](../tests/test_pii_and_release_gate.py), [test_phase2_search.py](../tests/test_phase2_search.py), [test_docs_and_locks.py](../tests/test_docs_and_locks.py)).
- **References:** [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md), [pii_scrubber.py](../src/clinex_ai/nlp/pii_scrubber.py), [release_gate.py](../src/clinex_ai/knowledge/release_gate.py), [service.py](../src/clinex_ai/search/service.py).

---

## Rejected Decisions & Anti-Regression Log

- **`Decision 07 (Rejected)`: Pure-Regex Clinical Triage Expansion (`legacy ref: ADR-007R`, `Status: Rejected`):** Halted under the 2-Strike Rule after two unguided blind sets hit a lexical ceiling: **Blind Set B** `7/15` (`3` missed L3) and **Blind Set C** `5/15` (`5` missed L3). Superseded by Decision 07 three-layer hybrid guardrails.
- **`Decision 02 (Rejected)`: Dedicated Neo4j Cluster in MVP (`legacy ref: ADR-002R`, `Status: Rejected`):** Introduces ~`2.3x` query latency and cluster overhead for `291` doctors; replaced by SQL Lite-KG (`clinical_nodes`/`clinical_edges`).
- **`Decision 04 (Rejected)`: Raw Textbook Chunking & Excluded Models (`legacy ref: ADR-004R`, `Status: Rejected`):** Raw textbook chunking causes vector topic dilution; `MCINext/Hakim` (closed weights/discontinued API), `SPLADE++` (English-biased fixed vocab), `Dorna2` (`34.87%` accuracy on `PersianMedQA`), and `Late Chunking` on raw noisy bios (70% admin noise) are explicitly excluded.
- **`Decision 06 (Rejected)`: Speculative Semantic Caching for Clinical Search (`legacy ref: ADR-006R`, `Status: Rejected`):** Risks merging affirmed vs. negated clinical red flags with high embedding similarity; replaced by Decision 06 exact versioned SHA-256 hash cache.
- **`Decision 08 (Rejected)`: Unweighted Max Retrieval Score Blending (`legacy ref: ADR-008R`, `Status: Rejected` — Resolved by `Decision 10`):** Lets noisy query-expansion matches override exact base symptom hits; resolved in `Decision 10` via calibrated `0.70/0.30` blending (`_blend_dual_dense_cosines` & `blend_retrieval_scores`).
- **`Decision 10 (Rejected)`: Verbose Bridge Concatenation, `0.55` Sparse Cutoff & Un-Gated `0.45` Bridge Affinity Floor (`Status: Rejected`):** (1) Appending raw English/verbose bridge expansion strings directly into the primary BM25/phonetic query diluted exact Persian drug and symptom hits; (2) tightening the degraded sparse-fallback trigger to `base_top < 0.55` in 4-point ablation saved ~`52ms` offline but dropped validation Top-2 `-7.40 pts` (`0.6667` vs `0.7407`) and colloquial Top-1 `-4.76 pts` (`0.5000` vs `0.5476`); (3) an un-gated constant `0.45` bridge affinity floor (`0.45 + 0.55 * bridge_confidence`) amplified a weak `top_score=0.183` generic-word depression hit on `col_neuro_08` (cervical radiculopathy) into a `0.551` scale (`+0.10` artificial psychiatry/psychology swing), overriding the `3072-dim` dense neurology winner and pushing all neurologists out of Top-5. Replaced in [service.py](../src/clinex_ai/search/service.py) and [bridges.py](../src/clinex_ai/knowledge/bridges.py) by `min_score=0.26`, ultra-generic standalone token exclusion, a strict `_BRIDGE_CONFIDENCE_FLOOR = 0.28` gate (`0.0` boost below `0.28`, smooth ramp to `1.0` at `0.60`), and mode-differentiated weights (`0.15` dense / `0.22` sparse).
