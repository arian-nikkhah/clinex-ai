# Clinex AI — Phase 1 & 2 Architectural Upgrade Plan (Phase 2.5: Clinical Intelligence & Fault-Tolerant Retrieval)

> Status: Historical Baseline (Phase 0.5) — Superseded by implemented clinical search and production infrastructure (see docs/DOCUMENTATION_MAP.md & docs/SYSTEM_ARCHITECTURE.md)  
> **Baseline Commit:** `471e1b6` (`main`, 291 SnappDoctor profiles across Neurology, Psychiatry, Psychology; 38 passing tests; `ruff` & `mypy` clean).  
> **Strategic Horizon:** The current 291-doctor / 3-specialty dataset is strictly an initial evaluation sandbox. All data schemas, interfaces, Qdrant indexing patterns, and registries are designed from Day 1 to scale seamlessly to **20+ specialties and thousands of physicians**.

---

## 1. Strategic Policy & Research Sandbox Mode

1. **Deep Clinical Intelligence Over Minimum-Viable Shortcuts:**
   - The system must bridge colloquial, typo-heavy Persian patient complaints to specialist clinical profiles, fellowships, and academic research (e.g., mapping *"severe inability to focus for more than 5 minutes"* to a neurologist with an *ISI paper on dopaminergic brain disorders* via multi-hop reasoning: `symptom -> ADHD / executive dysfunction -> dopaminergic pathway -> specialist`).
   - Current baseline diagnostics revealed two structural gaps: (a) **73%–90% cosine similarity drop** under common Persian typos, and (b) **multi-hop failure** (`0.2033` for dopaminergic ISI specialist vs. `0.1787` for an unrelated lumbar disc surgeon).
2. **Research Sandbox Mode (Provenance-Tracked Licensing):**
   - High-value authoritative references (`DSM-5-TR`, `Kaplan & Sadock`, `Adams & Victor`, `Bradley & Daroff`, `UpToDate`, `DynaMed`, `BMJ Best Practice`, `UMLS`, `SNOMED CT`, `PersianMedQA`) are **NOT excluded** during internal R&D.
   - Instead, **every** extracted knowledge card, lexicon entry, and enrichment artifact MUST record explicit `source_provenance` and `license_tag` metadata so commercial/public-release filtering remains deterministic and auditable in the future.
   - **Technical Anti-Dilution Rule (Non-Legal):** Raw textbook paragraphs MUST NEVER be chunked and indexed directly into Qdrant (prevents Topic Dilution). Textbooks and clinical databases serve strictly as **offline inputs** to synthesize atomic, structured clinical bridge cards.
3. **Retained Engineering Guardrails:**
   - No heavyweight `Neo4j` / full `GraphRAG` cluster in the current phase (`2.3x` latency overhead at initial scale) — replaced by a **Graph-Ready Lite-KG** adhering to the 5 Scalability Contracts below.
   - No raw embedding fine-tuning on 291 doctors (prevents catastrophic forgetting and severe overfitting).
   - Explicitly excluded components: `MCINext/Hakim` (closed weights, discontinued API), `SPLADE++` (English-biased fixed vocabulary), `Dorna2` (weak medical accuracy `34.87%` on `PersianMedQA`), and `Late Chunking` on raw noisy bios (70% administrative noise pollutes contextual embeddings).

---

## 2. Four-Layer Clinical Knowledge Stack (`clinex_clinical_bridges`)

To achieve genuine multi-hop clinical reasoning and ISI/fellowship linkage beyond `WHO ICD-11` alone, Clinex AI adopts a **4-layer knowledge stack** stored under `data/raw_sources/` (gitignored):

| Layer | Purpose | Approved Resources |
| :--- | :--- | :--- |
| **Layer 1: Biomedical Ontologies & Reasoning Graphs** | Formal concept IDs, hierarchical taxonomy, multi-hop symptom-disease-pathway-drug traversal, and ISI paper keyword bridging | `WHO ICD-11` (Ch. 06 & 08 initially, extensible to all chapters), `MeSH` (bridges clinical concepts to ISI research keywords), `UMLS` (`CUI` + `CHV` patient vocabulary), `SNOMED CT`, `PrimeKG` (symptom ↔ disease ↔ neurobiological pathway ↔ drug), `HPO` / `Mondo`, `RxNorm` / `WHO ATC` |
| **Layer 2: Clinical Point-of-Care & Reference Textbooks** | Deep clinical differentiation, cross-specialty referral criteria, and emergency red-flag protocols | Point-of-Care: `UpToDate`, `DynaMed`, `BMJ Best Practice`, `StatPearls` (*Approach to the patient* & *Indications for referral / Red flags*). Textbooks: `DSM-5-TR`, `Kaplan & Sadock`, `Adams & Victor`, `Bradley & Daroff`, and `Harrison's` (*Cardinal Manifestations* for future specialty expansion) |
| **Layer 3: Persian Colloquial Medical Corpora & Lexicons** | Layperson Persian symptom phrasings, colloquial-to-clinical mappings, typo patterns, and bilingual medical whitelist | `Gaokerena` (`MF3QA` 24k patient-doctor Q&A, `KOPP`, `FA_MED_MMLU`, `medical_corpus`), `PersianMedQA` (20.7k Qs across 23 specialties + 64,663-entry bilingual medical dictionary), `PerMedCQA` (68k Iranian telehealth pairs) |
| **Layer 4: Iranian Market Drug Registry** | Recognition & normalization of Iranian brand/generic drug names (look-alike safety) | `Iran FDA` (`Iran_FDA_1400_Dataset`), `medicine_ds_persian`, merged with `WHO ATC` / `RxNorm` |

---

## 3. Embedding, Reranker & LLM Strategy

- **Retirement of `paraphrase-multilingual-MiniLM-L12-v2` from Clinical Evaluation:** `MiniLM-L12-v2` is strictly demoted to fast CI/CD pipeline smoke tests and MUST NEVER be used as the clinical accuracy baseline.
- **Candidate Modern Instruction-Aware Models (Mandatory A/B Benchmark on Golden Eval Set):**
  - **Local GPU (4 GB VRAM GTX 1650 Ti / 15.4 GB RAM):**
    - `Qwen/Qwen3-Embedding-0.6B` (Apache 2.0, 32K context, 1024-dim MRL, ~1.2 GB FP16; English query instructions per QwenTeam guidance)
    - `microsoft/harrier-oss-v1-0.6b` (MIT, decoder-only last-token pooling, 32K context, 1024-dim; lightweight sibling `harrier-oss-v1-270m` at 640-dim)
    - `BAAI/bge-m3` (MIT, 568M, 8192 context, single-pass 1024-dim Dense + Learned Sparse + ColBERT Multi-Vector)
    - Local Reranker: `Qwen/Qwen3-Reranker-0.6B` (Apache 2.0, +8.0 MMTEB-R pts over `bge-reranker-v2-m3`) benchmarked against `BAAI/bge-reranker-v2-m3`.
  - **Cloud API / Future Server GPU Tiers:**
    - Embeddings: `Gemini Embedding 2` (`gemini-embedding-001` / `gemini-embedding-2`) and `Voyage 4` (`voyage-4-large`, 32K context, 200M free starter tokens); Server GPU: `Qwen3-Embedding-4B/8B` + `Qwen3-Reranker-4B`.
    - LLM Clinical Reasoner (Offline Enrichment & Online Escalation): **API with Fail-Open Fallback** (`Gemini 3.5 Flash-Lite` / `GPT-4o-mini` online; `Claude Haiku 4.5` / `Gemini Flash` offline) behind an abstract `ClinicalReasoner` protocol supporting future drop-in local `Ollama` / `vLLM` serving.

---

## 4. Five Mandatory Scalability Contracts (Day-1 Non-Negotiables)

Every module implemented in Phase 2.5 MUST strictly enforce these five architectural contracts so scaling from 291 to 10,000+ doctors and 20+ specialties requires zero rewrites:

1. **Graph-Ready Data Model on Lightweight Storage:**
   - Persist all clinical knowledge and doctor enrichments using canonical external IDs (`umls_cui`, `icd11_code`, `mesh_id`, `hpo_id`, `atc_code`) as explicit `ClinicalNode` and `ClinicalEdge` records (with `source_provenance` and `license_tag`).
   - Stored today in SQLite/PostgreSQL/JSON and flattened for Qdrant; directly importable into `Neo4j` via a single loader script when scale warrants full GraphRAG.
2. **Protocol / Adapter Pattern:**
   - Define strict Python `Protocol` interfaces (`EmbeddingProvider`, `SparseEncoderProvider`, `RerankerProvider`, `ClinicalReasoner`, `DoctorRetriever`, `QueryCacheProvider`).
   - FastAPI routers and domain services MUST never hardcode a concrete model name, vendor SDK, or storage backend.
3. **Mandatory Qdrant Collection Aliases (Blue-Green Re-Indexing):**
   - Search services MUST ONLY query aliases (`clinex_doctors_active`, `clinex_bridges_active`), never versioned physical collection names (`clinex_doctors_v2`, `clinex_doctors_v3`).
   - Upgrading embeddings or vector dimensions becomes a zero-downtime build-and-atomic-swap operation.
4. **Dynamic Hierarchical Specialty Registry (Zero Hardcoded Specialties):**
   - Eliminate all hardcoded references to `neurology`, `psychiatry`, or `psychology` in code, prompts, and `MMR + GroupBy` diversification logic.
   - Drive routing, prompts, and Qdrant pre-filtering from a database-backed hierarchical registry (`category -> specialty -> subspecialty`).
5. **PII-Free Structured Data Flywheel Telemetry:**
   - Emit structured async logs (`query_hash`, normalized/expanded representation, per-leg scores, fusion ranks, latency breakdown, escalation/fallback flags — strictly stripped of PII) to accumulate future contrastive fine-tuning datasets for `Qwen3-Reranker` / `bge-reranker-v2-m3`.

---

## 5. Six-Step Implementation Plan (Starts ONLY After Manual Resource Delivery & Sign-Off)

### Step 1 — Clean Clinical Card, Graph-Ready Knowledge Layer & Offline Bidirectional Enrichment
- **Target Modules:** `src/clinex_ai/schemas/clinical.py`, `src/clinex_ai/db/models.py` (graph-ready `ClinicalNode`, `ClinicalEdge`, `DoctorClinicalEnrichment`, hierarchical `SpecialtyRegistry`), `src/clinex_ai/etl/clinical_enrichment.py`, `src/clinex_ai/knowledge/builder.py`.
- **Actions:**
  - Strip 70% administrative noise (clinic address, phone, office hours) into non-searchable Qdrant payload; retain cleaned clinical bio alongside structured `CleanClinicalCard`.
  - Run offline bidirectional enrichment over all 291 profiles anchored in Layers 1–4 (`ICD-11`, `MeSH`, `PrimeKG`, `HPO`, `UMLS`/`SNOMED` when delivered, plus clinical refs) with `source_provenance` & `license_tag`.
  - Synthesize initial `clinex_clinical_bridges` knowledge graph nodes/edges (500–1,500 atomic cards) from Layers 1–4.
- **Acceptance Criteria (Pass/Fail):** 0% phone/address leakage in vectorized text; manual clinical spot-audit on first 30–50 enriched profiles; 100% of bridge cards carry valid `source_provenance`, `license_tag`, and canonical ontology IDs.

### Step 2 — Four-Stage Fault-Tolerant Persian Medical Normalization & Over-Correction Shield (`< 10 ms`)
- **Target Modules:** `src/clinex_ai/nlp/medical_lexicon.py`, `src/clinex_ai/nlp/phonetic.py`, `src/clinex_ai/nlp/spell_shield.py`.
- **Actions:**
  - Build in-memory Trie/Set Medical Whitelist + Look-Alike Exclusion List from 291 profiles, `Iran FDA` / `WHO ATC` / `RxNorm`, `ICD-11` / `MeSH`, and `PersianMedQA` / `Gaokerena` dictionaries.
  - Implement 4-stage shield: (1) Latin/acronym placeholder masking (`ADHD`, `ALS`, `MS`, `EEG`, `EMG`, doses), (2) Whitelist lock, (3) Phonetic folding + char deduplication + `RapidFuzz 4.0+` weighted Damerau-Levenshtein (ISIRI 9147 + Windows Legacy + PERTO visual weights) under a strict conditional gate (`DL_ph <= 1` with runner-up margin), (4) LLM rewrite Whitelist post-check.
- **Acceptance Criteria (Pass/Fail):** Passes all 10 documented Persian typo classes; `CWR = 0%` on 50 sensitive clinical/drug terms; CPU latency `< 8 ms`.

### Step 3 — Multi-Vector 4-Leg Fault-Tolerant Qdrant Retrieval Behind Collection Aliases
- **Target Modules:** `src/clinex_ai/search/sparse_encoders.py`, `src/clinex_ai/search/vector_store.py`, `src/clinex_ai/search/providers.py`, `src/clinex_ai/search/indexer.py`.
- **Actions:**
  - Provision physical versioned collection `clinex_doctors_v2` behind alias `clinex_doctors_active` with 4 parallel retrieval legs via `query_points` + `prefetch` + `RRF/DBSF`:
    1. `bio_dense` (cleaned clinical bio via modern `EmbeddingProvider`)
    2. `bridge_dense` (Clean Clinical Card + offline colloquial/mechanism bridge)
    3. `lexical_bm25` (Persian-preprocessed BM25 sparse + `Modifier.IDF`, custom Persian stopwords)
    4. `phonetic_ngram` (phonetic char 2/3-gram sparse + `Modifier.IDF`)
    5. Optional `colbert_multivector` with mandatory `hnsw_config=HnswConfigDiff(m=0)` when `BGE-M3` is active.
  - Provision `clinex_bridges_v1` behind alias `clinex_bridges_active`.
- **Acceptance Criteria (Pass/Fail):** Atomic alias swap verified with zero downtime; incremental 1-to-1 sync idempotency (`indexed=0, skipped=291`); top-5 recovery verified on both heavy typos and the `ADHD <-> Dopamine ISI` 2-hop test.

### Step 4 — Two-Tier Online FastAPI Pipeline (`Fast Path < 50 ms` / `Escalation < 1 s`), 2-Layer Cache & 3-Layer Safety
- **Target Modules:** `src/clinex_ai/search/cache.py`, `src/clinex_ai/search/clinical_reasoner.py`, `src/clinex_ai/search/guardrails.py`, `src/clinex_ai/search/telemetry.py`.
- **Actions:**
  - Exact + Semantic 2-layer cache (In-Memory LRU locally, Redis in Docker; caches **only** clinical expansion JSON with `version_tag`, NEVER doctor lists).
  - Confidence-gated async `ClinicalReasoner` querying `clinex_bridges_active` with `750 ms` hard timeout, Whitelist post-check, and Fail-Open fallback to Fast Path.
  - 3-layer non-diagnostic guardrails: pre-ranking Red-Flag filter (evaluated on Sensitivity/F1), Out-of-Domain rejection threshold, and PII-free async flywheel telemetry.
- **Acceptance Criteria (Pass/Fail):** Fast Path `< 50 ms`; Escalation `< 1,000 ms`; simulated timeout & whitelist-violation tests trigger clean Fail-Open 100% of the time.

### Step 5 — Dynamic Multi-Specialty Calibration (`MMR + GroupBy`) & WHO-Compliant Explainability
- **Target Modules:** `src/clinex_ai/search/diversifier.py`, `src/clinex_ai/search/service.py`, `src/clinex_ai/schemas/search.py`.
- **Actions:**
  - Configure Qdrant MMR with `candidates_limit = 30..40 > limit` and a strict **Quality Floor**.
  - Implement dynamic `GroupBy` specialty calibration driven entirely by the Specialty Registry (zero hardcoded specialty names) handling clear single-specialty vs. overlapping multi-symptom complaints.
  - Surface non-diagnostic, tag/phrase-backed `match_rationale_fa` alongside the approved patient guidance message.
- **Acceptance Criteria (Pass/Fail):** Adding a 4th synthetic specialty works with zero code changes; Quality Floor blocks weak specialists; 0% diagnostic language in rationales.

### Step 6 — Stratified Golden Evaluation Benchmark, Model A/B Matrix & Anti-Leakage Gate
- **Target Modules:** `eval/golden_queries_val.json`, `eval/golden_queries_test.json`, `eval/run_benchmark.py`, `eval/llm_judge.py`.
- **Actions:**
  - Build a 100–120 query 5-stratum Golden Benchmark (Simple, Typo/Colloquial, Cross-Specialty Overlapping, Multi-Hop Clinical Reasoning, Out-of-Domain & Imbalanced Red-Flag) with strict Validation vs. locked Hold-out Test isolation.
  - Execute head-to-head A/B benchmark across `Qwen3-Embedding-0.6B`, `microsoft/harrier-oss-v1-0.6b`, `BAAI/bge-m3`, and API (`Gemini Embedding 2` / `Voyage 4`) + Rerankers (`Qwen3-Reranker-0.6B` vs `bge-reranker-v2-m3`) and RRF vs. DBSF.
  - Deploy Calibrated LLM-as-a-Judge (distinct model family, A/B order swap, Clean Clinical Card input, reference-guided grading).
- **Acceptance Criteria (Pass/Fail):** Statistically verified lift over baseline `471e1b6` across `nDCG@5`, `MRR`, `Recall@10`, `Multi-Hop Hit Rate@5`, `CWR < 0.5%`, and `Red-Flag Sensitivity >= 0.95` on the locked Hold-out Test split.
