# Clinex AI — Phase 2.5 Technical Specification & API Contract

> **Scope:** Phase 2.5 (Steps 1 & 2 + Hybrid Silver-Standard Benchmark) — 100% Online API MVP via GapGPT behind replaceable Adapter interfaces, Zero-Assumption Medication Awareness, Two-Part 4-Level Emergency Triage, Live SQL `is_online` Priority Flip, 5-Condition Confidence Gate with `750ms` Fail-Open.  
> **Clinical Review Status:** All extracted clinical & triage rules carry explicit `review_status = "pending_clinical_review"`.  
> **Hard Boundary:** Strictly non-diagnostic and non-prescriptive (`is_diagnosis = False`, `is_prescription = False`). Phase 3 (`LangGraph` multi-turn agent) is out of scope here.

---

## 1. Gateway & 4-Role Model Configuration (Cross-Family Split)

Configured exclusively via local `.env` (verified gitignored) and loaded through `Settings`:

| Role | Env Variable | Verified Active Model ID | Family | Live Smoke Latency |
| :--- | :--- | :--- | :--- | :---: |
| Offline Cleaning & Enrichment | `LLM_OFFLINE_MODEL` | `gpt-6.1-terra` | OpenAI | `2877 ms` |
| Online Signal Extractor & Reasoner | `LLM_ONLINE_MODEL` | `gpt-6-luna` | OpenAI | `1553 ms` smoke / `4477 ms` avg live (guarded by `10000ms` Fail-Open) |
| Silver-Standard Judge / Labeler | `LLM_JUDGE_MODEL` | `gemini-3.5-flash-lite` | Google (distinct family) | `2380 ms` |
| Dense Multilingual Embeddings | `EMBEDDING_MODEL` | `gemini-embedding-2` (`3072-dim`) | Google | `2185 ms` |

---

## 2. Three-Tier Data Architecture

1. **Offline Raw Vault (`data/raw_sources/`, gitignored):** Five native-text clinical textbooks (`DSM-5-TR`, `Kaplan & Sadock 9th Ed`, `Adams & Victor`, `Bradley & Daroff`, `Harrison's 20th Ed` — 14,417 pages), `WHO ICD-11`, `MeSH 2026`, `PrimeKG`, `HPO`, `Mondo`, `StatPearls`, `PerMedCQA`, `PersianMedQA` (+ 64,663-entry bilingual dictionary), `Gaokerena`, `Iran_FDA_1400`, and `medicine_ds_persian`. **Prohibition:** Raw textbook paragraphs are NEVER chunked or indexed into Qdrant.
2. **Relational SQL (`clinex_ai.db` / PostgreSQL / MSSQL):** Live `doctors` table including `is_online` (`instant_consult_available`) for real-time Level 2/3 priority flipping without Qdrant re-indexing, `clinical_card_json`, `enrichment_version`, and graph-ready `clinical_nodes` / `clinical_edges` tables.
3. **Vector Store Qdrant (Mandatory Aliases):**
   - `clinex_doctors_active` -> `clinex_doctors_v2` (4 retrieval legs: `bio_dense`, `bridge_dense`, `lexical_bm25`, `phonetic_ngram` fused via RRF; admin/contact fields stored strictly in non-searchable payload).
   - `clinex_bridges_active` -> `clinex_bridges_v1` (atomic curated clinical bridge cards with `source_provenance`, `license_tag`, and `review_status = "pending_clinical_review"`).

---

## 3. Core Phase 2.5 Modules & Contracts

### 3.1 Adapter Pattern (`src/clinex_ai/providers/`)
- `LLMProvider`, `EmbeddingProvider`, `RerankerProvider` Python `Protocol` interfaces decoupled from FastAPI routers and search services, enabling zero-rewrite migration to self-hosted local/GPU models in production.

### 3.2 Zero-Assumption Medication Awareness (`src/clinex_ai/nlp/medication_engine.py`)
- CPU-backed exact + fuzzy lookup against `Iran_FDA_1400`, `medicine_ds_persian`, `WHO_ATC`, and `PersianMedQA/dictionary/medications.xlsx`.
- **0% silent auto-correction** of medication names (`auto_modified_count == 0`).
- **100% mandatory patient confirmation** (`requires_confirmation = True`, `confirmed_by_patient = False`) for BOTH `exact` and `fuzzy` matches, plus automated checks for missing `dose` and `duration`.

### 3.3 Two-Part 4-Level Emergency Triage (`src/clinex_ai/triage/`)
- **Part A (Online LLM Objective Extractor):** Extracts ONLY 5 objective JSON signals (`complaint_domain`, `onset_speed`, `neuro_red_flags`, `psych_risk_signals`, `is_persian_colloquial_hyperbole`).
- **Part B (Deterministic Python Rule Engine — `pending_clinical_review`):**
  - **Level 0 (Routine):** Pure clinical specialty relevance ordering (`9/10` offline beats `7/10` online).
  - **Level 1 (Soft Screening):** Warm, empathetic 1–2 clarifying questions.
  - **Level 2 (Urgent — Immediate Doctor):** Online priority flip (`0.65 * semantic + (0.35 if is_online and semantic >= 0.50 else 0.0)`) so an online `7/10` doctor (`0.805`) outranks an offline `9/10` doctor (`0.585`) while an irrelevant online doctor below the `0.50` quality floor (`0.45 -> 0.2925`) can never overtake an above-floor offline specialist.
  - **Level 3 (Acute — Active Emergency):** Same online priority flip as Level 2 + lightweight non-blocking `115 / 123` alert banner.

### 3.4 Five-Condition Confidence Gate & Configurable Fail-Open (`src/clinex_ai/search/confidence_gate.py`)
Triggers online LLM assistance ONLY when at least one deterministic condition fires:
1. Initial top retrieval score falls below `CONFIDENCE_GATE_MIN_SCORE`;
2. Top specialty scores are tied / ambiguous (`margin < CONFIDENCE_GATE_SPECIALTY_MARGIN`);
3. Multi-complaint input or clinical negation detected (e.g., «میگرن ندارم ولی...»);
4. Ambiguous medication mention detected;
5. Level 1 soft warning signs detected.

Any online LLM call exceeding `ONLINE_LLM_TIMEOUT_MS` (configured at **`10000ms`** for cloud GapGPT p99 latency; reducible to `750ms` for future self-hosted local GPU) or raising a network/gateway error **fails open** cleanly to the fast deterministic baseline with zero HTTP error.

---

## 4. Offline Enrichment & Qdrant v2 Indexing Verification

- **Doctors Enriched (`gpt-6.1-terra`):** `291 / 291` (`reused_cached = 123`, `newly_enriched_llm = 168`, `fallback_deterministic = 0`).
- **Admin/Contact Noise Leakage Audit:** `0 / 291` phone numbers or clinic contact strings present in searchable `clinical_bio_clean` vector text (moved strictly to non-searchable Qdrant payload).
- **Qdrant v2 Collections & Aliases (`gemini-embedding-2`, `3072-dim`):**
  - `clinex_doctors_active` -> `clinex_doctors_v2` (`291` points, 4-leg hybrid: `bio_dense`, `bridge_dense`, `lexical_bm25`, `phonetic_ngram`).
  - `clinex_bridges_active` -> `clinex_bridges_v1` (`18` curated bridge cards; `75` SQL nodes, `110` SQL edges, all tagged `pending_clinical_review`).
- **CPU Medication Lexicon:** `5,975` native entries loaded from `Iran_FDA_1400`, `medicine_ds_persian`, `WHO_ATC`, and `PersianMedQA/dictionary/medications.xlsx`.

---

## 5. Hybrid 70/30 Hold-out Benchmark Results (`eval/holdout_benchmark_report.json`)

- **Dataset Split:** `55` total cases (`37` real `PerMedCQA` [67.3%] + `18` targeted synthetic [32.7%]) labeled via Dual-Family Silver Standard (`gpt-6.1-terra` [OpenAI] + `gemini-3.5-flash-lite` [Google]) and split 50/50 into `eval/validation_set.json` (`28`) and locked `eval/holdout_test_set.json` (`27`: `18` real + `9` synthetic).
- **Dual-Family Silver Standard Agreement:** `83.64%` specialty agreement, `83.64%` emergency-level agreement.

| Metric (Locked Hold-out Test, `n=27`) | `750ms` Budget (Baseline Fail-Open) | `10000ms` Budget (Live `gpt-6-luna` Active) |
| :--- | :---: | :---: |
| Confidence Gate Escalations / Live LLM Completed | `23` / `0` (`0%`) | `23` / **`21`** (**`91.3%`**) |
| Graceful Fail-Open Fallbacks (`0` HTTP errors) | `23 / 23` | **`2 / 23`** |
| Specialty Routing Top-1 Accuracy | **`85.19%`** | `77.78%` |
| Specialty Routing Top-2 Accuracy | **`85.19%`** | **`85.19%`** |
| 4-Level Emergency Triage Accuracy (Overall / Synthetic) | **`92.59%`** / **`100.0%`** | **`92.59%`** / **`100.0%`** |
| Persian Colloquial Hyperbole False-Urgent Rate | **`0.0%`** | **`0.0%`** |
| Controlled Fixture Online Priority Flip (L0 -> L2) | **PASS (`true`)** | **PASS (`true`)** |
| Medication Auto-Mutation / Mandatory Confirmation Rate | **`0.0%`** / **`100.0%`** | **`0.0%`** / **`100.0%`** |
| Non-Diagnostic / Non-Prescriptive Violations | **`0`** | **`0`** |
| End-to-End Average Latency (Live GapGPT) | `4012.9 ms` | `12539.3 ms` |

### Live FastAPI HTTP End-to-End Verification (`POST /api/v1/doctors/search`, `ONLINE_LLM_TIMEOUT_MS=10000`)
All `6 / 6` live clinical scenarios returned **`HTTP 200`** with **`fail_open_triggered = false`**:
- `L0_HYPERBOLE` -> `lvl=0`, `flipped=false`, `alert115=false`, Top-1 Neurology
- `L1_SOFT_DEP` -> `lvl=1`, `soft_screening_questions=2`, Top-1 Psychology
- `L2_URGENT_PANIC` -> `lvl=2`, `flipped=true`, `alert115=false`, Top-1 Psychology
- `L3_ACUTE_STROKE` -> `lvl=3`, `flipped=true`, non-blocking `115/123` alert active, Top-1 Neurology
- `DRUG_ZERO_ASSUMP` -> `Sertraline` + `Adalimumab` (`هومیرا`, NOT `Humalog`), `100%` `requires_confirmation=true` & `dose_needed=true`
- `MULTIHOP_ADHD` -> `lvl=0`, Top-1 Psychiatry (`دکتر داود امینی`)

### Before vs. After Phase 2.5 Qualitative Leap (Live 291-Doctor Qdrant v2)
- **Heavy Persian Typos (`مگیرن شدیید و صردرد و ثرگیجه درام` & `اصطراب شدید و بیخوابی درام`):** Score drop reduced from **`73%–90%`** (Phase 2 `MiniLM`) to **`0.0%`** (Top-3 doctors and scores `100%` identical to clean queries: `0.6656 / 0.6580 / 0.6306` and `0.6129 / 0.5662 / 0.5649`).
- **Multi-Hop Clinical Reasoning (ADHD ↔ Dopamine focus query):** Top-1 semantic match jumped **>3.1x** from **`0.2033`** (Phase 2 `MiniLM`) to **`0.6306`** (Psychiatry Top-1, Psychology Top-2 `0.6171`, Psychiatry Top-3 `0.6152`).
