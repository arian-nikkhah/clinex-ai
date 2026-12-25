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
| Online Signal Extractor & Reasoner | `LLM_ONLINE_MODEL` | `gpt-6-luna` | OpenAI | `1553 ms` (guarded by `750ms` Fail-Open) |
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
  - **Level 2 (Urgent — Immediate Doctor):** Online priority flip (`7/10` online beats `9/10` offline, subject to minimum quality floor `>= 0.35`).
  - **Level 3 (Acute — Active Emergency):** Same online priority flip as Level 2 + lightweight non-blocking `115 / 123` alert banner.

### 3.4 Five-Condition Confidence Gate & `750ms` Fail-Open (`src/clinex_ai/search/confidence_gate.py`)
Triggers online LLM assistance ONLY when at least one deterministic condition fires:
1. Initial top retrieval score falls below `CONFIDENCE_GATE_MIN_SCORE`;
2. Top specialty scores are tied / ambiguous (`margin < CONFIDENCE_GATE_SPECIALTY_MARGIN`);
3. Multi-complaint input or clinical negation detected (e.g., «میگرن ندارم ولی...»);
4. Ambiguous medication mention detected;
5. Level 1 soft warning signs detected.

Any online LLM call exceeding `ONLINE_LLM_TIMEOUT_MS` (`750ms`) or raising a network/gateway error **fails open** cleanly to the fast deterministic baseline with zero HTTP error.
