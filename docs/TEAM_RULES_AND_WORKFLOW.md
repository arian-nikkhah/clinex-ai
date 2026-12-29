# Clinex AI — Engineering Governance & Protocols

> **Owner:** Governance & Clean-Room Auditor | **Last Verified:** 2026-12-29

---

## 1. No-Black-Box PM Communication Protocol

Every user/PM-facing progress or handoff message must avoid opaque engineering jargon and end with a **5-part plain-Persian station report**:

1. **Station:** Current milestone/phase and step out of total.
2. **What Was Built / Changed:** Concrete capabilities added or fixed in plain Persian.
3. **Why It Matters:** Clinical safety, latency, reliability, or business risk removed.
4. **Offline Proof & Gates:** Exact test, lint, type, and drift-gate pass summary (`0` paid API calls).
5. **Next Step & Decision Needed:** Next scheduled task and any explicit sign-off requested.

- **2-Strike Escalation Rule:** If an approach fails twice on the same defect class (e.g., pure regex failing Blind Sets B & C under `ADR-007`), **stop patching immediately**, log the dead end as `Status: Rejected` in [ADR_LOG.md](ADR_LOG.md), and present an architectural redesign for PM approval.

---

## 2. `HARD_LOCK` Escape Hatch & Waiver Policy

Baseline integrity is enforced via [LOCK_MANIFEST.json](LOCK_MANIFEST.json) and [test_docs_and_locks.py](../tests/test_docs_and_locks.py):

- **Non-Waivable Permanent Locks:** `eval/holdout_test_set.json`, `eval/holdout_benchmark_report.json`, `tests/fixtures/persian_negation_triage_cases.json`, and all `alembic/versions/*.py` migrations must never be weakened or deleted.
- **Waivable Transition Baselines:** `src/clinex_ai/nlp/negation.py` and `src/clinex_ai/triage/signal_extractor.py` may be unlocked **only** through a formal Waiver entry in `LOCK_MANIFEST.json` (`waivers` array) for an approved ADR task (such as `P0-A01..A03 V2`):
  1. Required fields: `waiver_id`, `path`, `adr_ref` (e.g., `ADR-007`), `owner`, `expires_on` (`<= 14` days from creation), and measurable `exit_criteria` (e.g., `0` missed Level 3 emergencies on fresh blind sets + full CI pass).
  2. When work completes, re-hash the updated baseline into `LOCK_MANIFEST.json`, remove the closed waiver, and verify `test_docs_and_locks.py` passes cleanly.

---

## 3. Biweekly Pruning Checklist

Run every 14 days (or at every phase boundary) by `Governance & Clean-Room Auditor`:

1. Check `Last Verified` dates across `AGENTS.md`, `README.md`, and `docs/*.md`; re-verify or archive any doc untouched for `> 30` days into `docs/archive/`.
2. Enforce context hygiene limits: `AGENTS.md <= 80` lines, `README.md <= 55` lines, `docs/GOVERNANCE.md <= 80` lines, `docs/INDEX.md < 120` lines, `docs/ARCHITECTURE_BASELINE.md < 180` lines.
3. Audit `LOCK_MANIFEST.json` waivers: close completed waivers and escalate any expired (`expires_on < today`) waiver.
4. Verify command parity across `.github/workflows/ci.yml`, `pyproject.toml`, `AGENTS.md`, and `README.md`.

---

## 4. Anti-Theater Health Metrics

Measure real engineering safety rather than vanity line or test counts:

| Metric | Target | Signal Source |
| :--- | :---: | :--- |
| **Blind Adversarial Level-3 Miss Rate** | `0%` | Fresh blind adversarial eval runs (`eval/blind_*.json`) |
| **Un-locked Escaped Defect Classes / Sprint** | `0` | PR Compound Engineering reflections + post-merge bugs |
| **Active / Expired `HARD_LOCK` Waivers** | `<= 2` active, `0` expired | `LOCK_MANIFEST.json` (`test_docs_and_locks.py`) |
| **CI Drift & Parity Gate Pass Rate** | `100%` before merge | `.github/workflows/ci.yml` (`ruff`, `mypy`, `pytest`) |
| **Clinical Red-Line & PII Violations** | `0` (`pii_leak = False`) | `clinex_ai.schemas` runtime checks + `telemetry_events` |
