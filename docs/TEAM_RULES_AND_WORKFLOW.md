# Clinex AI — Team Rules, Governance & Workflow

> **Owner:** Governance & Clean-Room Auditor | **Last Verified:** 2026-12-29

---

## 1. No-Black-Box PM Communication Protocol

Every user/PM-facing progress or handoff message must avoid opaque engineering jargon and end with a **5-part plain-Persian station report**:

1. **Station:** Current milestone and step out of total.
2. **What Was Built / Changed:** Concrete capabilities added or fixed in plain Persian.
3. **Why It Matters:** Clinical safety, latency, reliability, or business risk removed.
4. **Offline Proof & Gates:** Exact test, lint, type, and drift-gate pass summary (`0` paid API calls).
5. **Next Step & Decision Needed:** Next scheduled task and any explicit sign-off requested.

- **2-Strike Escalation Rule:** If an approach fails twice on the same defect class (e.g., pure regex failing unseen blind sets under Decision 07), **stop patching immediately**, log the dead end as `Status: Rejected` in [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md), and present an architectural redesign for PM approval.

---

## 2. `HARD_LOCK` Escape Hatch & Waiver Policy

Baseline integrity is enforced via [PROTECTED_FILES_LOCK.json](PROTECTED_FILES_LOCK.json) and [test_docs_and_locks.py](../tests/test_docs_and_locks.py). Living architecture docs ([SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md), [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md)) are protected by structural drift gates rather than byte locks; only the two frozen contracts under `docs/contracts/` carry `CONTRACT_LOCK`.

- **Non-Waivable Permanent Locks:** `eval/holdout_test_set.json`, `eval/holdout_benchmark_report.json`, `tests/fixtures/persian_negation_triage_cases.json`, and all `alembic/versions/*.py` migrations must never be weakened or deleted.
- **Waivable Transition Baselines:** `src/clinex_ai/nlp/negation.py` and `src/clinex_ai/triage/signal_extractor.py` may be unlocked **only** through a formal Waiver entry in `PROTECTED_FILES_LOCK.json` (`waivers` array) for an approved decision:
  1. Required fields: `waiver_id`, `paths` (list of waivable `HARD_LOCK` paths), `decision_ref`, `owner`, `created_on`, `expires_on` (`<= 14` days after `created_on` and not expired), and measurable `exit_criteria`.
  2. When work completes, re-hash the updated baseline into `PROTECTED_FILES_LOCK.json`, remove the closed waiver, and verify `test_docs_and_locks.py` passes cleanly.

---

## 3. Biweekly Pruning Checklist

Run every 14 days (or at every milestone boundary) by `Governance & Clean-Room Auditor`:

1. Check `Last Verified` dates across `AGENTS.md`, `README.md`, and `docs/*.md`; re-verify or archive any doc untouched for `> 30` days into `docs/archive/`.
2. Enforce context hygiene limits: `AGENTS.md <= 80` lines, `README.md <= 55` lines, `docs/TEAM_RULES_AND_WORKFLOW.md <= 95` lines, `docs/DOCUMENTATION_MAP.md < 120` lines, `docs/SYSTEM_ARCHITECTURE.md < 180` lines.
3. Audit `PROTECTED_FILES_LOCK.json` waivers: close completed waivers and escalate any expired (`expires_on < today`) waiver.
4. Verify command parity across `.github/workflows/ci.yml`, `pyproject.toml`, `AGENTS.md`, and `README.md`.

---

## 4. Anti-Theater Health Metrics

Measure real engineering safety rather than vanity line or test counts:

| Metric | Target | Signal Source |
| :--- | :---: | :--- |
| **Blind Adversarial Level-3 Miss Rate** | `0%` (post-V1, deferred per Decision 09) | Fresh blind adversarial eval runs (`eval/blind_*.json`, post-V1, deferred per Decision 09) |
| **Un-locked Escaped Defect Classes / Sprint** | `0` | PR Compound Engineering reflections + post-merge bugs |
| **Active / Expired `HARD_LOCK` Waivers** | `<= 2` active, `0` expired | `PROTECTED_FILES_LOCK.json` (`test_docs_and_locks.py`) |
| **CI Drift & Parity Gate Pass Rate** | `100%` before merge | `.github/workflows/ci.yml` (`ruff`, `mypy`, `pytest`) |
| **Clinical Red-Line & PII Violations** | `0` (`pii_leak = False`) | `clinex_ai.schemas` runtime checks + `telemetry_events` |

---

## 5. Human-Readable Naming Standard

All new branches, commits, and documentation files must be readable in plain English without looking up internal project codes:

- **Branches:** `<category>/<plain-english-goal>` (e.g., `feature/hybrid-triage-guardrails`, `fix/docker-data-paths`); ban cryptic codes (`phase-a`, `phase-2-5`, `p0`, `p1`).
- **Commits:** `<type>(<plain-scope>): <clear human-readable summary>`; never put cryptic codes (`P0-A01`, `P1-A10`, `ADR-007R`) as the subject headline (optional in body only).
- **Documents:** self-explanatory English filenames without cryptic codes or undefined abbreviations (`ADR`, `SSOT`, `L3`, `phase_a`, `p0_`, `p1_`); archived historical files live in `docs/archive/`.
