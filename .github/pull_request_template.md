## Summary

- **Owned Role (1-7):**
- **Scope / Motivation:**

## Compound Engineering Reflection (Required)

1. **Error Class & Permanent Lock:** What error class did this change expose or prevent, and what automated test, schema invariant, or static check guarantees it cannot recur?
2. **Rejected Paths:** Were any technical approaches tried and rejected? If yes, confirm they are logged with `Status: Rejected` in `docs/ARCHITECTURE_DECISIONS.md`.

## `HARD_LOCK` Waiver Check

- [ ] No `HARD_LOCK` files were modified, **OR**
- [ ] Approved `docs/PROTECTED_FILES_LOCK.json` Waiver attached (`waiver_id`, `paths`, `decision_ref`, `expires_on`): `N/A`

## Clinical, Naming & Privacy Safety Checklist

- [ ] Human-Readable Naming Standard followed (plain-English branch, commit subject, and doc filenames)
- [ ] `is_diagnosis = False` and `is_prescription = False` preserved
- [ ] `auto_modified_count == 0`, `requires_confirmation = True`, `patient_approved` invariants preserved
- [ ] `0` PII, `.env` secrets, or `data/raw_sources/` artifacts touched or logged
- [ ] `0` live paid API calls introduced in unit/CI tests

## CI Parity Verification

- [ ] `ruff check src tests eval`
- [ ] `mypy src tests eval`
- [ ] `pytest tests/test_docs_and_locks.py -q`
- [ ] `pytest -q`
