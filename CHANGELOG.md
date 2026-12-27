# Changelog

All notable changes to the **Starr Health Claims Copilot** are documented here.

## [2.0.0] — 2026-12-26 (M7 Change Request)

### Added
- **Date-versioned deterministic rules engine** (`app/rules.py`):
  - `resolve_rules_version(admission_date)` routes claims with `admission_date < 2027-01-01` to `2026-v1` (unchanged policy rules) and claims with `admission_date >= 2027-01-01` to `2027-v2`.
  - Persists `rules_version` and full adjudication snapshot on every claim record so in-flight or already-decided queue items are never silently mutated when rules evolve.
- **New claim type: Day-Care Procedures (`2027-v2`, Clause 1.1 amendment)**:
  - Classifies a claim as `daycare` when the discharge summary says `"day care"` / `"day-care"` OR when admission and discharge fall on the same date.
  - Waives room-rent capping (Clause 4.1) and proportionate deduction (Clause 4.2) for day-care claims.
  - Continues to enforce non-payable items (Clause 5.1), waiting periods (Clauses 3.1 & 3.2), cataract sub-limit (Clause 4.3), and co-pays (Clauses 6.1 & 6.2).
  - Surfaces `claim_type` in the officer workbench (badge + filter + detail banner), in the decision reason text, and in the `/api/eval/claims/{job_id}` test hook response (`"claim_type": "inpatient" | "daycare"`).
- **New co-pay rule: Non-Network Hospital (`2027-v2`, Clause 6.2 amendment)**:
  - Consumes `"network": true | false` sent by the test hook and lets officers set or update network status when unknown in the workbench (with instant deterministic re-adjudication and audit trail logging).
  - Applies a **15% non-network co-pay** after all other deductions and sub-limits, stacked on top of Clause 6.1 age/plan co-pay (Smart 10% at 61+, Senior 20%, Family 0%), **capped at 30% total co-pay**.
- **Tests & Evals**:
  - Added unit tests in `tests/test_all.py` verifying the `2027-01-01` cut-off boundary, day-care waiver & retained deductions, non-network co-pay & 30% cap (including the Senior ₹50,000 → ₹35,000 brief example), combined day-care + non-network claims, and the exact test hook schema.
  - Added 6 new M7 cases (`M7-01` through `M7-06`) in `evals/run_evals.py` and re-ran before (`2026-v1` baseline) vs after (`2026-v1` + `2027-v2` date-versioned) benchmarks.

### Why
Starr Health approved two policy changes effective for admissions on or after **1 January 2027**. Because claims admitted before that date remain governed by the prior wording, all logic lives strictly in the deterministic rules engine (never in an LLM prompt) and is versioned by `admission_date`.

### Rollout Without Breaking In-Flight Queue
1. **Zero destructive migration**: Both `2026-v1` and `2027-v2` live side-by-side inside `app/rules.py`; no existing claim rows are deleted or recomputed automatically.
2. **Version pinned at adjudication time**: Every claim records its `rules_version` (`2026-v1` or `2027-v2`) and full line-item snapshot in SQLite (`adjudication_json`). Re-opening or auditing an older claim reads its immutable snapshot.
3. **Backward-compatible API contract**: The eval test hook keeps every existing key intact and only adds `"claim_type": "inpatient" | "daycare"`. Optional `"network": null` defaults safely to unknown without breaking callers.
4. **Officer safety valve**: Unknown network status never silently charges or waives 15%; officers can explicitly set network status in the workbench, which logs a `claim_readjudicated` event in the immutable audit trail.

## [1.0.0] — 2026-12-25
- Initial deployment: FastAPI async queue, PyMuPDF + Tesseract OCR ingestion with page classification and source provenance, deterministic adjudication (`2026-v1`), 4-signal fraud detector (Clause 7.4), officer workbench UI with overrides & grounded claim chat, legacy SOAP 1.1 adapter with session caching/retries/idempotency, audit trail, eval harness, and Docker Compose on-prem packaging.
