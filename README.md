# Starr Health Claims Copilot

An AI-assisted, **India data-residency compliant** health insurance claims adjudication copilot built for **Starr Health** (40,000 claims/month). Combines an async OCR ingestion pipeline with source-page provenance, a **strictly deterministic date-versioned rules engine** (`2026-v1` and M7 `2027-v2`), grounded policy-clause reasoning, 4-signal fraud detection, an officer workbench with overrides and audit trail, and an idempotent **SOAP 1.1 core adapter**.

> **Live architecture & trade-offs**: See [ARCHITECTURE.md](ARCHITECTURE.md)  
> **M7 change request details & rollout**: See [CHANGELOG.md](CHANGELOG.md)

---

## Feature Status

| Requirement | Status | Implementation |
|---|---|---|
| **M1** Discovery, architecture & rollout | ✅ Complete | 5-officer pilot, metrics, risks, India residency in `ARCHITECTURE.md` |
| **M2** Async ingestion pipeline | ✅ Complete | Multi-file upload, PyMuPDF + OpenCV + local Tesseract OCR, page classification, dHash dedup, retries & progress bar (`app/ingestion.py`, `app/pipeline.py`) |
| **M3** Adjudication engine + citations | ✅ Complete | Deterministic rules (`4.1`, `4.2`, `4.3`, `5.1`, `5.2`, `3.1`, `3.2`, `6.1`, `6.2`, `1.3`) + grounded clause citations (`app/rules.py`, `app/llm.py`) |
| **M4** Fraud & quality signals | ✅ Complete | `duplicate_bill` (bill no + patient/date/total + perceptual dHash), `impossible_dates`, `total_mismatch`, `name_age_mismatch` (`app/fraud.py`) |
| **M5** Officer workbench | ✅ Complete | Queue, KPIs, clickable `[p.N]` source-page viewer, network override, approve/override with mandatory reason, turnaround metrics (`static/`) |
| **M6** Legacy SOAP core adapter | ✅ Complete | SOAP 1.1 XML, session cache, proactive refresh, `SESSION_EXPIRED` re-login, `SYSTEM_BUSY` retry/backoff, idempotent `RequestId`, status reconciliation (`app/soap_client.py`) |
| **M7** Change request (1 Jan 2027) | ✅ Complete | Date-versioned rules engine (`2026-v1` vs `2027-v2`), **day-care claim type** (room-rent waived, 5.1/3.1/3.2/4.3/6.1/6.2 retained), **non-network 15% co-pay** stacked & capped at 30%, `"claim_type"` in test hook |
| **G1** Reproducible evals | ✅ Complete | `evals/run_evals.py` covering `gold_set_20.json` + 6 M7 test cases |
| **G2** Immutable audit trail | ✅ Complete | Per-claim and global audit log of automated steps, human overrides, and SOAP calls |
| **Bonus** Grounded single-claim chat | ✅ Complete | `POST /api/claims/{claim_id}/chat` + Claim Chat tab in workbench |
| **Bonus** Docker Compose on-prem | ✅ Complete | `Dockerfile` + `docker-compose.yml` with `tesseract-ocr-hin` Hindi pack |
| **Bonus** Hindi OCR support | ✅ Ready | Auto-activates `eng+hin` when Hindi tessdata is installed (included in Docker image) |

---

## Quick Start

### 1. Local Development (Python 3.11+)

```bash
# Install dependencies (also install Tesseract OCR on host OS)
pip install -r requirements.txt

# Configure environment
cp .env.example .env

# Run unit & API contract tests
pytest tests/test_all.py -v

# Start server
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** in your browser.

### 2. Docker Compose (On-Prem / India Region, includes Hindi OCR)

```bash
docker compose up --build
```

---

## Test Logins (Officer Workbench)

| Username | Password | Role |
|---|---|---|
| `officer` | `starr-officer-2026` | Claims Officer (review, set network, approve/override, SOAP push) |
| `senior` | `starr-senior-2026` | Senior Claims Officer |
| `admin` | `starr-admin-2026` | Ops Admin |
| `auditor` | `starr-audit-2026` | IRDAI Auditor (read-only audit inspection) |

The sign-in modal also includes one-click quick-fill buttons for evaluators.

---

## Required Automated Test Hook (Exact Contract)

Enabled via environment flag `ENABLE_EVAL_HOOK=true`:

- **`POST /api/eval/claims`**
  ```json
  {
    "claim_id": "TEST-001",
    "policy_number": "STH2400074",
    "files": ["https://.../scan_01.pdf", "https://.../bill.jpg"],
    "network": false
  }
  ```
  Returns:
  ```json
  { "status_url": "https://<host>/api/eval/claims/<job_id>" }
  ```

- **`GET /api/eval/claims/<job_id>`**
  Returns:
  ```json
  {
    "status": "ready",
    "result": {
      "decision": "partial",
      "payable_amount": 35000,
      "claim_type": "inpatient",
      "fields": {
        "patient_name": "...",
        "admission_date": "2027-01-10",
        "discharge_date": "2027-01-13",
        "diagnosis": "Pneumonia",
        "total_billed": 50500
      },
      "fraud_flags": []
    }
  }
  ```
  *(All existing keys kept verbatim; `"claim_type": "inpatient" | "daycare"` added per M7.)*

---

## Environment Variables (`.env.example`)

Key flags:
- `SOAP_URL` — defaults to `https://d1zpa9eaxy19y4.cloudfront.net/core` (`sandbox` / `starr-sandbox`)
- `ENABLE_EVAL_HOOK` — `true` (must stay `true` for automated scoring)
- `LOCAL_ONLY_PROCESSING` — `true` (default; keeps all PHI inside host/India region)
- `LLM_PROVIDER` — `none` (default) | `openai` | `gemini` (optional narrative polish only; never computes money)
- `JWT_SECRET` — override with a strong random secret in production

---

## Evaluation Results — Before vs After M7

Reproducible command:
```bash
# Before M7 (forced 2026-v1 baseline)
python evals/run_evals.py --label before-v1 --limit 20 --baseline-v1

# After M7 (date-versioned 2026-v1 + 2027-v2)
python evals/run_evals.py --label after-2027-v2 --limit 20
```

### Gold Set (20 real scanned PDFs + phone photos)

| Metric | Before M7 (`2026-v1`) | After M7 (`2026-v1` + `2027-v2`) |
|---|---:|---:|
| Payable Exact Match (±₹10) | **100.0% (20/20)** | **100.0% (20/20)** |
| Payable MAE (₹) | **₹0.1** | **₹0.1** |
| Decision Accuracy | **95.0% (19/20)** | **95.0% (19/20)** |
| Macro Field-Level F1 | **98.0%** | **98.0%** |
| — `patient_name` F1 | 100.0% | 100.0% |
| — `admission_date` F1 | 100.0% | 100.0% |
| — `discharge_date` F1 | 95.0% | 95.0% |
| — `diagnosis` F1 | 100.0% | 100.0% |
| — `total_billed` F1 | 95.0% | 95.0% |
| Planted fraud caught (`CLM008`, `CLM016`) | 2/2 | 2/2 |
| Avg latency (rules + fraud) | ~4 ms | ~4 ms |
| Avg cost per claim | **₹0.00** | **₹0.00** |

*Note: On `CLM013`, payable amount matches exactly (₹24,000, ₹0 error), and a scan speck in `15,000.00` caused Tesseract to read `15,900.00`, triggering an honest `total_mismatch` query for officer review.*

### New M7 Test Cases (6 cases: day-care, non-network, both, 1 Jan 2027 cut-off)

| Case | Scenario | Before (`2026-v1`) | After (`2027-v2` date-versioned) |
|---|---|---:|---:|
| `M7-01` | Day-care cataract (`2027-01-10`, Senior, net=true) | FAIL (v1, inpatient) | **PASS** (₹24,000, daycare) |
| `M7-02` | Same-day lithotripsy (`2027-02-15`, Smart, net=true) | FAIL (₹26,500 vs ₹49,000) | **PASS** (₹49,000, daycare) |
| `M7-03` | Non-network Senior (brief example: 20%+15% cap 30%) | FAIL (₹40,000 vs ₹35,000) | **PASS** (₹35,000, inpatient) |
| `M7-04` | Non-network Smart age 65 (10%+15% = 25%) | FAIL (₹54,000 vs ₹45,000) | **PASS** (₹45,000, inpatient) |
| `M7-05` | **Both**: Day-care chemo + non-network (Family) | FAIL (₹52,000 vs ₹51,000) | **PASS** (₹51,000, daycare) |
| `M7-06` | Pre-cutoff boundary (`2026-12-31`, Senior, net=false) | PASS (₹24,000, v1) | **PASS** (₹24,000, v1) |
| **Summary** | **Suite Pass Rate / MAE** | **1/6 (16.7%) · ₹6,250 MAE** | **6/6 (100%) · ₹0.0 MAE** |

---

## AI Usage Log

- Used **AI coding assistance** (Antigravity) to scaffold the FastAPI server, SQLite schema, deterministic rules engine, SOAP 1.1 adapter, OCR pipeline, officer workbench UI, unit tests, eval harness, and documentation.
- **Verified directly**: Live SOAP sandbox `Login` and `GetPolicy` wire format against `https://d1zpa9eaxy19y4.cloudfront.net/core`, actual OCR output on scanned PDFs (`CLM001`–`CLM020`), visual inspection of `CLM013/scan_05.pdf`, all 12 pytest tests, and full before/after benchmark runs on `gold_set_20.json` + 6 M7 test cases.
- **Runtime AI design**: Zero rupee calculations are delegated to an LLM. Local Tesseract OCR and deterministic rules run fully offline at ₹0/claim with India data residency preserved.
