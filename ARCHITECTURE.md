# Architecture — Starr Health Claims Copilot

Starr Health processes ~40,000 claims/month with a 4-day turnaround target. This system pairs **local OCR & structured extraction** with a **strictly deterministic, date-versioned adjudication rules engine**, grounded **policy clause reasoning**, a **4-signal fraud detector**, an **officer workbench**, and an **idempotent SOAP 1.1 core adapter** — engineered for **India data residency** and **zero-downtime policy changes**.

---

## 1. High-Level System Architecture

```mermaid
flowchart LR
    U["Officer Workbench UI<br/>(HTML/CSS/JS)"] --> API["FastAPI Server<br/>(Auth, Queue, Upload, Chat)"]
    EVAL["Automated Eval Harness<br/>POST /api/eval/claims"] --> API

    API --> Q["Async Worker Pool<br/>(FIFO Queue + Retries)"]
    Q --> ING["Document Ingestion<br/>PyMuPDF + OpenCV + Tesseract<br/>(eng + hin)"]
    ING --> CLS["Page Classifier & dHash Dedup<br/>(bill / discharge / id / lab / rx)"]
    CLS --> EXT["Structured Extractor<br/>(field-level provenance)"]

    EXT --> SOAP["SOAP 1.1 Core Adapter<br/>(Session Cache, Retry, Idempotency)"]
    SOAP <--> CORE["Starr Core Service<br/>(Legacy SOAP/XML)"]

    EXT --> FRD["Fraud & Quality Detector<br/>(Clause 7.4: 4 signals)"]
    SOAP --> RULE["Date-Versioned Rules Engine<br/>2026-v1 (< 2027-01-01)<br/>2027-v2 (>= 2027-01-01)"]
    FRD --> RULE
    RULE --> REASON["Clause Reasoning & Officer Chat<br/>(Grounded citations; zero math)"]

    REASON --> DB[("SQLite WAL Store<br/>Claims, Pages, Audit Log,<br/>SOAP Ledger, Fingerprints")]
    API <--> DB
```

### Core Components

| Layer | File | Responsibility |
|---|---|---|
| API & Auth | `app/main.py` | FastAPI endpoints, JWT auth, exact `/api/eval/claims` hook, static workbench serving |
| Async Queue | `app/pipeline.py` | `asyncio.Queue` worker pool with 2× retry backoff, progress tracking, orchestrator |
| Ingestion & OCR | `app/ingestion.py` | PyMuPDF rendering (180 DPI), OpenCV preprocessing, local Tesseract OCR (`eng`/`eng+hin`), dHash perceptual hashing, page classifier, structured extractors with provenance |
| Fraud Engine | `app/fraud.py` | Detects `duplicate_bill`, `impossible_dates`, `total_mismatch`, `name_age_mismatch` (Clause 7.4) |
| Rules Engine | `app/rules.py` | Pure deterministic Python math, date-versioned (`2026-v1` vs `2027-v2`), zero LLM math |
| Clause Reasoning & Chat | `app/llm.py` | Policy wording citations + grounded single-claim Q&A (offline deterministic synthesizer + optional OpenAI/Gemini when India residency permits) |
| SOAP Core Adapter | `app/soap_client.py` | SOAP 1.1 XML envelopes, thread-safe token caching, proactive refresh, `SESSION_EXPIRED` re-login, `SYSTEM_BUSY` exponential backoff, idempotent `RequestId`, SQLite `policy_cache` |
| Persistence | `app/db.py` | SQLite (WAL mode) with foreign keys, immutable `audit_log`, `bill_fingerprints`, `soap_submissions`, `eval_jobs` |
| Workbench UI | `static/` | Single-page clinical desk: queue, KPIs, split-pane claim view, clickable `[p.N]` source viewer, network override, audit timeline, grounded chat, evals dashboard |

---

## 2. Data Model (SQLite WAL)

```mermaid
erDiagram
    CLAIMS ||--o{ CLAIM_DOCUMENTS : has
    CLAIMS ||--o{ CLAIM_PAGES : contains
    CLAIMS ||--o{ BILL_FINGERPRINTS : indexes
    CLAIMS ||--o{ SOAP_SUBMISSIONS : syncs
    CLAIMS ||--o{ AUDIT_LOG : records
    CLAIMS ||--o{ CHAT_MESSAGES : logs
    CLAIMS ||--o{ EVAL_JOBS : tracks

    CLAIMS {
        text claim_id PK
        text policy_number
        text status "queued|processing|ready|failed"
        int network "1=network, 0=non-network, NULL=unknown"
        text rules_version "2026-v1|2027-v2"
        text claim_type "inpatient|daycare"
        text decision "approve|partial|reject|query"
        real payable_amount
        real total_billed
        text adjudication_json "immutable rule snapshot"
        text fields_json "extracted fields + provenance"
        text fraud_flags_json
        text officer_decision
        real officer_payable_amount
        text officer_reason
    }
    CLAIM_PAGES {
        int id PK
        text claim_id FK
        text filename
        int page_number
        text doc_type
        real ocr_confidence
        text phash "64-bit dHash"
        int is_duplicate
        text extracted_json
    }
    SOAP_SUBMISSIONS {
        int id PK
        text claim_id FK
        text request_id UK "idempotency key"
        text reference_number
        text status "pending|submitted|reconciled|failed"
        int attempts
    }
    BILL_FINGERPRINTS {
        int id PK
        text claim_id FK
        text hospital_norm
        text bill_number_norm
        text patient_norm
        text admission_date
        real total_billed
        text phash
    }
    AUDIT_LOG {
        int id PK
        text claim_id FK
        text actor "system|soap_adapter|officer:<user>"
        text actor_type
        text action
        text details_json
        text created_at
    }
```

---

## 3. Legacy SOAP Core Adapter Sequence

```mermaid
sequenceDiagram
    participant W as Worker / Officer UI
    participant A as StarrSoapClient
    participant DB as SQLite Ledger & Cache
    participant S as Starr SOAP Core (/core)

    W->>A: get_policy(policy_number)
    A->>DB: check policy_cache
    alt Cache Hit
        DB-->>A: Policy snapshot (3-10ms)
    else Cache Miss
        A->>A: ensure valid SessionToken (< 240s, < 22 calls)
        A->>S: POST Login (if needed)
        S-->>A: SessionToken
        A->>S: POST GetPolicy
        alt SESSION_EXPIRED Fault
            A->>S: POST Login (force refresh)
            A->>S: Retry GetPolicy
        else SYSTEM_BUSY / Timeout / 5xx
            A->>S: Exponential backoff retry (up to 3x)
        end
        S-->>A: Policy XML
        A->>DB: cache policy + log_audit
    end

    W->>A: submit_claim_decision(claim_id, decision, payable, remarks)
    A->>A: request_id = sha256(claim_id:decision:payable:rev)
    A->>DB: check soap_submissions(request_id)
    alt Already submitted/reconciled
        DB-->>A: Return existing ReferenceNumber (idempotent replay)
    else New request
        A->>S: POST SubmitClaimDecision (with RequestId)
        S-->>A: ReferenceNumber, Status
        A->>DB: update ledger + log_audit
    end
```

---

## 4. M1 Discovery, Pilot & Rollout Plan

### 5-Officer Pilot (Weeks 1–2)
- **Cohort**: 5 experienced claims officers covering Smart Health, Family Floater, and Senior Care desks (~500 claims/week shadow + assisted mode).
- **Week 1 (Shadow Mode)**: Copilot runs alongside officers without pushing to SOAP. Compare copilot payable amount & fraud flags against officer final decisions. Target: ≥ 90% decision agreement and ≤ 2% MAE before enabling writes.
- **Week 2 (Human-in-the-Loop Assisted Mode)**: Officers review source-linked cards, approve or override with mandatory reason, and push decisions idempotently to SOAP.
- **Scale Phase (Weeks 3–6)**: Gradually expand queue share (10% → 30% → 100% of routine bills) while keeping `query`, high-value (> ₹2L), and fraud-flagged claims mandatory senior-officer sign-off.

### Success Metrics
- **Turnaround time (TAT)**: Reduce median TAT from **4 days (96 hrs)** to **< 4 hours** for clean claims and **< 24 hours** for queried claims.
- **Financial accuracy**: Payable amount exact match rate and MAE (₹) on weekly random audit sample (2% of decided claims).
- **Fraud recall & precision**: Catch rate on seeded test claims (duplicate bills, altered totals, impossible dates) vs false-positive query rate (< 5% target).
- **Officer adoption**: Override rate & time-per-claim in workbench (target: < 4 min/claim vs ~25 min manual reading).
- **Unit economics**: ₹ cost per claim (currently **₹0.00/claim** with local Tesseract OCR + deterministic rules).

### Key Risks & Mitigations
| Risk | Impact | Mitigation |
|---|---|---|
| OCR misread on faded/handwritten scans | Wrong line item or false `total_mismatch` | Dual-pass OCR (grayscale + adaptive threshold), confidence scores surfaced in UI, mandatory officer review when `total_mismatch` or low OCR confidence (< 65%) |
| SOAP core latency (2–6s) / expiring sessions | Queue stalls or duplicate payouts | SQLite `policy_cache`, proactive token refresh before 5m/25 calls, `SESSION_EXPIRED` auto re-login, deterministic `RequestId` idempotency |
| Mid-week policy change (M7) breaking in-flight claims | Retroactive mis-adjudication | Rules versioned by `admission_date` (`2026-v1` vs `2027-v2`) with immutable stored adjudication snapshots |
| External LLM PHI leakage | IRDAI / DPDP compliance violation | `LOCAL_ONLY_PROCESSING=true` by default; zero claim PHI leaves the host/India region |

### India Data Residency Approach
- **Default architecture**: 100% on-prem / India-region (`ap-south-1`, Mumbai) self-contained deployment via Docker Compose.
- **OCR & Reasoning**: Runs locally using Tesseract (`eng+hin`) + deterministic rule engine + local grounded Q&A synthesizer. **No patient data leaves India.**
- **Optional LLM flag**: External providers (`OPENAI_API_KEY` / `GEMINI_API_KEY`) are strictly gated behind `LOCAL_ONLY_PROCESSING=false` and `LLM_PROVIDER != "none"`. Production deploys either stay local-only or point to an India-region private endpoint (e.g., Vertex AI `asia-south1` / Azure OpenAI Central India).
- **Data security**: PBKDF2-SHA256 password hashing, JWT session tokens, TLS at reverse proxy, immutable audit trail for IRDAI inspection.

---

## 5. Design Trade-Offs (Walkthrough Prep)

### 1. What we kept OUT of the LLM — and why
- **Every rupee calculation** (non-payables Clause 5.1, room-rent capping 4.1, proportionate deduction ratio 4.2, cataract sub-limits 4.3, waiting periods 3.1/3.2, age co-pay 6.1, non-network co-pay 6.2 & 30% cap).
- **Date-version routing** (`admission_date < 2027-01-01` vs `>= 2027-01-01`) and **day-care classification**.
- **All 4 fraud flags** (`duplicate_bill`, `impossible_dates`, `total_mismatch`, `name_age_mismatch`).
- **Why**: Financial settlement requires **auditability, repeatability, and zero hallucination**. An insurer facing IRDAI audits cannot explain a ₹12,000 variance as "LLM sampling temperature." Deterministic code passes unit tests 100% of the time and costs ₹0 per claim.

### 2. How an officer can trust a number
- **Source provenance on every field**: Clicking `[p.1 · bill]` or any line-item row jumps straight to the original rendered scan image.
- **Line-by-line math table**: Every single line shows `Billed → Deduction → Payable → Policy Clause → Reason`.
- **Policy clause citations**: Decision reasoning quotes exact clauses (e.g., `Clause 4.1`, `Clause 4.2`, `Clause 4.3`, `Clause 5.1`, `Clause 6.1`, `Clause 6.2`, `Clause 7.4`).
- **Human override & audit trail**: Officers can override any decision or payable amount with a mandatory reason; both the system recommendation and the human override are permanently logged.

### 3. How we rolled out M7 without breaking claims already in the queue
- **Side-by-side versions**: `app/rules.py` hosts both `2026-v1` and `2027-v2`, selected deterministically via `resolve_rules_version(admission_date)`.
- **Immutable claim snapshots**: Every processed claim persists `rules_version` and `adjudication_json`. Pre-2027 claims already sitting in the queue stay on `2026-v1` even if re-opened or reconciled after rollout.
- **Backward-compatible API contract**: The eval test hook kept every existing key unchanged and only added `"claim_type": "inpatient" | "daycare"`.
- **Unknown hospital network fallback**: When `network` is unknown (`null`), the UI lets the officer set `Network` or `Non-Network` and click **Re-adjudicate**, recording an audited event rather than guessing.
