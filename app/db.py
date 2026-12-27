"""SQLite database layer (WAL mode) for claims, documents, audit log, queue, and SOAP sync."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.config import settings

_LOCK = threading.RLock()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_password(password: str, salt: str = "starr-health-v1") -> str:
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        100_000,
    ).hex()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('officer', 'senior_officer', 'admin', 'auditor')),
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS claims (
    claim_id TEXT PRIMARY KEY,
    policy_number TEXT,
    source TEXT NOT NULL DEFAULT 'upload', -- upload | eval_hook | dataset
    status TEXT NOT NULL DEFAULT 'queued', -- queued | processing | ready | failed
    progress INTEGER NOT NULL DEFAULT 0,
    progress_stage TEXT,
    error_message TEXT,
    retry_count INTEGER NOT NULL DEFAULT 0,

    -- Policy / context inputs
    network INTEGER, -- 1=true, 0=false, NULL=unknown
    policy_json TEXT, -- cached SOAP policy snapshot

    -- Adjudication output
    rules_version TEXT, -- 2026-v1 | 2027-v2
    claim_type TEXT, -- inpatient | daycare
    decision TEXT, -- approve | partial | reject | query
    payable_amount REAL,
    total_billed REAL,
    decision_reason TEXT,
    policy_clauses_json TEXT,
    adjudication_json TEXT, -- full deterministic line-item breakdown + citations
    llm_reasoning TEXT,

    -- Extracted fields summary
    fields_json TEXT,
    fraud_flags_json TEXT,
    fraud_details_json TEXT,

    -- Officer decision / override
    officer_decision TEXT,
    officer_payable_amount REAL,
    officer_reason TEXT,
    officer_username TEXT,
    decided_at TEXT,

    -- Timestamps & metrics
    latency_ms_json TEXT,
    cost_inr REAL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    ready_at TEXT
);

CREATE TABLE IF NOT EXISTS eval_jobs (
    job_id TEXT PRIMARY KEY,
    claim_id TEXT NOT NULL,
    policy_number TEXT,
    network INTEGER,
    files_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued', -- queued | processing | ready | failed
    error_message TEXT,
    result_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(claim_id) REFERENCES claims(claim_id)
);

CREATE TABLE IF NOT EXISTS claim_documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    original_url TEXT,
    local_path TEXT NOT NULL,
    mime_type TEXT,
    file_size INTEGER,
    sha256 TEXT,
    page_count INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    UNIQUE(claim_id, filename),
    FOREIGN KEY(claim_id) REFERENCES claims(claim_id)
);

CREATE TABLE IF NOT EXISTS claim_pages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id TEXT NOT NULL,
    document_id INTEGER NOT NULL,
    filename TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    doc_type TEXT NOT NULL DEFAULT 'other', -- bill | discharge | prescription | id | lab_report | other
    doc_type_confidence REAL DEFAULT 0.0,
    ocr_engine TEXT,
    ocr_text TEXT,
    ocr_confidence REAL DEFAULT 0.0,
    phash TEXT, -- perceptual dHash for duplicate detection
    image_path TEXT,
    extracted_json TEXT,
    is_duplicate INTEGER DEFAULT 0,
    duplicate_of TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(claim_id) REFERENCES claims(claim_id),
    FOREIGN KEY(document_id) REFERENCES claim_documents(id)
);

CREATE TABLE IF NOT EXISTS bill_fingerprints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id TEXT NOT NULL,
    document_id INTEGER,
    filename TEXT,
    hospital_norm TEXT,
    bill_number_norm TEXT,
    patient_norm TEXT,
    admission_date TEXT,
    total_billed REAL,
    phash TEXT,
    content_hash TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(claim_id) REFERENCES claims(claim_id)
);

CREATE TABLE IF NOT EXISTS soap_submissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id TEXT NOT NULL,
    request_id TEXT UNIQUE NOT NULL,
    decision TEXT NOT NULL,
    payable_amount REAL NOT NULL,
    remarks TEXT,
    reference_number TEXT,
    status TEXT NOT NULL, -- pending | submitted | failed | reconciled
    response_json TEXT,
    error_message TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(claim_id) REFERENCES claims(claim_id)
);

CREATE TABLE IF NOT EXISTS policy_cache (
    policy_number TEXT PRIMARY KEY,
    policy_json TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'soap', -- soap | mock
    fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id TEXT,
    actor TEXT NOT NULL, -- system | soap_adapter | officer:<user>
    actor_type TEXT NOT NULL DEFAULT 'system', -- system | human | integration
    action TEXT NOT NULL,
    details_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    citations_json TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(claim_id) REFERENCES claims(claim_id)
);

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    results_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pages_claim ON claim_pages(claim_id);
CREATE INDEX IF NOT EXISTS idx_pages_phash ON claim_pages(phash);
CREATE INDEX IF NOT EXISTS idx_bill_fp_claim ON bill_fingerprints(claim_id);
CREATE INDEX IF NOT EXISTS idx_bill_fp_key ON bill_fingerprints(hospital_norm, bill_number_norm);
CREATE INDEX IF NOT EXISTS idx_audit_claim ON audit_log(claim_id);
CREATE INDEX IF NOT EXISTS idx_claims_status ON claims(status);
CREATE INDEX IF NOT EXISTS idx_soap_claim ON soap_submissions(claim_id);
"""


def get_db_path() -> Path:
    return settings.DB_PATH


@contextmanager
def get_conn(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    path = db_path or get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        conn = sqlite3.connect(str(path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def init_db(db_path: Path | None = None) -> None:
    with get_conn(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        # Seed default officer & admin logins for the workbench
        default_users = [
            ("officer", "Priya Sharma (Claims Officer)", "officer", "starr-officer-2026"),
            ("senior", "Rajesh Verma (Senior Officer)", "senior_officer", "starr-senior-2026"),
            ("admin", "Ananya Iyer (Ops Admin)", "admin", "starr-admin-2026"),
            ("auditor", "Vikram Nair (IRDAI Auditor)", "auditor", "starr-audit-2026"),
        ]
        now = utc_now()
        for username, full_name, role, pw in default_users:
            conn.execute(
                """
                INSERT OR IGNORE INTO users (username, full_name, role, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (username, full_name, role, hash_password(pw), now),
            )


def log_audit(
    claim_id: str | None,
    actor: str,
    action: str,
    details: dict[str, Any] | None = None,
    actor_type: str = "system",
    db_path: Path | None = None,
) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO audit_log (claim_id, actor, actor_type, action, details_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                claim_id,
                actor,
                actor_type,
                action,
                json.dumps(details or {}, ensure_ascii=False),
                utc_now(),
            ),
        )


def json_loads(val: str | None, default: Any = None) -> Any:
    if not val:
        return default
    try:
        return json.loads(val)
    except Exception:
        return default
