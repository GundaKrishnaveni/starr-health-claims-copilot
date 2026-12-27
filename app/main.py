"""FastAPI server for Starr Health Claims Copilot."""
from __future__ import annotations

import asyncio
import json
import mimetypes
import shutil
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import jwt
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import BASE_DIR, settings
from app.db import get_conn, hash_password, init_db, json_loads, log_audit, utc_now
from app.ingestion import compute_sha256
from app.llm import POLICY_CLAUSE_TEXT, answer_claim_chat
from app.pipeline import process_claim_sync, readjudicate_existing_claim, worker_pool
from app.soap_client import soap_client

STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)


def _create_token(username: str, role: str, full_name: str) -> str:
    payload = {
        "sub": username,
        "role": role,
        "name": full_name,
        "exp": datetime.now(timezone.utc) + timedelta(hours=settings.SESSION_HOURS),
    }
    return jwt.encode(payload, settings.JWT_SECRET, algorithm="HS256")


def _decode_token(token: str) -> dict[str, Any]:
    try:
        return jwt.decode(token, settings.JWT_SECRET, algorithms=["HS256"])
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail=f"Invalid or expired token: {exc}") from exc


def get_current_user(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Authentication required")
    token = authorization.split(" ", 1)[1].strip()
    return _decode_token(token)


def get_optional_user(authorization: str | None = Header(default=None)) -> dict[str, Any] | None:
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    try:
        return _decode_token(authorization.split(" ", 1)[1].strip())
    except HTTPException:
        return None


def _seed_demo_claims_if_empty() -> None:
    """Seed a small sample metadata indicator only if dataset exists (fast startup)."""
    # Actual OCR processing runs cleanly on upload / seed endpoint / eval hook.
    return


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    await worker_pool.start()
    yield
    await worker_pool.stop()


app = FastAPI(
    title=settings.APP_NAME,
    version="2.0.0",
    description="AI-assisted health insurance claims adjudication copilot with deterministic date-versioned rules, OCR provenance, fraud signals, and legacy SOAP core adapter.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Pydantic Models
# ---------------------------------------------------------------------------

class LoginRequest(BaseModel):
    username: str
    password: str


class EvalClaimRequest(BaseModel):
    claim_id: str
    policy_number: str | None = None
    files: list[str] = Field(default_factory=list)
    network: bool | None = None


class DecisionRequest(BaseModel):
    decision: str  # approve | partial | reject | query
    payable_amount: float
    reason: str
    network: bool | None = None
    push_to_soap: bool = False


class NetworkUpdateRequest(BaseModel):
    network: bool | None


class ChatRequest(BaseModel):
    question: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _serialize_claim_summary(row: Any) -> dict[str, Any]:
    fields = json_loads(row["fields_json"], {}) or {}
    fraud_flags = json_loads(row["fraud_flags_json"], []) or []
    timings = json_loads(row["latency_ms_json"], {}) or {}
    net_val = row["network"]
    return {
        "claim_id": row["claim_id"],
        "policy_number": row["policy_number"] or "",
        "source": row["source"],
        "status": row["status"],
        "progress": row["progress"],
        "progress_stage": row["progress_stage"] or "",
        "error_message": row["error_message"],
        "network": None if net_val is None else bool(net_val),
        "rules_version": row["rules_version"] or "",
        "claim_type": row["claim_type"] or "inpatient",
        "decision": row["decision"],
        "payable_amount": row["payable_amount"],
        "total_billed": row["total_billed"],
        "decision_reason": row["decision_reason"] or "",
        "policy_clauses": json_loads(row["policy_clauses_json"], []) or [],
        "patient_name": fields.get("patient_name", ""),
        "diagnosis": fields.get("diagnosis", ""),
        "admission_date": fields.get("admission_date", ""),
        "discharge_date": fields.get("discharge_date", ""),
        "hospital_name": fields.get("hospital_name", ""),
        "fraud_flags": fraud_flags,
        "officer_decision": row["officer_decision"],
        "officer_payable_amount": row["officer_payable_amount"],
        "officer_reason": row["officer_reason"],
        "officer_username": row["officer_username"],
        "decided_at": row["decided_at"],
        "latency_ms": timings.get("total_ms", 0),
        "cost_inr": row["cost_inr"] or 0.0,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "ready_at": row["ready_at"],
    }


def _serialize_claim_detail(row: Any, conn: Any) -> dict[str, Any]:
    summary = _serialize_claim_summary(row)
    pages = [
        {
            "id": p["id"],
            "filename": p["filename"],
            "page_number": p["page_number"],
            "doc_type": p["doc_type"],
            "doc_type_confidence": p["doc_type_confidence"],
            "ocr_engine": p["ocr_engine"],
            "ocr_confidence": p["ocr_confidence"],
            "ocr_text": p["ocr_text"],
            "is_duplicate": bool(p["is_duplicate"]),
            "duplicate_of": p["duplicate_of"],
            "image_url": f"/api/claims/{row['claim_id']}/pages/{p['id']}/image",
            "extracted": json_loads(p["extracted_json"], {}),
        }
        for p in conn.execute(
            "SELECT * FROM claim_pages WHERE claim_id = ? ORDER BY filename ASC, page_number ASC",
            (row["claim_id"],),
        ).fetchall()
    ]
    audits = [
        {
            "id": a["id"],
            "actor": a["actor"],
            "actor_type": a["actor_type"],
            "action": a["action"],
            "details": json_loads(a["details_json"], {}),
            "created_at": a["created_at"],
        }
        for a in conn.execute(
            "SELECT * FROM audit_log WHERE claim_id = ? ORDER BY id DESC LIMIT 100",
            (row["claim_id"],),
        ).fetchall()
    ]
    soap_rows = [
        {
            "request_id": s["request_id"],
            "decision": s["decision"],
            "payable_amount": s["payable_amount"],
            "reference_number": s["reference_number"],
            "status": s["status"],
            "error_message": s["error_message"],
            "attempts": s["attempts"],
            "created_at": s["created_at"],
            "updated_at": s["updated_at"],
        }
        for s in conn.execute(
            "SELECT * FROM soap_submissions WHERE claim_id = ? ORDER BY id DESC",
            (row["claim_id"],),
        ).fetchall()
    ]
    chat_rows = [
        {
            "role": c["role"],
            "content": c["content"],
            "citations": json_loads(c["citations_json"], []),
            "created_at": c["created_at"],
        }
        for c in conn.execute(
            "SELECT * FROM chat_messages WHERE claim_id = ? ORDER BY id ASC",
            (row["claim_id"],),
        ).fetchall()
    ]

    summary.update({
        "policy": json_loads(row["policy_json"], {}) or {},
        "fields": json_loads(row["fields_json"], {}) or {},
        "adjudication": json_loads(row["adjudication_json"], {}) or {},
        "llm_reasoning": row["llm_reasoning"] or "",
        "fraud_details": json_loads(row["fraud_details_json"], []) or [],
        "timings_ms": json_loads(row["latency_ms_json"], {}) or {},
        "pages": pages,
        "audit_log": audits,
        "soap_submissions": soap_rows,
        "chat_history": chat_rows,
    })
    return summary


# ---------------------------------------------------------------------------
# Root & Health
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def serve_index():
    idx = STATIC_DIR / "index.html"
    if idx.exists():
        return idx.read_text(encoding="utf-8")
    return HTMLResponse("<h1>Starr Health Claims Copilot API</h1><p>UI not built yet.</p>")


@app.get("/api/health")
def health_check():
    with get_conn() as conn:
        total = conn.execute("SELECT COUNT(*) FROM claims").fetchone()[0]
        queued = conn.execute("SELECT COUNT(*) FROM claims WHERE status IN ('queued','processing')").fetchone()[0]
    return {
        "status": "ok",
        "service": settings.APP_NAME,
        "version": "2.0.0",
        "rules_versions": ["2026-v1", "2027-v2"],
        "cutoff_date": "2027-01-01",
        "eval_hook_enabled": settings.ENABLE_EVAL_HOOK,
        "data_region": settings.DATA_REGION,
        "local_only_processing": settings.LOCAL_ONLY_PROCESSING,
        "soap_mock": settings.MOCK_SOAP,
        "total_claims": total,
        "in_flight_claims": queued,
    }


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

@app.post("/api/auth/login")
def login(body: LoginRequest):
    with get_conn() as conn:
        user = conn.execute(
            "SELECT username, full_name, role, password_hash FROM users WHERE username = ?",
            (body.username.strip().lower(),),
        ).fetchone()
    if not user or user["password_hash"] != hash_password(body.password):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = _create_token(user["username"], user["role"], user["full_name"])
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"username": user["username"], "full_name": user["full_name"], "role": user["role"]},
    }


@app.get("/api/auth/me")
def get_me(user: dict[str, Any] = Depends(get_current_user)):
    return {"username": user["sub"], "full_name": user["name"], "role": user["role"]}


# ---------------------------------------------------------------------------
# EXACT REQUIRED TEST HOOK (enable with ENABLE_EVAL_HOOK=true)
# ---------------------------------------------------------------------------

@app.post("/api/eval/claims")
async def eval_submit_claim(body: EvalClaimRequest, request: Request):
    if not settings.ENABLE_EVAL_HOOK:
        raise HTTPException(status_code=404, detail="Eval hook disabled")

    claim_id = body.claim_id.strip()
    if not claim_id:
        raise HTTPException(status_code=400, detail="claim_id is required")
    if not body.files:
        raise HTTPException(status_code=400, detail="files list cannot be empty")

    job_id = uuid.uuid4().hex
    now = utc_now()
    net_int = None if body.network is None else int(bool(body.network))

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO claims (claim_id, policy_number, source, status, progress, progress_stage, network, created_at, updated_at)
            VALUES (?, ?, 'eval_hook', 'queued', 0, 'Queued via eval hook', ?, ?, ?)
            ON CONFLICT(claim_id) DO UPDATE SET
                policy_number = COALESCE(NULLIF(excluded.policy_number, ''), claims.policy_number),
                status = 'queued',
                progress = 0,
                progress_stage = 'Re-queued via eval hook',
                error_message = NULL,
                network = excluded.network,
                updated_at = excluded.updated_at
            """,
            (claim_id, (body.policy_number or "").strip().upper(), net_int, now, now),
        )
        # Clear previous documents for clean re-run of same claim_id
        conn.execute("DELETE FROM claim_pages WHERE claim_id = ?", (claim_id,))
        conn.execute("DELETE FROM claim_documents WHERE claim_id = ?", (claim_id,))
        conn.execute(
            """
            INSERT INTO eval_jobs (job_id, claim_id, policy_number, network, files_json, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)
            """,
            (job_id, claim_id, (body.policy_number or "").strip().upper(), net_int, json.dumps(body.files), now, now),
        )

    await worker_pool.enqueue({
        "claim_id": claim_id,
        "policy_number": (body.policy_number or "").strip().upper() or None,
        "file_urls": body.files,
        "network": body.network,
        "job_id": job_id,
    })

    # Build proxy-aware status_url so automated clients can GET it directly
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    status_url = f"{proto}://{host}/api/eval/claims/{job_id}"
    return {"status_url": status_url}


@app.get("/api/eval/claims/{job_id}")
def eval_get_status(job_id: str):
    if not settings.ENABLE_EVAL_HOOK:
        raise HTTPException(status_code=404, detail="Eval hook disabled")

    with get_conn() as conn:
        row = conn.execute("SELECT * FROM eval_jobs WHERE job_id = ?", (job_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Eval job not found")

    status = row["status"]
    resp: dict[str, Any] = {"status": status}
    if status == "ready" and row["result_json"]:
        resp["result"] = json_loads(row["result_json"], {})
    elif status == "failed":
        resp["error"] = row["error_message"] or "Processing failed"
    return resp


# ---------------------------------------------------------------------------
# Claims Queue, Upload & Detail
# ---------------------------------------------------------------------------

@app.get("/api/claims")
def list_claims(
    status: str | None = None,
    decision: str | None = None,
    claim_type: str | None = None,
    rules_version: str | None = None,
    fraud_only: bool = False,
    q: str | None = None,
):
    sql = "SELECT * FROM claims WHERE 1=1"
    params: list[Any] = []
    if status:
        sql += " AND status = ?"
        params.append(status)
    if decision:
        sql += " AND (COALESCE(officer_decision, decision) = ?)"
        params.append(decision)
    if claim_type:
        sql += " AND claim_type = ?"
        params.append(claim_type)
    if rules_version:
        sql += " AND rules_version = ?"
        params.append(rules_version)
    if fraud_only:
        sql += " AND fraud_flags_json IS NOT NULL AND fraud_flags_json != '[]'"
    sql += " ORDER BY updated_at DESC LIMIT 200"

    with get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
    items = [_serialize_claim_summary(r) for r in rows]
    if q:
        ql = q.lower()
        items = [
            it for it in items
            if ql in it["claim_id"].lower()
            or ql in it["policy_number"].lower()
            or ql in it["patient_name"].lower()
            or ql in it["diagnosis"].lower()
        ]
    return {"claims": items, "total": len(items)}


@app.post("/api/claims/upload")
async def upload_claim(
    files: list[UploadFile] = File(...),
    policy_number: str = Form(""),
    claim_id: str = Form(""),
    network: str = Form("unknown"),
    user: dict[str, Any] | None = Depends(get_optional_user),
):
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one file")

    cid = claim_id.strip().upper() or f"CLM-{uuid.uuid4().hex[:6].upper()}"
    net_val: bool | None
    if network.lower() in ("true", "1", "yes", "network"):
        net_val = True
    elif network.lower() in ("false", "0", "no", "non-network", "non_network"):
        net_val = False
    else:
        net_val = None

    claim_dir = settings.UPLOADS_DIR / cid
    claim_dir.mkdir(parents=True, exist_ok=True)
    now = utc_now()
    actor = f"officer:{user['sub']}" if user else "officer:guest"

    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO claims
            (claim_id, policy_number, source, status, progress, progress_stage, network, created_at, updated_at)
            VALUES (?, ?, 'upload', 'queued', 0, 'Queued for OCR & adjudication', ?, ?, ?)
            """,
            (cid, policy_number.strip().upper(), None if net_val is None else int(net_val), now, now),
        )
        conn.execute("DELETE FROM claim_pages WHERE claim_id = ?", (cid,))
        conn.execute("DELETE FROM claim_documents WHERE claim_id = ?", (cid,))

        for f in files:
            safe_name = "".join(c for c in (f.filename or "upload.bin") if c.isalnum() or c in "._-")
            dest = claim_dir / safe_name
            content = await f.read()
            dest.write_bytes(content)
            sha = compute_sha256(dest)
            mime, _ = mimetypes.guess_type(dest.name)
            conn.execute(
                """
                INSERT OR REPLACE INTO claim_documents
                (claim_id, filename, local_path, mime_type, file_size, sha256, page_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (cid, dest.name, str(dest), mime or f.content_type or "application/octet-stream", len(content), sha, now),
            )

    log_audit(cid, actor, "claim_uploaded", {"files": [f.filename for f in files], "network": net_val}, actor_type="human")
    await worker_pool.enqueue({
        "claim_id": cid,
        "policy_number": policy_number.strip().upper() or None,
        "network": net_val,
    })
    return {"claim_id": cid, "status": "queued"}


@app.post("/api/claims/load-sample")
async def load_sample_claims(count: int = 8):
    """Queue sample claims from the local Starr claims pack (if present)."""
    idx_file = settings.DATASET_DIR / "claims_index.json"
    if not idx_file.exists():
        raise HTTPException(status_code=404, detail="Claims dataset not found in data/starr_claims_v1")
    all_claims = json.loads(idx_file.read_text(encoding="utf-8"))
    queued = []
    now = utc_now()
    for entry in all_claims[: max(1, min(count, 20))]:
        cid = entry["claim_id"]
        with get_conn() as conn:
            exists = conn.execute("SELECT status FROM claims WHERE claim_id = ?", (cid,)).fetchone()
            if exists and exists["status"] in ("queued", "processing", "ready"):
                continue
            conn.execute(
                """
                INSERT OR REPLACE INTO claims
                (claim_id, policy_number, source, status, progress, progress_stage, network, created_at, updated_at)
                VALUES (?, ?, 'dataset', 'queued', 0, 'Queued from sample pack', 1, ?, ?)
                """,
                (cid, entry["policy_number"], now, now),
            )
            conn.execute("DELETE FROM claim_pages WHERE claim_id = ?", (cid,))
            conn.execute("DELETE FROM claim_documents WHERE claim_id = ?", (cid,))
            for fname in entry["files"]:
                src = settings.DATASET_DIR / "claims" / cid / fname
                if not src.exists():
                    continue
                sha = compute_sha256(src)
                mime, _ = mimetypes.guess_type(fname)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO claim_documents
                    (claim_id, filename, local_path, mime_type, file_size, sha256, page_count, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (cid, fname, str(src), mime or "application/octet-stream", src.stat().st_size, sha, now),
                )
        await worker_pool.enqueue({
            "claim_id": cid,
            "policy_number": entry["policy_number"],
            "network": True,
        })
        queued.append(cid)
    return {"queued": queued, "count": len(queued)}


@app.get("/api/claims/{claim_id}")
def get_claim_detail(claim_id: str):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM claims WHERE claim_id = ?", (claim_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Claim not found")
        return _serialize_claim_detail(row, conn)


@app.get("/api/claims/{claim_id}/pages/{page_id}/image")
def get_page_image(claim_id: str, page_id: int):
    with get_conn() as conn:
        row = conn.execute(
            "SELECT image_path FROM claim_pages WHERE claim_id = ? AND id = ?",
            (claim_id, page_id),
        ).fetchone()
    if not row or not row["image_path"] or not Path(row["image_path"]).exists():
        raise HTTPException(status_code=404, detail="Page image not found")
    return FileResponse(row["image_path"], media_type="image/png")


@app.post("/api/claims/{claim_id}/network")
def update_claim_network(
    claim_id: str,
    body: NetworkUpdateRequest,
    user: dict[str, Any] = Depends(get_current_user),
):
    """Officer sets hospital network status (e.g. when unknown) and triggers deterministic re-adjudication."""
    try:
        adj = readjudicate_existing_claim(claim_id, body.network, actor=f"officer:{user['sub']}")
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"claim_id": claim_id, "network": body.network, "adjudication": adj}


@app.post("/api/claims/{claim_id}/decision")
def decide_claim(
    claim_id: str,
    body: DecisionRequest,
    user: dict[str, Any] = Depends(get_current_user),
):
    norm = body.decision.strip().lower()
    if norm not in ("approve", "partial", "reject", "query"):
        raise HTTPException(status_code=400, detail="decision must be approve|partial|reject|query")
    if not body.reason.strip():
        raise HTTPException(status_code=400, detail="A decision/override reason is required")

    now = utc_now()
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM claims WHERE claim_id = ?", (claim_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Claim not found")
        prev_decision = row["decision"]
        prev_payable = row["payable_amount"]
        conn.execute(
            """
            UPDATE claims SET
                officer_decision = ?,
                officer_payable_amount = ?,
                officer_reason = ?,
                officer_username = ?,
                decided_at = ?,
                updated_at = ?
            WHERE claim_id = ?
            """,
            (norm, float(round(body.payable_amount)), body.reason.strip(), user["sub"], now, now, claim_id),
        )

    is_override = (prev_decision != norm) or (
        prev_payable is not None and abs(float(prev_payable) - float(body.payable_amount)) > 1.0
    )
    log_audit(
        claim_id,
        f"officer:{user['sub']}",
        "officer_override" if is_override else "officer_approved",
        {
            "previous_decision": prev_decision,
            "previous_payable": prev_payable,
            "decision": norm,
            "payable_amount": int(round(body.payable_amount)),
            "reason": body.reason.strip(),
            "is_override": is_override,
        },
        actor_type="human",
    )

    soap_resp = None
    if body.push_to_soap:
        try:
            soap_resp = soap_client.submit_claim_decision(
                claim_id=claim_id,
                decision=norm,
                payable_amount=body.payable_amount,
                remarks=body.reason.strip(),
            )
        except Exception as exc:
            soap_resp = {"error": str(exc)}

    return {
        "claim_id": claim_id,
        "decision": norm,
        "payable_amount": int(round(body.payable_amount)),
        "is_override": is_override,
        "decided_by": user["sub"],
        "decided_at": now,
        "soap": soap_resp,
    }


# ---------------------------------------------------------------------------
# SOAP Core Sync & Reconciliation
# ---------------------------------------------------------------------------

@app.post("/api/claims/{claim_id}/soap/submit")
def soap_submit(claim_id: str, user: dict[str, Any] = Depends(get_current_user)):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM claims WHERE claim_id = ?", (claim_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Claim not found")
    dec = row["officer_decision"] or row["decision"]
    amt = row["officer_payable_amount"] if row["officer_payable_amount"] is not None else row["payable_amount"]
    remarks = row["officer_reason"] or row["decision_reason"] or "Adjudicated by Starr Claims Copilot"
    if not dec or amt is None:
        raise HTTPException(status_code=400, detail="Claim is not adjudicated yet")
    try:
        return soap_client.submit_claim_decision(
            claim_id=claim_id,
            decision=dec,
            payable_amount=float(amt),
            remarks=remarks,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"SOAP SubmitClaimDecision failed: {exc}") from exc


@app.post("/api/claims/{claim_id}/soap/reconcile")
def soap_reconcile(claim_id: str, user: dict[str, Any] = Depends(get_current_user)):
    try:
        return soap_client.get_claim_status(claim_id)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"SOAP GetClaimStatus failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Grounded Claim Chat (Bonus)
# ---------------------------------------------------------------------------

@app.post("/api/claims/{claim_id}/chat")
def claim_chat(claim_id: str, body: ChatRequest):
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question is required")
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM claims WHERE claim_id = ?", (claim_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Claim not found")
        detail = _serialize_claim_detail(row, conn)

    answer, citations = answer_claim_chat(body.question, detail, detail.get("pages") or [])
    now = utc_now()
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO chat_messages (claim_id, role, content, citations_json, created_at) VALUES (?, 'user', ?, '[]', ?)",
            (claim_id, body.question.strip(), now),
        )
        conn.execute(
            "INSERT INTO chat_messages (claim_id, role, content, citations_json, created_at) VALUES (?, 'assistant', ?, ?, ?)",
            (claim_id, answer, json.dumps(citations), now),
        )
    return {"answer": answer, "citations": citations}


# ---------------------------------------------------------------------------
# Audit Log, Metrics & Eval Reports
# ---------------------------------------------------------------------------

@app.get("/api/audit")
def get_global_audit(limit: int = 100):
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?",
            (min(limit, 500),),
        ).fetchall()
    return {
        "events": [
            {
                "id": r["id"],
                "claim_id": r["claim_id"],
                "actor": r["actor"],
                "actor_type": r["actor_type"],
                "action": r["action"],
                "details": json_loads(r["details_json"], {}),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
    }


@app.get("/api/metrics")
def get_metrics():
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM claims").fetchall()
        soap_count = conn.execute("SELECT COUNT(*) FROM soap_submissions WHERE status IN ('submitted','reconciled')").fetchone()[0]
        overrides = conn.execute("SELECT COUNT(*) FROM audit_log WHERE action = 'officer_override'").fetchone()[0]

    total = len(rows)
    ready = [r for r in rows if r["status"] == "ready"]
    in_flight = [r for r in rows if r["status"] in ("queued", "processing")]
    failed = [r for r in rows if r["status"] == "failed"]
    fraud_count = sum(1 for r in ready if json_loads(r["fraud_flags_json"], []))
    daycare_count = sum(1 for r in ready if r["claim_type"] == "daycare")
    v2_count = sum(1 for r in ready if r["rules_version"] == "2027-v2")
    decided = [r for r in ready if r["officer_decision"]]

    latencies = [json_loads(r["latency_ms_json"], {}).get("total_ms", 0) for r in ready]
    avg_latency_ms = int(sum(latencies) / len(latencies)) if latencies else 0
    avg_cost = sum(float(r["cost_inr"] or 0.0) for r in ready) / len(ready) if ready else 0.0

    decisions_dist: dict[str, int] = {"approve": 0, "partial": 0, "reject": 0, "query": 0}
    for r in ready:
        d = r["officer_decision"] or r["decision"]
        if d in decisions_dist:
            decisions_dist[d] += 1

    return {
        "total_claims": total,
        "ready_claims": len(ready),
        "in_flight_claims": len(in_flight),
        "failed_claims": len(failed),
        "decided_claims": len(decided),
        "fraud_flagged_claims": fraud_count,
        "daycare_claims": daycare_count,
        "v2_claims": v2_count,
        "overrides": overrides,
        "soap_synced": soap_count,
        "avg_latency_ms": avg_latency_ms,
        "baseline_tat_hours": 96,  # 4-day manual turnaround baseline
        "estimated_tat_minutes": round(max(1.5, avg_latency_ms / 60000 + 3.0), 1),
        "avg_cost_inr": round(avg_cost, 2),
        "decisions": decisions_dist,
        "data_region": settings.DATA_REGION,
    }


@app.get("/api/evals/latest")
def get_latest_evals():
    reports_dir = BASE_DIR / "evals" / "reports"
    reports = []
    if reports_dir.exists():
        for f in sorted(reports_dir.glob("*.json"), reverse=True)[:10]:
            try:
                reports.append({"filename": f.name, "data": json.loads(f.read_text(encoding="utf-8"))})
            except Exception:
                continue
    return {"reports": reports}


@app.get("/api/clauses")
def get_policy_clauses():
    return {"clauses": POLICY_CLAUSE_TEXT}
