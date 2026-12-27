"""Async claim processing orchestrator: download -> OCR -> classify -> extract -> SOAP -> fraud -> rules -> audit."""
from __future__ import annotations

import asyncio
import json
import mimetypes
import shutil
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from app.config import settings
from app.db import get_conn, json_loads, log_audit, utc_now
from app.fraud import detect_fraud_signals, hamming_distance, store_bill_fingerprint
from app.ingestion import (
    aggregate_claim_fields,
    classify_page,
    compute_sha256,
    extract_page_structured,
    render_file_to_pages,
    run_ocr_on_image,
)
from app.llm import generate_clause_reasoning
from app.rules import LineItemInput, PolicyInfo, adjudicate_claim
from app.soap_client import soap_client


def _update_claim_progress(claim_id: str, status: str, progress: int, stage: str, error: str | None = None) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE claims
            SET status = ?, progress = ?, progress_stage = ?, error_message = ?, updated_at = ?
            WHERE claim_id = ?
            """,
            (status, progress, stage, error, utc_now(), claim_id),
        )


def _update_eval_job(job_id: str | None, status: str, result: dict[str, Any] | None = None, error: str | None = None) -> None:
    if not job_id:
        return
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE eval_jobs
            SET status = ?, result_json = ?, error_message = ?, updated_at = ?
            WHERE job_id = ?
            """,
            (status, json.dumps(result) if result is not None else None, error, utc_now(), job_id),
        )


def download_remote_file(url: str, dest_dir: Path, idx: int) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    parsed = urlparse(url)
    name = Path(parsed.path).name or f"file_{idx}.bin"
    # Sanitize filename
    safe_name = "".join(c for c in name if c.isalnum() or c in "._-") or f"file_{idx}.bin"
    dest = dest_dir / safe_name
    if dest.exists():
        dest = dest_dir / f"{idx}_{safe_name}"

    with httpx.Client(timeout=45.0, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
    return dest


def process_claim_sync(
    claim_id: str,
    policy_number: str | None = None,
    file_urls: list[str] | None = None,
    network: bool | None = None,
    job_id: str | None = None,
    force_rules_version: str | None = None,
) -> dict[str, Any]:
    """Run full deterministic pipeline for one claim (executed in a worker thread)."""
    timings: dict[str, int] = {}
    t_start = time.monotonic()

    claim_dir = settings.UPLOADS_DIR / claim_id
    pages_dir = claim_dir / "pages"
    claim_dir.mkdir(parents=True, exist_ok=True)
    pages_dir.mkdir(parents=True, exist_ok=True)

    try:
        _update_claim_progress(claim_id, "processing", 10, "Downloading & registering documents")
        _update_eval_job(job_id, "processing")
        log_audit(claim_id, "system", "processing_started", {"job_id": job_id, "network": network})

        # Step 1: Download any remote URLs provided via eval hook
        t0 = time.monotonic()
        if file_urls:
            for idx, url in enumerate(file_urls):
                local_path = download_remote_file(url, claim_dir, idx + 1)
                sha = compute_sha256(local_path)
                mime, _ = mimetypes.guess_type(local_path.name)
                with get_conn() as conn:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO claim_documents
                        (claim_id, filename, original_url, local_path, mime_type, file_size, sha256, page_count, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                        """,
                        (claim_id, local_path.name, url, str(local_path), mime or "application/octet-stream", local_path.stat().st_size, sha, utc_now()),
                    )
        timings["download_ms"] = int((time.monotonic() - t0) * 1000)

        # Load registered documents for this claim
        with get_conn() as conn:
            docs = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM claim_documents WHERE claim_id = ? ORDER BY id ASC",
                    (claim_id,),
                ).fetchall()
            ]
        if not docs:
            raise ValueError(f"No documents found for claim {claim_id}")

        # Step 2: Render PDFs/images, OCR, classify, extract per page, dedup intra-claim
        _update_claim_progress(claim_id, "processing", 30, f"Running OCR & classification on {len(docs)} files")
        t0 = time.monotonic()
        with get_conn() as conn:
            conn.execute("DELETE FROM claim_pages WHERE claim_id = ?", (claim_id,))

        seen_hashes: list[tuple[str, str]] = []  # (phash, "filename#pN")
        parsed_pages: list[dict[str, Any]] = []

        for d_idx, doc in enumerate(docs):
            file_path = Path(doc["local_path"])
            rendered = render_file_to_pages(file_path, pages_dir)
            with get_conn() as conn:
                conn.execute("UPDATE claim_documents SET page_count = ? WHERE id = ?", (len(rendered), doc["id"]))

            for rp in rendered:
                ocr_text, ocr_conf, engine = run_ocr_on_image(rp["image_path"], rp.get("embedded_text", ""))
                doc_type, dt_conf = classify_page(ocr_text)
                extracted = extract_page_structured(doc_type, ocr_text, doc["filename"], rp["page_number"])

                # Intra-claim duplicate page detection (perceptual hash)
                is_dup = 0
                dup_of = None
                for prev_hash, prev_ref in seen_hashes:
                    if hamming_distance(rp["phash"], prev_hash) <= 4:
                        is_dup = 1
                        dup_of = prev_ref
                        break
                if not is_dup:
                    seen_hashes.append((rp["phash"], f"{doc['filename']}#p{rp['page_number']}"))

                page_row = {
                    "claim_id": claim_id,
                    "document_id": doc["id"],
                    "filename": doc["filename"],
                    "page_number": rp["page_number"],
                    "doc_type": doc_type,
                    "doc_type_confidence": dt_conf,
                    "ocr_engine": engine,
                    "ocr_text": ocr_text,
                    "ocr_confidence": ocr_conf,
                    "phash": rp["phash"],
                    "image_path": rp["image_path"],
                    "extracted": extracted,
                    "is_duplicate": bool(is_dup),
                    "duplicate_of": dup_of,
                }
                parsed_pages.append(page_row)

                with get_conn() as conn:
                    conn.execute(
                        """
                        INSERT INTO claim_pages
                        (claim_id, document_id, filename, page_number, doc_type, doc_type_confidence,
                         ocr_engine, ocr_text, ocr_confidence, phash, image_path, extracted_json,
                         is_duplicate, duplicate_of, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            claim_id, doc["id"], doc["filename"], rp["page_number"],
                            doc_type, dt_conf, engine, ocr_text, ocr_conf,
                            rp["phash"], rp["image_path"], json.dumps(extracted),
                            is_dup, dup_of, utc_now(),
                        ),
                    )
            pct = 30 + int(((d_idx + 1) / max(1, len(docs))) * 35)
            _update_claim_progress(claim_id, "processing", pct, f"Processed {d_idx + 1}/{len(docs)} files")

        timings["ocr_extract_ms"] = int((time.monotonic() - t0) * 1000)

        # Step 3: Aggregate structured fields across documents
        _update_claim_progress(claim_id, "processing", 70, "Merging extracted fields & checking core policy")
        agg = aggregate_claim_fields(parsed_pages)
        effective_policy_no = (policy_number or agg.get("policy_number") or "").strip().upper()

        # Step 4: Fetch member policy from SOAP core adapter (cached in SQLite)
        t0 = time.monotonic()
        policy_dict: dict[str, Any] = {}
        if effective_policy_no:
            try:
                policy_dict = soap_client.get_policy(effective_policy_no)
            except Exception as soap_exc:
                log_audit(
                    claim_id,
                    "soap_adapter",
                    "soap_policy_fetch_failed",
                    {"policy_number": effective_policy_no, "error": str(soap_exc)},
                    actor_type="integration",
                )
        timings["soap_policy_ms"] = int((time.monotonic() - t0) * 1000)

        if not policy_dict:
            # Safe fallback policy object inferred from ID card if SOAP temporarily unreachable
            id_plan = "SMART"
            id_si = 500000.0
            for p in parsed_pages:
                if p["doc_type"] == "id":
                    raw_p = str(p["extracted"].get("plan") or "").upper()
                    if "SENIOR" in raw_p:
                        id_plan = "SENIOR"
                    elif "FAMILY" in raw_p:
                        id_plan = "FAMILY"
                    if p["extracted"].get("sum_insured"):
                        id_si = float(p["extracted"]["sum_insured"])
            policy_dict = {
                "policy_number": effective_policy_no or "UNKNOWN",
                "plan": id_plan,
                "member_name": agg.get("patient_name", ""),
                "age": 0,
                "gender": "",
                "date_of_birth": "",
                "sum_insured": id_si,
                "first_policy_start_date": "",
                "_fallback": True,
            }

        # Step 5: Fraud & quality signals (before persisting this claim's fingerprint)
        _update_claim_progress(claim_id, "processing", 82, "Running fraud & quality checks")
        t0 = time.monotonic()
        fraud_flags, fraud_details = detect_fraud_signals(
            claim_id=claim_id,
            extracted=agg,
            policy=None if policy_dict.get("_fallback") else policy_dict,
            page_hashes=[{"filename": p["filename"], "doc_type": p["doc_type"], "phash": p["phash"]} for p in parsed_pages],
        )
        # Store bill fingerprint AFTER checking against prior claims
        bill_page = next((p for p in parsed_pages if p["doc_type"] == "bill" and not p.get("is_duplicate")), None)
        store_bill_fingerprint(
            claim_id=claim_id,
            extracted=agg,
            filename=bill_page["filename"] if bill_page else "",
            phash=bill_page["phash"] if bill_page else "",
        )
        timings["fraud_ms"] = int((time.monotonic() - t0) * 1000)

        # Step 6: Deterministic adjudication rules engine (date-versioned: 2026-v1 vs 2027-v2)
        _update_claim_progress(claim_id, "processing", 90, "Applying policy rules & generating clause citations")
        t0 = time.monotonic()
        policy_obj = PolicyInfo.from_dict(policy_dict)
        line_inputs = [
            LineItemInput(
                description=li["description"],
                amount=float(li["amount"]),
                source_file=li.get("source_file"),
                page_number=li.get("page_number"),
            )
            for li in (agg.get("line_items") or [])
        ]
        adj = adjudicate_claim(
            policy=policy_obj,
            line_items=line_inputs,
            total_billed=agg.get("total_billed"),
            admission_date=agg.get("admission_date"),
            discharge_date=agg.get("discharge_date"),
            diagnosis=agg.get("diagnosis", ""),
            procedure=agg.get("procedure", ""),
            discharge_text=agg.get("discharge_text", ""),
            room_type=agg.get("room_type", "normal"),
            room_rent_per_day=agg.get("room_rent_per_day"),
            room_days=agg.get("room_days"),
            is_accident=bool(agg.get("is_accident")),
            network=network,
            fraud_flags=fraud_flags,
            force_rules_version=force_rules_version,
        )
        adj_dict = adj.to_dict()
        reasoning = generate_clause_reasoning(adj_dict, fraud_details)
        timings["rules_ms"] = int((time.monotonic() - t0) * 1000)
        timings["total_ms"] = int((time.monotonic() - t_start) * 1000)

        # Canonical fields required by test hook
        hook_fields = {
            "patient_name": agg.get("patient_name") or "",
            "admission_date": agg.get("admission_date") or "",
            "discharge_date": agg.get("discharge_date") or "",
            "diagnosis": agg.get("diagnosis") or "",
            "total_billed": int(round(agg.get("total_billed") or 0)),
        }
        hook_result = {
            "decision": adj.decision,
            "payable_amount": adj.payable_amount,
            "claim_type": adj.claim_type,
            "fields": hook_fields,
            "fraud_flags": fraud_flags,
        }

        now = utc_now()
        with get_conn() as conn:
            conn.execute(
                """
                UPDATE claims SET
                    policy_number = COALESCE(NULLIF(?, ''), policy_number),
                    status = 'ready',
                    progress = 100,
                    progress_stage = 'Ready for officer review',
                    error_message = NULL,
                    network = ?,
                    policy_json = ?,
                    rules_version = ?,
                    claim_type = ?,
                    decision = ?,
                    payable_amount = ?,
                    total_billed = ?,
                    decision_reason = ?,
                    policy_clauses_json = ?,
                    adjudication_json = ?,
                    llm_reasoning = ?,
                    fields_json = ?,
                    fraud_flags_json = ?,
                    fraud_details_json = ?,
                    latency_ms_json = ?,
                    cost_inr = ?,
                    updated_at = ?,
                    ready_at = ?
                WHERE claim_id = ?
                """,
                (
                    effective_policy_no,
                    None if network is None else int(bool(network)),
                    json.dumps(policy_dict),
                    adj.rules_version,
                    adj.claim_type,
                    adj.decision,
                    adj.payable_amount,
                    agg.get("total_billed") or 0.0,
                    adj.reason,
                    json.dumps(adj.policy_clauses),
                    json.dumps(adj_dict),
                    reasoning,
                    json.dumps(agg),
                    json.dumps(fraud_flags),
                    json.dumps(fraud_details),
                    json.dumps(timings),
                    0.0,  # Local Tesseract + deterministic rules = INR 0 per claim
                    now,
                    now,
                    claim_id,
                ),
            )

        _update_eval_job(job_id, "ready", result=hook_result)
        log_audit(
            claim_id,
            "system",
            "adjudication_completed",
            {
                "rules_version": adj.rules_version,
                "claim_type": adj.claim_type,
                "decision": adj.decision,
                "payable_amount": adj.payable_amount,
                "total_billed": hook_fields["total_billed"],
                "fraud_flags": fraud_flags,
                "latency_ms": timings["total_ms"],
            },
        )
        return hook_result

    except Exception as exc:
        _update_claim_progress(claim_id, "failed", 0, "Failed", error=str(exc))
        _update_eval_job(job_id, "failed", error=str(exc))
        log_audit(claim_id, "system", "processing_failed", {"error": str(exc)})
        raise


def readjudicate_existing_claim(claim_id: str, network: bool | None, actor: str = "system") -> dict[str, Any]:
    """Re-run deterministic rules engine on an already-extracted claim (e.g. officer sets network flag)."""
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM claims WHERE claim_id = ?", (claim_id,)).fetchone()
        if not row:
            raise ValueError(f"Claim {claim_id} not found")
        agg = json_loads(row["fields_json"], {})
        policy_dict = json_loads(row["policy_json"], {})
        fraud_flags = json_loads(row["fraud_flags_json"], [])
        fraud_details = json_loads(row["fraud_details_json"], [])

    policy_obj = PolicyInfo.from_dict(policy_dict)
    line_inputs = [
        LineItemInput(
            description=li["description"],
            amount=float(li["amount"]),
            source_file=li.get("source_file"),
            page_number=li.get("page_number"),
        )
        for li in (agg.get("line_items") or [])
    ]
    adj = adjudicate_claim(
        policy=policy_obj,
        line_items=line_inputs,
        total_billed=agg.get("total_billed"),
        admission_date=agg.get("admission_date"),
        discharge_date=agg.get("discharge_date"),
        diagnosis=agg.get("diagnosis", ""),
        procedure=agg.get("procedure", ""),
        discharge_text=agg.get("discharge_text", ""),
        room_type=agg.get("room_type", "normal"),
        room_rent_per_day=agg.get("room_rent_per_day"),
        room_days=agg.get("room_days"),
        is_accident=bool(agg.get("is_accident")),
        network=network,
        fraud_flags=fraud_flags,
    )
    adj_dict = adj.to_dict()
    reasoning = generate_clause_reasoning(adj_dict, fraud_details)
    now = utc_now()

    with get_conn() as conn:
        conn.execute(
            """
            UPDATE claims SET
                network = ?,
                rules_version = ?,
                claim_type = ?,
                decision = ?,
                payable_amount = ?,
                decision_reason = ?,
                policy_clauses_json = ?,
                adjudication_json = ?,
                llm_reasoning = ?,
                updated_at = ?
            WHERE claim_id = ?
            """,
            (
                None if network is None else int(bool(network)),
                adj.rules_version,
                adj.claim_type,
                adj.decision,
                adj.payable_amount,
                adj.reason,
                json.dumps(adj.policy_clauses),
                json.dumps(adj_dict),
                reasoning,
                now,
                claim_id,
            ),
        )
    log_audit(
        claim_id,
        actor,
        "claim_readjudicated",
        {
            "network": network,
            "rules_version": adj.rules_version,
            "claim_type": adj.claim_type,
            "decision": adj.decision,
            "payable_amount": adj.payable_amount,
        },
        actor_type="human" if actor.startswith("officer:") else "system",
    )
    return adj_dict


class ClaimWorkerPool:
    """Async FIFO worker queue with retries for non-blocking claim ingestion."""

    def __init__(self, concurrency: int = 2):
        self.concurrency = concurrency
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._tasks: list[asyncio.Task[Any]] = []
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        for i in range(self.concurrency):
            self._tasks.append(asyncio.create_task(self._worker(i + 1)))

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        self._tasks.clear()
        self._started = False

    async def enqueue(self, payload: dict[str, Any]) -> None:
        await self.queue.put(payload)

    async def _worker(self, worker_id: int) -> None:
        while True:
            item = await self.queue.get()
            claim_id = item["claim_id"]
            retries = item.get("retries", 0)
            try:
                await asyncio.to_thread(
                    process_claim_sync,
                    claim_id=claim_id,
                    policy_number=item.get("policy_number"),
                    file_urls=item.get("file_urls"),
                    network=item.get("network"),
                    job_id=item.get("job_id"),
                    force_rules_version=item.get("force_rules_version"),
                )
            except Exception as exc:
                if retries < 2:
                    with get_conn() as conn:
                        conn.execute(
                            "UPDATE claims SET retry_count = retry_count + 1, status = 'queued', progress_stage = ? WHERE claim_id = ?",
                            (f"Retrying ({retries + 1}/2)...", claim_id),
                        )
                    await asyncio.sleep(1.0 * (retries + 1))
                    await self.queue.put({**item, "retries": retries + 1})
                else:
                    log_audit(claim_id, "system", "worker_exhausted_retries", {"worker": worker_id, "error": str(exc)})
            finally:
                self.queue.task_done()


worker_pool = ClaimWorkerPool(concurrency=settings.OCR_WORKERS)
