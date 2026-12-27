"""Legacy SOAP 1.1 Core System adapter for Starr Health.

Handles:
- Session lifecycle (caches SessionToken, refreshes proactively before TTL/call limit,
  auto re-logins on SESSION_EXPIRED fault)
- Retries with exponential backoff + jitter on SYSTEM_BUSY / network / 5xx errors
- Idempotency via deterministic RequestId recorded in SQLite `soap_submissions`
- Policy caching in SQLite `policy_cache` to absorb the 2-6s SOAP latency
- Full audit trail logging for every outbound call and reconciliation
"""
from __future__ import annotations

import hashlib
import random
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any
from xml.sax.saxutils import escape

import httpx

from app.config import settings
from app.db import get_conn, json_loads, log_audit, utc_now

SOAPENV_NS = "http://schemas.xmlsoap.org/soap/envelope/"


class SoapFaultError(RuntimeError):
    def __init__(self, fault_code: str, fault_string: str):
        super().__init__(f"{fault_code}: {fault_string}")
        self.fault_code = fault_code
        self.fault_string = fault_string


class StarrSoapClient:
    def __init__(
        self,
        url: str | None = None,
        namespace: str | None = None,
        username: str | None = None,
        password: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        mock: bool | None = None,
    ):
        self.url = url or settings.SOAP_URL
        self.namespace = namespace or settings.SOAP_NAMESPACE
        self.username = username or settings.SOAP_USERNAME
        self.password = password or settings.SOAP_PASSWORD
        self.timeout = timeout or settings.SOAP_TIMEOUT_SECONDS
        self.max_retries = max_retries if max_retries is not None else settings.SOAP_MAX_RETRIES
        self.mock = settings.MOCK_SOAP if mock is None else mock

        self._lock = threading.RLock()
        self._session_token: str | None = None
        self._session_created_at: float = 0.0
        self._session_calls: int = 0
        self._mock_ledger: dict[str, dict[str, Any]] = {}
        self._mock_claim_status: dict[str, dict[str, Any]] = {}

    def _build_envelope(self, operation: str, params: dict[str, Any]) -> str:
        body_inner = "".join(
            f"<v1:{k}>{escape(str(v))}</v1:{k}>" for k, v in params.items() if v is not None
        )
        return (
            '<?xml version="1.0" encoding="utf-8"?>'
            f'<soapenv:Envelope xmlns:soapenv="{SOAPENV_NS}" xmlns:v1="{self.namespace}">'
            "<soapenv:Body>"
            f"<v1:{operation}>{body_inner}</v1:{operation}>"
            "</soapenv:Body>"
            "</soapenv:Envelope>"
        )

    def _strip_ns(self, tag: str) -> str:
        return tag.split("}", 1)[1] if "}" in tag else tag

    def _parse_response(self, xml_text: str) -> ET.Element:
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            raise SoapFaultError("INVALID_XML", f"Malformed SOAP XML: {exc}") from exc

        # Check for SOAP Fault
        for elem in root.iter():
            if self._strip_ns(elem.tag) == "Fault":
                code = ""
                message = ""
                for child in elem:
                    name = self._strip_ns(child.tag)
                    if name == "faultcode":
                        code = (child.text or "").strip()
                    elif name == "faultstring":
                        message = (child.text or "").strip()
                raise SoapFaultError(code or "SOAP_FAULT", message or "Unknown SOAP fault")
        return root

    def _extract_dict(self, root: ET.Element, parent_name: str) -> dict[str, str]:
        for elem in root.iter():
            if self._strip_ns(elem.tag) == parent_name:
                return {self._strip_ns(c.tag): (c.text or "").strip() for c in elem}
        return {}

    def _raw_call(self, operation: str, params: dict[str, Any]) -> ET.Element:
        envelope = self._build_envelope(operation, params)
        headers = {
            "Content-Type": "text/xml; charset=utf-8",
            "SOAPAction": f'"{self.namespace}/{operation}"',
        }
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 2):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(self.url, content=envelope.encode("utf-8"), headers=headers)
                if resp.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code}", request=resp.request, response=resp
                    )
                root = self._parse_response(resp.text)
                return root
            except SoapFaultError as fault:
                # Retry only SYSTEM_BUSY; bubble SESSION_EXPIRED / POLICY_NOT_FOUND / INVALID_REQUEST immediately
                if "SYSTEM_BUSY" in fault.fault_code.upper() or "SYSTEM_BUSY" in fault.fault_string.upper():
                    last_exc = fault
                    if attempt <= self.max_retries:
                        time.sleep((0.6 * (2 ** (attempt - 1))) + random.uniform(0.05, 0.25))
                        continue
                raise
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                if attempt <= self.max_retries:
                    time.sleep((0.6 * (2 ** (attempt - 1))) + random.uniform(0.05, 0.25))
                    continue
                raise
        raise last_exc or RuntimeError(f"SOAP {operation} failed after retries")

    def _session_valid(self) -> bool:
        if not self._session_token:
            return False
        age = time.monotonic() - self._session_created_at
        return age < settings.SOAP_SESSION_TTL_SECONDS and self._session_calls < settings.SOAP_SESSION_MAX_CALLS

    def login(self, force: bool = False) -> str:
        with self._lock:
            if not force and self._session_valid():
                return self._session_token  # type: ignore[return-value]
            if self.mock:
                self._session_token = "mock-session-token"
                self._session_created_at = time.monotonic()
                self._session_calls = 0
                return self._session_token

            root = self._raw_call(
                "Login",
                {"Username": self.username, "Password": self.password},
            )
            data = self._extract_dict(root, "LoginResponse")
            token = data.get("SessionToken")
            if not token:
                raise SoapFaultError("LOGIN_FAILED", "No SessionToken returned by core service")
            self._session_token = token
            self._session_created_at = time.monotonic()
            self._session_calls = 0
            log_audit(None, "soap_adapter", "soap_login", {"url": self.url}, actor_type="integration")
            return token

    def _call_with_session(self, operation: str, params: dict[str, Any]) -> ET.Element:
        token = self.login()
        full_params = {"SessionToken": token, **params}
        try:
            with self._lock:
                self._session_calls += 1
            return self._raw_call(operation, full_params)
        except SoapFaultError as fault:
            if "SESSION_EXPIRED" in fault.fault_code.upper() or "SESSION_EXPIRED" in fault.fault_string.upper():
                log_audit(
                    None,
                    "soap_adapter",
                    "soap_session_expired_retry",
                    {"operation": operation},
                    actor_type="integration",
                )
                token = self.login(force=True)
                full_params["SessionToken"] = token
                with self._lock:
                    self._session_calls += 1
                return self._raw_call(operation, full_params)
            raise

    def get_policy(self, policy_number: str, use_cache: bool = True) -> dict[str, Any]:
        policy_number = (policy_number or "").strip().upper()
        if not policy_number:
            raise ValueError("policy_number is required")

        if use_cache:
            with get_conn() as conn:
                row = conn.execute(
                    "SELECT policy_json, source, fetched_at FROM policy_cache WHERE policy_number = ?",
                    (policy_number,),
                ).fetchone()
                if row:
                    cached = json_loads(row["policy_json"], {})
                    if cached:
                        return {**cached, "_cache": True, "_source": row["source"], "_fetched_at": row["fetched_at"]}

        if self.mock:
            policy = {
                "policy_number": policy_number,
                "plan": "SMART",
                "member_name": "Mock Member",
                "age": 45,
                "gender": "M",
                "date_of_birth": "1981-01-01",
                "sum_insured": 500000,
                "first_policy_start_date": "2023-01-01",
            }
            self._save_policy_cache(policy_number, policy, "mock")
            return {**policy, "_cache": False, "_source": "mock"}

        t0 = time.monotonic()
        root = self._call_with_session("GetPolicy", {"PolicyNumber": policy_number})
        latency_ms = int((time.monotonic() - t0) * 1000)
        raw = self._extract_dict(root, "Policy")
        if not raw:
            raise SoapFaultError("POLICY_NOT_FOUND", f"Policy {policy_number} not found")

        policy = {
            "policy_number": raw.get("PolicyNumber", policy_number),
            "plan": raw.get("Plan", "SMART").upper(),
            "member_name": raw.get("MemberName", ""),
            "age": int(float(raw.get("Age") or 0)),
            "gender": raw.get("Gender", ""),
            "date_of_birth": raw.get("DateOfBirth", ""),
            "sum_insured": float(raw.get("SumInsured") or 500000),
            "first_policy_start_date": raw.get("FirstPolicyStartDate", ""),
        }
        self._save_policy_cache(policy_number, policy, "soap")
        log_audit(
            None,
            "soap_adapter",
            "soap_get_policy",
            {"policy_number": policy_number, "plan": policy["plan"], "latency_ms": latency_ms},
            actor_type="integration",
        )
        return {**policy, "_cache": False, "_source": "soap", "_latency_ms": latency_ms}

    def _save_policy_cache(self, policy_number: str, policy: dict[str, Any], source: str) -> None:
        with get_conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO policy_cache (policy_number, policy_json, source, fetched_at)
                VALUES (?, ?, ?, ?)
                """,
                (policy_number, json.dumps(policy), source, utc_now()),
            )

    @staticmethod
    def build_request_id(claim_id: str, decision: str, payable_amount: int | float, revision: str = "1") -> str:
        payload = f"{claim_id}:{decision.upper()}:{int(round(payable_amount))}:{revision}"
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16].upper()
        return f"REQ-{claim_id}-{digest}"

    def submit_claim_decision(
        self,
        claim_id: str,
        decision: str,
        payable_amount: float,
        remarks: str,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        norm_decision = decision.strip().upper()
        if norm_decision not in ("APPROVE", "PARTIAL", "REJECT", "QUERY"):
            raise ValueError(f"Invalid decision for SOAP SubmitClaimDecision: {decision}")

        req_id = request_id or self.build_request_id(claim_id, norm_decision, payable_amount)
        now = utc_now()

        # Check idempotency ledger first
        with get_conn() as conn:
            existing = conn.execute(
                "SELECT * FROM soap_submissions WHERE request_id = ?",
                (req_id,),
            ).fetchone()
            if existing and existing["status"] in ("submitted", "reconciled"):
                return {
                    "idempotent_replay": True,
                    "request_id": req_id,
                    "claim_id": claim_id,
                    "reference_number": existing["reference_number"],
                    "status": existing["status"],
                    "decision": existing["decision"],
                    "payable_amount": existing["payable_amount"],
                    "response": json_loads(existing["response_json"], {}),
                }
            if not existing:
                conn.execute(
                    """
                    INSERT INTO soap_submissions
                    (claim_id, request_id, decision, payable_amount, remarks, status, attempts, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, 'pending', 1, ?, ?)
                    """,
                    (claim_id, req_id, norm_decision, float(round(payable_amount)), remarks[:500], now, now),
                )
            else:
                conn.execute(
                    "UPDATE soap_submissions SET attempts = attempts + 1, updated_at = ? WHERE request_id = ?",
                    (now, req_id),
                )

        if self.mock:
            if req_id in self._mock_ledger:
                resp = self._mock_ledger[req_id]
            else:
                ref = f"MOCK-REF-{claim_id}-{req_id[-6:]}"
                resp = {"ReferenceNumber": ref, "Status": "SUBMITTED"}
                self._mock_ledger[req_id] = resp
                self._mock_claim_status[claim_id] = {
                    "Status": norm_decision,
                    "ReferenceNumber": ref,
                    "PayableAmount": str(int(round(payable_amount))),
                }
            with get_conn() as conn:
                conn.execute(
                    """
                    UPDATE soap_submissions
                    SET reference_number = ?, status = 'submitted', response_json = ?, updated_at = ?
                    WHERE request_id = ?
                    """,
                    (resp["ReferenceNumber"], json.dumps(resp), utc_now(), req_id),
                )
            log_audit(
                claim_id,
                "soap_adapter",
                "soap_submit_decision",
                {"request_id": req_id, "reference_number": resp["ReferenceNumber"], "decision": norm_decision, "mock": True},
                actor_type="integration",
            )
            return {
                "idempotent_replay": False,
                "request_id": req_id,
                "claim_id": claim_id,
                "reference_number": resp["ReferenceNumber"],
                "status": "submitted",
                "decision": norm_decision,
                "payable_amount": int(round(payable_amount)),
                "response": resp,
            }

        t0 = time.monotonic()
        try:
            root = self._call_with_session(
                "SubmitClaimDecision",
                {
                    "ClaimId": claim_id,
                    "Decision": norm_decision,
                    "PayableAmount": str(int(round(payable_amount))),
                    "Remarks": remarks[:500],
                    "RequestId": req_id,
                },
            )
            data = self._extract_dict(root, "SubmitClaimDecisionResponse")
            ref_no = data.get("ReferenceNumber", "")
            status_val = data.get("Status", "SUBMITTED")
            latency_ms = int((time.monotonic() - t0) * 1000)

            with get_conn() as conn:
                conn.execute(
                    """
                    UPDATE soap_submissions
                    SET reference_number = ?, status = 'submitted', response_json = ?, error_message = NULL, updated_at = ?
                    WHERE request_id = ?
                    """,
                    (ref_no, json.dumps(data), utc_now(), req_id),
                )
            log_audit(
                claim_id,
                "soap_adapter",
                "soap_submit_decision",
                {
                    "request_id": req_id,
                    "reference_number": ref_no,
                    "decision": norm_decision,
                    "payable_amount": int(round(payable_amount)),
                    "latency_ms": latency_ms,
                },
                actor_type="integration",
            )
            return {
                "idempotent_replay": False,
                "request_id": req_id,
                "claim_id": claim_id,
                "reference_number": ref_no,
                "status": status_val,
                "decision": norm_decision,
                "payable_amount": int(round(payable_amount)),
                "latency_ms": latency_ms,
                "response": data,
            }
        except Exception as exc:
            with get_conn() as conn:
                conn.execute(
                    """
                    UPDATE soap_submissions
                    SET status = 'failed', error_message = ?, updated_at = ?
                    WHERE request_id = ?
                    """,
                    (str(exc), utc_now(), req_id),
                )
            log_audit(
                claim_id,
                "soap_adapter",
                "soap_submit_failed",
                {"request_id": req_id, "error": str(exc)},
                actor_type="integration",
            )
            raise

    def get_claim_status(self, claim_id: str) -> dict[str, Any]:
        if self.mock:
            data = self._mock_claim_status.get(
                claim_id, {"Status": "NOT_FOUND", "ReferenceNumber": "", "PayableAmount": "0"}
            )
            return {"claim_id": claim_id, "reconciled_at": utc_now(), **data}

        t0 = time.monotonic()
        root = self._call_with_session("GetClaimStatus", {"ClaimId": claim_id})
        data = self._extract_dict(root, "GetClaimStatusResponse")
        latency_ms = int((time.monotonic() - t0) * 1000)

        with get_conn() as conn:
            conn.execute(
                """
                UPDATE soap_submissions
                SET status = CASE WHEN ? != '' THEN 'reconciled' ELSE status END,
                    updated_at = ?
                WHERE claim_id = ? AND status = 'submitted'
                """,
                (data.get("ReferenceNumber", ""), utc_now(), claim_id),
            )
        log_audit(
            claim_id,
            "soap_adapter",
            "soap_reconcile_status",
            {"status": data.get("Status"), "reference_number": data.get("ReferenceNumber"), "latency_ms": latency_ms},
            actor_type="integration",
        )
        return {
            "claim_id": claim_id,
            "status": data.get("Status", ""),
            "reference_number": data.get("ReferenceNumber", ""),
            "payable_amount": data.get("PayableAmount", ""),
            "latency_ms": latency_ms,
            "reconciled_at": utc_now(),
        }


import json  # noqa: E402

soap_client = StarrSoapClient()
