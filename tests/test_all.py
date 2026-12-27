"""Unit & integration tests for Starr Health Claims Copilot (including M7 cut-off & hook contract)."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ["MOCK_SOAP"] = "true"
os.environ["ENABLE_EVAL_HOOK"] = "true"

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.db import init_db
from app.fraud import detect_fraud_signals, store_bill_fingerprint
from app.rules import (
    CUTOFF_2027,
    RULES_VERSION_V1,
    RULES_VERSION_V2,
    LineItemInput,
    PolicyInfo,
    adjudicate_claim,
    detect_claim_type,
    resolve_rules_version,
)
from app.soap_client import StarrSoapClient


# ---------------------------------------------------------------------------
# 1. Date Versioning Cut-off (1 Jan 2027)
# ---------------------------------------------------------------------------

def test_rules_version_cutoff():
    assert resolve_rules_version("2026-12-30") == RULES_VERSION_V1
    assert resolve_rules_version("2026-12-31") == RULES_VERSION_V1
    assert resolve_rules_version("2027-01-01") == RULES_VERSION_V2
    assert resolve_rules_version("2027-06-15") == RULES_VERSION_V2
    assert resolve_rules_version(None) == RULES_VERSION_V1


# ---------------------------------------------------------------------------
# 2. M7 Day-Care Procedures (2027-v2)
# ---------------------------------------------------------------------------

def test_daycare_detection_keywords_and_same_day():
    ct, _ = detect_claim_type("2027-01-05", "2027-01-06", discharge_text="Admitted for day care dialysis", rules_version=RULES_VERSION_V2)
    assert ct == "daycare"

    ct2, _ = detect_claim_type("2027-01-05", "2027-01-06", discharge_text="Planned day-care chemotherapy", rules_version=RULES_VERSION_V2)
    assert ct2 == "daycare"

    ct3, _ = detect_claim_type("2027-02-10", "2027-02-10", discharge_text="Uncomplicated observation", rules_version=RULES_VERSION_V2)
    assert ct3 == "daycare"

    ct4, _ = detect_claim_type("2027-02-10", "2027-02-13", discharge_text="Routine inpatient stay", rules_version=RULES_VERSION_V2)
    assert ct4 == "inpatient"

    # Pre-2027 claim stays inpatient under v1
    ct5, _ = detect_claim_type("2026-12-31", "2026-12-31", discharge_text="day care cataract", rules_version=RULES_VERSION_V1)
    assert ct5 == "inpatient"


def test_daycare_waives_room_rent_but_keeps_non_payable_and_cataract_sublimit():
    senior = PolicyInfo("STH1", "SENIOR", "Test Senior", 68, "F", "1958-01-01", 500000, "2022-01-01")
    adj = adjudicate_claim(
        policy=senior,
        line_items=[
            LineItemInput("Room rent", 10000),  # > ₹5,000 limit, MUST be waived!
            LineItemInput("Surgeon fees", 25000),
            LineItemInput("IOL Implant", 20000),
            LineItemInput("Gloves", 500),  # Clause 5.1 non-payable MUST still deduct!
        ],
        admission_date="2027-01-01",
        discharge_date="2027-01-01",
        diagnosis="Cataract",
        discharge_text="day care cataract surgery",
        room_rent_per_day=10000,
        network=True,
    )
    assert adj.rules_version == RULES_VERSION_V2
    assert adj.claim_type == "daycare"
    assert adj.room_rent_applied is False
    assert adj.proportionate_ratio == 1.0
    assert "5.1" in adj.policy_clauses
    assert "4.3" in adj.policy_clauses
    assert "6.1" in adj.policy_clauses
    # 55,000 eligible -> cataract sub-limit 30,000 -> 20% Senior co-pay = 24,000
    assert adj.payable_amount == 24000
    assert "daycare" in adj.reason.lower()


def test_daycare_still_enforces_waiting_period():
    smart = PolicyInfo("STH2", "SMART", "New Member", 40, "M", "1986-01-01", 500000, "2026-06-01")
    adj = adjudicate_claim(
        policy=smart,
        line_items=[LineItemInput("Lithotripsy procedure", 40000)],
        admission_date="2027-01-15",
        discharge_date="2027-01-15",
        diagnosis="Kidney stones",
        discharge_text="day-care lithotripsy",
        network=True,
    )
    assert adj.rules_version == RULES_VERSION_V2
    assert adj.claim_type == "daycare"
    assert adj.decision == "reject"
    assert adj.payable_amount == 0
    assert "3.2" in adj.policy_clauses


# ---------------------------------------------------------------------------
# 3. M7 Non-Network Hospital Co-pay & 30% Cap (2027-v2)
# ---------------------------------------------------------------------------

def test_non_network_senior_capped_at_30_percent_brief_example():
    """Brief example: Senior plan, non-network, ₹50,000 payable after deductions -> 20%+15%=35% capped at 30% -> ₹35,000."""
    senior = PolicyInfo("STH3", "SENIOR", "Suresh", 70, "M", "1956-01-01", 500000, "2020-01-01")
    adj = adjudicate_claim(
        policy=senior,
        line_items=[LineItemInput("Medical package", 50000)],
        admission_date="2027-01-01",
        discharge_date="2027-01-04",
        diagnosis="Pneumonia",
        network=False,
    )
    assert adj.rules_version == RULES_VERSION_V2
    assert adj.age_copay_rate == 0.20
    assert adj.non_network_copay_rate == 0.15
    assert adj.total_copay_rate == 0.30
    assert adj.copay_capped is True
    assert adj.payable_amount == 35000
    assert "6.2" in adj.policy_clauses


def test_non_network_smart_age_61_plus_stacks_to_25_percent():
    smart65 = PolicyInfo("STH4", "SMART", "Meena", 65, "F", "1961-01-01", 500000, "2020-01-01")
    adj = adjudicate_claim(
        policy=smart65,
        line_items=[LineItemInput("Medical package", 40000)],
        admission_date="2027-02-01",
        discharge_date="2027-02-03",
        diagnosis="Dengue fever",
        network=False,
    )
    assert adj.age_copay_rate == 0.10
    assert adj.non_network_copay_rate == 0.15
    assert adj.total_copay_rate == 0.25
    assert adj.copay_capped is False
    assert adj.payable_amount == 30000


def test_non_network_family_gets_15_percent():
    family = PolicyInfo("STH5", "FAMILY", "Anita", 38, "F", "1988-01-01", 500000, "2020-01-01")
    adj = adjudicate_claim(
        policy=family,
        line_items=[LineItemInput("Medical package", 100000)],
        admission_date="2027-03-01",
        discharge_date="2027-03-03",
        diagnosis="Typhoid fever",
        network=False,
    )
    assert adj.total_copay_rate == 0.15
    assert adj.payable_amount == 85000


def test_pre_cutoff_claim_ignores_both_m7_rules():
    senior = PolicyInfo("STH6", "SENIOR", "Prakash", 68, "M", "1958-01-01", 500000, "2020-01-01")
    adj = adjudicate_claim(
        policy=senior,
        line_items=[
            LineItemInput("Room rent", 10000),
            LineItemInput("Nursing charges", 10000),
            LineItemInput("Pharmacy", 20000),
        ],
        admission_date="2026-12-31",
        discharge_date="2026-12-31",
        diagnosis="Pneumonia",
        discharge_text="day care observation",
        room_rent_per_day=10000,
        network=False,
    )
    assert adj.rules_version == RULES_VERSION_V1
    assert adj.claim_type == "inpatient"
    assert adj.room_rent_applied is True
    assert adj.non_network_copay_rate == 0.0
    assert adj.total_copay_rate == 0.20
    # Ratio 0.5 -> room 5k + nursing 5k + pharmacy 20k = 30k; 20% age co-pay = 24,000
    assert adj.payable_amount == 24000


def test_both_daycare_and_non_network_together():
    family = PolicyInfo("STH7", "FAMILY", "Ritu", 42, "F", "1984-01-01", 500000, "2020-01-01")
    adj = adjudicate_claim(
        policy=family,
        line_items=[
            LineItemInput("Room rent", 10000),  # waived as daycare
            LineItemInput("OT charges", 20000),  # NOT proportionately reduced
            LineItemInput("Pharmacy", 30000),
            LineItemInput("Toiletries", 1000),  # 5.1 non-payable STILL applies
        ],
        admission_date="2027-04-10",
        discharge_date="2027-04-11",
        diagnosis="Breast cancer",
        procedure="Chemotherapy",
        discharge_text="Day-care chemotherapy session",
        room_rent_per_day=10000,
        network=False,
    )
    assert adj.claim_type == "daycare"
    assert adj.room_rent_applied is False
    assert adj.non_network_copay_rate == 0.15
    # 60,000 payable after ₹1,000 toiletries; 15% non-network co-pay -> ₹51,000
    assert adj.payable_amount == 51000


# ---------------------------------------------------------------------------
# 4. Fraud Signals (Clause 7.4)
# ---------------------------------------------------------------------------

def test_fraud_signals_all_four_types(tmp_path: Path):
    from app.db import get_conn, utc_now

    db_file = tmp_path / "fraud_test.db"
    init_db(db_file)
    with get_conn(db_file) as conn:
        now = utc_now()
        conn.execute(
            "INSERT INTO claims (claim_id, status, created_at, updated_at) VALUES (?, 'ready', ?, ?)",
            ("CLM-ORIG", now, now),
        )
        conn.execute(
            "INSERT INTO claims (claim_id, status, created_at, updated_at) VALUES (?, 'processing', ?, ?)",
            ("CLM-DUP", now, now),
        )

    # Seed first claim bill fingerprint
    store_bill_fingerprint(
        claim_id="CLM-ORIG",
        extracted={
            "hospital_name": "Apollo Lite Clinic",
            "bill_number": "APO/2027/999",
            "patient_name": "Ravi Kumar",
            "admission_date": "2027-01-10",
            "total_billed": 50000,
        },
        db_path=db_file,
    )

    flags, details = detect_fraud_signals(
        claim_id="CLM-DUP",
        extracted={
            "hospital_name": "Apollo Lite Clinic",
            "bill_number": "APO/2027/999",
            "patient_name": "Ravi Kumar",
            "admission_date": "2027-01-15",
            "discharge_date": "2027-01-12",  # impossible date
            "line_items": [{"description": "Room rent", "amount": 10000}],
            "total_billed": 50000,  # total mismatch
            "patient_names_by_doc": [
                {"doc_type": "bill", "name": "Ravi Kumar"},
                {"doc_type": "discharge", "name": "Suresh Menon"},  # name mismatch
            ],
            "ages_by_doc": [
                {"doc_type": "bill", "age": 45},
                {"doc_type": "discharge", "age": 62},  # age mismatch
            ],
        },
        policy={"member_name": "Suresh Menon", "age": 62},
        db_path=db_file,
    )
    assert "duplicate_bill" in flags
    assert "impossible_dates" in flags
    assert "total_mismatch" in flags
    assert "name_age_mismatch" in flags
    assert len(details) >= 4


# ---------------------------------------------------------------------------
# 5. SOAP Adapter Idempotency & Reconciliation
# ---------------------------------------------------------------------------

def test_soap_adapter_idempotency(tmp_path: Path, monkeypatch):
    from app.db import get_conn, utc_now

    db_file = tmp_path / "soap_test.db"
    monkeypatch.setattr(settings, "DB_PATH", db_file)
    init_db(db_file)
    with get_conn(db_file) as conn:
        now = utc_now()
        conn.execute(
            "INSERT INTO claims (claim_id, status, created_at, updated_at) VALUES (?, 'ready', ?, ?)",
            ("CLM-TEST-1", now, now),
        )

    client = StarrSoapClient(mock=True)
    r1 = client.submit_claim_decision("CLM-TEST-1", "PARTIAL", 35000, "M7 Senior non-network capped at 30%")
    r2 = client.submit_claim_decision("CLM-TEST-1", "PARTIAL", 35000, "M7 Senior non-network capped at 30%")
    assert r1["request_id"] == r2["request_id"]
    assert r1["reference_number"] == r2["reference_number"]
    assert r1["idempotent_replay"] is False
    assert r2["idempotent_replay"] is True

    status = client.get_claim_status("CLM-TEST-1")
    assert status["ReferenceNumber"] == r1["reference_number"]


# ---------------------------------------------------------------------------
# 6. Exact Eval Hook Contract & Workbench Auth API
# ---------------------------------------------------------------------------

def test_api_health_auth_and_eval_hook_contract(tmp_path: Path, monkeypatch):
    import asyncio
    import httpx

    db_file = tmp_path / "api_test.db"
    monkeypatch.setattr(settings, "DB_PATH", db_file)
    monkeypatch.setattr(settings, "ENABLE_EVAL_HOOK", True)
    init_db(db_file)

    from app import main as main_mod
    from app.pipeline import _update_eval_job

    enqueued = []

    async def fake_enqueue(payload):
        enqueued.append(payload)

    monkeypatch.setattr(main_mod.worker_pool, "enqueue", fake_enqueue)

    async def run():
        transport = httpx.ASGITransport(app=main_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Health
            h = await client.get("/api/health")
            assert h.status_code == 200
            assert h.json()["rules_versions"] == ["2026-v1", "2027-v2"]

            # Auth login
            login = await client.post("/api/auth/login", json={"username": "officer", "password": "starr-officer-2026"})
            assert login.status_code == 200
            token = login.json()["access_token"]
            me = await client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
            assert me.status_code == 200
            assert me.json()["username"] == "officer"

            # Test hook POST returns {"status_url": ...}
            res = await client.post("/api/eval/claims", json={
                "claim_id": "HOOK-TEST-01",
                "policy_number": "STH2400074",
                "files": ["https://example.invalid/scan_01.pdf"],
                "network": False,
            })
            assert res.status_code == 200
            body = res.json()
            assert "status_url" in body
            assert len(enqueued) == 1
            assert enqueued[0]["network"] is False
            path = "/" + body["status_url"].split("/", 3)[3]
            st = await client.get(path)
            assert st.status_code == 200
            assert st.json()["status"] == "queued"

            # Verify ready response includes required fields + M7 claim_type
            _update_eval_job(
                enqueued[0]["job_id"],
                "ready",
                result={
                    "decision": "partial",
                    "payable_amount": 35000,
                    "claim_type": "daycare",
                    "fields": {
                        "patient_name": "Test Patient",
                        "admission_date": "2027-01-10",
                        "discharge_date": "2027-01-10",
                        "diagnosis": "Cataract",
                        "total_billed": 50000,
                    },
                    "fraud_flags": [],
                },
            )
            st2 = await client.get(path)
            assert st2.status_code == 200
            payload = st2.json()
            assert payload["status"] == "ready"
            assert payload["result"]["claim_type"] in ("inpatient", "daycare")
            for key in ("decision", "payable_amount", "claim_type", "fields", "fraud_flags"):
                assert key in payload["result"]
            for fkey in ("patient_name", "admission_date", "discharge_date", "diagnosis", "total_billed"):
                assert fkey in payload["result"]["fields"]

    asyncio.run(run())
