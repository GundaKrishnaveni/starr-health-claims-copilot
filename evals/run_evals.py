"""Reproducible evaluation suite for Starr Health Claims Copilot.

Runs:
  1. Gold set (20 scanned claims from data/starr_claims_v1/gold_set_20.json)
  2. M7 change-request suite (6 cases: day-care, non-network, both, pre-cutoff control)

Computes:
  - Field-level F1 (patient_name, admission_date, discharge_date, diagnosis, total_billed)
  - Payable amount MAE (INR) and exact/tolerance match rate
  - Decision accuracy
  - Claim type & rules version accuracy
  - Cost per claim (INR) and latency per step (ms)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from rapidfuzz import fuzz

from app.config import settings
from app.db import get_conn, init_db
from app.ingestion import (
    aggregate_claim_fields,
    classify_page,
    extract_page_structured,
    render_file_to_pages,
    run_ocr_on_image,
)
from app.fraud import detect_fraud_signals, hamming_distance
from app.rules import LineItemInput, PolicyInfo, adjudicate_claim
from app.soap_client import soap_client

REPORTS_DIR = BASE_DIR / "evals" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def norm_str(s: Any) -> str:
    return " ".join(str(s or "").lower().strip().split())


def field_matches(field_name: str, pred: Any, gold: Any) -> bool:
    if field_name == "total_billed":
        try:
            return abs(float(pred or 0) - float(gold or 0)) <= 5.0
        except Exception:
            return False
    if field_name in ("admission_date", "discharge_date"):
        return norm_str(pred) == norm_str(gold)
    # Fuzzy match for OCR'd text fields
    p, g = norm_str(pred), norm_str(gold)
    if not p and not g:
        return True
    if not p or not g:
        return False
    return fuzz.token_sort_ratio(p, g) >= 85 or fuzz.partial_ratio(p, g) >= 90


def build_m7_cases() -> list[dict[str, Any]]:
    """6 synthetic M7 test cases covering day-care, non-network, both, and 2027-01-01 cut-off."""
    return [
        {
            "case_id": "M7-01",
            "title": "Day-care cataract (2027-v2, Senior, network=true)",
            "policy": PolicyInfo("STH2700001", "SENIOR", "Kamala Devi", 68, "F", "1958-05-10", 500000, "2022-01-01"),
            "admission_date": "2027-01-10",
            "discharge_date": "2027-01-10",
            "diagnosis": "Cataract",
            "procedure": "Phacoemulsification day care",
            "discharge_text": "Patient admitted for day care cataract surgery. Discharged same evening.",
            "room_type": "normal",
            "room_rent_per_day": 9000,  # exceeds Senior ₹5,000 limit, MUST be waived!
            "network": True,
            "line_items": [
                LineItemInput("Room rent", 9000),
                LineItemInput("Surgeon fees", 25000),
                LineItemInput("IOL Implant", 18000),
                LineItemInput("Gloves", 500),  # 5.1 non-payable STILL applies
            ],
            "expected": {
                "rules_version": "2027-v2",
                "claim_type": "daycare",
                "decision": "partial",
                # After non-payable ₹500 -> ₹52,000; cataract sub-limit ₹30,000; Senior 20% co-pay -> ₹24,000
                "payable_amount": 24000,
            },
        },
        {
            "case_id": "M7-02",
            "title": "Same-day lithotripsy (2027-v2, Smart age 45, network=true)",
            "policy": PolicyInfo("STH2700002", "SMART", "Rohan Mehta", 45, "M", "1981-04-01", 500000, "2023-06-01"),
            "admission_date": "2027-02-15",
            "discharge_date": "2027-02-15",
            "diagnosis": "Kidney stones",
            "procedure": "ESWL lithotripsy",
            "discharge_text": "Admitted and discharged on same day post ESWL.",
            "room_type": "normal",
            "room_rent_per_day": 10000,  # exceeds Smart 1% (₹5,000), waived as daycare!
            "network": True,
            "line_items": [
                LineItemInput("Room rent", 10000),
                LineItemInput("OT charges", 20000),
                LineItemInput("Surgeon fees", 15000),
                LineItemInput("Pharmacy", 4000),
                LineItemInput("Toiletries", 1000),  # 5.1 non-payable
                LineItemInput("Admission kit", 500),  # 5.1 non-payable
            ],
            "expected": {
                "rules_version": "2027-v2",
                "claim_type": "daycare",
                "decision": "partial",
                # No room-rent cap! 49,000 payable, 1,500 non-payables (>1000 -> partial), 0% co-pay
                "payable_amount": 49000,
            },
        },
        {
            "case_id": "M7-03",
            "title": "Non-network inpatient Senior (brief example: 20%+15% capped at 30%)",
            "policy": PolicyInfo("STH2700003", "SENIOR", "Suresh Iyer", 70, "M", "1956-08-12", 500000, "2020-01-01"),
            "admission_date": "2027-03-01",
            "discharge_date": "2027-03-04",
            "diagnosis": "Pneumonia",
            "procedure": "Medical management",
            "discharge_text": "Inpatient stay for 3 days.",
            "room_type": "normal",
            "room_rent_per_day": 4000,
            "network": False,
            "line_items": [
                LineItemInput("Room rent", 12000),
                LineItemInput("Nursing charges", 8000),
                LineItemInput("Doctor visit charges", 15000),
                LineItemInput("Pharmacy", 15000),
                LineItemInput("Documentation charges", 500),
            ],
            "expected": {
                "rules_version": "2027-v2",
                "claim_type": "inpatient",
                "decision": "partial",
                # ₹50,000 after deductions; Senior 20% + non-network 15% = 35% -> capped at 30% -> ₹35,000
                "payable_amount": 35000,
            },
        },
        {
            "case_id": "M7-04",
            "title": "Non-network inpatient Smart age 65 (10%+15% = 25%)",
            "policy": PolicyInfo("STH2700004", "SMART", "Meena Kapoor", 65, "F", "1961-02-01", 600000, "2021-01-01"),
            "admission_date": "2027-01-20",
            "discharge_date": "2027-01-22",
            "diagnosis": "Dengue fever",
            "procedure": "Medical management",
            "discharge_text": "Inpatient care for dengue.",
            "room_type": "normal",
            "room_rent_per_day": 5000,
            "network": False,
            "line_items": [
                LineItemInput("Room rent", 10000),
                LineItemInput("Nursing charges", 10000),
                LineItemInput("Doctor visit charges", 20000),
                LineItemInput("Pharmacy", 20000),
            ],
            "expected": {
                "rules_version": "2027-v2",
                "claim_type": "inpatient",
                "decision": "partial",
                # ₹60,000 * (1 - 0.25) = ₹45,000
                "payable_amount": 45000,
            },
        },
        {
            "case_id": "M7-05",
            "title": "Day-care AND non-network combined (chemotherapy, Family plan)",
            "policy": PolicyInfo("STH2700005", "FAMILY", "Anita Verma", 42, "F", "1984-09-14", 800000, "2022-05-01"),
            "admission_date": "2027-04-05",
            "discharge_date": "2027-04-06",
            "diagnosis": "Lymphoma",
            "procedure": "Day-care chemotherapy cycle 3",
            "discharge_text": "Completed day-care chemotherapy infusion with overnight observation.",
            "room_type": "normal",
            "room_rent_per_day": 10000,  # exceeds Family ₹6,000 limit, waived as day-care!
            "network": False,
            "line_items": [
                LineItemInput("Room rent", 10000),
                LineItemInput("Doctor visit charges", 10000),
                LineItemInput("Pharmacy", 40000),
                LineItemInput("Gloves", 1000),  # 5.1 non-payable
            ],
            "expected": {
                "rules_version": "2027-v2",
                "claim_type": "daycare",
                "decision": "partial",
                # Room rent NOT capped -> ₹60,000 after ₹1,000 gloves; Family 0% + non-network 15% = ₹51,000
                "payable_amount": 51000,
            },
        },
        {
            "case_id": "M7-06",
            "title": "Pre-cutoff boundary (2026-12-31, Senior, network=false -> 2026-v1)",
            "policy": PolicyInfo("STH2700006", "SENIOR", "Prakash Rao", 69, "M", "1957-11-11", 500000, "2020-01-01"),
            "admission_date": "2026-12-31",
            "discharge_date": "2026-12-31",
            "diagnosis": "Pneumonia",
            "procedure": "Day care observation",
            "discharge_text": "Day care observation prior to new policy year.",
            "room_type": "normal",
            "room_rent_per_day": 10000,  # exceeds Senior ₹5,000 -> MUST apply 50% prop deduction under 2026-v1!
            "network": False,  # MUST NOT add 15% non-network co-pay under 2026-v1!
            "line_items": [
                LineItemInput("Room rent", 10000),
                LineItemInput("Nursing charges", 10000),
                LineItemInput("Pharmacy", 20000),
            ],
            "expected": {
                "rules_version": "2026-v1",
                "claim_type": "inpatient",
                "decision": "partial",
                # Ratio 0.5: room 5k + nursing 5k + pharmacy 20k = 30k; Senior 20% only -> ₹24,000
                "payable_amount": 24000,
            },
        },
    ]


def eval_m7_suite(force_v1_baseline: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cases = build_m7_cases()
    results = []
    exact_payable = 0
    exact_decision = 0
    exact_claim_type = 0
    exact_version = 0
    abs_errors = []

    for c in cases:
        t0 = time.monotonic()
        adj = adjudicate_claim(
            policy=c["policy"],
            line_items=c["line_items"],
            admission_date=c["admission_date"],
            discharge_date=c["discharge_date"],
            diagnosis=c["diagnosis"],
            procedure=c["procedure"],
            discharge_text=c["discharge_text"],
            room_type=c["room_type"],
            room_rent_per_day=c["room_rent_per_day"],
            network=c["network"],
            force_rules_version="2026-v1" if force_v1_baseline else None,
        )
        ms = (time.monotonic() - t0) * 1000
        exp = c["expected"]
        err = abs(adj.payable_amount - exp["payable_amount"])
        abs_errors.append(err)
        if err <= 10:
            exact_payable += 1
        if adj.decision == exp["decision"]:
            exact_decision += 1
        if adj.claim_type == exp["claim_type"]:
            exact_claim_type += 1
        if adj.rules_version == exp["rules_version"]:
            exact_version += 1

        results.append({
            "case_id": c["case_id"],
            "title": c["title"],
            "expected_version": exp["rules_version"],
            "pred_version": adj.rules_version,
            "expected_claim_type": exp["claim_type"],
            "pred_claim_type": adj.claim_type,
            "expected_decision": exp["decision"],
            "pred_decision": adj.decision,
            "expected_payable": exp["payable_amount"],
            "pred_payable": adj.payable_amount,
            "abs_error": err,
            "latency_ms": round(ms, 2),
            "passed": err <= 10 and adj.decision == exp["decision"] and adj.claim_type == exp["claim_type"] and adj.rules_version == exp["rules_version"],
        })

    n = len(cases)
    summary = {
        "total_cases": n,
        "passed": sum(1 for r in results if r["passed"]),
        "payable_mae_inr": round(sum(abs_errors) / n, 1),
        "payable_exact_pct": round(exact_payable / n * 100, 1),
        "decision_accuracy_pct": round(exact_decision / n * 100, 1),
        "claim_type_accuracy_pct": round(exact_claim_type / n * 100, 1),
        "version_accuracy_pct": round(exact_version / n * 100, 1),
    }
    return summary, results


def eval_gold_20(limit: int = 20, force_v1_baseline: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    gold_path = settings.DATASET_DIR / "gold_set_20.json"
    idx_path = settings.DATASET_DIR / "claims_index.json"
    gold_rows = json.loads(gold_path.read_text(encoding="utf-8"))[:limit]
    idx_map = {c["claim_id"]: c for c in json.loads(idx_path.read_text(encoding="utf-8"))}

    tmp_pages = BASE_DIR / "runtime_data" / "eval_pages"
    tmp_pages.mkdir(parents=True, exist_ok=True)

    fields_tracked = ["patient_name", "admission_date", "discharge_date", "diagnosis", "total_billed"]
    field_tp = {f: 0 for f in fields_tracked}
    field_fp = {f: 0 for f in fields_tracked}
    field_fn = {f: 0 for f in fields_tracked}

    abs_errors = []
    exact_payable = 0
    within_1pct = 0
    decision_ok = 0
    ocr_times = []
    soap_times = []
    rules_times = []
    results = []

    for gold in gold_rows:
        cid = gold["claim_id"]
        entry = idx_map[cid]
        policy_no = entry["policy_number"]
        claim_dir = settings.DATASET_DIR / "claims" / cid

        t0 = time.monotonic()
        parsed_pages = []
        seen_hashes: list[tuple[str, str]] = []
        for fname in entry["files"]:
            fpath = claim_dir / fname
            if not fpath.exists():
                continue
            rendered = render_file_to_pages(fpath, tmp_pages / cid)
            for rp in rendered:
                ocr_cache = Path(rp["image_path"] + ".ocr.json")
                if ocr_cache.exists():
                    cached = json.loads(ocr_cache.read_text(encoding="utf-8"))
                    txt, conf, eng = cached["text"], cached["conf"], cached["eng"]
                else:
                    txt, conf, eng = run_ocr_on_image(rp["image_path"], rp.get("embedded_text", ""))
                    ocr_cache.write_text(json.dumps({"text": txt, "conf": conf, "eng": eng}), encoding="utf-8")
                dtype, dconf = classify_page(txt)
                extracted = extract_page_structured(dtype, txt, fname, rp["page_number"])
                is_dup = False
                for ph, _ in seen_hashes:
                    if hamming_distance(rp["phash"], ph) <= 4:
                        is_dup = True
                        break
                if not is_dup:
                    seen_hashes.append((rp["phash"], fname))
                parsed_pages.append({
                    "filename": fname,
                    "page_number": rp["page_number"],
                    "doc_type": dtype,
                    "ocr_text": txt,
                    "ocr_confidence": conf,
                    "phash": rp["phash"],
                    "extracted": extracted,
                    "is_duplicate": is_dup,
                })
        ocr_ms = int((time.monotonic() - t0) * 1000)
        ocr_times.append(ocr_ms)

        agg = aggregate_claim_fields(parsed_pages)

        t1 = time.monotonic()
        try:
            policy_dict = soap_client.get_policy(policy_no)
        except Exception as exc:
            print(f"  [WARN] SOAP get_policy failed for {cid} ({policy_no}): {exc}")
            policy_dict = {"policy_number": policy_no, "plan": "SMART", "sum_insured": 500000, "age": 40, "first_policy_start_date": "2022-01-01", "_fallback": True}
        soap_ms = int((time.monotonic() - t1) * 1000)
        soap_times.append(soap_ms)

        t2 = time.monotonic()
        fraud_flags, _ = detect_fraud_signals(
            claim_id=f"EVAL-{cid}",
            extracted=agg,
            policy=None if policy_dict.get("_fallback") else policy_dict,
            page_hashes=[{"filename": p["filename"], "doc_type": p["doc_type"], "phash": p["phash"]} for p in parsed_pages],
        )
        policy_obj = PolicyInfo.from_dict(policy_dict)
        line_inputs = [
            LineItemInput(li["description"], float(li["amount"]), li.get("source_file"), li.get("page_number"))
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
            network=True,
            fraud_flags=fraud_flags,
            force_rules_version="2026-v1" if force_v1_baseline else None,
        )
        rules_ms = int((time.monotonic() - t2) * 1000)
        rules_times.append(rules_ms)

        # Field-level F1 accounting
        f_status = {}
        for fn in fields_tracked:
            pv = agg.get(fn)
            gv = gold.get(fn)
            ok = field_matches(fn, pv, gv)
            f_status[fn] = {"pred": pv, "gold": gv, "ok": ok}
            if ok and gv not in (None, ""):
                field_tp[fn] += 1
            else:
                if pv not in (None, "", 0):
                    field_fp[fn] += 1
                if gv not in (None, ""):
                    field_fn[fn] += 1

        err = abs(adj.payable_amount - int(gold["payable_amount"]))
        abs_errors.append(err)
        if err <= 10:
            exact_payable += 1
        if err <= max(10, 0.01 * max(1, int(gold["payable_amount"]))):
            within_1pct += 1
        dec_ok = adj.decision == gold["decision"]
        if dec_ok:
            decision_ok += 1

        mark = "OK" if (dec_ok and err <= 10) else "DIFF"
        print(
            f"[{mark:4s}] {cid} | {policy_obj.plan:6s} | dec: {adj.decision:7s} (exp {gold['decision']:7s}) | "
            f"pay: {adj.payable_amount:>7} (exp {gold['payable_amount']:>7}, err {err:>5}) | "
            f"flags={fraud_flags} | ocr={ocr_ms}ms soap={soap_ms}ms"
        )
        results.append({
            "claim_id": cid,
            "plan": policy_obj.plan,
            "expected_decision": gold["decision"],
            "pred_decision": adj.decision,
            "expected_payable": gold["payable_amount"],
            "pred_payable": adj.payable_amount,
            "abs_error": err,
            "fraud_flags": fraud_flags,
            "clauses": adj.policy_clauses,
            "claim_type": adj.claim_type,
            "rules_version": adj.rules_version,
            "fields": f_status,
            "ocr_ms": ocr_ms,
            "soap_ms": soap_ms,
            "rules_ms": rules_ms,
        })

    # Compute per-field and macro F1
    field_f1 = {}
    for fn in fields_tracked:
        tp, fp, fn_c = field_tp[fn], field_fp[fn], field_fn[fn]
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn_c) if (tp + fn_c) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        field_f1[fn] = round(f1 * 100, 1)

    n = len(results)
    summary = {
        "total_claims": n,
        "decision_accuracy_pct": round(decision_ok / n * 100, 1),
        "payable_exact_pct": round(exact_payable / n * 100, 1),
        "payable_within_1pct": round(within_1pct / n * 100, 1),
        "payable_mae_inr": round(sum(abs_errors) / n, 1),
        "macro_field_f1_pct": round(sum(field_f1.values()) / len(field_f1), 1),
        "field_f1_pct": field_f1,
        "avg_latency_ms": {
            "ocr_extract": int(sum(ocr_times) / n),
            "soap_policy": int(sum(soap_times) / n),
            "rules_fraud": int(sum(rules_times) / n),
        },
        "cost_per_claim_inr": 0.0,
    }
    return summary, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="2027-v2", help="Label for this eval run")
    parser.add_argument("--limit", type=int, default=20, help="Number of gold claims to evaluate")
    parser.add_argument("--baseline-v1", action="store_true", help="Force 2026-v1 rules for before/after comparison")
    args = parser.parse_args()

    init_db()
    print(f"=== Starr Health Claims Copilot Evals ({args.label}) ===")
    gold_summary, gold_results = eval_gold_20(limit=args.limit, force_v1_baseline=args.baseline_v1)
    m7_summary, m7_results = eval_m7_suite(force_v1_baseline=args.baseline_v1)

    print("\n--- GOLD SET (20) SUMMARY ---")
    print(json.dumps(gold_summary, indent=2))
    print("\n--- M7 SUITE (6) SUMMARY ---")
    print(json.dumps(m7_summary, indent=2))
    for r in m7_results:
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"  [{status}] {r['case_id']} | ver={r['pred_version']} (exp {r['expected_version']}) | "
            f"type={r['pred_claim_type']} (exp {r['expected_claim_type']}) | "
            f"pay={r['pred_payable']} (exp {r['expected_payable']})"
        )

    payload = {
        "label": args.label,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "rules_mode": "2026-v1 (baseline)" if args.baseline_v1 else "date-versioned (2026-v1 + 2027-v2)",
        "gold_summary": gold_summary,
        "m7_summary": m7_summary,
        "gold_results": gold_results,
        "m7_results": m7_results,
    }
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_file = REPORTS_DIR / f"eval_{args.label}_{ts}.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {out_file}")


if __name__ == "__main__":
    main()
