"""Deterministic fraud and document-quality signal detector (Clause 7.4).

Emits the exact required fraud flags:
- duplicate_bill
- impossible_dates
- total_mismatch
- name_age_mismatch
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any

from rapidfuzz import fuzz

from app.db import get_conn
from app.rules import parse_date


def normalize_text(value: str | None) -> str:
    if not value:
        return ""
    s = value.lower().strip()
    s = re.sub(r"^(mr|mrs|ms|dr|shri|smt)\.?\s+", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def hamming_distance(hex_a: str | None, hex_b: str | None) -> int:
    if not hex_a or not hex_b or len(hex_a) != len(hex_b):
        return 999
    try:
        return bin(int(hex_a, 16) ^ int(hex_b, 16)).count("1")
    except ValueError:
        return 999


def detect_fraud_signals(
    claim_id: str,
    extracted: dict[str, Any],
    policy: dict[str, Any] | None,
    page_hashes: list[dict[str, Any]] | None = None,
    db_path=None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Return (flags, details) for a single claim."""
    flags: list[str] = []
    details: list[dict[str, Any]] = []

    def add_flag(code: str, message: str, severity: str = "high", evidence: dict[str, Any] | None = None):
        if code not in flags:
            flags.append(code)
        details.append({
            "flag": code,
            "severity": severity,
            "clause": "7.4",
            "message": message,
            "evidence": evidence or {},
        })

    # 1. Impossible / inconsistent dates
    adm = parse_date(extracted.get("admission_date"))
    dis = parse_date(extracted.get("discharge_date"))
    bill_dt = parse_date(extracted.get("bill_date"))

    # Check primary admission/discharge
    if adm and dis and dis < adm:
        add_flag(
            "impossible_dates",
            f"Discharge date ({dis.isoformat()}) is before admission date ({adm.isoformat()}).",
            evidence={"admission_date": adm.isoformat(), "discharge_date": dis.isoformat()},
        )
    # Check per-document date conflicts (e.g. discharge summary vs bill)
    doc_dates = extracted.get("document_dates") or []
    for dd in doc_dates:
        da = parse_date(dd.get("admission_date"))
        ddis = parse_date(dd.get("discharge_date"))
        if da and ddis and ddis < da:
            add_flag(
                "impossible_dates",
                f"On {dd.get('filename', 'document')}: discharge date ({ddis.isoformat()}) precedes admission date ({da.isoformat()}).",
                evidence=dd,
            )
    if adm and bill_dt and bill_dt < adm:
        add_flag(
            "impossible_dates",
            f"Bill date ({bill_dt.isoformat()}) is before admission date ({adm.isoformat()}).",
            evidence={"bill_date": bill_dt.isoformat(), "admission_date": adm.isoformat()},
        )
    # Implausible future year check (> 2030) or pre-2000
    for lbl, dval in (("admission_date", adm), ("discharge_date", dis)):
        if dval and (dval.year < 2000 or dval.year > 2030):
            add_flag(
                "impossible_dates",
                f"Unrealistic {lbl}: {dval.isoformat()}.",
                evidence={lbl: dval.isoformat()},
            )

    # 2. Bill total mismatch vs sum of line items
    line_items = extracted.get("line_items") or []
    total_billed = float(extracted.get("total_billed") or 0.0)
    if line_items and total_billed > 0:
        line_sum = round(sum(float(li.get("amount") or 0.0) for li in line_items), 2)
        delta = round(total_billed - line_sum, 2)
        if abs(delta) > 5.0:  # INR 5 tolerance for rounding
            add_flag(
                "total_mismatch",
                f"Final bill total INR {total_billed:,.2f} does not match sum of line items INR {line_sum:,.2f} (difference INR {delta:+,.2f}).",
                evidence={"total_billed": total_billed, "line_items_sum": line_sum, "delta": delta},
            )

    # 3. Name / age mismatch across documents and core policy record
    names_seen: list[tuple[str, str]] = []
    for entry in extracted.get("patient_names_by_doc") or []:
        if entry.get("name"):
            names_seen.append((entry.get("doc_type", "doc"), entry["name"]))

    ages_seen: list[tuple[str, int]] = []
    for entry in extracted.get("ages_by_doc") or []:
        if entry.get("age") and 0 < int(entry["age"]) <= 120:
            ages_seen.append((entry.get("doc_type", "doc"), int(entry["age"])))

    if policy and policy.get("member_name"):
        names_seen.append(("policy", str(policy["member_name"])))
    if policy and policy.get("age"):
        ages_seen.append(("policy", int(policy["age"])))

    # Compare pairwise patient names (ignore very short OCR noise)
    clean_names = [(src, n, normalize_text(n)) for src, n in names_seen if len(normalize_text(n)) >= 4]
    if len(clean_names) >= 2:
        ref_src, ref_raw, ref_norm = clean_names[-1]  # prefer policy record if present
        for src, raw, norm in clean_names[:-1]:
            score = fuzz.token_sort_ratio(ref_norm, norm)
            partial = fuzz.partial_ratio(ref_norm, norm)
            if score < 70 and partial < 80:
                add_flag(
                    "name_age_mismatch",
                    f"Patient name mismatch: '{raw}' ({src}) vs '{ref_raw}' ({ref_src}) (similarity {score}%).",
                    evidence={"source_a": src, "name_a": raw, "source_b": ref_src, "name_b": ref_raw, "score": score},
                )
                break

    if len(ages_seen) >= 2:
        ref_src, ref_age = ages_seen[-1]
        for src, age_val in ages_seen[:-1]:
            if abs(age_val - ref_age) > 3:
                add_flag(
                    "name_age_mismatch",
                    f"Patient age mismatch: {age_val} yrs ({src}) vs {ref_age} yrs ({ref_src}).",
                    evidence={"source_a": src, "age_a": age_val, "source_b": ref_src, "age_b": ref_age},
                )
                break

    # 4. Duplicate bill detection across claims (SQLite bill_fingerprints + perceptual hash)
    hosp_norm = normalize_text(extracted.get("hospital_name"))
    bill_no_norm = normalize_text(extracted.get("bill_number"))
    patient_norm = normalize_text(extracted.get("patient_name"))
    adm_str = adm.isoformat() if adm else ""

    with get_conn(db_path) as conn:
        # 4a. Exact bill number + hospital match in another claim
        if hosp_norm and bill_no_norm and len(bill_no_norm) >= 4:
            row = conn.execute(
                """
                SELECT claim_id, filename, total_billed, admission_date
                FROM bill_fingerprints
                WHERE claim_id != ? AND hospital_norm = ? AND bill_number_norm = ?
                LIMIT 1
                """,
                (claim_id, hosp_norm, bill_no_norm),
            ).fetchone()
            if row:
                add_flag(
                    "duplicate_bill",
                    f"Same bill number ({extracted.get('bill_number')}) from {extracted.get('hospital_name')} was already submitted in claim {row['claim_id']}.",
                    evidence={"matching_claim_id": row["claim_id"], "bill_number": extracted.get("bill_number"), "hospital": extracted.get("hospital_name")},
                )

        # 4b. Same patient + admission_date + total_billed in another claim
        if "duplicate_bill" not in flags and patient_norm and adm_str and total_billed > 0:
            row = conn.execute(
                """
                SELECT claim_id, filename, bill_number_norm, total_billed
                FROM bill_fingerprints
                WHERE claim_id != ? AND patient_norm = ? AND admission_date = ?
                  AND ABS(total_billed - ?) < 2.0
                LIMIT 1
                """,
                (claim_id, patient_norm, adm_str, total_billed),
            ).fetchone()
            if row:
                add_flag(
                    "duplicate_bill",
                    f"Duplicate claim signature (same patient, admission date {adm_str}, and bill INR {total_billed:,.0f}) matches claim {row['claim_id']}.",
                    evidence={"matching_claim_id": row["claim_id"], "admission_date": adm_str, "total_billed": total_billed},
                )

        # 4c. Perceptual image hash match for bill pages across other claims
        if "duplicate_bill" not in flags and page_hashes:
            bill_pages = [p for p in page_hashes if p.get("doc_type") == "bill" and p.get("phash")]
            if bill_pages:
                other_rows = conn.execute(
                    """
                    SELECT claim_id, filename, phash
                    FROM claim_pages
                    WHERE claim_id != ? AND doc_type = 'bill' AND phash IS NOT NULL AND phash != ''
                    """,
                    (claim_id,),
                ).fetchall()
                for bp in bill_pages:
                    for other in other_rows:
                        dist = hamming_distance(bp["phash"], other["phash"])
                        if dist <= 6:
                            add_flag(
                                "duplicate_bill",
                                f"Bill scan visually matches {other['claim_id']}/{other['filename']} (perceptual hash distance {dist}/64).",
                                evidence={
                                    "matching_claim_id": other["claim_id"],
                                    "matching_file": other["filename"],
                                    "file": bp.get("filename"),
                                    "hamming_distance": dist,
                                },
                            )
                            break
                    if "duplicate_bill" in flags:
                        break

    return flags, details


def store_bill_fingerprint(
    claim_id: str,
    extracted: dict[str, Any],
    filename: str = "",
    phash: str = "",
    content_hash: str = "",
    db_path=None,
) -> None:
    from app.db import utc_now

    hosp_norm = normalize_text(extracted.get("hospital_name"))
    bill_no_norm = normalize_text(extracted.get("bill_number"))
    patient_norm = normalize_text(extracted.get("patient_name"))
    adm = parse_date(extracted.get("admission_date"))
    adm_str = adm.isoformat() if adm else ""
    total_billed = float(extracted.get("total_billed") or 0.0)

    if not (hosp_norm or bill_no_norm or patient_norm or total_billed > 0):
        return

    with get_conn(db_path) as conn:
        conn.execute(
            "DELETE FROM bill_fingerprints WHERE claim_id = ?",
            (claim_id,),
        )
        conn.execute(
            """
            INSERT INTO bill_fingerprints
            (claim_id, filename, hospital_norm, bill_number_norm, patient_norm, admission_date, total_billed, phash, content_hash, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                claim_id,
                filename,
                hosp_norm,
                bill_no_norm,
                patient_norm,
                adm_str,
                total_billed,
                phash,
                content_hash,
                utc_now(),
            ),
        )
