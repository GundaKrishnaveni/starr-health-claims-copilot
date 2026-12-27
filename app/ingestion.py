"""Document ingestion pipeline: PDF/image rendering, OCR, classification, structured extraction.

Extracts every field with source provenance (filename, page_number, snippet, confidence)
so officers can click any extracted field in the workbench and jump to the source scan.
"""
from __future__ import annotations

import hashlib
import mimetypes
import os
import re
import time
from pathlib import Path
from typing import Any

import cv2
import pymupdf as fitz  # PyMuPDF
import numpy as np
import pytesseract
from PIL import Image

from app.config import settings
from app.rules import parse_date

# Configure Tesseract executable if available
if settings.TESSERACT_CMD and Path(settings.TESSERACT_CMD).exists():
    pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute 64-bit difference perceptual hash (hex string)."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return f"{bits:016x}"


def render_file_to_pages(
    file_path: Path,
    output_dir: Path,
    dpi: int = 180,
) -> list[dict[str, Any]]:
    """Render a PDF or image file into PNG page images (and capture embedded PDF text if any)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = file_path.suffix.lower()
    pages: list[dict[str, Any]] = []

    if suffix == ".pdf":
        doc = fitz.open(str(file_path))
        try:
            for idx in range(len(doc)):
                page = doc[idx]
                embedded_text = (page.get_text("text") or "").strip()
                zoom = dpi / 72.0
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                out_name = f"{file_path.stem}_p{idx + 1}.png"
                out_path = output_dir / out_name
                pix.save(str(out_path))
                img = Image.open(out_path)
                pages.append({
                    "page_number": idx + 1,
                    "image_path": str(out_path),
                    "embedded_text": embedded_text,
                    "phash": compute_dhash(img),
                    "width": img.width,
                    "height": img.height,
                })
        finally:
            doc.close()
    else:
        img = Image.open(file_path).convert("RGB")
        # Upscale very small images slightly for sharper OCR
        if img.width < 900:
            scale = 1200 / max(1, img.width)
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.LANCZOS)
        out_name = f"{file_path.stem}_p1.png"
        out_path = output_dir / out_name
        img.save(str(out_path), format="PNG")
        pages.append({
            "page_number": 1,
            "image_path": str(out_path),
            "embedded_text": "",
            "phash": compute_dhash(img),
            "width": img.width,
            "height": img.height,
        })

    return pages


def preprocess_for_ocr(image_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (standard_gray, enhanced_binary) variants for OCR."""
    img = cv2.imread(image_path)
    if img is None:
        arr = np.asarray(Image.open(image_path).convert("RGB"))
        img = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Fast gentle denoise preserving thin text strokes
    denoised = cv2.GaussianBlur(gray, (3, 3), 0) if gray.shape[0] > 100 else gray

    # Contrast enhancement (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    # Adaptive threshold for faint scans or dark-header ID cards
    binary = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 14
    )
    return gray, binary


def detect_ocr_lang() -> str:
    """Use eng+hin when Hindi tessdata is installed, else configured OCR_LANG."""
    try:
        langs = pytesseract.get_languages(config="")
        if "hin" in langs and "eng" in langs:
            return "eng+hin"
    except Exception:
        pass
    return settings.OCR_LANG or "eng"


def run_ocr_on_image(image_path: str, embedded_text: str = "") -> tuple[str, float, str]:
    """Return (text, confidence_0_to_1, engine_name)."""
    if embedded_text and len(embedded_text.strip()) >= 80:
        return embedded_text.strip(), 0.99, "pdf_text"

    lang = detect_ocr_lang()
    try:
        gray, binary = preprocess_for_ocr(image_path)
        config = "--oem 3 --psm 6"
        data = pytesseract.image_to_data(gray, lang=lang, config=config, output_type=pytesseract.Output.DICT)
        text = pytesseract.image_to_string(gray, lang=lang, config=config)
        confs = [int(c) for c in data.get("conf", []) if str(c).lstrip("-").isdigit() and int(c) >= 0]
        mean_conf = (sum(confs) / len(confs) / 100.0) if confs else 0.0

        # Fallback to binary variant if confidence is low or text is sparse (e.g. noisy scans/IDs)
        if mean_conf < 0.68 or len(text.strip()) < 60:
            data2 = pytesseract.image_to_data(binary, lang=lang, config="--oem 3 --psm 4", output_type=pytesseract.Output.DICT)
            text2 = pytesseract.image_to_string(binary, lang=lang, config="--oem 3 --psm 4")
            confs2 = [int(c) for c in data2.get("conf", []) if str(c).lstrip("-").isdigit() and int(c) >= 0]
            mean_conf2 = (sum(confs2) / len(confs2) / 100.0) if confs2 else 0.0
            if len(text2.strip()) > len(text.strip()) * 1.15 or mean_conf2 > mean_conf + 0.08:
                text, mean_conf = text2, mean_conf2

        return text.strip(), round(max(0.0, min(1.0, mean_conf)), 3), f"tesseract:{lang}"
    except Exception as exc:
        return f"[OCR_ERROR: {exc}]", 0.0, "tesseract_error"


def classify_page(text: str) -> tuple[str, float]:
    """Classify a document page into bill | discharge | prescription | id | lab_report | other."""
    tl = (text or "").lower()
    scores: dict[str, float] = {
        "bill": 0.0,
        "discharge": 0.0,
        "prescription": 0.0,
        "id": 0.0,
        "lab_report": 0.0,
        "other": 0.1,
    }

    # Bill indicators
    for kw, wt in [
        ("final bill", 5.0),
        ("invoice", 3.5),
        ("bill no", 3.5),
        ("particulars", 3.0),
        ("room rent", 2.5),
        ("amount (rs", 3.0),
        ("authorised signatory", 2.5),
        ("gstin", 2.5),
        ("total", 1.2),
        ("nursing charges", 2.0),
        ("pharmacy", 1.0),
    ]:
        if kw in tl:
            scores["bill"] += wt

    # Discharge summary indicators
    for kw, wt in [
        ("discharge summary", 6.0),
        ("course in hospital", 4.5),
        ("date of admission", 3.0),
        ("date of discharge", 3.0),
        ("treating doctor", 2.5),
        ("ip no", 2.5),
        ("diagnosis", 2.0),
        ("discharged in stable", 3.0),
        ("day care", 2.0),
        ("day-care", 2.0),
    ]:
        if kw in tl:
            scores["discharge"] += wt

    # Member ID card indicators
    for kw, wt in [
        ("starr health insurance", 5.0),
        ("member:", 3.0),
        ("sum insured", 3.5),
        ("dob:", 2.5),
        ("policy no", 2.0),
        ("plan:", 2.5),
        ("starr smart", 3.0),
        ("starr family", 3.0),
        ("starr senior", 3.0),
    ]:
        if kw in tl:
            scores["id"] += wt

    # Lab report indicators
    for kw, wt in [
        ("haemoglobin", 3.5),
        ("hemoglobin", 3.5),
        ("total wbc", 3.5),
        ("platelets", 3.0),
        ("creatinine", 3.0),
        ("diagnostics lab", 4.0),
        ("collected:", 2.5),
        ("/cumm", 3.0),
        ("mg/dl", 2.5),
        ("g/dl", 2.5),
        ("investigation report", 3.5),
    ]:
        if kw in tl:
            scores["lab_report"] += wt

    # Prescription indicators
    for kw, wt in [
        ("rx ", 3.0),
        ("tab ", 2.5),
        ("cap ", 2.5),
        ("mbbs", 3.0),
        ("1-0-1", 3.0),
        ("1-0-0", 3.0),
        ("0-0-1", 3.0),
        ("sos", 2.0),
        ("pantoprazole", 2.5),
        ("ibuprofen", 2.5),
        ("amoxiclav", 2.5),
        ("paracetamol", 2.0),
    ]:
        if kw in tl:
            scores["prescription"] += wt

    best_type, best_score = max(scores.items(), key=lambda kv: kv[1])
    total_pos = sum(v for v in scores.values() if v > 0)
    conf = round(min(0.99, best_score / max(1.0, total_pos)), 2) if best_score >= 2.0 else 0.35
    if best_score < 2.0:
        return "other", 0.35
    return best_type, conf


def _clean_date_str(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip().replace("O", "0").replace("o", "0")
    s = re.sub(r"[^0-9A-Za-z\-/ ]", "", s).strip()
    d = parse_date(s)
    return d.isoformat() if d else None


def _parse_amount(raw: str) -> float | None:
    if not raw:
        return None
    s = raw.strip()
    # Fix common OCR letter-digit confusions inside numeric strings
    s = s.replace("O", "0").replace("o", "0").replace("S", "5").replace("l", "1").replace("I", "1")
    s = s.replace(" ", "").replace(",", "")
    # Remove leading Rs./INR/₹
    s = re.sub(r"^(?:rs\.?|inr|₹)", "", s, flags=re.IGNORECASE)
    # Keep digits and at most one decimal dot
    m = re.search(r"(\d+(?:\.\d{1,2})?)", s)
    if not m:
        return None
    try:
        val = float(m.group(1))
        return val if val >= 0 else None
    except ValueError:
        return None


def _clean_name(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip()
    # Cut trailing noise like "Age:", "DOB:", multiple spaces, trailing punctuation
    s = re.split(r"\s{2,}|\b(?:Age|Sex|DOB|Policy|Collected|Date|IP\s*No)\b", s, maxsplit=1)[0]
    s = re.sub(r"^[:\-_\s]+|[:\-_\s,\.]+$", "", s)
    s = re.sub(r"[^A-Za-z\s\.\']", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) >= 3 else None


def _clean_diagnosis(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip()
    # Strip ICD-10 code in parentheses like "(A90)" or "[J18]"
    s = re.sub(r"\s*[\(\[]\s*[A-Z]\d{2}(?:\.\d+)?\s*[\)\]]\s*", "", s)
    s = re.sub(r"^[:\-_\s]+|[:\-_\s,\.]+$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) >= 3 else None


def _find_line_value(text: str, patterns: list[str]) -> str | None:
    for line in text.splitlines():
        for pat in patterns:
            m = re.search(pat, line, re.IGNORECASE)
            if m:
                return m.group(1).strip()
    return None


def extract_bill_fields(text: str, filename: str, page_number: int) -> dict[str, Any]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    hospital_name = None
    for ln in lines[:4]:
        if re.search(r"hospital|clinic|nursing|medical|health|centre|center|care|apollo|fortis|max|manipal|medanta|city", ln, re.IGNORECASE):
            hospital_name = re.sub(r"[^A-Za-z0-9\s&\-\.]", "", ln).strip()
            break
    if not hospital_name and lines:
        if "final bill" not in lines[0].lower() and "invoice" not in lines[0].lower():
            hospital_name = re.sub(r"[^A-Za-z0-9\s&\-\.]", "", lines[0]).strip()

    bill_no = _find_line_value(text, [r"bill\s*(?:no|number|#)\s*[:\-]?\s*([A-Za-z0-9/\-]+)"])
    bill_date = _clean_date_str(_find_line_value(text, [r"bill\s*date\s*[:\-]?\s*([0-9Oo\-/]{8,12})"]))
    patient_name = _clean_name(_find_line_value(text, [r"patient(?:\s*name)?\s*[:\-]?\s*(.+)"]))
    policy_no = _find_line_value(text, [r"policy\s*(?:no|number)\s*[:\-]?\s*([A-Za-z0-9]+)"])
    admission_date = _clean_date_str(_find_line_value(text, [r"(?:admitted|date\s*of\s*admission|admission\s*date)\s*[:\-]?\s*([0-9Oo\-/]{8,12})"]))
    discharge_date = _clean_date_str(_find_line_value(text, [r"(?:discharged|date\s*of\s*discharge|discharge\s*date)\s*[:\-]?\s*([0-9Oo\-/]{8,12})"]))

    age = None
    age_raw = _find_line_value(text, [r"age\s*(?:/\s*sex)?\s*[:\-]?\s*(\d{1,3})"])
    if age_raw and age_raw.isdigit():
        age = int(age_raw)

    # Room info: e.g. "Single room @ Rs 5,000/day x 6" or "ICU @ Rs 14,000/day x 3"
    room_line = _find_line_value(text, [r"room\s*[:\-]?\s*(.+)"])
    room_type = "icu" if room_line and re.search(r"\bicu\b", room_line, re.IGNORECASE) else "normal"
    room_rent_per_day = None
    room_days = None
    if room_line:
        m_rate = re.search(r"(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d+)?)\s*/\s*day", room_line, re.IGNORECASE)
        if m_rate:
            room_rent_per_day = _parse_amount(m_rate.group(1))
        m_days = re.search(r"[x×\*]\s*(\d{1,3})\b", room_line, re.IGNORECASE)
        if m_days:
            room_days = int(m_days.group(1))

    # Extract line items between Particulars header and TOTAL line
    line_items: list[dict[str, Any]] = []
    total_billed: float | None = None
    in_table = False
    skip_keywords = (
        "bill no", "bill date", "patient", "age", "sex", "policy", "admitted",
        "discharged", "room:", "gstin", "authorised", "authorized", "signatory",
        "final bill", "invoice", "particulars", "description", "amount",
    )

    for ln in lines:
        low = ln.lower()
        if "particulars" in low or ("description" in low and "amount" in low):
            in_table = True
            continue
        if re.match(r"^(?:grand\s+|net\s+|final\s+)?total\b", low):
            # Grab last numeric token on total line
            nums = re.findall(r"[\d,]+\.\d{2}|[\d,]{3,}", ln)
            if nums:
                val = _parse_amount(nums[-1])
                if val is not None:
                    total_billed = val
            in_table = False
            continue
        if "authorised" in low or "authorized" in low or "signatory" in low:
            in_table = False
            continue
        if not in_table and any(k in low for k in skip_keywords):
            continue

        # Match "Description [optional OCR specks] Amount" (allowing OCR spaces in "12, 000. 00")
        m = re.match(
            r"^([A-Za-z][A-Za-z0-9\s\(\)/\-\.,&]+?)\s*(?:[\s‘’'`\":;|\-~_,!\*\.\\\/]+)\s*(?:rs\.?|inr|₹)?\s*([\dOo]+(?:,\s*[\dOo]{2,3})*(?:\.\s*[\dOo]{1,2})?)\s*[\.\,\;\:\|‘’'`]*$",
            ln,
            re.IGNORECASE,
        )
        if m:
            desc = re.sub(r"[\s:\-\.,;\|‘’'`~\*]+$", "", m.group(1)).strip()
            amt = _parse_amount(m.group(2))
            if desc and amt is not None and amt > 0 and len(desc) >= 3:
                dlow = desc.lower()
                if dlow.startswith("total") or "gstin" in dlow or re.search(r"\b(?:pin|mob|tel)\b", dlow):
                    if dlow.startswith("total") and total_billed is None:
                        total_billed = amt
                    continue
                # Avoid picking up header date/room metadata lines when not in table
                if not in_table and not re.search(
                    r"room|nursing|doctor|surgeon|anaesth|anesth|ot\s|pharmacy|medicine|diagnostic|lab|consumable|implant|lens|iol|admission|toilet|attendant|docum|glove|diet|phone|cosmetic|procedure|ward|icu|package|surgery|chemotherapy|dialysis|lithotripsy|endoscop|tonsil",
                    dlow,
                ):
                    continue
                line_items.append({
                    "description": desc,
                    "amount": round(amt, 2),
                    "source_file": filename,
                    "page_number": page_number,
                })

    if total_billed is None and line_items:
        total_billed = round(sum(li["amount"] for li in line_items), 2)

    return {
        "doc_type": "bill",
        "hospital_name": hospital_name,
        "bill_number": bill_no,
        "bill_date": bill_date,
        "patient_name": patient_name,
        "age": age,
        "policy_number": policy_no.upper() if policy_no else None,
        "admission_date": admission_date,
        "discharge_date": discharge_date,
        "room_type": room_type,
        "room_rent_per_day": room_rent_per_day,
        "room_days": room_days,
        "line_items": line_items,
        "total_billed": round(total_billed, 2) if total_billed is not None else None,
        "source_file": filename,
        "page_number": page_number,
    }


def extract_discharge_fields(text: str, filename: str, page_number: int) -> dict[str, Any]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    hospital_name = None
    for ln in lines[:3]:
        if "discharge" not in ln.lower():
            hospital_name = re.sub(r"[^A-Za-z0-9\s&\-\.]", "", ln).strip()
            break

    patient_name = _clean_name(_find_line_value(text, [r"(?:patient\s*)?name\s*[:\-]?\s*(.+)"]))
    age = None
    age_raw = _find_line_value(text, [r"\bage\s*[:\-]?\s*(\d{1,3})"])
    if age_raw and age_raw.isdigit():
        age = int(age_raw)
    admission_date = _clean_date_str(_find_line_value(text, [r"date\s*of\s*admission\s*[:\-]?\s*([0-9Oo\-/]{8,12})", r"admitted\s*[:\-]?\s*([0-9Oo\-/]{8,12})"]))
    discharge_date = _clean_date_str(_find_line_value(text, [r"date\s*of\s*discharge\s*[:\-]?\s*([0-9Oo\-/]{8,12})", r"discharged\s*[:\-]?\s*([0-9Oo\-/]{8,12})"]))
    diagnosis = _clean_diagnosis(_find_line_value(text, [r"diagnosis\s*[:\-]?\s*(.+)"]))
    procedure = _find_line_value(text, [r"procedure\s*[:\-]?\s*(.+)"])
    doctor = _find_line_value(text, [r"treating\s*doctor\s*[:\-]?\s*(.+)"])
    is_daycare_text = bool(re.search(r"\bday[\s-]?care\b", text, re.IGNORECASE))
    is_accident = bool(re.search(r"\b(accident|rta|road\s*traffic|trauma|fall\s*injury)\b", text, re.IGNORECASE))

    return {
        "doc_type": "discharge",
        "hospital_name": hospital_name,
        "patient_name": patient_name,
        "age": age,
        "admission_date": admission_date,
        "discharge_date": discharge_date,
        "diagnosis": diagnosis,
        "procedure": procedure,
        "treating_doctor": doctor,
        "is_daycare_text": is_daycare_text,
        "is_accident": is_accident,
        "full_text": text,
        "source_file": filename,
        "page_number": page_number,
    }


def extract_id_fields(text: str, filename: str, page_number: int) -> dict[str, Any]:
    member_name = _clean_name(_find_line_value(text, [r"member\s*(?:name)?\s*[:\-]?\s*(.+)"]))
    policy_no = _find_line_value(text, [r"policy\s*(?:no|number)\s*[:\-]?\s*([A-Za-z0-9]+)"])
    plan = _find_line_value(text, [r"plan\s*[:\-]?\s*(.+)"])
    dob = _clean_date_str(_find_line_value(text, [r"(?:dob|date\s*of\s*birth)\s*[:\-]?\s*([0-9Oo\-/]{8,12})"]))
    sum_insured = None
    si_raw = _find_line_value(text, [r"sum\s*insured\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+)"])
    if si_raw:
        sum_insured = _parse_amount(si_raw)

    return {
        "doc_type": "id",
        "patient_name": member_name,
        "policy_number": policy_no.upper() if policy_no else None,
        "plan": plan,
        "date_of_birth": dob,
        "sum_insured": sum_insured,
        "source_file": filename,
        "page_number": page_number,
    }


def extract_lab_fields(text: str, filename: str, page_number: int) -> dict[str, Any]:
    patient_name = _clean_name(_find_line_value(text, [r"patient\s*[:\-]?\s*(.+)"]))
    collected = _clean_date_str(_find_line_value(text, [r"collected\s*[:\-]?\s*([0-9Oo\-/]{8,12})"]))
    return {
        "doc_type": "lab_report",
        "patient_name": patient_name,
        "collected_date": collected,
        "source_file": filename,
        "page_number": page_number,
    }


def extract_prescription_fields(text: str, filename: str, page_number: int) -> dict[str, Any]:
    patient_name = _clean_name(_find_line_value(text, [r"(?:patient\s*)?name\s*[:\-]?\s*(.+)"]))
    rx_date = _clean_date_str(_find_line_value(text, [r"date\s*[:\-]?\s*([0-9Oo\-/]{8,12})"]))
    return {
        "doc_type": "prescription",
        "patient_name": patient_name,
        "date": rx_date,
        "notes": text[:500],
        "source_file": filename,
        "page_number": page_number,
    }


def extract_page_structured(doc_type: str, text: str, filename: str, page_number: int) -> dict[str, Any]:
    if doc_type == "bill":
        return extract_bill_fields(text, filename, page_number)
    if doc_type == "discharge":
        return extract_discharge_fields(text, filename, page_number)
    if doc_type == "id":
        return extract_id_fields(text, filename, page_number)
    if doc_type == "lab_report":
        return extract_lab_fields(text, filename, page_number)
    if doc_type == "prescription":
        return extract_prescription_fields(text, filename, page_number)
    return {"doc_type": "other", "source_file": filename, "page_number": page_number}


def aggregate_claim_fields(pages: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge extracted fields from all non-duplicate pages into a canonical claim record + provenance."""
    bills = [p["extracted"] for p in pages if p["doc_type"] == "bill" and not p.get("is_duplicate")]
    discharges = [p["extracted"] for p in pages if p["doc_type"] == "discharge" and not p.get("is_duplicate")]
    ids = [p["extracted"] for p in pages if p["doc_type"] == "id" and not p.get("is_duplicate")]
    labs = [p["extracted"] for p in pages if p["doc_type"] == "lab_report" and not p.get("is_duplicate")]
    rxs = [p["extracted"] for p in pages if p["doc_type"] == "prescription" and not p.get("is_duplicate")]

    # Fallback if all bills were marked duplicate (still pick first)
    if not bills:
        bills = [p["extracted"] for p in pages if p["doc_type"] == "bill"]
    if not discharges:
        discharges = [p["extracted"] for p in pages if p["doc_type"] == "discharge"]

    bill = bills[0] if bills else {}
    dis = discharges[0] if discharges else {}
    mid = ids[0] if ids else {}

    def pick_with_prov(candidates: list[tuple[str | None, dict[str, Any]]]) -> tuple[Any, dict[str, Any] | None]:
        for val, src in candidates:
            if val is not None and val != "":
                return val, {"file": src.get("source_file"), "page": src.get("page_number"), "doc_type": src.get("doc_type")}
        return None, None

    patient_name, name_prov = pick_with_prov([
        (dis.get("patient_name"), dis),
        (bill.get("patient_name"), bill),
        (mid.get("patient_name"), mid),
        (labs[0].get("patient_name") if labs else None, labs[0] if labs else {}),
    ])
    adm_date, adm_prov = pick_with_prov([
        (dis.get("admission_date"), dis),
        (bill.get("admission_date"), bill),
    ])
    dis_date, dis_prov = pick_with_prov([
        (dis.get("discharge_date"), dis),
        (bill.get("discharge_date"), bill),
    ])
    diagnosis, diag_prov = pick_with_prov([
        (dis.get("diagnosis"), dis),
    ])
    procedure, proc_prov = pick_with_prov([
        (dis.get("procedure"), dis),
    ])
    policy_number, pol_prov = pick_with_prov([
        (mid.get("policy_number"), mid),
        (bill.get("policy_number"), bill),
    ])
    hospital_name, hosp_prov = pick_with_prov([
        (bill.get("hospital_name"), bill),
        (dis.get("hospital_name"), dis),
    ])

    # Combine line items from primary bill (or all unique bills if multiple distinct bills exist)
    line_items = list(bill.get("line_items") or [])
    total_billed = float(bill.get("total_billed") or 0.0)
    if total_billed == 0.0 and line_items:
        total_billed = round(sum(float(li.get("amount") or 0.0) for li in line_items), 2)

    # Collect per-document names, ages, dates for cross-document consistency fraud checks
    patient_names_by_doc = []
    ages_by_doc = []
    document_dates = []
    for p in pages:
        if p.get("is_duplicate"):
            continue
        ex = p.get("extracted") or {}
        if ex.get("patient_name"):
            patient_names_by_doc.append({
                "doc_type": p["doc_type"],
                "filename": p["filename"],
                "name": ex["patient_name"],
            })
        if ex.get("age"):
            ages_by_doc.append({
                "doc_type": p["doc_type"],
                "filename": p["filename"],
                "age": ex["age"],
            })
        if ex.get("admission_date") or ex.get("discharge_date"):
            document_dates.append({
                "doc_type": p["doc_type"],
                "filename": p["filename"],
                "admission_date": ex.get("admission_date"),
                "discharge_date": ex.get("discharge_date"),
            })

    discharge_full_text = "\n".join(d.get("full_text", "") for d in discharges)
    is_daycare_text = any(d.get("is_daycare_text") for d in discharges)
    is_accident = any(d.get("is_accident") for d in discharges)

    provenance = {
        "patient_name": name_prov,
        "admission_date": adm_prov,
        "discharge_date": dis_prov,
        "diagnosis": diag_prov,
        "procedure": proc_prov,
        "policy_number": pol_prov,
        "hospital_name": hosp_prov,
        "total_billed": {"file": bill.get("source_file"), "page": bill.get("page_number"), "doc_type": "bill"} if bill else None,
        "bill_number": {"file": bill.get("source_file"), "page": bill.get("page_number"), "doc_type": "bill"} if bill else None,
    }

    return {
        "patient_name": patient_name or "",
        "admission_date": adm_date or "",
        "discharge_date": dis_date or "",
        "diagnosis": diagnosis or "",
        "procedure": procedure or "",
        "policy_number": policy_number or "",
        "hospital_name": hospital_name or "",
        "bill_number": bill.get("bill_number") or "",
        "bill_date": bill.get("bill_date") or "",
        "room_type": bill.get("room_type") or "normal",
        "room_rent_per_day": bill.get("room_rent_per_day"),
        "room_days": bill.get("room_days"),
        "line_items": line_items,
        "total_billed": round(total_billed, 2),
        "is_daycare_text": is_daycare_text,
        "is_accident": is_accident,
        "discharge_text": discharge_full_text,
        "patient_names_by_doc": patient_names_by_doc,
        "ages_by_doc": ages_by_doc,
        "document_dates": document_dates,
        "provenance": provenance,
        "counts": {
            "bills": len(bills),
            "discharges": len(discharges),
            "ids": len(ids),
            "labs": len(labs),
            "prescriptions": len(rxs),
        },
    }
