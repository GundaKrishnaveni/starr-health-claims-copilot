"""Policy clause reasoning & grounded single-claim officer chat (Bonus).

IMPORTANT: The LLM NEVER calculates or overrides payable rupee amounts.
It only produces human-readable clause explanations citing exact policy
wording, and answers officer questions strictly grounded in the claim's
extracted documents and deterministic adjudication output.
Works fully offline (deterministic grounded synthesizer) and optionally
enhances responses with OpenAI or Gemini when configured via .env.
"""
from __future__ import annotations

import json
from typing import Any

import httpx

from app.config import settings

POLICY_CLAUSE_TEXT: dict[str, str] = {
    "1.1": (
        "Hospitalisation means admission for at least 24 consecutive hours, except day care procedures "
        "listed in Annexure II. [2027-v2 M7 amendment: Day-care claims — discharge summary mentions "
        "'day care'/'day-care' or same-day admission & discharge — waive room-rent capping (4.1) and "
        "proportionate deduction (4.2).]"
    ),
    "1.2": "Network hospital means a hospital empanelled with Starr Health.",
    "1.3": "Sum insured is the maximum amount payable in a policy year.",
    "2.1": (
        "In-patient treatment covers room rent, nursing, doctor and surgeon fees, OT charges, "
        "medicines, implants, consumables and diagnostics incurred during hospitalisation, subject to Section 4 limits."
    ),
    "3.1": (
        "Initial waiting period: expenses for any illness contracted within 30 days of the first policy start "
        "date are not payable. This does not apply to accidents."
    ),
    "3.2": (
        "Specific waiting period: treatment of cataract, inguinal hernia, knee replacement, hysterectomy and "
        "kidney stones is payable only after 24 months of continuous coverage from the first policy start date."
    ),
    "4.1": (
        "Room rent limit: Smart Health = 1% of SI/day normal (2% ICU); Family Floater = INR 6,000 normal "
        "(INR 12,000 ICU); Senior Care = INR 5,000 normal (INR 10,000 ICU)."
    ),
    "4.2": (
        "Proportionate deduction: if room rent exceeds 4.1 limit, room rent is capped and nursing, doctor visit, "
        "surgeon, anaesthetist and OT charges are reduced by (limit / actual). Pharmacy, implants, consumables and "
        "diagnostics are NOT reduced."
    ),
    "4.3": (
        "Cataract sub-limit (after other deductions): Smart Health = INR 40,000/eye; Family Floater = INR 35,000/eye; "
        "Senior Care = INR 30,000/eye."
    ),
    "5.1": (
        "Non-payable items: admission kit, toiletries, attendant charges, documentation charges, gloves, "
        "diet charges for attendant, telephone charges, cosmetic charges."
    ),
    "5.2": "Cosmetic treatment, self-inflicted injury and treatment outside India are excluded.",
    "6.1": (
        "Age/plan co-payment (after all other deductions and sub-limits): Smart Health = 10% if aged 61+ at admission; "
        "Family Floater = 0%; Senior Care = 20%."
    ),
    "6.2": (
        "[2027-v2 M7 amendment] Non-network hospital co-payment: 15% applies when treatment is at a non-network hospital, "
        "stacked on top of Clause 6.1 age co-pay, capped at 30% total co-pay."
    ),
    "7.4": (
        "Fraud and misrepresentation: claims supported by duplicate, altered or inconsistent documents "
        "will be investigated and may be denied."
    ),
}


def _call_optional_llm(system_prompt: str, user_prompt: str) -> str | None:
    if settings.LOCAL_ONLY_PROCESSING or settings.LLM_PROVIDER == "none":
        return None
    try:
        if settings.LLM_PROVIDER == "openai" and settings.OPENAI_API_KEY:
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {settings.OPENAI_API_KEY}"},
                json={
                    "model": settings.OPENAI_MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.1,
                    "max_tokens": 450,
                },
                timeout=15.0,
            )
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"].strip()
        elif settings.LLM_PROVIDER == "gemini" and settings.GEMINI_API_KEY:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.GEMINI_MODEL}:generateContent"
            resp = httpx.post(
                url,
                params={"key": settings.GEMINI_API_KEY},
                json={
                    "contents": [{"parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}]}],
                    "generationConfig": {"temperature": 0.1, "maxOutputTokens": 450},
                },
                timeout=15.0,
            )
            if resp.status_code == 200:
                cands = resp.json().get("candidates", [])
                if cands:
                    return cands[0]["content"]["parts"][0]["text"].strip()
    except Exception:
        return None
    return None


def generate_clause_reasoning(adjudication: dict[str, Any], fraud_details: list[dict[str, Any]]) -> str:
    """Produce concise, grounded clause reasoning with exact policy citations."""
    clauses = adjudication.get("policy_clauses") or []
    rules_ver = adjudication.get("rules_version", "2026-v1")
    claim_type = adjudication.get("claim_type", "inpatient")
    decision = adjudication.get("decision", "partial").upper()
    payable = adjudication.get("payable_amount", 0)
    total_billed = adjudication.get("total_billed", 0)

    lines = [
        f"Adjudication Summary ({rules_ver} | Claim type: {claim_type}): {decision} — "
        f"Payable INR {int(round(payable)):,} out of billed INR {int(round(total_billed)):,}."
    ]
    for step in adjudication.get("steps") or []:
        lines.append(f"- [{step.get('clause', 'Policy')}] {step.get('detail', '')}")

    if fraud_details:
        lines.append("Quality / Fraud Signals (Clause 7.4):")
        for fd in fraud_details:
            lines.append(f"- [{fd['flag']}] {fd['message']}")

    cited = [f"Clause {c}: {POLICY_CLAUSE_TEXT[c]}" for c in clauses if c in POLICY_CLAUSE_TEXT]
    if cited:
        lines.append("Cited Policy Wordings:")
        for ct in cited[:6]:
            lines.append(f"  • {ct}")

    deterministic = "\n".join(lines)

    # Optionally refine narrative (never changing numbers!) if external LLM is enabled
    llm_text = _call_optional_llm(
        "You are a health insurance claims copilot. Summarize the deterministic adjudication decision "
        "in 4-6 crisp bullet points for a claims officer. Cite exact clause numbers. NEVER alter any rupee amount.",
        deterministic,
    )
    return llm_text or deterministic


def answer_claim_chat(
    question: str,
    claim_record: dict[str, Any],
    pages: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Grounded single-claim Q&A for the Officer Workbench (Bonus feature)."""
    q = (question or "").strip()
    ql = q.lower()
    adj = claim_record.get("adjudication") or {}
    fields = claim_record.get("fields") or {}
    fraud_details = claim_record.get("fraud_details") or []
    citations: list[dict[str, Any]] = []

    # Build compact grounded context from claim pages
    context_chunks = []
    for p in pages:
        snippet = (p.get("ocr_text") or "")[:900]
        context_chunks.append(
            f"[File: {p.get('filename')} | Page {p.get('page_number')} | Type: {p.get('doc_type')}]\n{snippet}"
        )

    # Try optional LLM first when enabled
    if not settings.LOCAL_ONLY_PROCESSING and settings.LLM_PROVIDER != "none":
        sys_prompt = (
            "You are Starr Health Claims Copilot. Answer the officer's question ONLY using the provided "
            "claim documents, extracted fields, deterministic adjudication, and policy clauses. "
            "Cite filenames/pages and clause numbers. If the answer is not in the claim documents, say so."
        )
        usr_prompt = (
            f"CLAIM {claim_record.get('claim_id')} ({claim_record.get('policy_number')})\n"
            f"FIELDS: {json.dumps(fields)}\n"
            f"ADJUDICATION: {json.dumps({k: adj.get(k) for k in ('rules_version','claim_type','decision','payable_amount','total_billed','reason','policy_clauses','age_copay_rate','non_network_copay_rate','total_copay_rate','proportionate_ratio')})}\n"
            f"FRAUD: {json.dumps(fraud_details)}\n"
            f"DOCUMENTS:\n" + "\n---\n".join(context_chunks[:8]) + f"\n\nQUESTION: {q}"
        )
        llm_ans = _call_optional_llm(sys_prompt, usr_prompt)
        if llm_ans:
            for c in adj.get("policy_clauses") or []:
                citations.append({"type": "clause", "label": f"Clause {c}"})
            return llm_ans, citations

    # Deterministic grounded responder (100% local, zero hallucinations, India residency)
    if any(w in ql for w in ("payable", "amount", "calculate", "math", "deduct", "why", "decision")):
        lines = [
            f"Claim {claim_record.get('claim_id')} is **{str(adj.get('decision', claim_record.get('decision', ''))).upper()}** "
            f"for **INR {int(round(adj.get('payable_amount', 0))):,}** (billed INR {int(round(adj.get('total_billed', 0))):,}).",
            f"Rules version: `{adj.get('rules_version', '2026-v1')}` | Claim type: `{adj.get('claim_type', 'inpatient')}`.",
            f"Reason: {adj.get('reason', claim_record.get('decision_reason', 'N/A'))}",
        ]
        deducted = [lr for lr in (adj.get("line_results") or []) if float(lr.get("deduction") or 0) > 0]
        if deducted:
            lines.append("Line-item deductions:")
            for lr in deducted[:8]:
                lines.append(
                    f"- {lr['description']}: billed INR {lr['billed_amount']:,.0f}, deducted INR {lr['deduction']:,.0f}, "
                    f"payable INR {lr['payable_amount']:,.0f} (Clause {lr['clause']})"
                )
                citations.append({"type": "clause", "label": f"Clause {lr['clause']}"})
                if lr.get("source_file"):
                    citations.append({"type": "page", "file": lr["source_file"], "page": lr.get("page_number", 1)})
        return "\n".join(lines), _dedupe_citations(citations)

    if any(w in ql for w in ("daycare", "day-care", "day care", "claim type", "room rent", "proportionate")):
        ct = adj.get("claim_type", "inpatient")
        rr_app = adj.get("room_rent_applied", False)
        ratio = adj.get("proportionate_ratio", 1.0)
        return (
            f"This claim is classified as **{ct}** under rules version `{adj.get('rules_version', '2026-v1')}`.\n"
            f"- Room rent limit: INR {adj.get('room_rent_limit_per_day', 0):,.0f}/day vs actual INR {adj.get('actual_room_rent_per_day', 0):,.0f}/day.\n"
            f"- Proportionate deduction applied: **{'Yes' if rr_app else 'No'}** (ratio `{ratio:.4f}`).\n"
            f"- Under M7 `2027-v2`, day-care claims waive Clauses 4.1 & 4.2, while Clauses 5.1, 3.1/3.2, 4.3, and 6.1/6.2 still apply.",
            [{"type": "clause", "label": "Clause 1.1"}, {"type": "clause", "label": "Clause 4.1"}, {"type": "clause", "label": "Clause 4.2"}],
        )

    if any(w in ql for w in ("copay", "co-pay", "network", "hospital")):
        net = claim_record.get("network")
        net_lbl = "Network" if net is True else ("Non-network" if net is False else "Unknown")
        return (
            f"Hospital network status: **{net_lbl}**.\n"
            f"- Age/plan co-pay (Clause 6.1): **{int((adj.get('age_copay_rate') or 0) * 100)}%**\n"
            f"- Non-network co-pay (Clause 6.2, `2027-v2` only): **{int((adj.get('non_network_copay_rate') or 0) * 100)}%**\n"
            f"- Effective total co-pay: **{int((adj.get('total_copay_rate') or 0) * 100)}%** "
            f"{'(capped at 30%)' if adj.get('copay_capped') else ''} = INR {adj.get('copay_amount', 0):,.2f}.",
            [{"type": "clause", "label": "Clause 6.1"}, {"type": "clause", "label": "Clause 6.2"}],
        )

    if any(w in ql for w in ("fraud", "flag", "suspicious", "duplicate", "mismatch", "risk", "tamper")):
        if not fraud_details:
            return "No fraud or document-quality flags were triggered on this claim (Clause 7.4 clear).", [{"type": "clause", "label": "Clause 7.4"}]
        lines = [f"Found **{len(fraud_details)}** fraud/quality signal(s) under Clause 7.4:"]
        for fd in fraud_details:
            lines.append(f"- `{fd['flag']}` ({fd['severity']}): {fd['message']}")
        return "\n".join(lines), [{"type": "clause", "label": "Clause 7.4"}]

    if any(w in ql for w in ("clause", "policy", "waiting", "sub-limit", "sublimit", "cataract")):
        clauses = adj.get("policy_clauses") or []
        if not clauses:
            return "No restriction clauses triggered; claim is covered under Clause 2.1.", [{"type": "clause", "label": "Clause 2.1"}]
        lines = ["Applicable policy clauses for this claim:"]
        for c in clauses:
            lines.append(f"- **Clause {c}**: {POLICY_CLAUSE_TEXT.get(c, 'See policy wording.')}")
            citations.append({"type": "clause", "label": f"Clause {c}"})
        return "\n".join(lines), citations

    # Fallback: keyword search over OCR text of claim documents
    tokens = [t for t in ql.split() if len(t) >= 3 and t not in ("the", "and", "for", "what", "when", "who", "how", "does", "this", "claim", "show", "give")]
    hits = []
    for p in pages:
        txt = p.get("ocr_text") or ""
        score = sum(1 for t in tokens if t in txt.lower())
        if score > 0:
            best_line = next((ln.strip() for ln in txt.splitlines() if any(t in ln.lower() for t in tokens)), txt[:180])
            hits.append((score, p, best_line))
    hits.sort(key=lambda x: x[0], reverse=True)
    if hits:
        lines = ["Here is what I found in this claim's documents:"]
        for _, p, ln in hits[:3]:
            lines.append(f"- **{p['filename']} (Page {p['page_number']}, {p['doc_type']})**: \"{ln[:200]}\"")
            citations.append({"type": "page", "file": p["filename"], "page": p["page_number"]})
        return "\n".join(lines), _dedupe_citations(citations)

    return (
        f"Claim **{claim_record.get('claim_id')}** — Patient: {fields.get('patient_name', 'Unknown')}, "
        f"Diagnosis: {fields.get('diagnosis', 'Unknown')}, Dates: {fields.get('admission_date', '?')} to {fields.get('discharge_date', '?')}, "
        f"Billed: INR {int(round(adj.get('total_billed', 0))):,}, Payable: INR {int(round(adj.get('payable_amount', 0))):,}. "
        "Ask me about deductions, payable math, day-care status, network co-pay, fraud flags, policy clauses, or any text inside the uploaded documents.",
        [{"type": "clause", "label": "Clause 2.1"}],
    )


def _dedupe_citations(citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    out = []
    for c in citations:
        key = json.dumps(c, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out
