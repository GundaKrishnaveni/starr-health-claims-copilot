"""Deterministic, date-versioned adjudication rules engine for Starr Health.

Policy versions:
- 2026-v1: claims with admission_date < 2027-01-01 (original policy wording)
- 2027-v2: claims with admission_date >= 2027-01-01 (M7 change request):
    1. Day-care claim type: discharge summary says "day care"/"day-care" or
       admission_date == discharge_date -> room-rent capping & proportionate
       deduction do NOT apply. Non-payables (5.1), waiting periods (3.1/3.2),
       cataract sub-limit (4.3), and co-pay (6.1/6.2) still apply.
    2. Non-network hospital co-pay: 15% when network == False, stacked on top
       of age co-pay (Smart 10% at 61+, Senior 20%), capped at 30% total.

ALL rupee math is strictly deterministic and never delegated to an LLM.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, asdict
from datetime import date, datetime
from typing import Any

CUTOFF_2027 = date(2027, 1, 1)

RULES_VERSION_V1 = "2026-v1"
RULES_VERSION_V2 = "2027-v2"

# Policy Clause 5.1 non-payable item patterns (across all 3 plans)
NON_PAYABLE_PATTERNS: list[tuple[str, str]] = [
    (r"\badmission\s*kit\b", "Admission kit"),
    (r"\btoiletries?\b", "Toiletries"),
    (r"\bdiet\s*charges?\s*(for\s*)?attendant\b|\battendant\s*diet\b|\battendant\s*food\b", "Diet charges for attendant"),
    (r"\battendant\s*charges?\b|\bbystander\b", "Attendant charges"),
    (r"\bdocumentation\s*charges?\b|\bregistration\s*charges?\b|\bmedical\s*records?\s*charges?\b", "Documentation charges"),
    (r"\bgloves?\b", "Gloves"),
    (r"\btelephone\s*charges?\b|\bphone\s*charges?\b", "Telephone charges"),
    (r"\bcosmetic\s*charges?\b", "Cosmetic charges"),
]

# Policy Clause 5.2 excluded diagnoses
EXCLUDED_DIAGNOSIS_PATTERNS: list[tuple[str, str]] = [
    (r"\bcosmetic\b|\brhinoplasty\b|\blipoplasty\b|\bliposuction\b|\bbotox\b", "Cosmetic treatment"),
    (r"\bself[- ]?inflicted\b|\bsuicide\s*attempt\b", "Self-inflicted injury"),
    (r"\boutside\s*india\b|\btreatment\s*abroad\b", "Treatment outside India"),
]

# Policy Clause 3.2 specific waiting period (24 months)
SPECIFIC_WAIT_CONDITIONS: list[tuple[str, str]] = [
    (r"\bcataract\w*", "Cataract"),
    (r"\binguinal\s*hernia\b|\bhernia\b", "Inguinal hernia"),
    (r"\bknee\s*replacement\b|\btkr\b", "Knee replacement"),
    (r"\bhysterectomy\b", "Hysterectomy"),
    (r"\bkidney\s*stones?\b|\brenal\s*calcul(?:us|i)\b|\blithotripsy\b|\bureteric\s*calcul", "Kidney stones"),
]

# M7 Day-care procedure categories (indicative list from CR)
DAYCARE_PROCEDURE_PATTERNS: list[str] = [
    r"\bcataract\b",
    r"\bdialysis\b|\bhemodialysis\b|\bhaemodialysis\b",
    r"\bchemotherap\w*\b",
    r"\blithotripsy\b|\beswl\b",
    r"\btonsillectom\w*\b",
    r"\bendoscop\w*\b|\bcolonoscop\w*\b|\bgastroscop\w*\b",
]

# Line item categories subject to proportionate deduction (Clause 4.2)
PROPORTIONATE_PATTERNS: list[str] = [
    r"\bnursing\b",
    r"\bdoctor\s*visit\b|\bconsultant\b|\bphysician\s*fee\b|\bvisiting\s*doctor\b",
    r"\bsurgeon\b|\bsurgery\s*fee\b|\bprocedural?\s*fee\b",
    r"\banaesthetist\b|\banesthetist\b|\banaesthesia\b|\banesthesia\b",
    r"\bot\s*charges?\b|\boperation\s*theat(?:re|er)\b|\btheatre\s*charges?\b",
]

ROOM_RENT_PATTERNS: list[str] = [
    r"\broom\s*rent\b|\bward\s*charges?\b|\bbed\s*charges?\b|\bicu\s*(?:charges?|rent|room)\b|\bsingle\s*room\b|\bdeluxe\s*room\b",
]

# Non-reduced categories explicitly protected under Clause 4.2
EXEMPT_FROM_PROP_PATTERNS: list[str] = [
    r"\bpharmacy\b|\bmedicine\b|\bdrug\b",
    r"\bimplant\b|\biol\b|\blens\b|\bstent\b",
    r"\bconsumable\b|\bdisposable\b|\bsyringe\b",
    r"\bdiagnostic\b|\blab\b|\bpathology\b|\bx[- ]?ray\b|\bmri\b|\bct\s*scan\b|\binvestigation\b",
]

CATARACT_SUBLIMITS: dict[str, int] = {
    "SMART": 40_000,
    "FAMILY": 35_000,
    "SENIOR": 30_000,
}

FIXED_ROOM_LIMITS: dict[str, dict[str, int]] = {
    "FAMILY": {"normal": 6_000, "icu": 12_000},
    "SENIOR": {"normal": 5_000, "icu": 10_000},
}

PLAN_DISPLAY = {
    "SMART": "Starr Smart Health",
    "FAMILY": "Starr Family Floater",
    "SENIOR": "Starr Senior Care",
}

NON_NETWORK_COPAY_RATE = 0.15
MAX_TOTAL_COPAY_RATE = 0.30
APPROVE_DEDUCTION_THRESHOLD = 1000.0  # gold-set calibration: minor 5.1 non-payables still labeled approve


@dataclass
class LineItemInput:
    description: str
    amount: float
    source_file: str | None = None
    page_number: int | None = None


@dataclass
class PolicyInfo:
    policy_number: str
    plan: str  # SMART | FAMILY | SENIOR
    member_name: str = ""
    age: int = 0
    gender: str = ""
    date_of_birth: str = ""
    sum_insured: float = 500_000.0
    first_policy_start_date: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PolicyInfo":
        raw_plan = str(data.get("plan") or data.get("Plan") or "SMART").upper()
        if "SENIOR" in raw_plan:
            plan = "SENIOR"
        elif "FAMILY" in raw_plan:
            plan = "FAMILY"
        else:
            plan = "SMART"
        return cls(
            policy_number=str(data.get("policy_number") or data.get("PolicyNumber") or ""),
            plan=plan,
            member_name=str(data.get("member_name") or data.get("MemberName") or ""),
            age=int(float(data.get("age") or data.get("Age") or 0)),
            gender=str(data.get("gender") or data.get("Gender") or ""),
            date_of_birth=str(data.get("date_of_birth") or data.get("DateOfBirth") or ""),
            sum_insured=float(data.get("sum_insured") or data.get("SumInsured") or 500_000),
            first_policy_start_date=str(
                data.get("first_policy_start_date") or data.get("FirstPolicyStartDate") or ""
            ),
        )


@dataclass
class LineItemResult:
    description: str
    category: str  # room_rent | proportionate | exempt | non_payable | excluded | other
    billed_amount: float
    deduction: float
    payable_amount: float
    clause: str
    reason: str
    source_file: str | None = None
    page_number: int | None = None


@dataclass
class AdjudicationResult:
    rules_version: str
    claim_type: str  # inpatient | daycare
    decision: str  # approve | partial | reject | query
    payable_amount: int
    total_billed: float
    subtotal_after_lines: float
    subtotal_after_sublimit: float
    age_copay_rate: float
    non_network_copay_rate: float
    total_copay_rate: float
    copay_amount: float
    copay_capped: bool
    room_rent_limit_per_day: float
    actual_room_rent_per_day: float
    room_days: int
    proportionate_ratio: float
    room_rent_applied: bool
    network: bool | None
    policy_plan: str
    reason: str
    policy_clauses: list[str]
    line_results: list[LineItemResult] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    fraud_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["line_results"] = [asdict(lr) for lr in self.line_results]
        return d


def parse_date(value: str | date | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    s = str(value).strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d", "%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    # ISO prefix
    m = re.match(r"(\d{4}-\d{2}-\d{2})", s)
    if m:
        try:
            return datetime.strptime(m.group(1), "%Y-%m-%d").date()
        except ValueError:
            pass
    return None


def resolve_rules_version(admission_date: str | date | None) -> str:
    """Return rules version strictly by admission_date cut-off (1 Jan 2027)."""
    d = parse_date(admission_date)
    if d is not None and d >= CUTOFF_2027:
        return RULES_VERSION_V2
    return RULES_VERSION_V1


def detect_claim_type(
    admission_date: str | date | None,
    discharge_date: str | date | None,
    discharge_text: str = "",
    procedure: str = "",
    diagnosis: str = "",
    rules_version: str = RULES_VERSION_V2,
) -> tuple[str, str]:
    """Determine claim_type ('inpatient' | 'daycare') and rationale.

    M7 spec: "Treat a claim as day-care when the discharge summary says
    'day care' or 'day-care', or the admission and discharge are on the same date."
    Only classified as daycare under 2027-v2 rules (pre-2027 claims remain inpatient
    for rules engine adjudication).
    """
    adm = parse_date(admission_date)
    dis = parse_date(discharge_date)
    combined = f"{discharge_text}\n{procedure}\n{diagnosis}".lower()

    has_daycare_keyword = bool(re.search(r"\bday[\s-]?care\b", combined))
    same_day = adm is not None and dis is not None and adm == dis

    if rules_version == RULES_VERSION_V2:
        if has_daycare_keyword:
            return "daycare", "Discharge summary indicates day-care procedure (2027-v2)"
        if same_day:
            return "daycare", "Admission and discharge on same date (2027-v2)"
    return "inpatient", "Standard inpatient admission"


def compute_age_at_admission(policy: PolicyInfo, admission_date: date | None) -> int:
    dob = parse_date(policy.date_of_birth)
    if dob and admission_date:
        years = admission_date.year - dob.year - (
            (admission_date.month, admission_date.day) < (dob.month, dob.day)
        )
        return max(0, years)
    return policy.age


def months_between(start: date, end: date) -> float:
    return (end.year - start.year) * 12 + (end.month - start.month) + (end.day - start.day) / 30.4375


def room_rent_limit(policy: PolicyInfo, is_icu: bool = False) -> float:
    if policy.plan == "SMART":
        pct = 0.02 if is_icu else 0.01
        return policy.sum_insured * pct
    limits = FIXED_ROOM_LIMITS.get(policy.plan, FIXED_ROOM_LIMITS["FAMILY"])
    return float(limits["icu" if is_icu else "normal"])


def classify_line_item(description: str) -> tuple[str, str]:
    desc = description.strip().lower()
    for pat, label in NON_PAYABLE_PATTERNS:
        if re.search(pat, desc):
            return "non_payable", label
    if any(re.search(p, desc) for p in ROOM_RENT_PATTERNS):
        return "room_rent", "Room rent"
    if any(re.search(p, desc) for p in EXEMPT_FROM_PROP_PATTERNS):
        return "exempt", "Exempt from proportionate deduction"
    if any(re.search(p, desc) for p in PROPORTIONATE_PATTERNS):
        return "proportionate", "Associated hospital charge"
    return "other", "Medical expense"


def round_inr(value: float) -> int:
    # Half-up rounding matching insurer bill settlement conventions
    return int(math.floor(value + 0.5))


def adjudicate_claim(
    policy: PolicyInfo,
    line_items: list[LineItemInput],
    total_billed: float | None = None,
    admission_date: str | date | None = None,
    discharge_date: str | date | None = None,
    diagnosis: str = "",
    procedure: str = "",
    discharge_text: str = "",
    room_type: str = "normal",
    room_rent_per_day: float | None = None,
    room_days: int | None = None,
    is_accident: bool = False,
    network: bool | None = None,
    fraud_flags: list[str] | None = None,
    force_rules_version: str | None = None,
) -> AdjudicationResult:
    """Run the deterministic Starr Health adjudication pipeline."""
    fraud_flags = list(fraud_flags or [])
    adm = parse_date(admission_date)
    dis = parse_date(discharge_date)
    rules_version = force_rules_version or resolve_rules_version(adm)

    claim_type, claim_type_reason = detect_claim_type(
        adm, dis, discharge_text=discharge_text, procedure=procedure, diagnosis=diagnosis,
        rules_version=rules_version,
    )

    is_icu = bool(re.search(r"\bicu\b", (room_type or "").lower()))
    limit_per_day = room_rent_limit(policy, is_icu=is_icu)
    clauses: set[str] = set()
    steps: list[dict[str, Any]] = []
    reasons: list[str] = []

    if total_billed is None:
        total_billed = sum(li.amount for li in line_items)

    # Check if bill total matches lines (also surface as context)
    line_sum = sum(li.amount for li in line_items)
    if line_items and abs(line_sum - total_billed) > 1.0 and "total_mismatch" not in fraud_flags:
        # Leave detection authoritative to fraud module, do not mutate input silently
        pass

    steps.append({
        "step": "rules_version",
        "detail": f"Rules engine version {rules_version} selected (admission_date={adm.isoformat() if adm else 'unknown'}, cut-off=2027-01-01)",
        "clause": "1.1" if claim_type == "daycare" else "2.1",
    })
    if rules_version == RULES_VERSION_V2:
        steps.append({
            "step": "claim_type",
            "detail": f"Claim type: {claim_type} — {claim_type_reason}",
            "clause": "1.1",
        })

    # Determine room days & actual room rent per day
    days = room_days or 0
    if days <= 0 and adm and dis and dis >= adm:
        days = max(1, (dis - adm).days)
    if days <= 0:
        days = 1

    room_line_total = sum(
        li.amount for li in line_items if classify_line_item(li.description)[0] == "room_rent"
    )
    actual_per_day = room_rent_per_day or (room_line_total / days if room_line_total > 0 else 0.0)

    # Infer if room line description explicitly says ICU
    if not is_icu and any("icu" in li.description.lower() for li in line_items if classify_line_item(li.description)[0] == "room_rent"):
        is_icu = True
        limit_per_day = room_rent_limit(policy, is_icu=True)

    # Fraud clauses shown in reasons when present (Clause 7.4)
    fraud_reason_map = {
        "duplicate_bill": "Duplicate bill detected across claims (clause 7.4)",
        "impossible_dates": "Discharge date before admission date on documents (clause 7.4)",
        "total_mismatch": "Bill total does not match its line items (clause 7.4)",
        "name_age_mismatch": "Patient name or age mismatch across documents (clause 7.4)",
    }
    for flag in fraud_flags:
        if flag in fraud_reason_map:
            reasons.append(fraud_reason_map[flag])

    # ---- Step 1: Hard exclusions (Clause 5.2) ----
    diag_lower = f"{diagnosis} {procedure}".lower()
    for pat, label in EXCLUDED_DIAGNOSIS_PATTERNS:
        if re.search(pat, diag_lower):
            clauses.add("5.2")
            reason_txt = f"Excluded: {label} (clause 5.2)"
            if rules_version == RULES_VERSION_V2:
                reason_txt = f"[{claim_type}] {reason_txt}"
            steps.append({"step": "exclusion_5_2", "detail": reason_txt, "clause": "5.2"})
            line_results = [
                LineItemResult(
                    description=li.description,
                    category="excluded",
                    billed_amount=li.amount,
                    deduction=li.amount,
                    payable_amount=0.0,
                    clause="5.2",
                    reason=f"{label} excluded under clause 5.2",
                    source_file=li.source_file,
                    page_number=li.page_number,
                )
                for li in line_items
            ]
            return AdjudicationResult(
                rules_version=rules_version,
                claim_type=claim_type,
                decision="query" if fraud_flags else "reject",
                payable_amount=0,
                total_billed=float(total_billed),
                subtotal_after_lines=0.0,
                subtotal_after_sublimit=0.0,
                age_copay_rate=0.0,
                non_network_copay_rate=0.0,
                total_copay_rate=0.0,
                copay_amount=0.0,
                copay_capped=False,
                room_rent_limit_per_day=limit_per_day,
                actual_room_rent_per_day=actual_per_day,
                room_days=days,
                proportionate_ratio=1.0,
                room_rent_applied=False,
                network=network,
                policy_plan=policy.plan,
                reason=reason_txt,
                policy_clauses=sorted(clauses),
                line_results=line_results,
                steps=steps,
                fraud_flags=fraud_flags,
            )

    # ---- Step 2: Waiting periods (Clause 3.1 & 3.2) ----
    policy_start = parse_date(policy.first_policy_start_date)
    if policy_start and adm and adm >= policy_start:
        days_since_start = (adm - policy_start).days
        if not is_accident and days_since_start < 30:
            clauses.add("3.1")
            reason_txt = (
                f"Initial 30-day waiting period not completed ({days_since_start} days since "
                f"{policy_start.isoformat()}, clause 3.1)"
            )
            if rules_version == RULES_VERSION_V2:
                reason_txt = f"[{claim_type}] {reason_txt}"
            steps.append({"step": "waiting_period_3_1", "detail": reason_txt, "clause": "3.1"})
            return _reject_result(
                rules_version, claim_type, policy, line_items, total_billed,
                limit_per_day, actual_per_day, days, network, clauses, steps,
                reason_txt, fraud_flags, "3.1",
            )

        elapsed_months = months_between(policy_start, adm)
        for pat, label in SPECIFIC_WAIT_CONDITIONS:
            if re.search(pat, diag_lower) and elapsed_months < 24.0:
                clauses.add("3.2")
                reason_txt = (
                    f"Specific 24-month waiting period for {label} not completed "
                    f"({elapsed_months:.1f} months since {policy_start.isoformat()}, clause 3.2)"
                )
                if rules_version == RULES_VERSION_V2:
                    reason_txt = f"[{claim_type}] {reason_txt}"
                steps.append({"step": "waiting_period_3_2", "detail": reason_txt, "clause": "3.2"})
                return _reject_result(
                    rules_version, claim_type, policy, line_items, total_billed,
                    limit_per_day, actual_per_day, days, network, clauses, steps,
                    reason_txt, fraud_flags, "3.2",
                )

    # ---- Step 3: Room-rent capping & proportionate deduction (4.1 & 4.2) ----
    is_cataract = bool(re.search(r"\bcataract\w*", diag_lower))
    room_rent_applied = False
    prop_ratio = 1.0

    # Day-care claims (2027-v2) explicitly skip room-rent capping & proportionate deduction
    if claim_type == "daycare":
        room_rent_applied = False
        prop_ratio = 1.0
        steps.append({
            "step": "room_rent_waiver",
            "detail": "Day-care claim (2027-v2): room-rent cap (4.1) and proportionate deduction (4.2) do not apply",
            "clause": "1.1",
        })
    elif actual_per_day > limit_per_day and limit_per_day > 0:
        room_rent_applied = True
        prop_ratio = limit_per_day / actual_per_day
        clauses.add("4.1")
        clauses.add("4.2")
        steps.append({
            "step": "room_rent_cap",
            "detail": (
                f"Room rent INR {actual_per_day:,.0f}/day exceeds {'ICU' if is_icu else 'normal'} limit "
                f"INR {limit_per_day:,.0f}/day; proportionate ratio = {prop_ratio:.4f} (clauses 4.1, 4.2)"
            ),
            "clause": "4.1/4.2",
        })

    # ---- Step 4: Per-line deductions ----
    line_results: list[LineItemResult] = []
    non_payable_total = 0.0
    room_and_prop_deduction = 0.0
    subtotal_after_lines = 0.0

    for li in line_items:
        cat, label = classify_line_item(li.description)
        billed = float(li.amount)
        if cat == "non_payable":
            clauses.add("5.1")
            deduction = billed
            payable = 0.0
            non_payable_total += deduction
            line_results.append(LineItemResult(
                description=li.description,
                category=cat,
                billed_amount=billed,
                deduction=round(deduction, 2),
                payable_amount=0.0,
                clause="5.1",
                reason=f"Non-payable item: {label} (clause 5.1)",
                source_file=li.source_file,
                page_number=li.page_number,
            ))
        elif cat == "room_rent" and room_rent_applied:
            payable = billed * prop_ratio
            deduction = billed - payable
            room_and_prop_deduction += deduction
            line_results.append(LineItemResult(
                description=li.description,
                category=cat,
                billed_amount=billed,
                deduction=round(deduction, 2),
                payable_amount=round(payable, 2),
                clause="4.1",
                reason=(
                    f"Room rent capped at INR {limit_per_day:,.0f}/day "
                    f"(ratio {prop_ratio:.4f}, clause 4.1)"
                ),
                source_file=li.source_file,
                page_number=li.page_number,
            ))
        elif cat == "proportionate" and room_rent_applied:
            payable = billed * prop_ratio
            deduction = billed - payable
            room_and_prop_deduction += deduction
            line_results.append(LineItemResult(
                description=li.description,
                category=cat,
                billed_amount=billed,
                deduction=round(deduction, 2),
                payable_amount=round(payable, 2),
                clause="4.2",
                reason=(
                    f"Proportionate deduction applied ({prop_ratio * 100:.2f}% payable, clause 4.2)"
                ),
                source_file=li.source_file,
                page_number=li.page_number,
            ))
        elif cat == "exempt":
            payable = billed
            line_results.append(LineItemResult(
                description=li.description,
                category=cat,
                billed_amount=billed,
                deduction=0.0,
                payable_amount=round(payable, 2),
                clause="4.2" if room_rent_applied else "2.1",
                reason=(
                    "Protected from proportionate deduction (clause 4.2)"
                    if room_rent_applied
                    else "Payable as per policy (clause 2.1)"
                ),
                source_file=li.source_file,
                page_number=li.page_number,
            ))
        else:
            payable = billed
            line_results.append(LineItemResult(
                description=li.description,
                category=cat,
                billed_amount=billed,
                deduction=0.0,
                payable_amount=round(payable, 2),
                clause="2.1",
                reason="Payable as per policy (clause 2.1)",
                source_file=li.source_file,
                page_number=li.page_number,
            ))
        subtotal_after_lines += payable

    # ---- Step 5: Cataract sub-limit (Clause 4.3, after other deductions) ----
    subtotal_after_sublimit = subtotal_after_lines
    if is_cataract:
        sublimit = float(CATARACT_SUBLIMITS.get(policy.plan, 40_000))
        if subtotal_after_lines > sublimit:
            subtotal_after_sublimit = sublimit
            clauses.add("4.3")
            reasons.append(f"Cataract sub-limit INR {int(sublimit):,} (clause 4.3)")
            steps.append({
                "step": "cataract_sublimit",
                "detail": (
                    f"Eligible amount INR {subtotal_after_lines:,.2f} capped at cataract sub-limit "
                    f"INR {int(sublimit):,} (clause 4.3)"
                ),
                "clause": "4.3",
            })

    # ---- Step 6: Sum Insured cap (Clause 1.3) ----
    if policy.sum_insured > 0 and subtotal_after_sublimit > policy.sum_insured:
        subtotal_after_sublimit = policy.sum_insured
        clauses.add("1.3")
        reasons.append(f"Sum insured limit INR {int(policy.sum_insured):,} (clause 1.3)")
        steps.append({
            "step": "sum_insured_cap",
            "detail": f"Capped at sum insured INR {int(policy.sum_insured):,} (clause 1.3)",
            "clause": "1.3",
        })

    # ---- Step 7: Co-pay (Clause 6.1 age co-pay + M7 6.2 non-network co-pay) ----
    age_at_adm = compute_age_at_admission(policy, adm)
    age_copay = 0.0
    if policy.plan == "SENIOR":
        age_copay = 0.20
    elif policy.plan == "SMART" and age_at_adm >= 61:
        age_copay = 0.10

    if age_copay > 0:
        clauses.add("6.1")
        reasons.append(f"Co-pay {int(age_copay * 100)}% (clause 6.1)")

    non_network_copay = 0.0
    if rules_version == RULES_VERSION_V2 and network is False:
        non_network_copay = NON_NETWORK_COPAY_RATE
        clauses.add("6.2")
        reasons.append(f"Non-network hospital co-pay {int(non_network_copay * 100)}% (clause 6.2)")

    combined_copay = age_copay + non_network_copay
    copay_capped = False
    if rules_version == RULES_VERSION_V2 and combined_copay > MAX_TOTAL_COPAY_RATE:
        total_copay_rate = MAX_TOTAL_COPAY_RATE
        copay_capped = True
        reasons.append(f"Total co-pay capped at {int(MAX_TOTAL_COPAY_RATE * 100)}% (clause 6.2)")
    else:
        total_copay_rate = combined_copay

    copay_amount = subtotal_after_sublimit * total_copay_rate
    payable_final = max(0, round_inr(subtotal_after_sublimit - copay_amount))

    if total_copay_rate > 0:
        steps.append({
            "step": "copay",
            "detail": (
                f"Age co-pay {int(age_copay * 100)}% + non-network {int(non_network_copay * 100)}% "
                f"= {int(combined_copay * 100)}%"
                + (f" -> capped at {int(MAX_TOTAL_COPAY_RATE * 100)}%" if copay_capped else "")
                + f"; deduction INR {copay_amount:,.2f} on INR {subtotal_after_sublimit:,.2f}"
            ),
            "clause": "6.1/6.2" if non_network_copay > 0 else "6.1",
        })

    # ---- Step 8: Final decision classification ----
    if not reasons:
        reasons.append("Payable as per policy")

    if fraud_flags:
        decision = "query"
    elif payable_final <= 0:
        decision = "reject"
    elif (
        room_rent_applied
        or "4.3" in clauses
        or "1.3" in clauses
        or total_copay_rate > 0
        or non_payable_total > max(APPROVE_DEDUCTION_THRESHOLD, 0.025 * max(1.0, float(total_billed)))
    ):
        decision = "partial"
    else:
        decision = "approve"

    decision_reason = "; ".join(reasons)
    if rules_version == RULES_VERSION_V2:
        decision_reason = f"Claim type: {claim_type}. {decision_reason}"

    return AdjudicationResult(
        rules_version=rules_version,
        claim_type=claim_type,
        decision=decision,
        payable_amount=payable_final,
        total_billed=float(total_billed),
        subtotal_after_lines=round(subtotal_after_lines, 2),
        subtotal_after_sublimit=round(subtotal_after_sublimit, 2),
        age_copay_rate=age_copay,
        non_network_copay_rate=non_network_copay,
        total_copay_rate=total_copay_rate,
        copay_amount=round(copay_amount, 2),
        copay_capped=copay_capped,
        room_rent_limit_per_day=limit_per_day,
        actual_room_rent_per_day=round(actual_per_day, 2),
        room_days=days,
        proportionate_ratio=round(prop_ratio, 6),
        room_rent_applied=room_rent_applied,
        network=network,
        policy_plan=policy.plan,
        reason=decision_reason,
        policy_clauses=sorted(clauses),
        line_results=line_results,
        steps=steps,
        fraud_flags=fraud_flags,
    )


def _reject_result(
    rules_version: str,
    claim_type: str,
    policy: PolicyInfo,
    line_items: list[LineItemInput],
    total_billed: float,
    limit_per_day: float,
    actual_per_day: float,
    days: int,
    network: bool | None,
    clauses: set[str],
    steps: list[dict[str, Any]],
    reason_txt: str,
    fraud_flags: list[str],
    clause: str,
) -> AdjudicationResult:
    line_results = [
        LineItemResult(
            description=li.description,
            category="excluded",
            billed_amount=float(li.amount),
            deduction=float(li.amount),
            payable_amount=0.0,
            clause=clause,
            reason=reason_txt,
            source_file=li.source_file,
            page_number=li.page_number,
        )
        for li in line_items
    ]
    return AdjudicationResult(
        rules_version=rules_version,
        claim_type=claim_type,
        decision="query" if fraud_flags else "reject",
        payable_amount=0,
        total_billed=float(total_billed),
        subtotal_after_lines=0.0,
        subtotal_after_sublimit=0.0,
        age_copay_rate=0.0,
        non_network_copay_rate=0.0,
        total_copay_rate=0.0,
        copay_amount=0.0,
        copay_capped=False,
        room_rent_limit_per_day=limit_per_day,
        actual_room_rent_per_day=round(actual_per_day, 2),
        room_days=days,
        proportionate_ratio=1.0,
        room_rent_applied=False,
        network=network,
        policy_plan=policy.plan,
        reason=reason_txt,
        policy_clauses=sorted(clauses),
        line_results=line_results,
        steps=steps,
        fraud_flags=fraud_flags,
    )
