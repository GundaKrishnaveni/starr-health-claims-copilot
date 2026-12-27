/* Starr Health Claims Copilot — Officer Workbench JS */
(() => {
  const state = {
    view: "queue",
    filter: "all",
    search: "",
    claims: [],
    selectedClaim: null,
    selectedPageId: null,
    rightTab: "docs",
    showOcrText: false,
    token: localStorage.getItem("starr_token") || null,
    user: JSON.parse(localStorage.getItem("starr_user") || "null"),
    pollTimer: null,
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function esc(s) {
    return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function inr(n) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
    return "₹" + Math.round(Number(n)).toLocaleString("en-IN");
  }

  function toast(msg, isError = false) {
    const el = $("#toast");
    el.textContent = msg;
    el.className = "toast" + (isError ? " error" : "");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.add("hidden"), 3400);
  }

  async function api(path, opts = {}) {
    const headers = Object.assign({}, opts.headers || {});
    if (state.token) headers["Authorization"] = "Bearer " + state.token;
    if (opts.body && !(opts.body instanceof FormData) && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    const res = await fetch(path, { ...opts, headers });
    const text = await res.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch { data = { raw: text }; }
    if (!res.ok) {
      throw new Error(data.detail || data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  function updateUserUI() {
    if (state.user) {
      $("#user-name").textContent = state.user.full_name || state.user.username;
      $("#user-role").textContent = state.user.role.replace("_", " ").toUpperCase();
      $("#auth-btn").textContent = "Sign out";
    } else {
      $("#user-name").textContent = "Viewing as Guest";
      $("#user-role").textContent = "Sign in to decide/override";
      $("#auth-btn").textContent = "Sign in";
    }
  }

  function decisionBadge(d) {
    if (!d) return `<span class="badge badge-unknown">—</span>`;
    return `<span class="badge badge-${esc(d)}">${esc(d.toUpperCase())}</span>`;
  }

  function claimTypeBadge(ct) {
    const isDay = ct === "daycare";
    return `<span class="badge ${isDay ? "badge-daycare" : "badge-inpatient"}">${isDay ? "DAY-CARE" : "INPATIENT"}</span>`;
  }

  function versionBadge(v) {
    if (!v) return `<span class="badge badge-unknown">—</span>`;
    return `<span class="badge ${v === "2027-v2" ? "badge-v2" : "badge-v1"}">${esc(v)}</span>`;
  }

  function networkBadge(n) {
    if (n === true) return `<span class="badge badge-network">Network</span>`;
    if (n === false) return `<span class="badge badge-nonnet">Non-Network</span>`;
    return `<span class="badge badge-unknown">Unknown</span>`;
  }

  function setView(view) {
    state.view = view;
    $$(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === view || (view === "detail" && b.dataset.view === "queue")));
    $("#view-queue").classList.toggle("hidden", view !== "queue");
    $("#view-detail").classList.toggle("hidden", view !== "detail");
    $("#view-evals").classList.toggle("hidden", view !== "evals");
    $("#view-audit").classList.toggle("hidden", view !== "audit");
    $("#back-to-queue-btn").classList.toggle("hidden", view !== "detail");

    if (view === "queue") {
      $("#page-title").textContent = "Claims Adjudication Queue";
      $("#page-sub").textContent = "Deterministic rules engine · Source-linked OCR · Fraud signals · Legacy SOAP Core";
      loadQueue();
    } else if (view === "evals") {
      $("#page-title").textContent = "Reproducible Evals & M7 Accuracy";
      $("#page-sub").textContent = "Gold 20-claim benchmark + M7 Day-Care / Non-Network / Cut-off test suite";
      loadEvals();
    } else if (view === "audit") {
      $("#page-title").textContent = "Global Audit Trail";
      $("#page-sub").textContent = "Immutable record of automated pipeline steps, human overrides, and SOAP core calls";
      loadAudit();
    }
  }

  // ---- QUEUE ----
  async function loadQueue() {
    try {
      const [metrics, data] = await Promise.all([api("/api/metrics"), api("/api/claims")]);
      state.claims = data.claims || [];
      $("#nav-queue-count").textContent = metrics.total_claims;
      renderKPIs(metrics);
      renderQueueTable();

      const hasInFlight = state.claims.some((c) => c.status === "queued" || c.status === "processing");
      clearTimeout(state.pollTimer);
      if (hasInFlight && state.view === "queue") {
        state.pollTimer = setTimeout(loadQueue, 2500);
      }
    } catch (err) {
      toast("Failed to load queue: " + err.message, true);
    }
  }

  function renderKPIs(m) {
    const cards = [
      { label: "Total Claims", value: m.total_claims, hint: `${m.ready_claims} ready · ${m.in_flight_claims} in-flight`, cls: "" },
      { label: "Est. Turnaround", value: `${m.estimated_tat_minutes}m`, hint: `vs ${m.baseline_tat_hours}h (4d) baseline`, cls: "highlight" },
      { label: "Day-Care (M7 v2)", value: m.daycare_claims, hint: `${m.v2_claims} on 2027-v2 rules`, cls: "" },
      { label: "Fraud Flagged", value: m.fraud_flagged_claims, hint: "Clause 7.4 review", cls: m.fraud_flagged_claims > 0 ? "danger" : "" },
      { label: "Overrides", value: m.overrides, hint: `${m.decided_claims} officer decided`, cls: "warn" },
      { label: "SOAP Synced", value: m.soap_synced, hint: "Idempotent ledger", cls: "" },
      { label: "Avg Cost / Claim", value: `₹${m.avg_cost_inr}`, hint: "Local Tesseract + rules", cls: "highlight" },
    ];
    $("#kpi-grid").innerHTML = cards.map((c) => `
      <div class="kpi-card ${c.cls}">
        <div class="kpi-label">${esc(c.label)}</div>
        <div class="kpi-value">${esc(c.value)}</div>
        <div class="kpi-hint">${esc(c.hint)}</div>
      </div>
    `).join("");
  }

  function renderQueueTable() {
    let items = state.claims.slice();
    const f = state.filter;
    if (f === "daycare") items = items.filter((c) => c.claim_type === "daycare");
    else if (f === "v2") items = items.filter((c) => c.rules_version === "2027-v2");
    else if (f === "fraud") items = items.filter((c) => (c.fraud_flags || []).length > 0);
    else if (["approve", "partial", "query", "reject"].includes(f)) {
      items = items.filter((c) => (c.officer_decision || c.decision) === f);
    }
    if (state.search.trim()) {
      const q = state.search.toLowerCase();
      items = items.filter((c) =>
        (c.claim_id + " " + c.patient_name + " " + c.policy_number + " " + c.diagnosis).toLowerCase().includes(q)
      );
    }

    if (!items.length) {
      $("#queue-tbody").innerHTML = `<tr><td colspan="11"><div class="empty-state">No claims match this filter yet. Click <strong>Load Sample Claims</strong> or <strong>+ Upload Claim</strong> to get started.</div></td></tr>`;
      return;
    }

    $("#queue-tbody").innerHTML = items.map((c) => {
      const effDec = c.officer_decision || c.decision;
      const effPay = c.officer_payable_amount !== null && c.officer_payable_amount !== undefined ? c.officer_payable_amount : c.payable_amount;
      const flagsHtml = (c.fraud_flags || []).map((fl) => `<span class="badge badge-flag">${esc(fl)}</span>`).join("") || `<span style="color:#94a3b8;font-size:11px">Clean</span>`;
      const statusHtml = c.status === "ready"
        ? `<span style="color:var(--green);font-weight:700;font-size:11.5px">${c.officer_decision ? "✓ Decided" : "Ready"}</span>`
        : c.status === "failed"
          ? `<span style="color:var(--red);font-weight:700;font-size:11.5px">Failed</span>`
          : `<div><div class="progress-bar"><div class="progress-fill" style="width:${c.progress || 15}%"></div></div><div style="font-size:10px;color:#64748b;margin-top:2px">${esc(c.progress_stage || c.status)}</div></div>`;
      return `
        <tr class="clickable" data-cid="${esc(c.claim_id)}">
          <td class="mono"><strong>${esc(c.claim_id)}</strong></td>
          <td><strong>${esc(c.patient_name || "Extracting...")}</strong><div style="font-size:11px;color:#64748b">${esc(c.diagnosis || c.admission_date || "")}</div></td>
          <td class="mono">${esc(c.policy_number || "—")}</td>
          <td>${claimTypeBadge(c.claim_type)}</td>
          <td>${versionBadge(c.rules_version)}</td>
          <td>${networkBadge(c.network)}</td>
          <td>${decisionBadge(effDec)}${c.officer_decision ? ` <span style="font-size:10px;color:#64748b">(officer)</span>` : ""}</td>
          <td class="num">${inr(c.total_billed)}</td>
          <td class="num"><strong>${inr(effPay)}</strong></td>
          <td>${flagsHtml}</td>
          <td>${statusHtml}</td>
        </tr>
      `;
    }).join("");

    $$("#queue-tbody tr.clickable").forEach((tr) => {
      tr.addEventListener("click", () => openClaim(tr.dataset.cid));
    });
  }

  // ---- CLAIM DETAIL WORKBENCH ----
  async function openClaim(claimId) {
    try {
      const claim = await api(`/api/claims/${encodeURIComponent(claimId)}`);
      state.selectedClaim = claim;
      if (!state.selectedPageId || !(claim.pages || []).some((p) => p.id === state.selectedPageId)) {
        state.selectedPageId = claim.pages && claim.pages[0] ? claim.pages[0].id : null;
      }
      state.view = "detail";
      $$(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === "queue"));
      $("#view-queue").classList.add("hidden");
      $("#view-evals").classList.add("hidden");
      $("#view-audit").classList.add("hidden");
      $("#view-detail").classList.remove("hidden");
      $("#back-to-queue-btn").classList.remove("hidden");
      $("#page-title").textContent = `Claim ${claim.claim_id} — ${claim.patient_name || "Review"}`;
      $("#page-sub").textContent = `Policy ${claim.policy_number || "—"} (${claim.policy?.plan || "—"}) · Rules ${claim.rules_version || "—"} · ${claim.claim_type || "inpatient"}`;
      renderDetail();
    } catch (err) {
      toast("Failed to load claim: " + err.message, true);
    }
  }

  function jumpToSource(file, pageNo) {
    const pages = state.selectedClaim?.pages || [];
    const hit = pages.find((p) => p.filename === file && Number(p.page_number) === Number(pageNo))
      || pages.find((p) => p.filename === file);
    if (hit) {
      state.selectedPageId = hit.id;
      state.rightTab = "docs";
      renderRightPane();
    }
  }

  function renderDetail() {
    const c = state.selectedClaim;
    if (!c) return;
    const adj = c.adjudication || {};
    const fields = c.fields || {};
    const prov = fields.provenance || {};
    const effDec = c.officer_decision || c.decision || "partial";
    const effPay = c.officer_payable_amount !== null && c.officer_payable_amount !== undefined ? c.officer_payable_amount : (c.payable_amount ?? 0);

    const fieldDefs = [
      ["patient_name", "Patient Name", fields.patient_name],
      ["policy_number", "Policy Number", c.policy_number || fields.policy_number],
      ["admission_date", "Admission Date", fields.admission_date],
      ["discharge_date", "Discharge Date", fields.discharge_date],
      ["diagnosis", "Diagnosis", fields.diagnosis],
      ["procedure", "Procedure", fields.procedure],
      ["hospital_name", "Hospital", fields.hospital_name],
      ["bill_number", "Bill Number", fields.bill_number],
      ["total_billed", "Total Billed", inr(fields.total_billed)],
      ["plan", "Core Policy Plan", c.policy?.plan ? `${c.policy.plan} (SI ${inr(c.policy.sum_insured)}, age ${c.policy.age})` : "—"],
    ];

    const fieldsHtml = fieldDefs.map(([key, lbl, val]) => {
      const p = prov[key];
      const provBtn = p && p.file
        ? `<button class="prov-link" data-file="${esc(p.file)}" data-page="${esc(p.page || 1)}">p.${esc(p.page || 1)} · ${esc(p.doc_type || "doc")}</button>`
        : "";
      return `
        <div class="field-item">
          <div class="field-label"><span>${esc(lbl)}</span>${provBtn}</div>
          <div class="field-val">${esc(val || "—")}</div>
        </div>
      `;
    }).join("");

    const fraudHtml = (c.fraud_details || []).length
      ? c.fraud_details.map((fd) => `
          <div class="fraud-item">
            <div style="font-weight:700;color:#b91c1c">${esc(fd.flag)} <span class="badge-clause">Clause ${esc(fd.clause || "7.4")}</span></div>
            <div style="font-size:12px;margin-top:3px">${esc(fd.message)}</div>
          </div>
        `).join("")
      : `<div class="fraud-clear">✓ No fraud or document inconsistency signals detected (Clause 7.4 clear).</div>`;

    const linesHtml = (adj.line_results || []).map((lr) => `
      <tr class="clickable" data-file="${esc(lr.source_file || "")}" data-page="${esc(lr.page_number || 1)}">
        <td><strong>${esc(lr.description)}</strong><div style="font-size:11px;color:#64748b">${esc(lr.reason)}</div></td>
        <td><span class="badge badge-v1">${esc(lr.category)}</span></td>
        <td class="num">${inr(lr.billed_amount)}</td>
        <td class="num" style="color:${lr.deduction > 0 ? "var(--red)" : "#94a3b8"}">${lr.deduction > 0 ? "-" + inr(lr.deduction) : "₹0"}</td>
        <td class="num"><strong>${inr(lr.payable_amount)}</strong></td>
        <td><span class="badge-clause">${esc(lr.clause)}</span></td>
      </tr>
    `).join("") || `<tr><td colspan="6" style="text-align:center;color:#64748b">No line items extracted.</td></tr>`;

    const netSel = c.network === true ? "true" : (c.network === false ? "false" : "unknown");

    $("#view-detail").innerHTML = `
      <div class="decision-banner ${esc(effDec)}">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px">
            ${decisionBadge(effDec)}
            ${claimTypeBadge(c.claim_type)}
            ${versionBadge(c.rules_version)}
            ${networkBadge(c.network)}
            ${c.officer_decision ? `<span class="badge badge-v1">Officer decision</span>` : `<span class="badge badge-v1">Automated recommendation</span>`}
          </div>
          <div style="font-size:12.5px;color:#334155;max-width:650px">${esc(c.officer_reason || c.decision_reason || "—")}</div>
        </div>
        <div style="text-align:right">
          <div class="amount-big">${inr(effPay)}</div>
          <div class="amount-sub">Payable of ${inr(c.total_billed)} billed</div>
          <div class="amount-sub">Co-pay: ${Math.round((adj.total_copay_rate || 0) * 100)}% ${adj.copay_capped ? "(capped 30%)" : ""} · Prop. ratio: ${Number(adj.proportionate_ratio ?? 1).toFixed(2)}</div>
        </div>
      </div>

      <div class="workbench">
        <!-- LEFT PANE -->
        <div>
          <div class="card">
            <div class="card-header">
              <h3 class="card-title">Extracted Fields <span style="font-weight:400;color:#64748b;font-size:11.5px">(click badge to view source scan)</span></h3>
              <div style="display:flex;align-items:center;gap:6px">
                <label style="font-size:11px;font-weight:700;color:#64748b">Hospital Network:</label>
                <select id="detail-network-select" style="padding:4px 8px;border:1px solid var(--border-strong);border-radius:6px;font-size:12px">
                  <option value="unknown" ${netSel === "unknown" ? "selected" : ""}>Unknown</option>
                  <option value="true" ${netSel === "true" ? "selected" : ""}>Network</option>
                  <option value="false" ${netSel === "false" ? "selected" : ""}>Non-Network (+15%)</option>
                </select>
                <button class="btn btn-sm btn-accent" id="apply-network-btn">Re-adjudicate</button>
              </div>
            </div>
            <div class="card-body"><div class="fields-grid">${fieldsHtml}</div></div>
          </div>

          <div class="card">
            <div class="card-header"><h3 class="card-title">Fraud &amp; Quality Signals (Clause 7.4)</h3></div>
            <div class="card-body">${fraudHtml}</div>
          </div>

          <div class="card">
            <div class="card-header"><h3 class="card-title">Line-Item Adjudication</h3><span style="font-size:11.5px;color:#64748b">Subtotal after lines: <strong>${inr(adj.subtotal_after_lines)}</strong></span></div>
            <div class="table-wrap">
              <table>
                <thead><tr><th>Description / Reason</th><th>Category</th><th class="num">Billed</th><th class="num">Deduct</th><th class="num">Payable</th><th>Clause</th></tr></thead>
                <tbody id="lines-tbody">${linesHtml}</tbody>
              </table>
            </div>
          </div>

          <div class="card">
            <div class="card-header"><h3 class="card-title">Policy Clause Reasoning</h3><div>${(c.policy_clauses || []).map((cl) => `<span class="badge-clause" style="margin-left:3px">Clause ${esc(cl)}</span>`).join("")}</div></div>
            <div class="card-body"><div class="reasoning-box">${esc(c.llm_reasoning || c.decision_reason || "—")}</div></div>
          </div>

          <div class="card">
            <div class="card-header"><h3 class="card-title">Officer Decision &amp; Override</h3></div>
            <div class="card-body">
              <form id="decision-form">
                <div class="form-grid">
                  <div class="form-field">
                    <label>Final Decision</label>
                    <select id="dec-select">
                      <option value="approve" ${effDec === "approve" ? "selected" : ""}>Approve</option>
                      <option value="partial" ${effDec === "partial" ? "selected" : ""}>Partial</option>
                      <option value="query" ${effDec === "query" ? "selected" : ""}>Query</option>
                      <option value="reject" ${effDec === "reject" ? "selected" : ""}>Reject</option>
                    </select>
                  </div>
                  <div class="form-field">
                    <label>Final Payable Amount (₹)</label>
                    <input type="number" id="dec-amount" step="1" min="0" value="${Math.round(effPay)}" required />
                  </div>
                </div>
                <div class="form-field">
                  <label>Decision / Override Reason (required &amp; logged to audit trail)</label>
                  <textarea id="dec-reason" rows="2" required placeholder="Explain approval or override with policy basis...">${esc(c.officer_reason || c.decision_reason || "")}</textarea>
                </div>
                <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px">
                  <label style="font-size:12px;display:flex;align-items:center;gap:6px;cursor:pointer">
                    <input type="checkbox" id="dec-push-soap" checked /> Push idempotently to SOAP Core
                  </label>
                  <div style="display:flex;gap:8px">
                    <button type="submit" class="btn btn-primary">Save Decision</button>
                  </div>
                </div>
              </form>
            </div>
          </div>
        </div>

        <!-- RIGHT PANE (STICKY) -->
        <div class="sticky-right">
          <div class="card" id="right-pane-card"></div>
        </div>
      </div>
    `;

    // Bind left pane interactions
    $$("#view-detail .prov-link").forEach((b) => {
      b.addEventListener("click", () => jumpToSource(b.dataset.file, b.dataset.page));
    });
    $$("#lines-tbody tr.clickable").forEach((tr) => {
      if (tr.dataset.file) {
        tr.addEventListener("click", () => jumpToSource(tr.dataset.file, tr.dataset.page));
      }
    });

    $("#apply-network-btn").addEventListener("click", async () => {
      if (!ensureAuth()) return;
      const val = $("#detail-network-select").value;
      const network = val === "true" ? true : (val === "false" ? false : null);
      try {
        await api(`/api/claims/${encodeURIComponent(c.claim_id)}/network`, {
          method: "POST",
          body: JSON.stringify({ network }),
        });
        toast("Network status updated & re-adjudicated");
        openClaim(c.claim_id);
      } catch (err) {
        toast(err.message, true);
      }
    });

    $("#decision-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!ensureAuth()) return;
      try {
        const res = await api(`/api/claims/${encodeURIComponent(c.claim_id)}/decision`, {
          method: "POST",
          body: JSON.stringify({
            decision: $("#dec-select").value,
            payable_amount: Number($("#dec-amount").value),
            reason: $("#dec-reason").value,
            push_to_soap: $("#dec-push-soap").checked,
          }),
        });
        toast(res.is_override ? "Override logged & saved" : "Decision approved & saved");
        openClaim(c.claim_id);
      } catch (err) {
        toast(err.message, true);
      }
    });

    renderRightPane();
  }

  function renderRightPane() {
    const c = state.selectedClaim;
    const container = $("#right-pane-card");
    if (!c || !container) return;

    const tabsHtml = `
      <div class="tabs">
        <button class="tab-btn ${state.rightTab === "docs" ? "active" : ""}" data-tab="docs">Documents (${(c.pages || []).length})</button>
        <button class="tab-btn ${state.rightTab === "chat" ? "active" : ""}" data-tab="chat">Claim Chat</button>
        <button class="tab-btn ${state.rightTab === "audit" ? "active" : ""}" data-tab="audit">Audit (${(c.audit_log || []).length})</button>
        <button class="tab-btn ${state.rightTab === "soap" ? "active" : ""}" data-tab="soap">SOAP Core</button>
      </div>
    `;

    let bodyHtml = "";
    if (state.rightTab === "docs") {
      const pages = c.pages || [];
      const activePage = pages.find((p) => p.id === state.selectedPageId) || pages[0];
      const thumbs = pages.map((p) => `
        <button class="doc-thumb ${activePage && p.id === activePage.id ? "active" : ""}" data-pid="${p.id}">
          <span>${esc(p.doc_type)}</span>
          <span style="color:#94a3b8">${esc(p.filename)}#${p.page_number}</span>
          ${p.is_duplicate ? `<span class="badge badge-flag">DUP</span>` : ""}
        </button>
      `).join("");
      bodyHtml = `
        <div class="doc-thumbs">${thumbs || "<span style='color:#64748b;font-size:12px'>No pages</span>"}</div>
        <div style="padding:8px 12px;display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--border);font-size:11.5px;color:#64748b">
          <span>${activePage ? `${esc(activePage.filename)} (p.${activePage.page_number}) · OCR conf: ${Math.round((activePage.ocr_confidence || 0) * 100)}% · ${esc(activePage.ocr_engine || "")}` : ""}</span>
          <button class="btn btn-sm" id="toggle-ocr-btn">${state.showOcrText ? "Show Scan Image" : "Show OCR Text"}</button>
        </div>
        <div class="doc-viewer">
          ${activePage
            ? (state.showOcrText
                ? `<pre class="ocr-pre">${esc(activePage.ocr_text || "No OCR text")}</pre>`
                : `<img src="${esc(activePage.image_url)}" alt="Claim scan" />`)
            : `<div class="empty-state">No document preview</div>`}
        </div>
      `;
    } else if (state.rightTab === "chat") {
      const msgs = c.chat_history || [];
      const msgsHtml = msgs.length
        ? msgs.map((m) => `<div class="msg ${esc(m.role)}">${esc(m.content)}</div>`).join("")
        : `<div class="msg assistant">Ask me anything about claim <strong>${esc(c.claim_id)}</strong> — payable calculation, day-care status, non-network co-pay, fraud signals, or text from any uploaded scan.</div>`;
      bodyHtml = `
        <div class="chat-wrap">
          <div class="chat-msgs" id="chat-msgs">${msgsHtml}</div>
          <form class="chat-input-row" id="chat-form">
            <input type="text" id="chat-input" placeholder="e.g. Why was co-pay capped? Or show deductions..." required />
            <button type="submit" class="btn btn-primary btn-sm">Ask</button>
          </form>
        </div>
      `;
    } else if (state.rightTab === "audit") {
      const items = (c.audit_log || []).map((a) => `
        <div class="audit-item">
          <div class="audit-head"><span>${esc(a.action)}</span><span style="font-size:10.5px;color:#64748b">${esc(a.created_at.slice(0, 19).replace("T", " "))}</span></div>
          <div class="audit-meta"><strong>${esc(a.actor)}</strong> (${esc(a.actor_type)}) · ${esc(JSON.stringify(a.details))}</div>
        </div>
      `).join("") || `<div class="empty-state">No audit events yet</div>`;
      bodyHtml = `<div class="card-body" style="max-height:480px;overflow-y:auto">${items}</div>`;
    } else if (state.rightTab === "soap") {
      const subs = (c.soap_submissions || []).map((s) => `
        <div class="audit-item">
          <div class="audit-head"><span class="mono">${esc(s.reference_number || s.request_id)}</span><span class="badge badge-${s.status === "failed" ? "reject" : "approve"}">${esc(s.status)}</span></div>
          <div class="audit-meta">Decision: <strong>${esc(s.decision)}</strong> · ${inr(s.payable_amount)} · Attempts: ${s.attempts} · Key: <span class="mono">${esc(s.request_id)}</span></div>
          ${s.error_message ? `<div style="color:var(--red);font-size:11px">${esc(s.error_message)}</div>` : ""}
        </div>
      `).join("") || `<div style="color:#64748b;font-size:12px;margin-bottom:12px">No SOAP submission sent yet.</div>`;
      bodyHtml = `
        <div class="card-body">
          <div style="display:flex;gap:8px;margin-bottom:12px">
            <button class="btn btn-primary btn-sm" id="soap-push-btn">Push Decision to SOAP</button>
            <button class="btn btn-sm" id="soap-reconcile-btn">Reconcile Status</button>
          </div>
          <div style="font-size:11.5px;font-weight:700;color:var(--text-muted);margin-bottom:6px">IDEMPOTENT SUBMISSION LEDGER</div>
          ${subs}
        </div>
      `;
    }

    container.innerHTML = tabsHtml + bodyHtml;

    $$("#right-pane-card .tab-btn").forEach((b) => {
      b.addEventListener("click", () => { state.rightTab = b.dataset.tab; renderRightPane(); });
    });
    $$("#right-pane-card .doc-thumb").forEach((b) => {
      b.addEventListener("click", () => { state.selectedPageId = Number(b.dataset.pid); renderRightPane(); });
    });
    const toggleOcr = $("#toggle-ocr-btn");
    if (toggleOcr) toggleOcr.addEventListener("click", () => { state.showOcrText = !state.showOcrText; renderRightPane(); });

    const chatForm = $("#chat-form");
    if (chatForm) {
      const box = $("#chat-msgs");
      box.scrollTop = box.scrollHeight;
      chatForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const q = $("#chat-input").value.trim();
        if (!q) return;
        $("#chat-input").value = "";
        c.chat_history = c.chat_history || [];
        c.chat_history.push({ role: "user", content: q });
        renderRightPane();
        try {
          const res = await api(`/api/claims/${encodeURIComponent(c.claim_id)}/chat`, {
            method: "POST",
            body: JSON.stringify({ question: q }),
          });
          c.chat_history.push({ role: "assistant", content: res.answer, citations: res.citations });
          renderRightPane();
        } catch (err) {
          toast("Chat failed: " + err.message, true);
        }
      });
    }

    const pushBtn = $("#soap-push-btn");
    if (pushBtn) {
      pushBtn.addEventListener("click", async () => {
        if (!ensureAuth()) return;
        try {
          const r = await api(`/api/claims/${encodeURIComponent(c.claim_id)}/soap/submit`, { method: "POST" });
          toast(r.idempotent_replay ? `Idempotent replay: ${r.reference_number}` : `Submitted: ${r.reference_number}`);
          openClaim(c.claim_id);
        } catch (err) { toast(err.message, true); }
      });
    }
    const recBtn = $("#soap-reconcile-btn");
    if (recBtn) {
      recBtn.addEventListener("click", async () => {
        if (!ensureAuth()) return;
        try {
          const r = await api(`/api/claims/${encodeURIComponent(c.claim_id)}/soap/reconcile`, { method: "POST" });
          toast(`SOAP Status: ${r.status || "—"} (Ref ${r.reference_number || "—"})`);
          openClaim(c.claim_id);
        } catch (err) { toast(err.message, true); }
      });
    }
  }

  // ---- EVALS VIEW ----
  async function loadEvals() {
    try {
      const data = await api("/api/evals/latest");
      const reports = data.reports || [];
      if (!reports.length) {
        $("#view-evals").innerHTML = `<div class="card"><div class="empty-state">No eval reports yet. Run <code>python evals/run_evals.py</code> to generate benchmark metrics.</div></div>`;
        return;
      }
      const latest = reports[0].data;
      const g = latest.gold_summary || {};
      const m7 = latest.m7_summary || {};
      const bars = Object.entries(g.field_f1_pct || {}).map(([fn, pct]) => `
        <div class="bar-row">
          <div class="bar-label">${esc(fn)}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
          <div class="bar-val">${pct}%</div>
        </div>
      `).join("");

      const m7Rows = (latest.m7_results || []).map((r) => `
        <tr>
          <td class="mono"><strong>${esc(r.case_id)}</strong></td>
          <td>${esc(r.title)}</td>
          <td>${versionBadge(r.pred_version)}</td>
          <td>${claimTypeBadge(r.pred_claim_type)}</td>
          <td class="num">${inr(r.expected_payable)}</td>
          <td class="num"><strong>${inr(r.pred_payable)}</strong></td>
          <td>${r.passed ? `<span class="badge badge-approve">PASS</span>` : `<span class="badge badge-reject">FAIL</span>`}</td>
        </tr>
      `).join("");

      $("#view-evals").innerHTML = `
        <div class="kpi-grid">
          <div class="kpi-card highlight"><div class="kpi-label">Gold Decision Acc.</div><div class="kpi-value">${g.decision_accuracy_pct}%</div><div class="kpi-hint">${g.total_claims} scanned claims</div></div>
          <div class="kpi-card highlight"><div class="kpi-label">Payable Exact Match</div><div class="kpi-value">${g.payable_exact_pct}%</div><div class="kpi-hint">MAE: ${inr(g.payable_mae_inr)}</div></div>
          <div class="kpi-card"><div class="kpi-label">Macro Field F1</div><div class="kpi-value">${g.macro_field_f1_pct}%</div><div class="kpi-hint">5 core fields</div></div>
          <div class="kpi-card highlight"><div class="kpi-label">M7 Suite Pass</div><div class="kpi-value">${m7.passed}/${m7.total_cases}</div><div class="kpi-hint">Day-care &amp; Non-network</div></div>
          <div class="kpi-card"><div class="kpi-label">Avg OCR Latency</div><div class="kpi-value">${((g.avg_latency_ms?.ocr_extract || 0) / 1000).toFixed(1)}s</div><div class="kpi-hint">Rules: ${g.avg_latency_ms?.rules_fraud || 0}ms</div></div>
          <div class="kpi-card"><div class="kpi-label">Cost / Claim</div><div class="kpi-value">₹${g.cost_per_claim_inr ?? 0}</div><div class="kpi-hint">Local Tesseract + rules</div></div>
        </div>
        <div class="card">
          <div class="card-header"><h3 class="card-title">Field-Level Extraction F1 (${esc(latest.label)})</h3><span style="font-size:11.5px;color:#64748b">${esc(latest.timestamp?.slice(0, 19).replace("T", " "))}</span></div>
          <div class="card-body">${bars}</div>
        </div>
        <div class="card">
          <div class="card-header"><h3 class="card-title">M7 Change Request Suite (Cut-off: 1 Jan 2027)</h3></div>
          <div class="table-wrap"><table><thead><tr><th>Case</th><th>Scenario</th><th>Rules Ver.</th><th>Type</th><th class="num">Expected</th><th class="num">Actual</th><th>Status</th></tr></thead><tbody>${m7Rows}</tbody></table></div>
        </div>
      `;
    } catch (err) {
      toast("Failed to load evals: " + err.message, true);
    }
  }

  // ---- GLOBAL AUDIT ----
  async function loadAudit() {
    try {
      const data = await api("/api/audit?limit=120");
      const rows = (data.events || []).map((e) => `
        <tr>
          <td class="mono" style="white-space:nowrap">${esc(e.created_at.slice(0, 19).replace("T", " "))}</td>
          <td class="mono">${esc(e.claim_id || "SYSTEM")}</td>
          <td><strong>${esc(e.actor)}</strong></td>
          <td><span class="badge badge-v1">${esc(e.actor_type)}</span></td>
          <td class="mono">${esc(e.action)}</td>
          <td style="font-size:11.5px;color:#475569">${esc(JSON.stringify(e.details))}</td>
        </tr>
      `).join("");
      $("#view-audit").innerHTML = `
        <div class="card">
          <div class="card-header"><h3 class="card-title">Recent Audit Events</h3></div>
          <div class="table-wrap"><table><thead><tr><th>Timestamp (UTC)</th><th>Claim</th><th>Actor</th><th>Type</th><th>Action</th><th>Details</th></tr></thead><tbody>${rows}</tbody></table></div>
        </div>
      `;
    } catch (err) {
      toast("Failed to load audit: " + err.message, true);
    }
  }

  // ---- AUTH ----
  function ensureAuth() {
    if (!state.token) {
      $("#login-modal").classList.remove("hidden");
      toast("Please sign in to perform this action", true);
      return false;
    }
    return true;
  }

  // ---- INIT EVENTS ----
  $$(".nav-item").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
  $("#back-to-queue-btn").addEventListener("click", () => setView("queue"));
  $("#refresh-queue-btn").addEventListener("click", loadQueue);
  $("#queue-search").addEventListener("input", (e) => { state.search = e.target.value; renderQueueTable(); });
  $$(".chip").forEach((c) => c.addEventListener("click", () => {
    $$(".chip").forEach((x) => x.classList.remove("active"));
    c.classList.add("active");
    state.filter = c.dataset.filter;
    renderQueueTable();
  }));

  $("#auth-btn").addEventListener("click", () => {
    if (state.token) {
      state.token = null; state.user = null;
      localStorage.removeItem("starr_token"); localStorage.removeItem("starr_user");
      updateUserUI(); toast("Signed out");
    } else {
      $("#login-modal").classList.remove("hidden");
    }
  });
  $("#close-login-btn").addEventListener("click", () => $("#login-modal").classList.add("hidden"));
  $$(".demo-cred-btn").forEach((b) => b.addEventListener("click", () => {
    $("#login-username").value = b.dataset.u;
    $("#login-password").value = b.dataset.p;
  }));
  $("#login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const r = await api("/api/auth/login", {
        method: "POST",
        body: JSON.stringify({ username: $("#login-username").value, password: $("#login-password").value }),
      });
      state.token = r.access_token; state.user = r.user;
      localStorage.setItem("starr_token", r.access_token);
      localStorage.setItem("starr_user", JSON.stringify(r.user));
      updateUserUI();
      $("#login-modal").classList.add("hidden");
      toast(`Signed in as ${r.user.full_name}`);
    } catch (err) { toast(err.message, true); }
  });

  $("#open-upload-btn").addEventListener("click", () => $("#upload-modal").classList.remove("hidden"));
  $("#close-upload-btn").addEventListener("click", () => $("#upload-modal").classList.add("hidden"));
  $("#upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const files = $("#up-files").files;
    if (!files.length) return;
    const fd = new FormData();
    for (const f of files) fd.append("files", f);
    fd.append("claim_id", $("#up-claim-id").value);
    fd.append("policy_number", $("#up-policy-no").value);
    fd.append("network", $("#up-network").value);
    try {
      const r = await api("/api/claims/upload", { method: "POST", body: fd });
      $("#upload-modal").classList.add("hidden");
      $("#upload-form").reset();
      toast(`Claim ${r.claim_id} queued for processing`);
      setView("queue");
    } catch (err) { toast(err.message, true); }
  });

  $("#load-sample-btn").addEventListener("click", async () => {
    try {
      const r = await api("/api/claims/load-sample?count=6", { method: "POST" });
      toast(`Queued ${r.count} sample claims from dataset`);
      setView("queue");
    } catch (err) { toast(err.message, true); }
  });

  updateUserUI();
  loadQueue();
})();
