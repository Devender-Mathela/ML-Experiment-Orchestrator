const API_BASE = window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "";

let currentRunId = null;
let currentEda = null;

const el = (id) => document.getElementById(id);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function setStatusBadge(status) {
  const badge = el("status-badge");
  badge.textContent = status.replace("_", " ");
  badge.className = "badge " + (
    status === "waiting_approval" ? "badge-waiting" :
    status === "approved" || status === "done" ? "badge-approved" :
    status === "rejected" || status === "failed" ? "badge-rejected" : "badge-idle"
  );
}

function showBanner(id, text) {
  const box = el(id);
  box.textContent = text;
  box.classList.toggle("hidden", !text);
}

function renderEvents(events) {
  const stepItems = document.querySelectorAll("#stepper li");
  stepItems.forEach((li) => (li.className = ""));
  const list = el("events-log");
  list.innerHTML = "";

  events.forEach((ev) => {
    const li = document.createElement("li");
    li.textContent = `[${ev.step}] ${ev.message}`;
    list.appendChild(li);

    const stepEl = document.querySelector(`#stepper li[data-step="${ev.step}"]`);
    if (stepEl && ev.status) stepEl.className = ev.status;
  });
}

function subscribeEvents(runId) {
  const es = new EventSource(`${API_BASE}/api/runs/${runId}/events`);
  const collected = [];
  es.onmessage = (e) => {
    collected.push(JSON.parse(e.data));
    renderEvents(collected);
  };
  es.addEventListener("end", () => es.close());
  es.onerror = () => es.close();
}

function renderQuality(run) {
  const q = run.quality_report || {};
  const b = q.breakdown || {};
  const prof = q.profile || {};
  el("quality-section").classList.remove("hidden");
  el("problem-pill").textContent = `Problem: ${run.problem_type || "unknown"}`;
  el("quality-score").textContent = q.score ?? "--";
  el("quality-grade").textContent = q.grade || "--";

  const stats = [
    ["Rows", prof.rows ?? "-"],
    ["Columns", prof.columns ?? "-"],
    ["Duplicates", b.duplicate_rows ?? 0],
    ["Missing %", `${b.missing_pct ?? 0}%`],
    ["Outlier Cols", Object.keys(b.outlier_columns || {}).length],
  ];
  el("quality-stats").innerHTML = stats
    .map(([k, v]) => `<div class="stat-card"><div class="stat-label">${k}</div><div class="stat-val">${v}</div></div>`)
    .join("");

  const warns = q.warnings || [];
  el("quality-warnings").innerHTML = warns.length
    ? warns.map((w) => `<li>${esc(w)}</li>`).join("")
    : "<li>No major quality warnings detected.</li>";
}

function renderTables(tables) {
  const numRows = (tables.numeric || []).map((r) =>
    `<tr><td>${esc(r.column)}</td><td>${r.missing}</td><td>${r.mean}</td><td>${r.median}</td><td>${r.min}</td><td>${r.max}</td><td>${r.skew}</td></tr>`
  ).join("");
  const catRows = (tables.categorical || []).map((r) =>
    `<tr><td>${esc(r.column)}</td><td>${r.missing}</td><td>${r.unique}</td><td>${esc(r.top_value)}</td><td>${r.top_count}</td></tr>`
  ).join("");
  return `
    <h3>Numeric Summary</h3>
    <table><tr><th>Column</th><th>Missing</th><th>Mean</th><th>Median</th><th>Min</th><th>Max</th><th>Skew</th></tr>${numRows}</table>
    <h3>Categorical Summary</h3>
    <table><tr><th>Column</th><th>Missing</th><th>Unique</th><th>Top Value</th><th>Top Count</th></tr>${catRows}</table>
  `;
}

function selectEdaTab(tabKey) {
  document.querySelectorAll("#eda-tabs .tab-btn").forEach((b) =>
    b.classList.toggle("active", b.dataset.tab === tabKey)
  );
  const chartBox = el("plotly-chart");
  const tablesBox = el("tables-view");
  const profBox = el("profile-view");

  chartBox.classList.add("hidden");
  tablesBox.classList.add("hidden");
  profBox.classList.add("hidden");

  if (tabKey === "tables") {
    tablesBox.classList.remove("hidden");
    tablesBox.innerHTML = renderTables(currentEda.tables || {});
  } else if (tabKey === "profile") {
    profBox.classList.remove("hidden");
    const frame = el("profile-frame");
    if (!frame.dataset.loaded) {
      frame.src = `${API_BASE}/api/runs/${currentRunId}/profile`;
      frame.dataset.loaded = "true";
    }
  } else {
    chartBox.classList.remove("hidden");
    const fig = currentEda.charts[tabKey];
    Plotly.newPlot(chartBox, fig.data, fig.layout, { responsive: true });
  }
}

async function loadEda(runId) {
  const res = await fetch(`${API_BASE}/api/runs/${runId}/eda`);
  if (!res.ok) return;
  currentEda = await res.json();
  el("eda-section").classList.remove("hidden");

  const labels = {
    missingness: "Missingness",
    numeric_distributions: "Distributions",
    outliers_boxplot: "Outliers",
    correlation_heatmap: "Correlations",
    categorical_counts: "Categories",
    target_distribution: "Target Balance",
  };
  const tabs = Object.keys(currentEda.charts || {}).map((k) => [k, labels[k] || k]);
  tabs.push(["tables", "Summary Tables"], ["profile", "Full Profile HTML"]);

  el("eda-tabs").innerHTML = tabs
    .map(([k, label]) => `<button type="button" class="tab-btn" data-tab="${k}">${label}</button>`)
    .join("");
  el("eda-tabs").querySelectorAll(".tab-btn").forEach((b) =>
    b.addEventListener("click", () => selectEdaTab(b.dataset.tab))
  );
  if (tabs.length) selectEdaTab(tabs[0][0]);
}

function renderHitlPlan(run) {
  const p = run.cleaning_plan || {};
  el("hitl-section").classList.remove("hidden");

  const items = [
    ["Duplicates", `${p.duplicates?.duplicate_rows ?? 0} rows (${p.duplicates?.action || "none"})`],
    ["Outliers", `${p.outliers?.method || "iqr"} (${p.outliers?.tool || "Winsorizer"})`],
    ["Imputation", `${p.imputation?.numeric || ""} / ${p.imputation?.categorical || ""}`],
    ["Feature & Balance", `${p.feature_engineering?.encoder || ""} | Balance: ${p.balancing?.strategy || "none"}`],
  ];
  el("plan-summary").innerHTML = items
    .map(([title, desc]) => `<div class="plan-item"><strong>${title}</strong>${desc}</div>`)
    .join("");

  const previews = p.text_cleaning?.previews || {};
  const canonEntries = Object.entries(run.canonical_lists || {});
  el("canonical-editors").innerHTML = canonEntries.length
    ? canonEntries.map(([col, vals]) => {
        const diffRows = (previews[col] || []).map((d) =>
          `<tr><td>${esc(d.raw)}</td><td>${esc(d.cleaned)}</td><td>${d.count}</td></tr>`
        ).join("");
        return `
          <div class="canonical-card">
            <label>Canonical values for "${esc(col)}" (comma-separated)</label>
            <input type="text" data-canon-col="${esc(col)}" value="${esc(vals.join(", "))}" />
            ${diffRows ? `<table><tr><th>Raw Value</th><th>Mapped Canonical</th><th>Rows</th></tr>${diffRows}</table>` : ""}
          </div>
        `;
      }).join("")
    : `<p class="hint">No low-cardinality text columns require fuzzy canonical mapping.</p>`;
}

function readCanonicalInputs() {
  const result = {};
  document.querySelectorAll("input[data-canon-col]").forEach((inp) => {
    result[inp.dataset.canonCol] = inp.value.split(",").map((s) => s.trim()).filter(Boolean);
  });
  return result;
}

async function applyRunView(run, loadCharts = true) {
  currentRunId = run.run_id;
  setStatusBadge(run.status);
  el("pipeline-section").classList.remove("hidden");
  renderEvents(run.events || []);

  if (run.status === "rejected" || run.status === "failed") {
    showBanner("error-banner", run.error || "Run rejected during validation.");
    return;
  }
  showBanner("error-banner", "");

  renderQuality(run);
  if (loadCharts) await loadEda(run.run_id);
  renderHitlPlan(run);

  if (run.status === "approved") {
    showBanner("approved-banner", "Plan & canonical lists approved! Ready for Phase 1B preprocessing pipeline.");
    el("revise-btn").disabled = true;
    el("approve-btn").disabled = true;
  } else {
    showBanner("approved-banner", "");
    el("revise-btn").disabled = false;
    el("approve-btn").disabled = false;
  }
}

el("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = el("csv-file").files[0];
  if (!file) return;

  const btn = el("start-btn");
  btn.disabled = true;
  btn.textContent = "Analyzing...";
  showBanner("error-banner", "");
  showBanner("approved-banner", "");
  el("profile-frame").dataset.loaded = "";

  const fd = new FormData();
  fd.append("file", file);
  fd.append("target", el("target-input").value.trim());
  fd.append("goal", el("goal-input").value.trim());

  try {
    const res = await fetch(`${API_BASE}/api/runs`, { method: "POST", body: fd });
    const run = await res.json();
    await applyRunView(run, true);
    if (run.run_id) subscribeEvents(run.run_id);
  } catch (err) {
    showBanner("error-banner", `Request failed: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyze & Build Plan";
  }
});

el("revise-btn").addEventListener("click", async () => {
  if (!currentRunId) return;
  const res = await fetch(`${API_BASE}/api/runs/${currentRunId}/request-changes`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      feedback: el("feedback-input").value.trim(),
      canonical_lists: readCanonicalInputs(),
    }),
  });
  const run = await res.json();
  await applyRunView(run, false);
});

el("approve-btn").addEventListener("click", async () => {
  if (!currentRunId) return;
  const res = await fetch(`${API_BASE}/api/runs/${currentRunId}/approve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      canonical_lists: readCanonicalInputs(),
      apply_transforms: false,
    }),
  });
  const run = await res.json();
  await applyRunView(run, false);
});
