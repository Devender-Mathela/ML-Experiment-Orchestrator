const API_BASE =
  window.ORCHESTRATOR_API_BASE ||
  (window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "");

let currentRunId = null;
let currentEda = null;
let currentInsights = null;

const el = (id) => document.getElementById(id);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function setStatusBadge(status) {
  const badge = el("status-badge");
  const label = status === "packaged" || status === "deployed" ? "packaged (local inference)" : status.replace(/_/g, " ");
  badge.textContent = label;
  badge.className = "badge " + (
    status === "waiting_approval" || status === "waiting_deploy_approval" ? "badge-waiting" :
    status === "approved" || status === "done" || status === "packaged" || status === "deployed" ? "badge-approved" :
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

function subscribeEvents(runId, afterId = 0) {
  const es = new EventSource(`${API_BASE}/api/runs/${runId}/events?after_id=${afterId}`);
  const collected = [];
  es.onmessage = (e) => {
    const ev = JSON.parse(e.data);
    if (!collected.some((x) => x.event_id && x.event_id === ev.event_id)) {
      collected.push(ev);
    }
    renderEvents(collected);
  };
  es.addEventListener("end", () => es.close());
  es.onerror = () => es.close();
  return es;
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
  if (p.notes_applied?.length) {
    items.push(["Notes Applied", esc(p.notes_applied.join(" | "))]);
  }
  if (run.reasoning || p.reasoning) {
    items.push(["LLM Reasoning", esc(run.reasoning || p.reasoning)]);
  }
  if ((run.web_research || p.web_research || []).length) {
    const cites = (run.web_research || p.web_research).map((w) => `<a href="${esc(w.url)}" target="_blank" rel="noopener">${esc(w.title || w.url)}</a>`).join(" · ");
    items.push(["Tavily Web Research", cites]);
  }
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

  const diffBox = el("plan-diff-box");
  if (diffBox) {
    const diffs = p.last_diff || [];
    if (p.revision_warning) {
      showStatus("plan-diff-box", p.revision_warning, true);
    } else if (diffs.length) {
      const txt = diffs.map((d) => `${d.field}: ${d.before} -> ${d.after}`).join(" | ");
      showStatus("plan-diff-box", `Applied changes: ${txt}`, false);
    } else {
      showStatus("plan-diff-box", "", false);
    }
  }

  const metricInfo = run.plan?.suggested_metric;
  if (metricInfo && el("auto-train-metric") && !el("auto-train-metric").value) {
    el("auto-train-metric").value = metricInfo.metric || "";
  }
  renderModelCheckboxes("auto-candidate-models", run.plan?.available_models || [], "auto");
}

function renderModelCheckboxes(containerId, models, prefix) {
  const box = el(containerId);
  if (!box || !models.length) return;
  box.innerHTML = `<span>Candidate Models <small>(uncheck to exclude before training)</small></span>` +
    `<div style="display:flex;flex-wrap:wrap;gap:10px;font-weight:400;">` +
    models.map((m) =>
      `<label class="inline-check"><input type="checkbox" data-model-pick="${esc(prefix)}" value="${esc(m.name)}" checked /> ${esc(m.name)}${m.benchmark_only ? " <small>(Benchmark-Only)</small>" : ""}</label>`
    ).join("") + `</div>`;
}

function readSelectedModels(prefix) {
  const checked = [];
  document.querySelectorAll(`input[data-model-pick="${prefix}"]:checked`).forEach((c) => checked.push(c.value));
  return checked.length ? checked : null;
}

function readCanonicalInputs() {
  const result = {};
  document.querySelectorAll("input[data-canon-col]").forEach((inp) => {
    result[inp.dataset.canonCol] = inp.value.split(",").map((s) => s.trim()).filter(Boolean);
  });
  return result;
}

function renderHandoff(run) {
  el("handoff-section").classList.remove("hidden");
  const diff = run.clean_diff || {};
  const split = run.split_info || {};
  const pv = run.post_validation || {};

  el("post-val-badge").textContent = pv.passed
    ? `Pandera Passed · ${pv.feature_count} features · ${pv.null_count} NaNs`
    : "Post-Validation Pending";

  const textNormalized = Object.entries(diff.text_rows_normalized || {})
    .map(([col, n]) => `${col}: ${n}`)
    .join(", ") || "none";
  const classInfo = split.train_class_counts_after
    ? ` | Classes: ${Object.entries(split.train_class_counts_after).map(([k, v]) => `${k}=${v}`).join(", ")}`
    : "";

  const cards = [
    ["Before / After Cleaning", `${diff.rows_before ?? "-"} → ${diff.rows_after ?? "-"} rows (${diff.duplicates_dropped ?? 0} dupes dropped; text fixed: ${esc(textNormalized)})`],
    ["Train / Test Split", `${split.train_rows_after_balance ?? "-"} train / ${split.test_rows ?? "-"} test (stratified: ${split.stratified ? "yes" : "no"})`],
    ["Balancing Applied", `${split.balance_strategy || "none"}${esc(classInfo)}`],
    ["Post-Validation", pv.passed ? `0 NaNs across ${pv.feature_count} encoded features` : "Not run"],
  ];
  el("handoff-summary").innerHTML = cards
    .map(([title, desc]) => `<div class="plan-item"><strong>${title}</strong>${desc}</div>`)
    .join("");

  const labels = {
    train_raw: "train_raw.csv",
    test_raw: "test_raw.csv",
    X_train_ready: "X_train_ready.csv",
    X_test_ready: "X_test_ready.csv",
    y_train: "y_train.csv",
    y_test: "y_test.csv",
    prep_pipeline: "prep_pipeline.joblib",
    run_log: "run_log.json",
    profile_html: "profile.html",
  };
  const artifacts = run.artifacts || {};
  el("download-links").innerHTML = Object.entries(labels)
    .filter(([key]) => artifacts[key])
    .map(([key, label]) => `<a class="btn-download" href="${API_BASE}/api/runs/${esc(run.run_id)}/download/${key}" download="${label}">${label}</a>`)
    .join("");

  const metricInfo = run.plan?.suggested_metric;
  if (metricInfo && el("train-metric")) {
    if (!el("train-metric").value) el("train-metric").value = metricInfo.metric || "";
    if (el("metric-detected-hint")) {
      el("metric-detected-hint").textContent = `(Auto from ${metricInfo.source || "goal"}: ${(metricInfo.metric || "").toUpperCase()})`;
    }
  }
  renderModelCheckboxes("candidate-models-box", run.plan?.available_models || [], "manual");
}

function selectEvalTab(tabKey) {
  document.querySelectorAll("#eval-tabs .tab-btn").forEach((b) =>
    b.classList.toggle("active", b.dataset.tab === tabKey)
  );
  const fig = (currentInsights?.eval_charts || {})[tabKey];
  if (fig) Plotly.newPlot(el("eval-chart"), fig.data, fig.layout, { responsive: true });
}

function renderPhase2(run, insights) {
  el("leaderboard-section").classList.remove("hidden");
  el("insights-section").classList.remove("hidden");
  el("deploy-section").classList.remove("hidden");

  el("mlflow-pill").textContent = run.mlflow_run_id ? `MLflow: ${run.mlflow_run_id.slice(0, 8)}` : "MLflow";
  const isPackaged = run.status === "packaged" || run.status === "deployed";
  const vm = run.val_metrics || {};
  const tm = run.test_metrics || {};
  const activeMap = run.holdout_evaluated && Object.keys(tm).length ? tm : vm;

  if (el("eval-scope-note")) {
    const modeTag = run.evaluation_mode === "exploratory" ? " [EXPLORATORY: rerun after holdout already revealed]" : "";
    const mSrc = run.model_plan?.metric_source ? ` [${run.model_plan.metric_source}]` : "";
    const pDiff = (run.model_plan?.last_diff || []).length
      ? " | Changes: " + run.model_plan.last_diff.map((d) => `${d.field}: ${JSON.stringify(d.before)} -> ${JSON.stringify(d.after)}`).join(", ")
      : "";
    el("eval-scope-note").textContent = run.holdout_evaluated
      ? `Holdout test set evaluated once after human winner lock. Validation OOF vs Final Holdout Test shown below (Objective: ${run.target_metric || "auto"}${mSrc}).${modeTag}${pDiff}`
      : `Ranked by Validation OOF (${run.target_metric || "auto"}${mSrc}). Untouched holdout X_test runs once after you lock & package.${modeTag}${pDiff}`;
  }

  const metricEntries = [
    ["Selected Candidate", run.best_model_name || "-"],
    ["Retries", run.retry_count ?? 0],
  ];
  Object.entries(vm).forEach(([k, v]) => {
    if (v !== null && typeof v !== "object" && k !== "evaluation_scope") metricEntries.push([`Val ${k}`, v]);
  });
  Object.entries(tm).forEach(([k, v]) => {
    if (v !== null && typeof v !== "object" && k !== "evaluation_scope") metricEntries.push([`Holdout ${k}`, v]);
  });
  if (!metricEntries.length && Object.keys(activeMap).length) {
    Object.entries(activeMap).forEach(([k, v]) => {
      if (v !== null && typeof v !== "object") metricEntries.push([k, v]);
    });
  }
  el("test-metrics-grid").innerHTML = metricEntries
    .map(([k, v]) => `<div class="stat-card"><div class="stat-label">${esc(k)}</div><div class="stat-val">${esc(v)}</div></div>`)
    .join("");

  const rows = (run.leaderboard || []).map((r, i) => {
    const isActive = r.model_name === run.best_model_name;
    const actionBtn = r.benchmark_only
      ? `<span class="hint">Benchmark-Only</span>`
      : `<button type="button" class="btn btn-secondary select-model-btn" data-entry-id="${esc(r.entry_id || "")}" data-model="${esc(r.model_name)}" data-stage="${esc(r.stage)}" ${isActive ? "disabled" : ""}>${isActive ? "Selected" : "Select"}</button>`;
    return `<tr><td>${i + 1}</td><td>${esc(r.model_name)}</td><td>${esc(r.stage)}</td><td>${r.cv_score}</td><td><code>${esc(JSON.stringify(r.params || {}))}</code></td><td>${actionBtn}</td></tr>`;
  }).join("");
  el("leaderboard-table").innerHTML = `<table><tr><th>#</th><th>Model</th><th>Stage</th><th>CV (${esc(run.target_metric)})</th><th>Params</th><th>Action</th></tr>${rows}</table>`;
  el("leaderboard-table").querySelectorAll(".select-model-btn").forEach((btn) =>
    btn.addEventListener("click", async () => {
      await postAction(
        `${API_BASE}/api/runs/${currentRunId}/select-model`,
        { model_name: btn.dataset.model, stage: btn.dataset.stage || null, entry_id: btn.dataset.entryId || null },
        btn,
        "Selecting...",
        (updated) => `Switched candidate to ${updated.best_model_name} (Validation OOF updated).`,
        "deploy-status"
      );
    })
  );

  currentInsights = insights || { eval_charts: {} };
  el("insights-report").textContent = run.insights_report || "";

  const chartLabels = {
    confusion_matrix: "Confusion Matrix",
    roc_curve: "ROC Curve",
    predicted_vs_actual: "Predicted vs Actual",
    cluster_scatter: "Clusters (PCA)",
    shap_importance: "SHAP Drivers",
  };
  const tabs = Object.keys(currentInsights.eval_charts || {}).map((k) => [k, chartLabels[k] || k]);
  el("eval-tabs").innerHTML = tabs
    .map(([k, label]) => `<button type="button" class="tab-btn" data-tab="${k}">${label}</button>`)
    .join("");
  el("eval-tabs").querySelectorAll(".tab-btn").forEach((b) =>
    b.addEventListener("click", () => selectEvalTab(b.dataset.tab))
  );
  if (tabs.length) selectEvalTab(tabs[0][0]);

  if (isPackaged) {
    el("deploy-revise-btn").disabled = false;
    el("deploy-approve-btn").disabled = true;
    el("deployed-box").classList.remove("hidden");
    el("full-model-download").innerHTML = `<a class="btn-download" href="${API_BASE}/api/runs/${esc(run.run_id)}/download/full_model" download="full_model.joblib">Download full_model.joblib</a>`;
    if (!el("predict-input").value.trim() && currentEda?.tables?.preview_rows?.length) {
      const sample = { ...currentEda.tables.preview_rows[0] };
      if (run.target) delete sample[run.target];
      el("predict-input").value = JSON.stringify(sample);
    }
  } else {
    el("deploy-revise-btn").disabled = false;
    el("deploy-approve-btn").disabled = false;
    el("deployed-box").classList.add("hidden");
  }
}

async function applyRunView(run, loadCharts = true) {
  currentRunId = run.run_id;
  setStatusBadge(run.status);
  el("pipeline-section").classList.remove("hidden");
  renderEvents(run.events || []);

  if (run.status === "rejected" || run.status === "failed") {
    el("quality-section").classList.add("hidden");
    el("eda-section").classList.add("hidden");
    el("hitl-section").classList.add("hidden");
    el("handoff-section").classList.add("hidden");
    el("leaderboard-section").classList.add("hidden");
    el("insights-section").classList.add("hidden");
    el("deploy-section").classList.add("hidden");
    showBanner("approved-banner", "");
    showBanner("error-banner", run.error || "Run rejected during validation.");
    return;
  }
  showBanner("error-banner", "");

  renderQuality(run);
  if (loadCharts) await loadEda(run.run_id);
  renderHitlPlan(run);

  const isPhase1Done = ["approved", "done", "waiting_deploy_approval", "packaged", "deployed"].includes(run.status);
  if (isPhase1Done) {
    showBanner(
      "approved-banner",
      (run.status === "packaged" || run.status === "deployed")
        ? "Holdout test evaluated once & model packaged as full_model.joblib (ready for local inference)!"
        : "Phase 1B complete! Split-safe train_raw & preprocessing exports are ready for training."
    );
    el("revise-btn").disabled = true;
    el("approve-btn").disabled = true;
    if (run.status !== "approved") renderHandoff(run);
  } else {
    el("handoff-section").classList.add("hidden");
    showBanner("approved-banner", "");
    el("revise-btn").disabled = false;
    el("approve-btn").disabled = false;
  }

  if (run.status === "waiting_deploy_approval" || run.status === "packaged" || run.status === "deployed") {
    const insRes = await fetch(`${API_BASE}/api/runs/${run.run_id}/insights`);
    const insights = insRes.ok ? await insRes.json() : { eval_charts: {} };
    renderPhase2(run, insights);
  } else {
    el("leaderboard-section").classList.add("hidden");
    el("insights-section").classList.add("hidden");
    el("deploy-section").classList.add("hidden");
  }
}

const asyncSuffix = () => (typeof setTimeout === "function" && !window.__SYNC_MODE__ ? "?async_run=true" : "");

async function resolveJobIfQueued(initialData) {
  if (!initialData || !initialData.job_id || initialData.status !== "running") return initialData;
  const es = subscribeEvents(initialData.run_id, 0);
  try {
    while (true) {
      await new Promise((r) => setTimeout(r, 1000));
      const jRes = await fetch(`${API_BASE}/api/jobs/${initialData.job_id}`);
      if (jRes.ok) {
        const job = await jRes.json();
        if (job.status === "failed") throw new Error(job.error || "Background job failed");
        if (job.status === "succeeded") break;
      }
    }
    const rRes = await fetch(`${API_BASE}/api/runs/${initialData.run_id}`);
    if (!rRes.ok) throw new Error(`Failed to fetch completed run (${rRes.status})`);
    return await rRes.json();
  } finally {
    if (es && typeof es.close === "function") es.close();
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
  showStatus("hitl-status", "");
  showStatus("deploy-status", "");
  el("profile-frame").dataset.loaded = "";

  const fd = new FormData();
  fd.append("file", file);
  fd.append("target", el("target-input").value.trim());
  fd.append("goal", el("goal-input").value.trim());

  const url = `${API_BASE}/api/runs${asyncSuffix()}`;
  try {
    const res = await fetch(url, { method: "POST", body: fd });
    let payload = null;
    if (typeof res.text === "function") {
      const text = await res.text();
      try {
        payload = text ? JSON.parse(text) : null;
      } catch (_) {
        throw new Error(`HTTP ${res.status}: ${text.slice(0, 140) || "non-JSON response"}`);
      }
    } else {
      payload = await res.json();
    }
    if (!res.ok || !payload) {
      throw new Error((payload && payload.detail) || `HTTP ${res.status}`);
    }
    if (payload.run_id) el("pipeline-section").classList.remove("hidden");
    const run = await resolveJobIfQueued(payload);
    await applyRunView(run, true);
    refreshHistory();
    if (run.run_id && !payload.job_id) subscribeEvents(run.run_id);
  } catch (err) {
    showBanner("error-banner", `Request failed: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyze & Build Plan";
  }
});

function showStatus(id, text, isError = false) {
  const box = el(id);
  box.textContent = text;
  box.className = "banner" + (text ? (isError ? " banner-error" : " banner-success") : " hidden");
}

async function postAction(url, body, btn, busyLabel, successMsg, statusId = "hitl-status") {
  const origLabel = btn.textContent;
  let ok = false;
  btn.disabled = true;
  btn.textContent = busyLabel;
  showStatus(statusId, "");
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const rawData = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg = res.status === 404
        ? "Run not found (server may have reloaded). Please re-upload your CSV."
        : (rawData.detail || `Request failed (${res.status})`);
      showBanner("error-banner", msg);
      showStatus(statusId, msg, true);
      return;
    }
    const data = await resolveJobIfQueued(rawData);
    await applyRunView(data, false);
    ok = true;
    if (successMsg) showStatus(statusId, successMsg(data), false);
  } catch (err) {
    const msg = `Request failed: ${err.message}`;
    showBanner("error-banner", msg);
    showStatus(statusId, msg, true);
  } finally {
    btn.textContent = origLabel;
    if (!ok) btn.disabled = false;
  }
}

el("revise-btn").addEventListener("click", async () => {
  if (!currentRunId) return;
  const dupesVal = el("revise-dupes")?.value;
  await postAction(
    `${API_BASE}/api/runs/${currentRunId}/request-changes${asyncSuffix()}`,
    {
      feedback: el("feedback-input").value.trim(),
      canonical_lists: readCanonicalInputs(),
      outlier_method: el("revise-outlier")?.value || null,
      balance_strategy: el("revise-balance")?.value || null,
      drop_duplicates: dupesVal === "true" ? true : (dupesVal === "false" ? false : null),
    },
    el("revise-btn"),
    "Updating...",
    (run) => {
      el("feedback-input").value = "";
      const p = run.cleaning_plan || {};
      return p.revision_warning
        ? p.revision_warning
        : `Plan updated — Outliers: ${p.outliers?.method || "iqr"}, Balance: ${p.balancing?.strategy || "none"}, Dupes: ${p.duplicates?.action || "drop_duplicates"}.`;
    }
  );
});

el("auto-train-check")?.addEventListener("change", () => {
  el("auto-train-options")?.classList.toggle("hidden", !el("auto-train-check").checked);
});

el("approve-btn").addEventListener("click", async () => {
  if (!currentRunId) return;
  const autoOn = Boolean(el("auto-train-check")?.checked);
  const autoThresh = el("auto-train-threshold")?.value?.trim();
  const payload = {
    canonical_lists: readCanonicalInputs(),
    apply_transforms: true,
    train_baseline: false,
    auto_train: autoOn,
  };
  if (autoOn) {
    payload.target_metric = el("auto-train-metric")?.value || null;
    payload.target_threshold = autoThresh ? Number(autoThresh) : null;
    payload.selected_models = readSelectedModels("auto");
  }
  await postAction(
    `${API_BASE}/api/runs/${currentRunId}/approve${asyncSuffix()}`,
    payload,
    el("approve-btn"),
    "Applying..."
  );
  refreshHistory();
});

async function refreshHistory() {
  const sel = el("history-select");
  if (!sel) return;
  try {
    const res = await fetch(`${API_BASE}/api/runs`);
    if (!res.ok) return;
    const rows = await res.json();
    sel.innerHTML = `<option value="">Recent runs (${rows.length})...</option>` +
      rows.map((r) => `<option value="${esc(r.run_id)}">${esc(r.run_id)} · ${esc(r.problem_type || "?")} · ${esc(r.status)}</option>`).join("");
  } catch (_) {}
}

el("load-run-btn")?.addEventListener("click", async () => {
  const rid = el("history-select")?.value;
  if (!rid) return;
  try {
    const res = await fetch(`${API_BASE}/api/runs/${rid}`);
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      showBanner("error-banner", data.detail || `Failed to load run '${rid}' (${res.status})`);
      return;
    }
    el("profile-frame").dataset.loaded = "";
    await applyRunView(await res.json(), true);
  } catch (err) {
    showBanner("error-banner", `Failed to load run: ${err.message}`);
  }
});

async function checkServerHealth() {
  try {
    if (el("server-status-banner")) {
      showStatus("server-status-banner", "Connecting to backend (free server may take ~30-60s to wake)...", false);
    }
    const res = await fetch(`${API_BASE}/health`);
    if (res.ok) {
      const h = await res.json().catch(() => ({}));
      if (h.db_configured && h.db_connected === false) {
        showStatus("server-status-banner", "Warning: Postgres database is configured but unreachable; runs will not persist.", true);
      } else if (el("server-status-banner")) {
        showStatus("server-status-banner", "", false);
      }
    }
  } catch (_) {}
  refreshHistory();
}

checkServerHealth();

el("train-btn").addEventListener("click", async () => {
  if (!currentRunId) return;
  const threshVal = el("train-threshold").value.trim();
  await postAction(
    `${API_BASE}/api/runs/${currentRunId}/train${asyncSuffix()}`,
    {
      target_metric: el("train-metric").value || null,
      target_threshold: threshVal ? Number(threshVal) : null,
      n_trials: 12,
      selected_models: readSelectedModels("manual"),
    },
    el("train-btn"),
    "Training & Tuning..."
  );
});

el("deploy-revise-btn").addEventListener("click", async () => {
  if (!currentRunId) return;
  await postAction(
    `${API_BASE}/api/runs/${currentRunId}/deploy-request-changes${asyncSuffix()}`,
    { feedback: el("deploy-feedback").value.trim(), n_trials: 16 },
    el("deploy-revise-btn"),
    "Retraining...",
    () => {
      el("deploy-feedback").value = "";
      return "Phase 2 retrained with updated tuning trials.";
    },
    "deploy-status"
  );
});

  el("deploy-approve-btn").addEventListener("click", async () => {
    if (!currentRunId) return;
    await postAction(
      `${API_BASE}/api/runs/${currentRunId}/deploy-approve${asyncSuffix()}`,
      {},
      el("deploy-approve-btn"),
      "Evaluating Holdout & Packaging...",
      () => "Model locked, holdout evaluated once, and packaged as full_model.joblib!",
      "deploy-status"
    );
  });

  el("predict-btn").addEventListener("click", async () => {
    if (!currentRunId) return;
    try {
      const record = JSON.parse(el("predict-input").value);
      const res = await fetch(`${API_BASE}/api/runs/${currentRunId}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ record }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        showStatus("predict-output", data.detail || `Prediction failed (${res.status})`, true);
        return;
      }
      const probText = data.probability !== undefined ? ` (probability: ${data.probability})` : "";
      showStatus("predict-output", `Prediction: ${data.prediction}${probText}`, false);
    } catch (err) {
      showStatus("predict-output", `Prediction error: ${err.message}`, true);
    }
  });
