const API_BASE =
  window.ORCHESTRATOR_API_BASE ||
  (window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "");

let currentRunId = null;
let currentInsights = null;

const el = (id) => document.getElementById(id);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function getClientId() {
  try {
    let cid = localStorage.getItem("mlo_client_id");
    if (!cid) {
      cid = (typeof crypto !== "undefined" && crypto.randomUUID)
        ? crypto.randomUUID()
        : `usr_${Math.random().toString(36).slice(2)}_${Date.now()}`;
      localStorage.setItem("mlo_client_id", cid);
    }
    return cid;
  } catch (_) {
    return "default_client";
  }
}

function setStatusBadge(status) {
  const badge = el("status-badge");
  const label = status === "packaged" ? "packaged (local inference)" : status.replace(/_/g, " ");
  badge.textContent = label;
  badge.className = "badge " + (
    status === "waiting_deploy_approval" ? "badge-waiting" :
    status === "ready" || status === "packaged" ? "badge-approved" :
    status === "rejected" || status === "failed" ? "badge-rejected" : "badge-idle"
  );
}

function showBanner(id, text) {
  const box = el(id);
  if (!box) return;
  box.textContent = text;
  box.classList.toggle("hidden", !text);
}

function showStatus(id, text, isError = false) {
  const box = el(id);
  if (!box) return;
  box.textContent = text;
  box.className = "banner" + (text ? (isError ? " banner-error" : " banner-success") : " hidden");
}

function renderEvents(events) {
  document.querySelectorAll("#stepper li").forEach((li) => (li.className = ""));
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
    if (!collected.some((x) => x.event_id && x.event_id === ev.event_id)) collected.push(ev);
    renderEvents(collected);
  };
  es.addEventListener("end", () => es.close());
  es.onerror = () => es.close();
  return es;
}

function renderCandidateModels(containerId, models) {
  const box = el(containerId);
  if (!box) return;
  if (!models || !models.length) {
    box.innerHTML = "";
    return;
  }
  const items = models.map((m) => `
    <label class="inline-check">
      <input type="checkbox" class="model-check" value="${esc(m.name)}" checked />
      <span>${esc(m.name)}${m.benchmark_only ? " (benchmark only)" : ""}</span>
    </label>
  `).join("");
  box.innerHTML = `<span style="display:block;font-weight:600;margin-bottom:6px;">Candidate Models <small>(fold-local SimpleImputer + StandardScaler + OneHotEncoder)</small></span><div class="canonical-row">${items}</div>`;
}

function readSelectedModels(containerId) {
  const checks = Array.from(document.querySelectorAll(`#${containerId} .model-check:checked`));
  return checks.length ? checks.map((c) => c.value) : null;
}

function formatMetricLabel(key) {
  const labels = {
    f1: "F1 Score",
    roc_auc: "ROC-AUC",
    accuracy: "Accuracy",
    precision: "Precision",
    recall: "Recall",
    rmse: "RMSE",
    mae: "MAE",
    r2: "R2 Score",
    silhouette: "Silhouette",
    n_clusters: "Clusters",
    eval_rows: "OOF Val Rows",
    test_rows: "Holdout Rows",
    train_score: "Train Score",
    train_val_gap: "Train-Val Gap",
    threshold: "Decision Cutoff",
  };
  return labels[key] || key.replace(/_/g, " ");
}

function renderSplitSummary(run) {
  const sec = el("handoff-section");
  const s = run.split_info || {};
  sec.classList.remove("hidden");
  el("problem-pill").textContent = `Task: ${run.problem_type || "unknown"}`;

  const cards = [
    ["Dataset Size", `${s.rows ?? "-"} rows x ${s.columns ?? "-"} cols`],
    ["Train Split (CV Input)", `${s.train_rows ?? "-"} rows (${s.stratified ? "stratified 80%" : "random 80%"})`],
    ["Holdout Test Split", `${s.test_rows ?? "-"} rows (untouched until lock)`],
    ["Fold-Local Preprocessing", "Numeric: Median Impute + Scale | Categorical: Impute + OneHot"],
  ];
  el("handoff-summary").innerHTML = cards
    .map(([t, b]) => `<div class="plan-card"><strong>${t}</strong><p>${esc(b)}</p></div>`)
    .join("");

  const links = [["train_raw", "Download train_raw.csv"], ["test_raw", "Download test_raw.csv"]]
    .filter(([k]) => run.artifacts?.[k])
    .map(([k, lbl]) => `<a class="btn-link" href="${API_BASE}/api/runs/${run.run_id}/download/${k}" target="_blank" rel="noopener">${lbl}</a>`);
  el("download-links").innerHTML = links.join("");

  const metricInfo = run.plan?.suggested_metric;
  if (metricInfo && el("train-metric")) {
    el("train-metric").value = metricInfo.metric || "";
    el("metric-detected-hint").textContent = `(Detected: ${metricInfo.metric}, ${metricInfo.source})`;
  }
  renderCandidateModels("candidate-models-box", run.plan?.available_models || []);
  el("train-btn").disabled = run.status !== "ready";
}

function renderEvalChart(tabKey) {
  const chart = currentInsights?.eval_charts?.[tabKey];
  el("eval-chart").innerHTML = "";
  if (chart && window.Plotly) {
    Plotly.newPlot("eval-chart", chart.data, chart.layout, { responsive: true });
  }
}

function renderLeaderboardAndReview(run, insights) {
  el("leaderboard-section").classList.remove("hidden");
  el("insights-section").classList.remove("hidden");
  el("deploy-section").classList.remove("hidden");

  const modeTag = run.evaluation_mode === "exploratory" ? " · exploratory" : "";
  el("mlflow-pill").textContent = `Winner: ${run.best_model_name || "-"} (Retries: ${run.retry_count ?? 0}${modeTag})`;
  const hasHoldout = run.status === "packaged" && Boolean(run.holdout_evaluated && run.test_metrics && Object.keys(run.test_metrics).length);
  const activeMap = hasHoldout ? run.test_metrics : (run.val_metrics || {});

  const scopeEl = el("eval-scope-note");
  scopeEl.className = "banner-scope" + (hasHoldout ? " holdout" : "");
  scopeEl.textContent = hasHoldout
    ? `Final Holdout Test Metrics (test_raw evaluated once after human lock) — mode: ${run.evaluation_mode || "standard"}.`
    : "Validation Scope: Out-of-Fold CV metrics on train_raw ONLY (holdout test_raw remains untouched until you click Approve).";

  const metricEntries = [];
  if (activeMap && typeof activeMap === "object") {
    Object.entries(activeMap).forEach(([k, v]) => {
      if (v !== null && typeof v !== "object" && k !== "evaluation_scope") metricEntries.push([k, v]);
    });
  }
  el("test-metrics-grid").innerHTML = metricEntries
    .map(([k, v]) => `<div class="stat-card"><div class="stat-label">${esc(formatMetricLabel(k))}</div><div class="stat-val">${esc(v)}</div></div>`)
    .join("");

  const activeParamsJson = JSON.stringify(run.best_params || {});
  const rows = (run.leaderboard || []).map((r, i) => {
    const isActive = r.model_name === run.best_model_name && JSON.stringify(r.params || {}) === activeParamsJson;
    const stageClass = r.stage === "optuna_tuned" ? "stage-tag tuned" : "stage-tag";
    const actionBtn = r.benchmark_only
      ? `<span class="hint">Benchmark-Only</span>`
      : `<button type="button" class="btn btn-secondary select-model-btn" data-entry-id="${esc(r.entry_id || "")}" ${isActive ? "disabled" : ""}>${isActive ? "Selected" : "Select"}</button>`;
    return `<tr class="${isActive ? "row-active" : ""}"><td>${i + 1}</td><td><strong>${esc(r.model_name)}</strong></td><td><span class="${stageClass}">${esc(r.stage)}</span></td><td><strong>${r.cv_score}</strong></td><td><code>${esc(JSON.stringify(r.params || {}))}</code></td><td>${actionBtn}</td></tr>`;
  }).join("");
  el("leaderboard-table").innerHTML = `<table><tr><th>#</th><th>Model</th><th>Stage</th><th>CV (${esc(run.target_metric)})</th><th>Hyperparameters</th><th>Action</th></tr>${rows}</table>`;
  el("leaderboard-table").querySelectorAll(".select-model-btn").forEach((btn) =>
    btn.addEventListener("click", async () => {
      await postAction(
        `${API_BASE}/api/runs/${currentRunId}/select-model`,
        { entry_id: btn.dataset.entryId },
        btn,
        "Selecting...",
        (updated) => `Switched candidate to ${updated.best_model_name} (Validation OOF metrics & SHAP updated).`,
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
    cluster_scatter: "Cluster Scatter",
    shap_importance: "SHAP Drivers",
  };
  const keys = Object.keys(currentInsights.eval_charts || {});
  const evalTabs = el("eval-tabs");
  evalTabs.innerHTML = "";
  keys.forEach((k, idx) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "tab-btn" + (idx === 0 ? " active" : "");
    b.textContent = chartLabels[k] || k;
    b.onclick = () => {
      evalTabs.querySelectorAll(".tab-btn").forEach((t) => t.classList.remove("active"));
      b.classList.add("active");
      renderEvalChart(k);
    };
    evalTabs.appendChild(b);
  });
  if (keys.length) renderEvalChart(keys[0]);

  const isPackaged = run.status === "packaged";
  el("deploy-approve-btn").disabled = isPackaged;
  el("deploy-revise-btn").disabled = false;
  el("deployed-box").classList.toggle("hidden", !isPackaged);
  if (isPackaged) {
    const dlLinks = [["full_model", "Download full_model.joblib"], ["run_log", "Download run_log.json"]]
      .filter(([k]) => run.artifacts?.[k])
      .map(([k, lbl]) => `<a class="btn-link" href="${API_BASE}/api/runs/${run.run_id}/download/${k}" target="_blank" rel="noopener">${lbl}</a>`);
    el("full-model-download").innerHTML = dlLinks.join("");
  }
}

async function applyRunView(run) {
  currentRunId = run.run_id;
  setStatusBadge(run.status);
  el("pipeline-section").classList.remove("hidden");
  renderEvents(run.events || []);

  if (run.status === "rejected" || run.status === "failed") {
    el("handoff-section").classList.add("hidden");
    el("leaderboard-section").classList.add("hidden");
    el("insights-section").classList.add("hidden");
    el("deploy-section").classList.add("hidden");
    showBanner("approved-banner", "");
    showBanner("error-banner", run.error || "Run failed.");
    return;
  }
  showBanner("error-banner", "");

  renderSplitSummary(run);
  showBanner(
    "approved-banner",
    run.status === "packaged"
      ? "Holdout test evaluated once & model packaged as full_model.joblib (ready for local inference)!"
      : ""
  );

  if (run.status === "waiting_deploy_approval" || run.status === "packaged") {
    const insRes = await fetch(`${API_BASE}/api/runs/${run.run_id}/insights`);
    const insights = insRes.ok ? await insRes.json() : { eval_charts: {} };
    renderLeaderboardAndReview(run, insights);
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
      const rLive = await fetch(`${API_BASE}/api/runs/${initialData.run_id}`).catch(() => null);
      if (rLive && rLive.ok) {
        const liveRun = await rLive.json().catch(() => null);
        if (liveRun && Array.isArray(liveRun.events)) renderEvents(liveRun.events);
      }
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
  if (file.name && !file.name.toLowerCase().endsWith(".csv")) {
    showBanner("error-banner", "Unsupported file type. Please choose a .csv file.");
    return;
  }
  if (file.size === 0) {
    showBanner("error-banner", "Selected CSV file is empty.");
    return;
  }
  if (file.size > 50 * 1024 * 1024) {
    showBanner("error-banner", "File exceeds the 50 MB upload limit.");
    return;
  }

  const btn = el("start-btn");
  btn.disabled = true;
  btn.textContent = "Uploading & Splitting...";
  showBanner("error-banner", "");
  showBanner("approved-banner", "");
  showStatus("deploy-status", "");

  const fd = new FormData();
  fd.append("file", file);
  fd.append("target", el("target-input").value.trim());
  fd.append("goal", el("goal-input").value.trim());
  fd.append("client_id", getClientId());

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
    if (!res.ok || !payload) throw new Error((payload && payload.detail) || `HTTP ${res.status}`);
    if (payload.run_id) el("pipeline-section").classList.remove("hidden");
    const run = await resolveJobIfQueued(payload);
    await applyRunView(run);
    refreshHistory();
  } catch (err) {
    showBanner("error-banner", `Request failed: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Upload & Split Dataset";
  }
});

async function postAction(url, body, btn, busyLabel, successMsg, statusId = "deploy-status") {
  const origLabel = btn.textContent;
  let ok = false;
  btn.disabled = true;
  btn.textContent = busyLabel;
  showStatus(statusId, `${busyLabel} Please wait — progress is updating in the timeline above...`, false);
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
    await applyRunView(data);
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

async function refreshHistory() {
  const sel = el("history-select");
  if (!sel) return;
  try {
    const res = await fetch(`${API_BASE}/api/runs?client_id=${encodeURIComponent(getClientId())}`);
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
    await applyRunView(await res.json());
  } catch (err) {
    showBanner("error-banner", `Failed to load run: ${err.message}`);
  }
});

async function checkServerHealth() {
  try {
    showStatus("server-status-banner", "Connecting to backend (free server may take ~30-60s to wake)...", false);
    const res = await fetch(`${API_BASE}/health`);
    if (res.ok) {
      const h = await res.json().catch(() => ({}));
      if (h.db_configured && h.db_connected === false) {
        showStatus("server-status-banner", "Warning: Postgres database is configured but unreachable; runs will not persist.", true);
      } else {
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
  const trialsVal = Number(el("train-trials")?.value || 12);
  await postAction(
    `${API_BASE}/api/runs/${currentRunId}/train${asyncSuffix()}`,
    {
      target_metric: el("train-metric").value || null,
      target_threshold: threshVal ? Number(threshVal) : null,
      n_trials: Number.isFinite(trialsVal) && trialsVal >= 2 ? trialsVal : 12,
      selected_models: readSelectedModels("candidate-models-box"),
    },
    el("train-btn"),
    "Training & Tuning..."
  );
  refreshHistory();
});

el("deploy-revise-btn").addEventListener("click", async () => {
  if (!currentRunId) return;
  await postAction(
    `${API_BASE}/api/runs/${currentRunId}/deploy-request-changes${asyncSuffix()}`,
    { feedback: el("deploy-feedback").value.trim(), n_trials: 16 },
    el("deploy-revise-btn"),
    "Retraining...",
    (updated) => {
      el("deploy-feedback").value = "";
      const modeLabel = updated.evaluation_mode === "exploratory" ? " [Exploratory mode]" : "";
      const notes = updated.revision_notes || [];
      const lastNote = notes.length ? ` Feedback: "${notes[notes.length - 1]}" ->` : "";
      return `${updated.reasoning || "Retrained with updated settings."}${lastNote} Now reviewing ${updated.best_model_name || "updated winner"} (Retries: ${updated.retry_count ?? 0})${modeLabel}.`.trim();
    },
    "deploy-status"
  );
  refreshHistory();
});

el("deploy-approve-btn").addEventListener("click", async () => {
  if (!currentRunId) return;
  await postAction(
    `${API_BASE}/api/runs/${currentRunId}/deploy-approve${asyncSuffix()}`,
    {},
    el("deploy-approve-btn"),
    "Scoring Holdout & Packaging...",
    () => "Model approved, holdout scored once, and packaged as full_model.joblib!",
    "deploy-status"
  );
  refreshHistory();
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
