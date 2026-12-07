import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import app
from sample_data import make_messy

FRONTEND_DIR = Path(__file__).resolve().parents[3] / "frontend"


def test_frontend_handoff_markup_and_approve_payload():
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="handoff-section"' in html
    assert 'id="post-val-badge"' in html
    assert 'id="download-links"' in html

    # Verify approve button sends apply_transforms=true, train_baseline=false and renders handoff on done
    js_path = FRONTEND_DIR / "app.js"
    harness = f"""
const fs = require('fs');
const vm = require('vm');
function makeClassList(init = []) {{
  const s = new Set(init);
  return {{ add: (...c) => c.forEach(x => s.add(x)), remove: (...c) => c.forEach(x => s.delete(x)),
    toggle: (c, f) => (f === undefined ? (s.has(c) ? s.delete(c) : s.add(c)) : (f ? s.add(c) : s.delete(c))),
    contains: c => s.has(c) }};
}}
function makeEl(id, hidden = false) {{
  return {{ id, textContent: '', innerHTML: '', value: '', disabled: false, dataset: {{}}, files: [],
    className: '', classList: makeClassList(hidden ? ['hidden'] : []), listeners: {{}},
    addEventListener(t, fn) {{ this.listeners[t] = fn; }}, appendChild() {{}}, querySelectorAll() {{ return []; }} }};
}}
const elements = {{
  'error-banner': makeEl('error-banner', true), 'approved-banner': makeEl('approved-banner', true),
  'pipeline-section': makeEl('pipeline-section', true), 'quality-section': makeEl('quality-section', true),
  'eda-section': makeEl('eda-section', true), 'hitl-section': makeEl('hitl-section', true),
  'handoff-section': makeEl('handoff-section', true), 'profile-frame': makeEl('profile-frame'),
}};
let lastPayload = null;
const ctx = {{
  window: {{ location: {{ protocol: 'http:' }} }},
  document: {{ getElementById: id => (elements[id] ||= makeEl(id)), querySelectorAll: () => [], querySelector: () => null, createElement: t => makeEl(t) }},
  Plotly: {{ newPlot: () => {{}} }}, EventSource: class {{ addEventListener() {{}} close() {{}} }}, FormData: class {{}},
  fetch: async (_url, opts) => {{
    lastPayload = JSON.parse(opts.body);
    return {{ ok: true, status: 200, json: async () => ({{
      run_id: 'r99', status: 'done', problem_type: 'classification',
      quality_report: {{ score: 82, grade: 'Good', breakdown: {{}}, profile: {{ rows: 100, columns: 4 }} }},
      cleaning_plan: {{}}, canonical_lists: {{}}, events: [],
      clean_diff: {{ rows_before: 100, rows_after: 95, duplicates_dropped: 5, text_rows_normalized: {{ city: 3 }} }},
      split_info: {{ train_rows_after_balance: 80, test_rows: 19, stratified: true, balance_strategy: 'smote' }},
      post_validation: {{ passed: true, feature_count: 6, null_count: 0 }},
      artifacts: {{ X_train_ready: 'a', X_test_ready: 'b', prep_pipeline: 'c', run_log: 'd' }},
    }}) }};
  }},
  console,
}};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync({json.dumps(str(js_path))}, 'utf8'), ctx);
(async () => {{
  vm.runInContext("currentRunId = 'r99';", ctx);
  await elements['approve-btn'].listeners.click();
  console.log(JSON.stringify({{
    payload: lastPayload,
    handoffHidden: elements['handoff-section'].classList.contains('hidden'),
    linksHtml: elements['download-links'].innerHTML,
    badge: elements['post-val-badge'].textContent,
  }}));
}})();
"""
    proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip())
    assert out["payload"]["apply_transforms"] is True
    assert out["payload"]["train_baseline"] is False
    assert out["handoffHidden"] is False
    assert "X_train_ready.csv" in out["linksHtml"]
    assert "prep_pipeline.joblib" in out["linksHtml"]
    assert "Pandera Passed" in out["badge"]


def test_full_phase1a_to_phase1b_end_to_end():
    client = TestClient(app)
    csv = make_messy(120).to_csv(index=False)

    created = client.post(
        "/api/runs",
        files={"file": ("sample.csv", csv)},
        data={"target": "churn", "goal": "Predict customer churn, metric = F1"},
    ).json()
    rid = created["run_id"]
    assert created["status"] == "waiting_approval"

    revised = client.post(
        f"/api/runs/{rid}/request-changes",
        json={"feedback": "Use MAD for outliers and SMOTE for balancing"},
    ).json()
    assert revised["cleaning_plan"]["outliers"]["method"] == "mad"
    assert revised["cleaning_plan"]["balancing"]["strategy"] == "smote"

    done = client.post(
        f"/api/runs/{rid}/approve",
        json={"apply_transforms": True, "train_baseline": False},
    ).json()
    assert done["status"] == "done"
    assert done["post_validation"]["passed"] is True
    assert done["post_validation"]["null_count"] == 0
    assert done["split_info"]["balance_strategy"] == "smote"
    assert client.get(f"/api/runs/{rid}/download/X_train_ready").status_code == 200
    assert client.get(f"/api/runs/{rid}/download/prep_pipeline").status_code == 200
