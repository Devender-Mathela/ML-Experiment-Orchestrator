import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import cleaning_agent
from app.pipeline import validation
from sample_data import make_messy

FRONTEND_APP_JS = Path(__file__).resolve().parents[3] / "frontend" / "app.js"


def _run_app_js_scenario(scenario_js: str) -> dict:
    """Run frontend/app.js in a minimal Node DOM + fetch harness and return state."""
    harness = f"""
const fs = require('fs');
const vm = require('vm');

function makeClassList(initial = []) {{
  const set = new Set(initial);
  return {{
    add: (...c) => c.forEach((x) => set.add(x)),
    remove: (...c) => c.forEach((x) => set.delete(x)),
    toggle: (c, force) => (force === undefined ? (set.has(c) ? set.delete(c) : set.add(c)) : (force ? set.add(c) : set.delete(c))),
    contains: (c) => set.has(c),
  }};
}}

function makeEl(id, hidden = false) {{
  return {{
    id,
    textContent: '',
    innerHTML: '',
    value: '',
    disabled: false,
    dataset: {{}},
    files: [],
    className: '',
    classList: makeClassList(hidden ? ['hidden'] : []),
    listeners: {{}},
    addEventListener(type, fn) {{ this.listeners[type] = fn; }},
    appendChild() {{}},
    querySelectorAll() {{ return []; }},
  }};
}}

const elements = {{
  'status-badge': makeEl('status-badge'),
  'error-banner': makeEl('error-banner', true),
  'approved-banner': makeEl('approved-banner', true),
  'pipeline-section': makeEl('pipeline-section', true),
  'quality-section': makeEl('quality-section', false),
  'eda-section': makeEl('eda-section', false),
  'hitl-section': makeEl('hitl-section', false),
  'events-log': makeEl('events-log'),
  'problem-pill': makeEl('problem-pill'),
  'quality-score': makeEl('quality-score'),
  'quality-grade': makeEl('quality-grade'),
  'quality-stats': makeEl('quality-stats'),
  'quality-warnings': makeEl('quality-warnings'),
  'eda-tabs': makeEl('eda-tabs'),
  'plotly-chart': makeEl('plotly-chart'),
  'tables-view': makeEl('tables-view'),
  'profile-view': makeEl('profile-view'),
  'profile-frame': makeEl('profile-frame'),
  'plan-summary': makeEl('plan-summary'),
  'canonical-editors': makeEl('canonical-editors'),
  'feedback-input': makeEl('feedback-input'),
  'upload-form': makeEl('upload-form'),
  'revise-btn': makeEl('revise-btn'),
  'approve-btn': makeEl('approve-btn'),
}};

const context = {{
  window: {{ location: {{ protocol: 'http:' }} }},
  document: {{
    getElementById: (id) => elements[id] || makeEl(id),
    querySelectorAll: () => [],
    querySelector: () => null,
    createElement: (tag) => makeEl(tag),
  }},
  Plotly: {{ newPlot: () => {{}} }},
  EventSource: class {{ addEventListener() {{}} close() {{}} }},
  FormData: class {{ append() {{}} }},
  fetch: async () => ({{ ok: true, status: 200, json: async () => ({{}}) }}),
  console,
  setTimeout,
}};

vm.createContext(context);
const code = fs.readFileSync({json.dumps(str(FRONTEND_APP_JS))}, 'utf8');
vm.runInContext(code, context);

(async () => {{
  {scenario_js}
  console.log(JSON.stringify({{
    errorText: elements['error-banner'].textContent,
    errorHidden: elements['error-banner'].classList.contains('hidden'),
    qualityHidden: elements['quality-section'].classList.contains('hidden'),
    edaHidden: elements['eda-section'].classList.contains('hidden'),
    hitlHidden: elements['hitl-section'].classList.contains('hidden'),
  }}));
}})().catch((err) => {{
  console.error(err);
  process.exit(1);
}});
"""
    proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"JS execution failed: {proc.stderr}"
    return json.loads(proc.stdout.strip())


def test_bug1_rejected_upload_hides_previous_panels():
    res = _run_app_js_scenario("""
      await context.applyRunView({
        run_id: 'bad1',
        status: 'rejected',
        error: 'need at least 50 rows',
        events: [{ step: 'rejected', message: 'need at least 50 rows', status: 'error' }],
      });
    """)
    assert res["errorText"] == "need at least 50 rows"
    assert res["qualityHidden"] is True
    assert res["edaHidden"] is True
    assert res["hitlHidden"] is True


def test_bug2_revise_and_approve_show_http_error_on_409():
    res = _run_app_js_scenario("""
      context.fetch = async () => ({
        ok: false,
        status: 409,
        json: async () => ({ detail: "run is 'approved', not waiting for approval" }),
      });
      vm.runInContext("currentRunId = 'run1';", context);
      await elements['revise-btn'].listeners.click();
      const firstErr = elements['error-banner'].textContent;
      await elements['approve-btn'].listeners.click();
      if (!firstErr.includes('approved')) throw new Error('missing revise error');
    """)
    assert "approved" in res["errorText"]
    assert res["errorHidden"] is False


def test_bug3_latest_revision_note_overrides_older_note():
    df = make_messy(80)
    quality = {"breakdown": {"outlier_columns": {"income": 3}, "duplicate_rows": 2, "imbalance_ratio": 2.0}}
    plan, _ = cleaning_agent.build_cleaning_plan(
        df,
        quality,
        target="churn",
        problem_type="classification",
        goal="Predict churn",
        revision_notes=[
            "Use MAD for outliers and SMOTE for balancing",
            "Switch back to IQR and class_weight",
        ],
    )
    assert plan["outliers"]["method"] == "iqr"
    assert plan["balancing"]["strategy"] == "class_weight"


def test_bug4_explicit_regression_goal_overrides_discrete_target():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "age": rng.normal(35, 5, 60),
        "rating": rng.integers(1, 6, 60),  # discrete integers <= 20 unique values
    })
    detected = validation.validate_before(df, target="rating", goal="Regression model, metric = RMSE")
    assert detected == "regression"
