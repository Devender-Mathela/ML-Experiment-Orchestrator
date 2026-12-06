import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import main
from app.agents import cleaning_agent, llm_tools, model_agent
from app.pipeline import preprocessing, validation
from sample_data import make_messy

FRONTEND_JS = Path(__file__).resolve().parents[3] / "frontend" / "app.js"


def _tool_llm(tool_calls: list[dict], content: str = ""):
    return SimpleNamespace(
        bind_tools=lambda _tools: SimpleNamespace(
            invoke=lambda _prompt: SimpleNamespace(tool_calls=tool_calls, content=content)
        )
    )


def test_qa3_set_drop_duplicates_conflicting_llm_guard_and_typed_precedence(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "")
    df = make_messy(80)
    # Force an exact duplicate row so dup_count > 0
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    q = {"score": 70, "warnings": ["dup"], "breakdown": {"outlier_columns": {"income": 2}, "duplicate_rows": 1, "imbalance_ratio": 3.0}}

    prior = {
        "outliers": {"method": "iqr"},
        "balancing": {"strategy": "smote"},
        "duplicates": {"action": "drop_duplicates"},
        "feature_engineering": {"rare_label_encoding": False},
        "reasoning": "Initial",
        "web_research": [],
    }

    # Conflicting LLM tool calls on the same field must preserve prior plan & emit revision_warning
    monkeypatch.setattr(llm_tools, "get_llm", lambda: _tool_llm([
        {"name": "set_balance_strategy", "args": {"strategy": "smote"}},
        {"name": "set_balance_strategy", "args": {"strategy": "none"}},
    ]))
    conflict_plan, _ = cleaning_agent.build_cleaning_plan(
        df, q, target="churn", problem_type="classification", goal="Predict churn",
        revision_notes=["conflicting request"], current_plan=prior,
    )
    assert conflict_plan["balancing"]["strategy"] == "smote"
    assert conflict_plan["revision_warning"]

    # set_drop_duplicates(enabled=False) actually skips deduplication inside preprocessing.py
    monkeypatch.setattr(llm_tools, "get_llm", lambda: _tool_llm([
        {"name": "set_drop_duplicates", "args": {"enabled": False, "reason": "Keep duplicate rows"}},
    ]))
    keep_dup_plan, canon = cleaning_agent.build_cleaning_plan(
        df, q, target="churn", problem_type="classification", goal="Predict churn",
        revision_notes=["keep duplicate rows"], current_plan=prior,
        typed_overrides={"balance_strategy": "none"},  # typed control beats prior/text!
    )
    assert keep_dup_plan["duplicates"]["action"] == "skip_duplicates"
    assert keep_dup_plan["balancing"]["strategy"] == "none"
    assert any(d["field"] == "duplicates.action" for d in keep_dup_plan["last_diff"])

    prep_res = preprocessing.run_preprocessing(
        df, target="churn", problem_type="classification",
        cleaning_plan=keep_dup_plan, canonical_lists=canon,
    )
    assert prep_res["clean_diff"]["duplicates_dropped"] == 0


def test_qa4_predict_error_uses_red_banner_in_frontend_and_cors_on_errors():
    js_code = FRONTEND_JS.read_text(encoding="utf-8")
    harness = f"""
const vm = require('vm');
function makeClassList(init = []) {{
  const s = new Set(init);
  return {{ add: (...c) => c.forEach(x => s.add(x)), remove: (...c) => c.forEach(x => s.delete(x)),
    toggle: (c, f) => (f === undefined ? (s.has(c) ? s.delete(c) : s.add(c)) : (f ? s.add(c) : s.delete(c))),
    contains: c => s.has(c) }};
}}
function makeEl(id, hidden = false) {{
  return {{ id, textContent: '', innerHTML: '', value: '', disabled: false, dataset: {{}}, files: [],
    className: 'banner hidden', classList: makeClassList(hidden ? ['hidden'] : []), listeners: {{}},
    addEventListener(t, fn) {{ this.listeners[t] = fn; }}, appendChild() {{}}, querySelectorAll() {{ return []; }} }};
}}
const els = {{ 'predict-input': makeEl('predict-input'), 'predict-output': makeEl('predict-output', true), 'predict-btn': makeEl('predict-btn') }};
els['predict-input'].value = '{{"age": "bad"}}';
const ctx = {{
  window: {{ location: {{ protocol: 'http:' }} }},
  document: {{ getElementById: id => (els[id] ||= makeEl(id)), querySelectorAll: () => [], querySelector: () => null, createElement: t => makeEl(t) }},
  Plotly: {{ newPlot: () => {{}} }}, EventSource: class {{ addEventListener() {{}} close() {{}} }}, FormData: class {{}},
  fetch: async () => ({{ ok: false, status: 422, json: async () => ({{ detail: "Field 'age' must be numeric" }}) }}),
  console,
}};
vm.createContext(ctx);
vm.runInContext({json.dumps(js_code)}, ctx);
(async () => {{
  vm.runInContext("currentRunId = 'r1';", ctx);
  await els['predict-btn'].listeners.click();
  console.log(JSON.stringify({{ className: els['predict-output'].className, text: els['predict-output'].textContent }}));
}})();
"""
    proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip())
    assert "banner-error" in out["className"]
    assert "banner-success" not in out["className"]
    assert "numeric" in out["text"]

    # Check CORS header preserved on 422 / error responses from Vercel origin
    client = TestClient(main.app)
    res = client.post(
        "/api/runs/nonexistent/predict",
        headers={"Origin": "https://ml-experiment-orchestrator-frontend.vercel.app"},
        json={"record": {"age": 10}},
    )
    assert res.status_code == 404
    assert res.headers.get("access-control-allow-origin") == "https://ml-experiment-orchestrator-frontend.vercel.app"


def test_qa6_metric_word_boundary_no_substring_misfires():
    # "account" contains "acc", "process" contains "roc" — must NOT override F1!
    info1 = model_agent.metric_resolution_details("classification", "Process account churn, metric = F1")
    assert info1["metric"] == "f1"

    info2 = model_agent.metric_resolution_details("classification", "Predict customer churn with process improvements")
    assert info2["metric"] == "f1"

    # Typed manual override wins over goal text
    info3 = model_agent.metric_resolution_details("classification", "metric = F1", override="roc_auc")
    assert info3 == {"metric": "roc_auc", "higher_is_better": True, "source": "manual"}


def test_qa7_plain_english_validation_errors():
    # Header-only CSV
    with pytest.raises(ValueError) as e_hdr:
        validation.validate_csv_bytes(b"age,income,churn\n")
    assert "0 data rows" in str(e_hdr.value)

    # Fewer than 50 rows
    df_small = make_messy(12)
    with pytest.raises(ValueError) as e_small:
        validation.validate_before(df_small, target="churn")
    assert "50 rows" in str(e_small.value)
    assert "DataFrameSchema" not in str(e_small.value) and "<lambda>" not in str(e_small.value)

    # Single-class target
    df_one = make_messy(60)
    df_one["churn"] = 1
    with pytest.raises(ValueError) as e_one:
        validation.validate_before(df_one, target="churn")
    assert "distinct value" in str(e_one.value)
    assert "DataFrameSchema" not in str(e_one.value) and "<Check" not in str(e_one.value)


def test_qa8_clustering_e2e_benchmark_only_guard_and_auto_train_parity():
    client = TestClient(main.app)
    csv = make_messy(120).drop(columns=["churn"]).to_csv(index=False)

    created = client.post(
        "/api/runs",
        files={"file": ("clust.csv", csv)},
        data={"goal": "Segment customer groups"},
    ).json()
    rid = created["run_id"]
    assert created["problem_type"] == "clustering"

    # Auto-train parity passes selected_models cleanly
    trained = client.post(
        f"/api/runs/{rid}/approve",
        json={
            "apply_transforms": True,
            "auto_train": True,
            "n_trials": 3,
            "selected_models": ["KMeans_k3", "KMeans_k4", "Agglomerative_k3"],
        },
    ).json()
    assert trained["status"] == "waiting_deploy_approval"
    agg_rows = [r for r in trained["leaderboard"] if r["model_name"] == "Agglomerative_k3"]
    if agg_rows:
        assert agg_rows[0]["benchmark_only"] is True
        # Attempting to package/select benchmark-only AgglomerativeClustering must be blocked with 409
        bad_sel = client.post(f"/api/runs/{rid}/select-model", json={"model_name": "Agglomerative_k3"})
        assert bad_sel.status_code == 409

    # Select a serving-capable KMeans entry by entry_id, package, and predict cleanly!
    km_row = next(r for r in trained["leaderboard"] if not r.get("benchmark_only"))
    sel = client.post(
        f"/api/runs/{rid}/select-model",
        json={"model_name": km_row["model_name"], "entry_id": km_row["entry_id"]},
    ).json()
    assert sel["best_model_name"] == km_row["model_name"]

    packaged = client.post(f"/api/runs/{rid}/deploy-approve").json()
    assert packaged["status"] == "packaged"
    assert "silhouette" in packaged["test_metrics"]

    pred = client.post(f"/api/runs/{rid}/predict", json={"record": {"age": 38, "income": None, "city": "Dehli"}})
    assert pred.status_code == 200
    assert isinstance(pred.json()["prediction"], int)
