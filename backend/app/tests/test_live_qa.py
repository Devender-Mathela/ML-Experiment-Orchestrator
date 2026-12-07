import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import main
from app.agents import model_agent
from app.pipeline import validation
from sample_data import make_messy

FRONTEND_JS = Path(__file__).resolve().parents[3] / "frontend" / "app.js"


def test_qa4_predict_error_uses_red_banner_in_frontend_and_cors_on_errors():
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
vm.runInContext(fs.readFileSync({json.dumps(str(FRONTEND_JS))}, 'utf8'), ctx);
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

    client = TestClient(main.app)
    res = client.post(
        "/api/runs/nonexistent/predict",
        headers={"Origin": "https://ml-experiment-orchestrator-frontend.vercel.app"},
        json={"record": {"age": 10}},
    )
    assert res.status_code == 404
    assert res.headers.get("access-control-allow-origin") == "https://ml-experiment-orchestrator-frontend.vercel.app"


def test_qa6_metric_word_boundary_no_substring_misfires():
    info1 = model_agent.metric_resolution_details("classification", "Process account churn, metric = F1")
    assert info1["metric"] == "f1"

    info2 = model_agent.metric_resolution_details("classification", "Predict customer churn with process improvements")
    assert info2["metric"] == "f1"

    info3 = model_agent.metric_resolution_details("classification", "metric = F1", override="roc_auc")
    assert info3 == {"metric": "roc_auc", "higher_is_better": True, "source": "manual"}


def test_qa7_plain_english_validation_errors():
    with pytest.raises(ValueError) as e_hdr:
        validation.validate_csv_bytes(b"age,income,churn\n")
    assert "0 data rows" in str(e_hdr.value)

    df_small = make_messy(60).head(12).copy()
    df_small.loc[df_small.index[0], "churn"] = 1
    df_small.loc[df_small.index[1], "churn"] = 0
    with pytest.raises(ValueError) as e_small:
        validation.validate_before(df_small, target="churn")
    assert "50 rows" in str(e_small.value)
    assert "DataFrameSchema" not in str(e_small.value) and "<lambda>" not in str(e_small.value)

    df_one = make_messy(60)
    df_one["churn"] = 1
    with pytest.raises(ValueError) as e_one:
        validation.validate_before(df_one, target="churn")
    assert "distinct value" in str(e_one.value)
    assert "DataFrameSchema" not in str(e_one.value) and "<Check" not in str(e_one.value)

    # Non-.csv filename guardrail
    with pytest.raises(ValueError, match="Unsupported file type"):
        validation.validate_csv_bytes(b"a,b\n1,2\n", filename="data.xlsx")

    # All-empty feature column guardrail
    df_null_col = make_messy(60)
    df_null_col["empty_feat"] = None
    with pytest.raises(ValueError, match="only missing values"):
        validation.validate_before(df_null_col, target="churn")


def test_qa8_clustering_e2e_benchmark_only_guard_and_select_by_entry_id():
    client = TestClient(main.app)
    csv = make_messy(120).drop(columns=["churn"]).to_csv(index=False)

    created = client.post(
        "/api/runs",
        files={"file": ("clust.csv", csv)},
        data={"goal": "Segment customer groups"},
    ).json()
    rid = created["run_id"]
    assert created["problem_type"] == "clustering"

    trained = client.post(
        f"/api/runs/{rid}/train",
        json={"n_trials": 3, "selected_models": ["KMeans_k3", "KMeans_k4", "Agglomerative_k3"]},
    ).json()
    assert trained["status"] == "waiting_deploy_approval"
    agg_rows = [r for r in trained["leaderboard"] if r["model_name"] == "Agglomerative_k3"]
    if agg_rows:
        assert agg_rows[0]["benchmark_only"] is True
        bad_sel = client.post(f"/api/runs/{rid}/select-model", json={"entry_id": agg_rows[0]["entry_id"]})
        assert bad_sel.status_code == 409

    km_row = next(r for r in trained["leaderboard"] if not r.get("benchmark_only"))
    sel = client.post(f"/api/runs/{rid}/select-model", json={"entry_id": km_row["entry_id"]}).json()
    assert sel["best_model_name"] == km_row["model_name"]

    packaged = client.post(f"/api/runs/{rid}/deploy-approve").json()
    assert packaged["status"] == "packaged"
    assert "silhouette" in packaged["test_metrics"]

    pred = client.post(f"/api/runs/{rid}/predict", json={"record": {"age": 38, "income": None, "city": "Dehli"}})
    assert pred.status_code == 200
    assert isinstance(pred.json()["prediction"], int)


def test_recent_runs_scoped_by_client_id():
    client = TestClient(main.app)
    csv = make_messy(60).to_csv(index=False)

    r_a = client.post(
        "/api/runs",
        files={"file": ("a.csv", csv)},
        data={"target": "churn", "goal": "User A", "client_id": "browser_user_a"},
    ).json()["run_id"]
    r_b = client.post(
        "/api/runs",
        files={"file": ("b.csv", csv)},
        data={"target": "churn", "goal": "User B", "client_id": "browser_user_b"},
    ).json()["run_id"]

    list_a = [r["run_id"] for r in client.get("/api/runs?client_id=browser_user_a").json()]
    list_b = [r["run_id"] for r in client.get("/api/runs?client_id=browser_user_b").json()]
    assert r_a in list_a and r_b not in list_a
    assert r_b in list_b and r_a not in list_b
