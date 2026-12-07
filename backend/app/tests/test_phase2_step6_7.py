import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import app
from sample_data import make_messy


def test_full_pure_ml_e2e_classification_deploy_and_predict():
    client = TestClient(app)
    csv = make_messy(120).to_csv(index=False)

    created = client.post(
        "/api/runs",
        files={"file": ("sample.csv", csv)},
        data={"target": "churn", "goal": "Predict customer churn, metric = F1"},
    ).json()
    rid = created["run_id"]
    assert created["status"] == "ready"

    trained = client.post(f"/api/runs/{rid}/train", json={"n_trials": 4, "target_threshold": 0.0}).json()
    assert trained["status"] == "waiting_deploy_approval"
    assert trained["test_metrics"] == {}
    assert "f1" in trained["val_metrics"]
    assert len(trained["leaderboard"]) >= 5
    assert trained["mlflow_run_id"]

    lb = client.get(f"/api/runs/{rid}/leaderboard")
    assert lb.status_code == 200 and lb.json()["best_model_name"] == trained["best_model_name"]

    ins = client.get(f"/api/runs/{rid}/insights")
    assert ins.status_code == 200
    assert "shap_importance" in ins.json()["eval_charts"]

    # Predict before final approval must fail cleanly with 409
    assert client.post(f"/api/runs/{rid}/predict", json={"record": {"age": 45, "income": 35000, "city": "Dehli"}}).status_code == 409

    # Revision / retrain loop
    revised = client.post(f"/api/runs/{rid}/deploy-request-changes", json={"feedback": "Try 6 trials", "n_trials": 4}).json()
    assert revised["status"] == "waiting_deploy_approval"

    # Approve winner -> single holdout evaluation + full_model.joblib + live raw prediction
    deployed = client.post(f"/api/runs/{rid}/deploy-approve").json()
    assert deployed["status"] == "packaged"
    assert deployed["packaged"] is True
    assert deployed["holdout_evaluated"] is True
    assert "f1" in deployed["test_metrics"]
    assert client.get(f"/api/runs/{rid}/download/full_model").status_code == 200

    pred = client.post(f"/api/runs/{rid}/predict", json={"record": {"age": 45, "income": 35000, "city": "Dehli"}})
    assert pred.status_code == 200
    assert pred.json()["prediction"] in {0, 1}

    pred_null = client.post(f"/api/runs/{rid}/predict", json={"record": {"age": 45, "income": None, "city": "Dehli"}})
    assert pred_null.status_code == 200
    assert pred_null.json()["prediction"] in {0, 1}

    bad_type = client.post(f"/api/runs/{rid}/predict", json={"record": {"age": "not-a-num", "income": 35000, "city": "Dehli"}})
    assert bad_type.status_code == 422


def test_train_rejects_rejected_run_and_supports_regression():
    client = TestClient(app)
    bad = client.post("/api/runs", files={"file": ("empty.csv", b"")}, data={"goal": "bad"}).json()
    assert client.post(f"/api/runs/{bad['run_id']}/train", json={}).status_code == 409

    csv = make_messy(120).to_csv(index=False)
    created = client.post(
        "/api/runs",
        files={"file": ("reg.csv", csv)},
        data={"target": "income", "goal": "Regression model, metric = RMSE"},
    ).json()
    rid = created["run_id"]

    trained = client.post(f"/api/runs/{rid}/train", json={"n_trials": 4}).json()
    assert trained["status"] == "waiting_deploy_approval"
    assert trained["target_metric"] == "rmse"
    deployed = client.post(f"/api/runs/{rid}/deploy-approve").json()
    assert deployed["status"] == "packaged"
    assert "rmse" in deployed["test_metrics"]

    pred = client.post(f"/api/runs/{rid}/predict", json={"record": {"age": 40, "city": "Mumbai", "churn": 0}})
    assert pred.status_code == 200
    assert isinstance(pred.json()["prediction"], float)
