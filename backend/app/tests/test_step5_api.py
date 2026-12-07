import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from app.main import app
from sample_data import make_messy


def test_api_upload_split_train_and_events():
    client = TestClient(app)
    csv = make_messy(120).to_csv(index=False)

    res = client.post(
        "/api/runs",
        files={"file": ("messy.csv", csv)},
        data={"target": "churn", "goal": "Predict customer churn, metric = F1"},
    )
    assert res.status_code == 200
    data = res.json()
    run_id = data["run_id"]
    assert data["status"] == "ready"
    assert data["problem_type"] == "classification"
    assert data["split_info"]["train_rows"] > 0

    ev = client.get(f"/api/runs/{run_id}/events")
    assert ev.status_code == 200
    assert "validate" in ev.text

    trained = client.post(f"/api/runs/{run_id}/train", json={"n_trials": 4}).json()
    assert trained["status"] == "waiting_deploy_approval"
    assert len(trained["leaderboard"]) >= 4


def test_api_rejects_empty_csv_and_supports_clustering():
    client = TestClient(app)

    bad = client.post("/api/runs", files={"file": ("empty.csv", b"")}, data={"goal": "test"}).json()
    assert bad["status"] == "rejected"
    assert "empty" in bad["error"].lower()

    csv = make_messy(80).drop(columns=["churn"]).to_csv(index=False)
    clust = client.post(
        "/api/runs",
        files={"file": ("clust.csv", csv)},
        data={"goal": "Find customer groups"},
    ).json()
    assert clust["status"] == "ready"
    assert clust["problem_type"] == "clustering"
