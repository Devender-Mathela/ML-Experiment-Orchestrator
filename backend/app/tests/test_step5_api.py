import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from app.main import app
from sample_data import make_messy


def test_phase1a_api_eda_events_revision_and_approval_gate():
    client = TestClient(app)
    csv = make_messy(120).to_csv(index=False)

    # 1. Create run with goal
    res = client.post(
        "/api/runs",
        files={"file": ("messy.csv", csv)},
        data={"target": "churn", "goal": "Predict customer churn, metric = F1"},
    )
    assert res.status_code == 200
    data = res.json()
    run_id = data["run_id"]
    assert data["status"] == "waiting_approval"
    assert data["problem_type"] == "classification"
    assert 0 <= data["quality_report"]["score"] <= 100
    assert "city" in data["canonical_lists"]

    # 2. Check EDA, profile HTML, and SSE events endpoints
    eda = client.get(f"/api/runs/{run_id}/eda")
    assert eda.status_code == 200
    assert "missingness" in eda.json()["charts"]

    prof = client.get(f"/api/runs/{run_id}/profile")
    assert prof.status_code == 200
    assert "<html" in prof.text.lower()

    ev = client.get(f"/api/runs/{run_id}/events")
    assert ev.status_code == 200
    assert "checkpoint" in ev.text

    # 3. Request changes (loops back to Cleaning Agent)
    rev = client.post(
        f"/api/runs/{run_id}/request-changes",
        json={"feedback": "Use MAD for outliers and SMOTE for balancing"},
    ).json()
    assert rev["status"] == "waiting_approval"
    assert rev["cleaning_plan"]["outliers"]["method"] == "mad"
    assert rev["cleaning_plan"]["balancing"]["strategy"] == "smote"

    # 4. Approve checkpoint without applying Phase 1B transforms yet
    approved = client.post(
        f"/api/runs/{run_id}/approve",
        json={"apply_transforms": False, "canonical_lists": {"city": ["delhi", "mumbai", "pune"]}},
    ).json()
    assert approved["status"] == "approved"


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
    assert clust["status"] == "waiting_approval"
    assert clust["problem_type"] == "clustering"
