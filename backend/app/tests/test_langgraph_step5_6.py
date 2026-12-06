import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import main
from sample_data import make_messy


def test_auto_train_single_graph_and_db_reload_recovery(tmp_path, monkeypatch):
    db_uri = f"sqlite:///{(tmp_path / 'runs.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_uri)
    client = TestClient(main.app)

    csv = make_messy(120).to_csv(index=False)
    created = client.post(
        "/api/runs",
        files={"file": ("sample.csv", csv)},
        data={"target": "churn", "goal": "Predict churn, metric = F1"},
    ).json()
    rid = created["run_id"]
    assert created["status"] == "waiting_approval"

    # Simulate server restart wiping in-memory RUNS; _get() must reload from DB cleanly
    main.RUNS.clear()
    reloaded = client.get(f"/api/runs/{rid}")
    assert reloaded.status_code == 200
    assert reloaded.json()["run_id"] == rid
    assert client.get(f"/api/runs/{rid}/eda").status_code == 200

    # History endpoint returns persisted run
    history = client.get("/api/runs").json()
    assert any(r["run_id"] == rid for r in history)

    # One-click auto_train=True runs Phase 1B -> Phase 2 straight through in one LangGraph invoke
    trained = client.post(
        f"/api/runs/{rid}/approve",
        json={"apply_transforms": True, "auto_train": True},
    ).json()
    assert trained["status"] == "waiting_deploy_approval"
    assert trained["post_validation"]["passed"] is True
    assert len(trained["leaderboard"]) >= 5
    assert trained["mlflow_run_id"]
