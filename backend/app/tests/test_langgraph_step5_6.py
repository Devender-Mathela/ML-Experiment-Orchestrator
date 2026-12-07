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
    assert created["status"] == "ready"

    # Simulate server restart wiping in-memory RUNS; _get() must reload from DB cleanly
    main.RUNS.clear()
    reloaded = client.get(f"/api/runs/{rid}")
    assert reloaded.status_code == 200
    assert reloaded.json()["run_id"] == rid

    # History endpoint returns persisted run
    history = client.get("/api/runs").json()
    assert any(r["run_id"] == rid for r in history)

    # One-step upload + auto_train=True runs split -> train -> deploy_checkpoint straight through
    auto = client.post(
        "/api/runs",
        files={"file": ("auto.csv", csv)},
        data={"target": "churn", "goal": "Predict churn, metric = F1", "auto_train": "true", "n_trials": "4"},
    ).json()
    assert auto["status"] == "waiting_deploy_approval"
    assert len(auto["leaderboard"]) >= 5
    assert auto["mlflow_run_id"]
