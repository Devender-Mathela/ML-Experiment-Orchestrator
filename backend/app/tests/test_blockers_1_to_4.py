import shutil
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config, db, main
from app.agents import evaluation_agent, feature_agent, model_agent
from app.pipeline import runner
from sample_data import make_messy


def test_blocker1_zero_test_leakage_and_once_only_holdout_with_exploratory_flag(monkeypatch):
    """Holdout X_test must never be evaluated during selection/retries/switching, and only once at lock."""
    holdout_calls = 0
    orig_eval_test = evaluation_agent.evaluate_on_test

    def spy_eval_test(*args, **kwargs):
        nonlocal holdout_calls
        holdout_calls += 1
        return orig_eval_test(*args, **kwargs)

    monkeypatch.setattr(evaluation_agent, "evaluate_on_test", spy_eval_test)
    client = TestClient(main.app)
    csv = make_messy(120).to_csv(index=False)

    rid = client.post(
        "/api/runs",
        files={"file": ("leak.csv", csv)},
        data={"target": "churn", "goal": "Predict churn, metric = F1"},
    ).json()["run_id"]

    # Retry loop + manual model switch must incur ZERO holdout test calls
    trained = client.post(f"/api/runs/{rid}/train", json={"n_trials": 4, "target_threshold": 0.999}).json()
    assert trained["status"] == "waiting_deploy_approval"
    assert trained["test_metrics"] == {}
    assert "f1" in trained["val_metrics"]
    assert holdout_calls == 0

    lr_row = next(r for r in trained["leaderboard"] if r["model_name"] == "LogisticRegression")
    switched = client.post(
        f"/api/runs/{rid}/select-model",
        json={"entry_id": lr_row["entry_id"]},
    ).json()
    assert switched["best_model_name"] == "LogisticRegression"
    assert switched["test_metrics"] == {}
    assert holdout_calls == 0

    # Human lock evaluates holdout ONCE
    packaged = client.post(f"/api/runs/{rid}/deploy-approve").json()
    assert packaged["status"] == "packaged"
    assert packaged["holdout_evaluated"] is True
    assert packaged["evaluation_mode"] == "standard"
    assert "f1" in packaged["test_metrics"]
    assert holdout_calls == 1

    # Post-holdout retrain must mark evaluation_mode='exploratory', clear stale test_metrics, and record reasoning
    rerun = client.post(
        f"/api/runs/{rid}/deploy-request-changes",
        json={"feedback": "Run 4 trials", "n_trials": 4},
    ).json()
    assert rerun["evaluation_mode"] == "exploratory"
    assert rerun["status"] == "waiting_deploy_approval"
    assert rerun["test_metrics"] == {}
    assert rerun["reasoning"]


def test_blocker2_fold_local_preprocessing_and_tiny_class_guard():
    df = make_messy(120)
    # 1. Tiny class (<2 rows) must fail cleanly instead of crashing cryptically inside StratifiedKFold
    tiny = df.copy()
    tiny.loc[tiny.index[-1], "churn"] = 99
    with pytest.raises(ValueError, match="at least 2"):
        feature_agent.split_data(tiny, target="churn", problem_type="classification")

    # 2. Fold-local pipeline must accept raw untransformed X_train with string city & NaNs
    X_train_raw, _X_test_raw, y_train_raw, _y_test_raw, _ = feature_agent.split_data(
        df, target="churn", problem_type="classification"
    )
    assert X_train_raw["city"].dtype == object

    board, _ = model_agent.benchmark_models(X_train_raw, y_train_raw, "classification", "f1")
    assert len(board) == 4


def test_blocker3_postgres_url_normalization_empty_disk_recovery_and_jobs(tmp_path, monkeypatch):
    assert config.sqlalchemy_database_url("postgres://u:p@h:5432/db") == "postgresql+psycopg://u:p@h:5432/db"
    monkeypatch.setenv("DATABASE_URL", "postgres://u:p@h:5432/db")
    assert config.database_url() == "postgresql://u:p@h:5432/db"

    db_uri = f"sqlite:///{(tmp_path / 'durable.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_uri)
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path / "runs")
    client = TestClient(main.app)

    csv = make_messy(120).to_csv(index=False)
    created = client.post(
        "/api/runs",
        files={"file": ("dur.csv", csv)},
        data={"target": "churn", "goal": "Predict churn, metric = F1"},
    ).json()
    rid = created["run_id"]
    assert created["status"] == "ready"

    def _wipe_memory_and_disk():
        main.RUNS.clear()
        run_folder = runner.RUNS_DIR / rid
        if run_folder.exists():
            shutil.rmtree(run_folder)
        assert not run_folder.exists()

    # Gate 1 recovery (ready) with empty memory & disk -> /train works!
    _wipe_memory_and_disk()
    trained = client.post(f"/api/runs/{rid}/train", json={"n_trials": 4, "target_threshold": 0.0}).json()
    assert trained["status"] == "waiting_deploy_approval"

    # Gate 2 recovery (waiting_deploy_approval) with empty memory & disk -> /insights & /deploy-approve work!
    _wipe_memory_and_disk()
    assert client.get(f"/api/runs/{rid}/insights").status_code == 200
    packaged = client.post(f"/api/runs/{rid}/deploy-approve").json()
    assert packaged["status"] == "packaged"

    # Final recovery with empty memory & disk -> download & predict work!
    _wipe_memory_and_disk()
    dl = client.get(f"/api/runs/{rid}/download/full_model")
    assert dl.status_code == 200 and len(dl.content) > 0
    pred = client.post(f"/api/runs/{rid}/predict", json={"record": {"age": 42, "income": None, "city": "Dehli"}})
    assert pred.status_code == 200

    # Background job persistence & replayable events check
    job = client.post(f"/api/runs/{rid}/deploy-request-changes?async_run=true", json={"feedback": "Run 4 trials"}).json()
    assert "job_id" in job and job["status"] == "running"
    for _ in range(120):
        j = client.get(f"/api/jobs/{job['job_id']}").json()
        if j["status"] != "running":
            break
        time.sleep(0.25)
    assert j["status"] == "succeeded"
    evs = client.get(f"/api/runs/{rid}/events?after_id=0").text
    assert "id:" in evs


def test_blocker4_readme_and_packaged_terminology(tmp_path, monkeypatch):
    # Cross-OS Windows backslash path must resolve cleanly to local filename under RUNS_DIR
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path / "runs")
    resolved = runner.resolve_artifact_path("c8c353bb", r"D:\AI Engineer\ML Experiment Orchestrator\backend\runs\c8c353bb\train_raw.csv")
    assert resolved == tmp_path / "runs" / "c8c353bb" / "train_raw.csv"

    readme = (Path(__file__).resolve().parents[3] / "README.md").read_text(encoding="utf-8")
    assert len(readme) > 500
    assert "Session pooler" in readme
    assert "packaged" in readme.lower()
    assert "The test set is scored once, after I approve the model." in readme
