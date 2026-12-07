import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import orchestrator
from app.state import RunState
from sample_data import make_messy


def test_orchestrator_split_train_approve_and_predict(tmp_path):
    df = make_messy(120)
    raw_copy = df.copy()
    out_dir = tmp_path / "runs" / "r1"
    state = RunState(run_id="r1", target="churn", goal="Predict churn, metric = F1", df=df)

    orchestrator.create_and_split(state, out_dir)
    assert state.status == "ready"
    assert state.problem_type == "classification"
    assert state.split_info["train_rows"] + state.split_info["test_rows"] == len(df)
    assert state.df.equals(raw_copy)

    orchestrator.start_training(state, out_dir, target_metric="f1", n_trials=4)
    assert state.status == "waiting_deploy_approval"
    assert state.test_metrics == {}
    assert "f1" in state.val_metrics

    orchestrator.approve_deploy(state, out_dir)
    assert state.status == "packaged"
    assert state.holdout_evaluated is True
    assert "f1" in state.test_metrics


def test_orchestrator_rejects_bad_target_immediately(tmp_path):
    state = RunState(run_id="r3", target="nope", df=make_messy(120))
    orchestrator.create_and_split(state, tmp_path / "runs" / "r3")

    assert state.status == "rejected"
    assert "not found" in (state.error or "")
