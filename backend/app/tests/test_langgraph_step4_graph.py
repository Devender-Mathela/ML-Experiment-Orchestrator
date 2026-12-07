import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from app.agents.graph import build_orchestrator_graph
from sample_data import make_messy


def test_single_langgraph_runs_end_to_end_with_interrupts_and_retries(tmp_path):
    out_dir = tmp_path / "runs" / "g1"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = out_dir / "raw.csv"
    make_messy(120).to_csv(raw_csv, index=False)

    graph = build_orchestrator_graph(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "g1"}}

    # 1. Start graph -> validates & splits into train_raw/test_raw -> pauses at train_ready_gate
    s1 = graph.invoke(
        {
            "run_id": "g1",
            "out_dir": str(out_dir),
            "target": "churn",
            "goal": "Predict customer churn, metric = F1",
            "artifacts": {"raw_csv": str(raw_csv)},
        },
        config=cfg,
    )
    assert s1["status"] == "ready"
    assert "__interrupt__" in s1

    # 2. Resume -> runs CV benchmark + Optuna + retries on train_raw ONLY (never test_raw) -> deploy_checkpoint
    s2 = graph.invoke(Command(resume={"target_metric": "f1", "target_threshold": 0.999, "n_trials": 4}), config=cfg)
    assert s2["status"] == "waiting_deploy_approval"
    assert s2["retry_count"] == 3
    assert s2.get("test_metrics") == {}
    assert "f1" in s2.get("val_metrics", {})
    assert "shap_importance" in s2["eval_charts"]
    assert s2["mlflow_run_id"]

    # 3. Resume deploy approval -> evaluates untouched holdout test_raw ONCE, packages full_model.joblib, ends
    s3 = graph.invoke(Command(resume={"action": "approve"}), config=cfg)
    assert s3["status"] == "packaged"
    assert s3["packaged"] is True
    assert s3["holdout_evaluated"] is True
    assert "f1" in s3["test_metrics"]
    assert Path(s3["artifacts"]["full_model"]).exists()
