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

    # 1. Start graph -> pauses at pre_transform_checkpoint
    s1 = graph.invoke(
        {
            "run_id": "g1",
            "out_dir": str(out_dir),
            "target": "churn",
            "goal": "Predict customer churn, metric = F1",
            "run_profile": False,
            "artifacts": {"raw_csv": str(raw_csv)},
        },
        config=cfg,
    )
    assert s1["status"] == "waiting_approval"
    assert "__interrupt__" in s1

    # 2. Resume with revise -> loops back to cleaning_plan and pauses again
    s2 = graph.invoke(
        Command(resume={"action": "revise", "feedback": "Use MAD for outliers and SMOTE for balancing"}),
        config=cfg,
    )
    assert s2["status"] == "waiting_approval"
    assert s2["cleaning_plan"]["outliers"]["method"] == "mad"
    assert s2["cleaning_plan"]["balancing"]["strategy"] == "smote"

    # 3. Resume with approve -> runs Phase 1B preprocessing & pauses at training_handoff_gate
    s3 = graph.invoke(Command(resume={"action": "approve", "apply_transforms": True}), config=cfg)
    assert s3["status"] == "done"
    assert s3["post_validation"]["passed"] is True

    # 4. Resume handoff -> runs Phase 2A (validation OOF retry loop ONLY, never X_test) -> pauses at deploy_checkpoint
    s4 = graph.invoke(Command(resume={"target_metric": "f1", "target_threshold": 0.999, "n_trials": 4}), config=cfg)
    assert s4["status"] == "waiting_deploy_approval"
    assert s4["retry_count"] == 3
    assert s4.get("test_metrics") == {}
    assert "f1" in s4.get("val_metrics", {})
    assert "shap_importance" in s4["eval_charts"]
    assert s4["mlflow_run_id"]

    # 5. Resume deploy approval -> evaluates untouched holdout X_test ONCE, packages full_model.joblib, ends
    s5 = graph.invoke(Command(resume={"action": "approve"}), config=cfg)
    assert s5["status"] == "packaged"
    assert s5["packaged"] is True
    assert s5["holdout_evaluated"] is True
    assert "f1" in s5["test_metrics"]
    assert Path(s5["artifacts"]["full_model"]).exists()
