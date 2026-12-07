import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import evaluation_agent, feature_agent
from sample_data import make_messy


def test_eval_loop_stops_at_max_3_retries_when_target_unreachable():
    df = make_messy(120)
    X_train, _X_test, y_train, _y_test, _ = feature_agent.split_data(df, "churn", "classification")
    res = evaluation_agent.run_eval_and_retry_loop(
        X_train,
        y_train,
        problem_type="classification",
        target_metric="f1",
        target_threshold=0.999,  # unreachable so all 3 retries fire
        n_trials=4,
    )
    assert res["retry_count"] == 3
    assert res["target_met"] is False
    assert "confusion_matrix" in res["eval_charts"]
    assert "roc_curve" in res["eval_charts"]


def test_eval_passes_without_retry_when_threshold_met_and_supports_reg_cluster():
    df = make_messy(120)
    X_tr_r, _X_te_r, y_tr_r, _y_te_r, _ = feature_agent.split_data(df, "income", "regression")
    reg_res = evaluation_agent.run_eval_and_retry_loop(
        X_tr_r,
        y_tr_r,
        problem_type="regression",
        target_metric="rmse",
        target_threshold=None,
        n_trials=4,
    )
    assert reg_res["retry_count"] == 0
    assert "predicted_vs_actual" in reg_res["eval_charts"]
    assert "rmse" in reg_res["val_metrics"]

    X_tr_c, _X_te_c, _, _, _ = feature_agent.split_data(df.drop(columns=["churn"]), None, "clustering")
    cl_res = evaluation_agent.run_eval_and_retry_loop(
        X_tr_c,
        None,
        problem_type="clustering",
        target_metric="silhouette",
        target_threshold=0.1,
        n_trials=4,
    )
    assert cl_res["retry_count"] == 0
    assert "cluster_scatter" in cl_res["eval_charts"]
    assert "silhouette" in cl_res["val_metrics"]
