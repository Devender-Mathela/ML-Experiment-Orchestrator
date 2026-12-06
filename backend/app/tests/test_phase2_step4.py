import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import evaluation_agent
from app.pipeline import preprocessing
from sample_data import make_messy


def test_eval_loop_stops_at_max_3_retries_when_target_unreachable():
    df = make_messy(120)
    prep = preprocessing.run_preprocessing(
        df,
        target="churn",
        problem_type="classification",
        cleaning_plan={"outliers": {"method": "iqr"}, "balancing": {"strategy": "class_weight"}},
        canonical_lists={"city": ["delhi", "mumbai", "pune"]},
    )
    res = evaluation_agent.run_eval_and_retry_loop(
        prep["X_train_ready"],
        prep["X_test_ready"],
        prep["y_train_ready"],
        prep["y_test_ready"],
        problem_type="classification",
        target_metric="f1",
        target_threshold=0.999,  # unreachable so all 3 retries fire
        balance_strategy="class_weight",
        n_trials=4,
    )
    assert res["retry_count"] == 3
    assert res["target_met"] is False
    assert "confusion_matrix" in res["eval_charts"]
    assert "roc_curve" in res["eval_charts"]


def test_eval_passes_without_retry_when_threshold_met_and_supports_reg_cluster():
    df = make_messy(120)
    reg = preprocessing.run_preprocessing(
        df,
        target="income",
        problem_type="regression",
        cleaning_plan={"outliers": {"method": "iqr"}, "balancing": {"strategy": "none"}},
        canonical_lists={"city": ["delhi", "mumbai", "pune"]},
    )
    reg_res = evaluation_agent.run_eval_and_retry_loop(
        reg["X_train_ready"],
        reg["X_test_ready"],
        reg["y_train_ready"],
        reg["y_test_ready"],
        problem_type="regression",
        target_metric="rmse",
        target_threshold=None,
        n_trials=4,
    )
    assert reg_res["retry_count"] == 0
    assert "predicted_vs_actual" in reg_res["eval_charts"]
    assert "rmse" in reg_res["test_metrics"]

    clust = preprocessing.run_preprocessing(
        df.drop(columns=["churn"]),
        target=None,
        problem_type="clustering",
        cleaning_plan={"outliers": {"method": "iqr"}, "balancing": {"strategy": "none"}},
        canonical_lists={"city": ["delhi", "mumbai", "pune"]},
    )
    cl_res = evaluation_agent.run_eval_and_retry_loop(
        clust["X_train_ready"],
        clust["X_test_ready"],
        None,
        None,
        problem_type="clustering",
        target_metric="silhouette",
        target_threshold=0.1,
        n_trials=4,
    )
    assert cl_res["retry_count"] == 0
    assert "cluster_scatter" in cl_res["eval_charts"]
    assert "silhouette" in cl_res["test_metrics"]
