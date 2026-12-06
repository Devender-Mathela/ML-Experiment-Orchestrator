import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import evaluation_agent, insights_agent
from app.pipeline import preprocessing
from sample_data import make_messy


def test_shap_insights_and_mlflow_logging_for_classification(tmp_path):
    df = make_messy(120)
    prep = preprocessing.run_preprocessing(
        df,
        target="churn",
        problem_type="classification",
        cleaning_plan={"outliers": {"method": "iqr"}, "balancing": {"strategy": "class_weight"}},
        canonical_lists={"city": ["delhi", "mumbai", "pune"]},
    )
    ev = evaluation_agent.run_eval_and_retry_loop(
        prep["X_train_ready"],
        prep["X_test_ready"],
        prep["y_train_ready"],
        prep["y_test_ready"],
        problem_type="classification",
        target_metric="f1",
        target_threshold=0.5,
        balance_strategy="class_weight",
        n_trials=4,
    )

    shap_summary, shap_chart = insights_agent.compute_shap_summary(
        ev["best_model"], prep["X_train_ready"], prep["X_test_ready"], prep["y_test_ready"], "classification"
    )
    assert len(shap_summary["top_drivers"]) == prep["X_test_ready"].shape[1]
    assert "data" in shap_chart and "layout" in shap_chart

    report = insights_agent.generate_insights_report(
        "classification",
        "f1",
        ev["best_model_name"],
        ev["test_metrics"],
        ev["leaderboard"],
        shap_summary,
        goal="Predict churn",
        retry_count=ev["retry_count"],
    )
    assert ev["best_model_name"] in report
    assert "driver" in report.lower()
    assert shap_summary["top_drivers"][0]["feature"] in report

    model_file = tmp_path / "best_model.joblib"
    joblib.dump(ev["best_model"], model_file)
    ml_id = insights_agent.log_to_mlflow(
        run_id="t_step5",
        mlruns_dir=tmp_path / "mlruns",
        problem_type="classification",
        target_metric="f1",
        best_model_name=ev["best_model_name"],
        best_params=ev["best_params"],
        test_metrics=ev["test_metrics"],
        leaderboard=ev["leaderboard"],
        shap_summary=shap_summary,
        insights_report=report,
        retry_count=ev["retry_count"],
        model_artifact_path=model_file,
    )
    assert isinstance(ml_id, str) and len(ml_id) > 8


def test_insights_supports_clustering_centroids():
    df = make_messy(100).drop(columns=["churn"])
    prep = preprocessing.run_preprocessing(
        df,
        target=None,
        problem_type="clustering",
        cleaning_plan={"outliers": {"method": "iqr"}, "balancing": {"strategy": "none"}},
        canonical_lists={"city": ["delhi", "mumbai", "pune"]},
    )
    ev = evaluation_agent.run_eval_and_retry_loop(
        prep["X_train_ready"], prep["X_test_ready"], None, None,
        problem_type="clustering", target_metric="silhouette", target_threshold=0.1, n_trials=3,
    )
    shap_summary, _ = insights_agent.compute_shap_summary(
        ev["best_model"], prep["X_train_ready"], prep["X_test_ready"], None, "clustering"
    )
    assert shap_summary["method"] == "cluster_centroid_spread"
    assert len(shap_summary["top_drivers"]) == prep["X_test_ready"].shape[1]
