import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import evaluation_agent, feature_agent, insights_agent
from sample_data import make_messy


def test_shap_insights_and_mlflow_logging_for_classification(tmp_path):
    df = make_messy(120)
    X_train, X_test, y_train, y_test, _ = feature_agent.split_data(df, "churn", "classification")
    ev = evaluation_agent.run_eval_and_retry_loop(
        X_train,
        y_train,
        problem_type="classification",
        target_metric="f1",
        target_threshold=0.5,
        n_trials=4,
    )
    prep = ev["best_pipeline"].named_steps["prep"]
    X_tr_t = prep.transform(X_train)
    X_te_t = prep.transform(X_test)

    shap_summary, shap_chart = insights_agent.compute_shap_summary(
        ev["best_model"], X_tr_t, X_te_t, y_test, "classification"
    )
    assert len(shap_summary["top_drivers"]) == min(10, X_te_t.shape[1])
    assert "data" in shap_chart and "layout" in shap_chart

    report = insights_agent.generate_insights_report(
        "classification",
        "f1",
        ev["best_model_name"],
        ev["val_metrics"],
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
        val_metrics=ev["val_metrics"],
        leaderboard=ev["leaderboard"],
        shap_summary=shap_summary,
        insights_report=report,
        retry_count=ev["retry_count"],
        model_artifact_path=model_file,
    )
    assert isinstance(ml_id, str) and len(ml_id) > 8


def test_insights_supports_clustering_centroids():
    df = make_messy(100).drop(columns=["churn"])
    X_train, X_test, _, _, _ = feature_agent.split_data(df, None, "clustering")
    ev = evaluation_agent.run_eval_and_retry_loop(
        X_train, None,
        problem_type="clustering", target_metric="silhouette", target_threshold=0.1, n_trials=3,
    )
    prep = ev["best_pipeline"].named_steps["prep"]
    X_tr_t = prep.transform(X_train)
    X_te_t = prep.transform(X_test)
    shap_summary, _ = insights_agent.compute_shap_summary(
        ev["best_model"], X_tr_t, X_te_t, None, "clustering"
    )
    assert shap_summary["method"] == "cluster_centroid_spread"
    assert len(shap_summary["top_drivers"]) == min(10, X_te_t.shape[1])
