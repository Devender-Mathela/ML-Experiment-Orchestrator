import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import feature_agent, model_agent, tuning_agent
from sample_data import make_messy


def test_optuna_tuning_builds_leaderboard_and_fits_classification_winner():
    df = make_messy(120)
    X_train, X_test, y_train, _y_test, _ = feature_agent.split_data(df, "churn", "classification")
    board, _ = model_agent.benchmark_models(X_train, y_train, "classification", "f1")
    res = tuning_agent.tune_and_select(X_train, y_train, "classification", "f1", board, n_trials=6, top_k=2)

    stages = {r["stage"] for r in res["leaderboard"]}
    assert "baseline" in stages
    assert "optuna_tuned" in stages
    assert res["best_model_name"] == res["leaderboard"][0]["model_name"]
    assert 0.15 <= res["threshold"] <= 0.85
    assert res["best_pipeline"].predict(X_test).shape[0] == len(X_test)


def test_optuna_tuning_regression_and_clustering():
    df = make_messy(120)
    X_tr_r, _X_te_r, y_tr_r, _y_te_r, _ = feature_agent.split_data(df, "income", "regression")
    r_board, _ = model_agent.benchmark_models(X_tr_r, y_tr_r, "regression", "rmse")
    r_res = tuning_agent.tune_and_select(X_tr_r, y_tr_r, "regression", "rmse", r_board, n_trials=4, top_k=2)
    assert r_res["threshold"] is None
    assert r_res["leaderboard"][0]["cv_score"] <= r_res["leaderboard"][-1]["cv_score"]

    X_tr_c, X_te_c, _, _, _ = feature_agent.split_data(df.drop(columns=["churn"]), None, "clustering")
    c_board, _ = model_agent.benchmark_models(X_tr_c, None, "clustering", "silhouette")
    c_res = tuning_agent.tune_and_select(X_tr_c, None, "clustering", "silhouette", c_board, n_trials=4)
    assert any(r["stage"] == "optuna_tuned" for r in c_res["leaderboard"])
    assert len(c_res["best_pipeline"].predict(X_te_c)) == len(X_te_c)
