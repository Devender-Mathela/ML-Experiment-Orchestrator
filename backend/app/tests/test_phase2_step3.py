import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import model_agent, tuning_agent
from app.pipeline import preprocessing
from sample_data import make_messy


def test_optuna_tuning_builds_leaderboard_and_fits_classification_winner():
    df = make_messy(120)
    prep = preprocessing.run_preprocessing(
        df,
        target="churn",
        problem_type="classification",
        cleaning_plan={"outliers": {"method": "iqr"}, "balancing": {"strategy": "class_weight"}},
        canonical_lists={"city": ["delhi", "mumbai", "pune"]},
    )
    board, _ = model_agent.benchmark_models(
        prep["X_train_ready"], prep["y_train_ready"], "classification", "f1", balance_strategy="class_weight"
    )
    res = tuning_agent.tune_and_select(
        prep["X_train_ready"],
        prep["y_train_ready"],
        "classification",
        "f1",
        board,
        balance_strategy="class_weight",
        n_trials=6,
        top_k=2,
    )

    stages = {r["stage"] for r in res["leaderboard"]}
    assert "baseline" in stages
    assert "optuna_tuned" in stages
    assert res["best_model_name"] == res["leaderboard"][0]["model_name"]
    assert 0.15 <= res["threshold"] <= 0.85
    assert res["best_model"].predict(prep["X_test_ready"]).shape[0] == len(prep["X_test_ready"])


def test_optuna_tuning_regression_and_clustering():
    df = make_messy(120)
    reg = preprocessing.run_preprocessing(
        df,
        target="income",
        problem_type="regression",
        cleaning_plan={"outliers": {"method": "iqr"}, "balancing": {"strategy": "none"}},
        canonical_lists={"city": ["delhi", "mumbai", "pune"]},
    )
    r_board, _ = model_agent.benchmark_models(reg["X_train_ready"], reg["y_train_ready"], "regression", "rmse")
    r_res = tuning_agent.tune_and_select(
        reg["X_train_ready"], reg["y_train_ready"], "regression", "rmse", r_board, n_trials=4, top_k=2
    )
    assert r_res["threshold"] is None
    assert r_res["leaderboard"][0]["cv_score"] <= r_res["leaderboard"][-1]["cv_score"]

    clust = preprocessing.run_preprocessing(
        df.drop(columns=["churn"]),
        target=None,
        problem_type="clustering",
        cleaning_plan={"outliers": {"method": "iqr"}, "balancing": {"strategy": "none"}},
        canonical_lists={"city": ["delhi", "mumbai", "pune"]},
    )
    c_board, _ = model_agent.benchmark_models(clust["X_train_ready"], None, "clustering", "silhouette")
    c_res = tuning_agent.tune_and_select(
        clust["X_train_ready"], None, "clustering", "silhouette", c_board, n_trials=4
    )
    assert any(r["stage"] == "optuna_tuned" for r in c_res["leaderboard"])
    assert len(c_res["best_model"].predict(clust["X_test_ready"])) == len(clust["X_test_ready"])
