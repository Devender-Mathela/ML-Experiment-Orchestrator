import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import feature_agent, model_agent
from sample_data import make_messy


def test_model_benchmark_classification_and_string_targets():
    df = make_messy(120)
    df["churn"] = df["churn"].map({0: "no", 1: "yes"})
    X_train, _X_test, y_train, _y_test, _ = feature_agent.split_data(df, "churn", "classification")

    metric, hib = model_agent.choose_target_metric("classification", "Predict churn, metric = F1")
    assert (metric, hib) == ("f1", True)

    board, higher = model_agent.benchmark_models(X_train, y_train, "classification", metric)
    assert higher is True
    assert len(board) == 4
    assert any(r["stage"] == "baseline" and r["model_name"] == "LogisticRegression" for r in board)
    assert any(r["model_name"] == "XGBClassifier" for r in board)
    assert board[0]["cv_score"] >= board[-1]["cv_score"]


def test_model_benchmark_regression_and_clustering():
    df = make_messy(120)
    X_tr_r, _X_te_r, y_tr_r, _y_te_r, _ = feature_agent.split_data(df, "income", "regression")
    metric, hib = model_agent.choose_target_metric("regression", "Predict income, metric = RMSE")
    assert (metric, hib) == ("rmse", False)

    reg_board, higher = model_agent.benchmark_models(X_tr_r, y_tr_r, "regression", metric)
    assert higher is False
    assert len(reg_board) == 4
    assert reg_board[0]["cv_score"] <= reg_board[-1]["cv_score"]

    X_tr_c, _X_te_c, _, _, _ = feature_agent.split_data(df.drop(columns=["churn"]), None, "clustering")
    cl_board, cl_higher = model_agent.benchmark_models(X_tr_c, None, "clustering", "silhouette")
    assert cl_higher is True
    assert len(cl_board) >= 3
    assert cl_board[0]["cv_score"] >= cl_board[-1]["cv_score"]
