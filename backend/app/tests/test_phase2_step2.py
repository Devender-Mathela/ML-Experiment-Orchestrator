import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import model_agent
from app.pipeline import preprocessing
from sample_data import make_messy


def test_model_benchmark_classification_and_string_targets():
    df = make_messy(120)
    df["churn"] = df["churn"].map({0: "no", 1: "yes"})
    res = preprocessing.run_preprocessing(
        df,
        target="churn",
        problem_type="classification",
        cleaning_plan={"outliers": {"method": "iqr"}, "balancing": {"strategy": "class_weight"}},
        canonical_lists={"city": ["delhi", "mumbai", "pune"]},
    )
    metric, hib = model_agent.choose_target_metric("classification", "Predict churn, metric = F1")
    assert (metric, hib) == ("f1", True)

    board, higher = model_agent.benchmark_models(
        res["X_train_ready"], res["y_train_ready"], "classification", metric, balance_strategy="class_weight"
    )
    assert higher is True
    assert len(board) == 4
    assert any(r["stage"] == "baseline" and r["model_name"] == "LogisticRegression" for r in board)
    assert any(r["model_name"] == "XGBClassifier" for r in board)
    assert board[0]["cv_score"] >= board[-1]["cv_score"]


def test_model_benchmark_regression_and_clustering():
    df = make_messy(120)
    reg = preprocessing.run_preprocessing(
        df,
        target="income",
        problem_type="regression",
        cleaning_plan={"outliers": {"method": "iqr"}, "balancing": {"strategy": "none"}},
        canonical_lists={"city": ["delhi", "mumbai", "pune"]},
    )
    metric, hib = model_agent.choose_target_metric("regression", "Predict income, metric = RMSE")
    assert (metric, hib) == ("rmse", False)

    reg_board, higher = model_agent.benchmark_models(reg["X_train_ready"], reg["y_train_ready"], "regression", metric)
    assert higher is False
    assert len(reg_board) == 4
    assert reg_board[0]["cv_score"] <= reg_board[-1]["cv_score"]  # lower RMSE is better

    clust = preprocessing.run_preprocessing(
        df.drop(columns=["churn"]),
        target=None,
        problem_type="clustering",
        cleaning_plan={"outliers": {"method": "iqr"}, "balancing": {"strategy": "none"}},
        canonical_lists={"city": ["delhi", "mumbai", "pune"]},
    )
    cl_board, cl_higher = model_agent.benchmark_models(clust["X_train_ready"], None, "clustering", "silhouette")
    assert cl_higher is True
    assert len(cl_board) >= 3
    assert cl_board[0]["cv_score"] >= cl_board[-1]["cv_score"]
