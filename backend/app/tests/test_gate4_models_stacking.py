import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import main
from app.agents import evaluation_agent, model_agent, tuning_agent
from app.pipeline import preprocessing
from sample_data import make_messy


def test_gate4_extended_classification_and_regression_models_with_oof_stacking():
    df = make_messy(120)
    plan = {"outliers": {"method": "iqr"}, "balancing": {"strategy": "class_weight"}}
    prep = preprocessing.run_preprocessing(
        df, target="churn", problem_type="classification",
        cleaning_plan=plan, canonical_lists={"city": ["delhi", "mumbai", "pune"]},
    )
    train_raw = prep["train_raw"]
    X_tr, y_tr = train_raw.drop(columns=["churn"]), train_raw["churn"]

    # Extended classification models (Linear + Probabilistic GaussianNB + Bagging + Boosting)
    board, _ = model_agent.benchmark_models(
        X_tr, y_tr, "classification", "f1", balance_strategy="class_weight",
        cleaning_plan=plan, include_extended=True,
    )
    names = {r["model_name"] for r in board}
    assert {"GaussianNB", "BaggingClassifier", "ExtraTreesClassifier", "GradientBoostingClassifier"}.issubset(names)

    res = tuning_agent.tune_and_select(
        X_tr, y_tr, "classification", "f1", board, balance_strategy="class_weight",
        n_trials=4, top_k=2, cleaning_plan=plan, search_mode="wide", enable_stacking=True,
    )
    assert any(r["model_name"] == "StackingEnsemble" and r["stage"] == "stacking_oof" for r in res["leaderboard"])

    # Extended regression models + OOF stacking regressor
    reg_prep = preprocessing.run_preprocessing(
        df, target="income", problem_type="regression",
        cleaning_plan={"outliers": {"method": "iqr"}, "balancing": {"strategy": "none"}},
        canonical_lists={"city": ["delhi", "mumbai", "pune"]},
    )
    r_raw = reg_prep["train_raw"]
    Xr, yr = r_raw.drop(columns=["income"]), r_raw["income"]
    r_board, _ = model_agent.benchmark_models(
        Xr, yr, "regression", "rmse", cleaning_plan={"outliers": {"method": "iqr"}, "balancing": {"strategy": "none"}},
        include_extended=True,
    )
    assert {"BaggingRegressor", "ExtraTreesRegressor", "GradientBoostingRegressor"}.issubset({r["model_name"] for r in r_board})


def test_gate4_select_and_package_oof_stacking_ensemble_e2e_and_adaptive_no_smote_lock():
    cfg_retry = evaluation_agent.next_retry_config(1, "classification", "none", 12, locked_no_smote=True)
    assert cfg_retry["balance_strategy"] == "class_weight"  # never switches to smote when locked!
    assert cfg_retry["search_mode"] == "wide"
    assert cfg_retry["include_extended"] is True
    assert cfg_retry["enable_stacking"] is True

    client = TestClient(main.app)
    csv = make_messy(120).to_csv(index=False)
    rid = client.post(
        "/api/runs",
        files={"file": ("stack.csv", csv)},
        data={"target": "churn", "goal": "Predict churn, metric = F1"},
    ).json()["run_id"]
    client.post(f"/api/runs/{rid}/approve", json={"apply_transforms": True})

    trained = client.post(
        f"/api/runs/{rid}/train",
        json={"n_trials": 4, "target_threshold": 0.0, "selected_models": ["LogisticRegression", "GaussianNB", "ExtraTreesClassifier", "StackingEnsemble"]},
    ).json()
    stack_rows = [r for r in trained["leaderboard"] if r["model_name"] == "StackingEnsemble"]
    assert stack_rows, "StackingEnsemble should appear on leaderboard"

    # Manually choose StackingEnsemble, package it, and predict a row with null numeric field
    sel = client.post(
        f"/api/runs/{rid}/select-model",
        json={"entry_id": stack_rows[0]["entry_id"]},
    ).json()
    assert sel["best_model_name"] == "StackingEnsemble"

    packaged = client.post(f"/api/runs/{rid}/deploy-approve").json()
    assert packaged["status"] == "packaged"
    pred = client.post(f"/api/runs/{rid}/predict", json={"record": {"age": 40, "income": None, "city": "Dehli"}})
    assert pred.status_code == 200
    assert pred.json()["prediction"] in {0, 1}
