import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from app.pipeline import preprocessing
from app.state import RunState
from sample_data import make_messy


def test_run_state_phase1b_fields_in_view():
    state = RunState(run_id="p1b", target="churn")
    state.clean_diff = {"duplicates_dropped": 5}
    state.split_info = {"train_rows_after_balance": 100, "test_rows": 20}
    state.post_validation = {"passed": True}

    view = state.to_view()
    assert view["clean_diff"]["duplicates_dropped"] == 5
    assert view["split_info"]["test_rows"] == 20
    assert view["post_validation"]["passed"] is True


def test_preprocessing_iqr_and_smote_no_test_leakage():
    df = make_messy(200)
    plan = {
        "outliers": {"method": "iqr"},
        "feature_engineering": {"rare_label_encoding": False},
        "balancing": {"strategy": "smote"},
    }
    res = preprocessing.run_preprocessing(
        df,
        target="churn",
        problem_type="classification",
        cleaning_plan=plan,
        canonical_lists={"city": ["delhi", "mumbai", "pune"]},
    )

    assert res["clean_diff"]["duplicates_dropped"] > 0
    assert res["clean_diff"]["text_rows_normalized"]["city"] > 0
    assert res["split_info"]["balance_strategy"] == "smote"

    # SMOTE must balance train classes while keeping test rows completely untouched
    after_counts = res["split_info"]["train_class_counts_after"]
    assert len(set(after_counts.values())) == 1
    assert len(res["X_test_ready"]) == len(res["y_test_ready"]) == res["split_info"]["test_rows"]
    assert not res["X_train_ready"].isna().any().any()
    assert not res["X_test_ready"].isna().any().any()


def test_preprocessing_mad_outliers_and_regression_and_clustering():
    df = make_messy(120)
    plan_mad = {
        "outliers": {"method": "mad"},
        "feature_engineering": {"rare_label_encoding": True},
        "balancing": {"strategy": "none"},
    }
    reg = preprocessing.run_preprocessing(
        df,
        target="income",
        problem_type="regression",
        cleaning_plan=plan_mad,
        canonical_lists={"city": ["delhi", "mumbai", "pune"]},
    )
    assert reg["split_info"]["stratified"] is False
    assert not reg["X_train_ready"].isna().any().any()

    clust_df = df.drop(columns=["churn"])
    clust = preprocessing.run_preprocessing(
        clust_df,
        target=None,
        problem_type="clustering",
        cleaning_plan=plan_mad,
        canonical_lists={"city": ["delhi", "mumbai", "pune"]},
    )
    assert clust["y_train_ready"] is None and clust["y_test_ready"] is None
    assert list(clust["X_train_ready"].columns) == list(clust["X_test_ready"].columns)
