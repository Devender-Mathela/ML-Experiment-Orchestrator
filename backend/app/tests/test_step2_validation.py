import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest
from pandera.errors import SchemaError
from app.pipeline import validation


def _df(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "age": rng.normal(35, 8, n).round(),
        "income": rng.normal(50000, 10000, n),
        "city": rng.choice(["delhi", "mumbai"], n),
        "churn": rng.choice([0, 1], n),
    })


def test_validate_csv_bytes_rejects_bad_inputs():
    with pytest.raises(ValueError, match="empty"):
        validation.validate_csv_bytes(b"")
    with pytest.raises(ValueError, match="at least 2 columns"):
        validation.validate_csv_bytes(b"only_col\n1\n2\n")


def test_detect_problem_types():
    df = _df()
    assert validation.validate_before(df, "churn") == "classification"
    assert validation.validate_before(df, "income", goal="predict income") == "regression"
    assert validation.validate_before(df, None, goal="find customer groups") == "clustering"


def test_validate_before_rejects_missing_target_or_few_rows():
    with pytest.raises(ValueError, match="not found"):
        validation.validate_before(_df(), "missing_col")
    with pytest.raises(ValueError, match="50 rows"):
        validation.validate_before(_df(20), "churn")
    df_one = _df()
    df_one["churn"] = 1
    with pytest.raises(ValueError, match="distinct value"):
        validation.validate_before(df_one, "churn")
