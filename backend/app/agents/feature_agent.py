"""Feature & Prep Agent: builds the fit-on-train ColumnTransformer from the approved cleaning plan."""
from typing import Any
import pandas as pd
from feature_engine.encoding import OneHotEncoder, RareLabelEncoder
from feature_engine.imputation import CategoricalImputer
from feature_engine.outliers import Winsorizer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _winsorizable_columns(X_train: pd.DataFrame, num_cols: list[str], method: str) -> list[str]:
    """Select numeric columns with non-zero IQR or MAD so Winsorizer never fails on binary/low-variance columns."""
    cols: list[str] = []
    for col in num_cols:
        s = X_train[col].dropna()
        if s.empty:
            continue
        if method == "iqr" and (s.quantile(0.75) - s.quantile(0.25)) > 0:
            cols.append(col)
        elif method == "mad" and (s - s.median()).abs().median() > 0:
            cols.append(col)
    return cols


def build_preprocessor(X_train: pd.DataFrame, cleaning_plan: dict | None = None) -> ColumnTransformer:
    """Create a pandas-output ColumnTransformer using the approved outlier and encoding settings."""
    plan = cleaning_plan or {}
    outlier_method = plan.get("outliers", {}).get("method", "iqr")
    rare_label = bool(plan.get("feature_engineering", {}).get("rare_label_encoding", False))

    num_cols = X_train.select_dtypes("number").columns.tolist()
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    transformers = []
    if num_cols:
        num_steps = []
        if outlier_method in {"iqr", "mad"}:
            winsor_cols = _winsorizable_columns(X_train, num_cols, outlier_method)
            if winsor_cols:
                num_steps.append(
                    ("winsorizer", Winsorizer(capping_method=outlier_method, tail="both", fold="auto", missing_values="ignore", variables=winsor_cols))
                )
        num_steps.extend([
            ("imputer", IterativeImputer(random_state=0, max_iter=10)),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", Pipeline(num_steps), num_cols))

    if cat_cols:
        cat_steps = [("fill", CategoricalImputer(fill_value="missing"))]
        if rare_label:
            cat_steps.append(("rare", RareLabelEncoder(tol=0.05, n_categories=10, replace_with="rare")))
        cat_steps.append(("onehot", OneHotEncoder(drop_last=False)))
        transformers.append(("cat", Pipeline(cat_steps), cat_cols))

    return ColumnTransformer(transformers, verbose_feature_names_out=False).set_output(transform="pandas")


class PlanPreprocessor(BaseEstimator, TransformerMixin):
    """Fold-safe wrapper that builds and fits ColumnTransformer strictly inside each CV fold."""

    def __init__(self, cleaning_plan: dict[str, Any] | None = None):
        self.cleaning_plan = cleaning_plan

    def fit(self, X: pd.DataFrame, y: Any = None):
        self.ct_ = build_preprocessor(X, self.cleaning_plan)
        self.ct_.fit(X, y)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.ct_.transform(X)
