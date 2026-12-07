"""Train/test splitter and minimal fold-local sklearn preprocessor (numeric impute+scale, categorical impute+OHE)."""
from typing import Any, Optional
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def split_data(
    df: pd.DataFrame,
    target: Optional[str],
    problem_type: Optional[str],
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, Optional[pd.Series], Optional[pd.Series], bool]:
    """Split raw DataFrame before any fitting. Returns X_train, X_test, y_train, y_test, stratified."""
    if not target or problem_type == "clustering":
        X_train, X_test = train_test_split(df, test_size=test_size, random_state=seed)
        return X_train, X_test, None, None, False

    X, y = df.drop(columns=[target]), df[target]
    min_count = int(y.value_counts().min()) if not y.empty else 0
    if problem_type == "classification" and min_count < 2:
        raise ValueError(
            f"Smallest class in target '{target}' has only {min_count} row(s); at least 2 rows per class are required to split."
        )
    can_stratify = bool(problem_type == "classification" and min_count >= 2)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=(y if can_stratify else None), random_state=seed
    )
    return X_train, X_test, y_train, y_test, can_stratify


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """Create a fold-safe pandas-output ColumnTransformer with zero domain-specific assumptions."""
    num_cols = X_train.select_dtypes("number").columns.tolist()
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    transformers = []
    if num_cols:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", num_pipe, num_cols))

    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(transformers, verbose_feature_names_out=False).set_output(transform="pandas")


class TabularPreprocessor(BaseEstimator, TransformerMixin):
    """Fold-safe wrapper that builds and fits ColumnTransformer strictly inside each CV fold."""

    def fit(self, X: pd.DataFrame, y: Any = None):
        self.ct_ = build_preprocessor(X)
        self.ct_.fit(X, y)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.ct_.transform(X)
