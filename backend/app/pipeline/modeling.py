"""Step 5-6: split, then ONE sklearn Pipeline that is fitted on the train part only."""
import numpy as np
import pandas as pd
from feature_engine.encoding import OneHotEncoder
from feature_engine.imputation import CategoricalImputer
from feature_engine.outliers import Winsorizer
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 (needed, sklearn marks it experimental)
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def split(df: pd.DataFrame, target: str, seed: int = 42):
    X, y = df.drop(columns=[target]), df[target]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]

    num_steps = Pipeline([
        ("winsorizer", Winsorizer(capping_method="iqr", tail="both", fold=1.5, missing_values="ignore")),
        ("imputer", IterativeImputer(random_state=0, max_iter=10)),
        ("scaler", StandardScaler()),   # keeps the logistic regression stable
    ])
    # feature-engine encoders fail on NaN, so fill missing first
    cat_steps = Pipeline([
        ("fill", CategoricalImputer(fill_value="missing")),
        ("onehot", OneHotEncoder(drop_last=False)),
    ])
    prep = ColumnTransformer(
        [("num", num_steps, num), ("cat", cat_steps, cat)],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    return Pipeline([
        ("prep", prep),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])


def pick_threshold(pipe: Pipeline, X_train, y_train) -> float:
    """Choose the probability cut-off with the best F1, using ONLY train data (cross-validated)."""
    proba = cross_val_predict(pipe, X_train, y_train, cv=5, method="predict_proba")[:, 1]
    grid = np.arange(0.1, 0.91, 0.05)
    return float(max(grid, key=lambda t: f1_score(y_train, proba >= t)))


def train_and_score(X_train, X_test, y_train, y_test) -> tuple[Pipeline, dict]:
    pipe = build_pipeline(X_train)
    threshold = pick_threshold(pipe, X_train, y_train)
    pipe.fit(X_train, y_train)                     # fitted on train only
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = proba >= threshold
    return pipe, {
        "threshold": round(threshold, 2),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "train_rows": len(X_train), "test_rows": len(X_test),
    }
