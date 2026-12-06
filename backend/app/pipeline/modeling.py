"""Step 5-6: split, then ONE sklearn Pipeline that is fitted on train folds / train only."""
import numpy as np
import pandas as pd
from feature_engine.encoding import OneHotEncoder
from feature_engine.imputation import CategoricalImputer
from feature_engine.outliers import Winsorizer
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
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
        ("scaler", StandardScaler()),
    ])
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
    """Choose the probability cut-off with the best F1, using ONLY train CV predictions."""
    proba = cross_val_predict(pipe, X_train, y_train, cv=5, method="predict_proba")[:, 1]
    grid = np.arange(0.1, 0.91, 0.05)
    return float(max(grid, key=lambda t: f1_score(y_train, proba >= t)))


def train_and_score(X_train, _X_test_unused, y_train, _y_test_unused=None) -> tuple[Pipeline, dict]:
    """Score baseline strictly via OOF cross-validation on X_train (never touching X_test), then fit on train."""
    pipe = build_pipeline(X_train)
    n_splits = min(5, max(2, int(pd.Series(y_train).value_counts().min())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_proba = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    grid = np.arange(0.1, 0.91, 0.05)
    threshold = float(max(grid, key=lambda t: f1_score(y_train, oof_proba >= t)))
    oof_pred = oof_proba >= threshold
    pipe.fit(X_train, y_train)
    return pipe, {
        "evaluation_scope": "train_cv_oof",
        "threshold": round(threshold, 2),
        "roc_auc": round(float(roc_auc_score(y_train, oof_proba)), 4),
        "f1": round(float(f1_score(y_train, oof_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_train, oof_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_train, oof_pred, zero_division=0)), 4),
        "train_rows": len(X_train),
    }
