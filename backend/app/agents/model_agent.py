"""Model Benchmark Agent: runs a fast baseline, then compares candidate families via CV on train only."""
from typing import Any, Optional
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor


def choose_target_metric(problem_type: str, goal: str = "", override: Optional[str] = None) -> tuple[str, bool]:
    """Select (metric_name, higher_is_better) from override, goal text, or problem_type."""
    text = (override or goal or "").lower()
    if problem_type == "clustering":
        return "silhouette", True
    if problem_type == "regression":
        if "r2" in text:
            return "r2", True
        if "mae" in text:
            return "mae", False
        return "rmse", False
    # classification
    if "roc" in text or "auc" in text:
        return "roc_auc", True
    if "accuracy" in text or "acc" in text:
        return "accuracy", True
    return "f1", True


def _sklearn_scorer(metric: str, n_classes: int) -> tuple[str, bool]:
    """Map user-facing metric name to (sklearn_scoring_string, negate_score)."""
    if metric == "rmse":
        return "neg_root_mean_squared_error", True
    if metric == "mae":
        return "neg_mean_absolute_error", True
    if metric == "r2":
        return "r2", False
    if metric == "roc_auc":
        return ("roc_auc" if n_classes == 2 else "roc_auc_ovr_weighted"), False
    if metric == "accuracy":
        return "accuracy", False
    return ("f1" if n_classes == 2 else "f1_weighted"), False


def candidate_names(problem_type: str) -> list[str]:
    if problem_type == "classification":
        return ["LogisticRegression", "RandomForestClassifier", "HistGradientBoostingClassifier", "XGBClassifier"]
    if problem_type == "regression":
        return ["Ridge", "RandomForestRegressor", "HistGradientBoostingRegressor", "XGBRegressor"]
    return ["KMeans_k3", "KMeans_k2", "KMeans_k4", "KMeans_k5", "Agglomerative_k3"]


def make_estimator(
    model_name: str,
    problem_type: str,
    balance_strategy: str = "none",
    params: Optional[dict[str, Any]] = None,
    seed: int = 42,
):
    """Instantiate an sklearn / XGBoost estimator by name with optional hyperparameter overrides."""
    p = dict(params or {})
    cw = "balanced" if balance_strategy == "class_weight" else None

    if problem_type == "classification":
        if model_name == "LogisticRegression":
            return LogisticRegression(class_weight=cw, max_iter=1000, random_state=seed, **p)
        if model_name == "RandomForestClassifier":
            return RandomForestClassifier(n_estimators=p.pop("n_estimators", 150), class_weight=cw, random_state=seed, **p)
        if model_name == "HistGradientBoostingClassifier":
            return HistGradientBoostingClassifier(random_state=seed, **p)
        if model_name == "XGBClassifier":
            return XGBClassifier(
                n_estimators=p.pop("n_estimators", 150),
                max_depth=p.pop("max_depth", 4),
                learning_rate=p.pop("learning_rate", 0.1),
                eval_metric="logloss",
                random_state=seed,
                **p,
            )

    if problem_type == "regression":
        if model_name == "Ridge":
            return Ridge(random_state=seed, **p)
        if model_name == "RandomForestRegressor":
            return RandomForestRegressor(n_estimators=p.pop("n_estimators", 150), random_state=seed, **p)
        if model_name == "HistGradientBoostingRegressor":
            return HistGradientBoostingRegressor(random_state=seed, **p)
        if model_name == "XGBRegressor":
            return XGBRegressor(
                n_estimators=p.pop("n_estimators", 150),
                max_depth=p.pop("max_depth", 4),
                learning_rate=p.pop("learning_rate", 0.1),
                random_state=seed,
                **p,
            )

    if model_name.startswith("KMeans_k"):
        k = int(p.pop("n_clusters", model_name.split("_k")[1]))
        return KMeans(n_clusters=k, n_init="auto", random_state=seed, **p)
    if model_name == "Agglomerative_k3":
        k = int(p.pop("n_clusters", 3))
        return AgglomerativeClustering(n_clusters=k, **p)
    raise ValueError(f"unknown model '{model_name}' for problem_type '{problem_type}'")


def encode_target_if_needed(y: Optional[pd.Series]) -> tuple[Optional[np.ndarray], Optional[LabelEncoder]]:
    """Ensure classification labels are contiguous 0..K-1 integers (required by XGBoost)."""
    if y is None:
        return None, None
    le = LabelEncoder()
    return le.fit_transform(y), le


def benchmark_models(
    X_train: pd.DataFrame,
    y_train: Optional[pd.Series],
    problem_type: str,
    target_metric: str,
    balance_strategy: str = "none",
    cv_folds: int = 5,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], bool]:
    """Run baseline + candidate models strictly on X_train. Returns (sorted_leaderboard, higher_is_better)."""
    _, higher_is_better = choose_target_metric(problem_type, override=target_metric)
    entries: list[dict[str, Any]] = []

    if problem_type == "clustering":
        for idx, name in enumerate(candidate_names("clustering")):
            est = make_estimator(name, "clustering", seed=seed)
            n_clusters = getattr(est, "n_clusters", 2)
            if n_clusters >= len(X_train):
                continue
            labels = est.fit_predict(X_train)
            if len(set(labels)) < 2:
                continue
            score = float(silhouette_score(X_train, labels))
            entries.append({
                "model_name": name,
                "stage": "baseline" if idx == 0 else "benchmark",
                "cv_score": round(score, 4),
                "metric": "silhouette",
                "higher_is_better": True,
                "params": {"n_clusters": n_clusters},
            })
        entries.sort(key=lambda r: r["cv_score"], reverse=True)
        return entries, True

    if y_train is None:
        raise ValueError("y_train is required for supervised benchmarking")

    if problem_type == "classification":
        y_arr, _ = encode_target_if_needed(y_train)
        n_classes = int(pd.Series(y_arr).nunique())
        n_splits = min(cv_folds, max(2, int(pd.Series(y_arr).value_counts().min())))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    else:
        y_arr = y_train.to_numpy()
        n_classes = 0
        n_splits = min(cv_folds, max(2, len(X_train) // 5))
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    scorer, negate = _sklearn_scorer(target_metric, n_classes)
    for idx, name in enumerate(candidate_names(problem_type)):
        est = make_estimator(name, problem_type, balance_strategy=balance_strategy, seed=seed)
        scores = cross_val_score(est, X_train, y_arr, cv=cv, scoring=scorer)
        mean_score = float(scores.mean())
        if negate:
            mean_score = -mean_score
        entries.append({
            "model_name": name,
            "stage": "baseline" if idx == 0 else "benchmark",
            "cv_score": round(mean_score, 4),
            "metric": target_metric,
            "higher_is_better": higher_is_better,
            "params": {},
        })

    entries.sort(key=lambda r: r["cv_score"], reverse=higher_is_better)
    return entries, higher_is_better
