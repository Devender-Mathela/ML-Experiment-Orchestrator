"""Optuna Tuning & Leaderboard Agent: tunes top CV candidates strictly on train and ranks all models."""
from typing import Any, Optional
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, silhouette_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score
from app.agents import model_agent

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _suggest_params(trial: optuna.Trial, model_name: str) -> dict[str, Any]:
    if model_name == "LogisticRegression":
        return {"C": trial.suggest_float("C", 0.05, 10.0, log=True)}
    if model_name == "Ridge":
        return {"alpha": trial.suggest_float("alpha", 0.05, 20.0, log=True)}
    if model_name in {"RandomForestClassifier", "RandomForestRegressor"}:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 220, step=20),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
        }
    if model_name in {"HistGradientBoostingClassifier", "HistGradientBoostingRegressor"}:
        return {
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
        }
    if model_name in {"XGBClassifier", "XGBRegressor"}:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 220, step=20),
            "max_depth": trial.suggest_int("max_depth", 2, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
        }
    return {}


def _pick_binary_threshold(est, X_train: pd.DataFrame, y_arr: np.ndarray, cv, metric: str) -> float:
    """Tune binary cutoff strictly on CV train probabilities (0.5 default for ROC-AUC)."""
    if metric == "roc_auc" or not hasattr(est, "predict_proba"):
        return 0.5
    proba = cross_val_predict(est, X_train, y_arr, cv=cv, method="predict_proba")[:, 1]
    scorer = accuracy_score if metric == "accuracy" else f1_score
    grid = np.arange(0.15, 0.86, 0.05)
    return round(float(max(grid, key=lambda t: scorer(y_arr, proba >= t))), 2)


def tune_and_select(
    X_train: pd.DataFrame,
    y_train: Optional[pd.Series],
    problem_type: str,
    target_metric: str,
    benchmark_board: list[dict[str, Any]],
    balance_strategy: str = "none",
    n_trials: int = 12,
    top_k: int = 2,
    cv_folds: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Tune top CV models with Optuna on X_train only, merge into Leaderboard, and fit winner."""
    _, higher_is_better = model_agent.choose_target_metric(problem_type, override=target_metric)
    direction = "maximize" if higher_is_better else "minimize"
    tuned_entries: list[dict[str, Any]] = []

    if problem_type == "clustering":
        max_k = min(8, max(2, len(X_train) - 1))
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))

        def obj_cluster(trial: optuna.Trial) -> float:
            k = trial.suggest_int("n_clusters", 2, max_k)
            est = model_agent.make_estimator("KMeans_k3", "clustering", params={"n_clusters": k}, seed=seed)
            labels = est.fit_predict(X_train)
            if len(set(labels)) < 2:
                return -1.0
            return float(silhouette_score(X_train, labels))

        study.optimize(obj_cluster, n_trials=min(n_trials, max(2, max_k - 1)))
        best_k = int(study.best_params["n_clusters"])
        tuned_name = f"KMeans_k{best_k}"
        tuned_entries.append({
            "model_name": tuned_name,
            "stage": "optuna_tuned",
            "cv_score": round(float(study.best_value), 4),
            "metric": "silhouette",
            "higher_is_better": True,
            "params": {"n_clusters": best_k},
        })
        leaderboard = sorted(benchmark_board + tuned_entries, key=lambda r: r["cv_score"], reverse=True)
        predictable = [r for r in leaderboard if r["model_name"].startswith("KMeans")]
        winner = predictable[0] if predictable else leaderboard[0]
        best_est = model_agent.make_estimator(winner["model_name"], "clustering", params=winner["params"], seed=seed)
        best_est.fit(X_train)
        return {
            "leaderboard": leaderboard,
            "best_model_name": winner["model_name"],
            "best_params": winner["params"],
            "best_model": best_est,
            "label_encoder": None,
            "threshold": None,
            "higher_is_better": True,
        }

    if y_train is None:
        raise ValueError("y_train is required for supervised tuning")

    if problem_type == "classification":
        y_arr, le = model_agent.encode_target_if_needed(y_train)
        n_classes = int(pd.Series(y_arr).nunique())
        n_splits = min(cv_folds, max(2, int(pd.Series(y_arr).value_counts().min())))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    else:
        y_arr, le = y_train.to_numpy(), None
        n_classes = 0
        n_splits = min(cv_folds, max(2, len(X_train) // 5))
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    scorer, negate = model_agent._sklearn_scorer(target_metric, n_classes)
    # Deduplicate candidate names preserving best CV rank
    to_tune: list[str] = []
    for row in benchmark_board:
        if row["model_name"] not in to_tune:
            to_tune.append(row["model_name"])
        if len(to_tune) >= top_k:
            break

    trials_each = max(2, n_trials // max(len(to_tune), 1))
    for name in to_tune:
        study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=seed))

        def objective(trial: optuna.Trial, m_name: str = name) -> float:
            params = _suggest_params(trial, m_name)
            est = model_agent.make_estimator(m_name, problem_type, balance_strategy=balance_strategy, params=params, seed=seed)
            score = float(cross_val_score(est, X_train, y_arr, cv=cv, scoring=scorer).mean())
            return -score if negate else score

        study.optimize(objective, n_trials=trials_each)
        tuned_entries.append({
            "model_name": name,
            "stage": "optuna_tuned",
            "cv_score": round(float(study.best_value), 4),
            "metric": target_metric,
            "higher_is_better": higher_is_better,
            "params": dict(study.best_params),
        })

    leaderboard = sorted(benchmark_board + tuned_entries, key=lambda r: r["cv_score"], reverse=higher_is_better)
    winner = leaderboard[0]
    best_est = model_agent.make_estimator(
        winner["model_name"], problem_type, balance_strategy=balance_strategy, params=winner["params"], seed=seed
    )

    threshold = _pick_binary_threshold(best_est, X_train, y_arr, cv, target_metric) if (
        problem_type == "classification" and n_classes == 2
    ) else None

    best_est.fit(X_train, y_arr)
    return {
        "leaderboard": leaderboard,
        "best_model_name": winner["model_name"],
        "best_params": winner["params"],
        "best_model": best_est,
        "label_encoder": le,
        "threshold": threshold,
        "higher_is_better": higher_is_better,
    }
