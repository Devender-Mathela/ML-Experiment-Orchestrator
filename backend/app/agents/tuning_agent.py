"""Optuna Tuning & Leaderboard Agent: tunes top CV candidates strictly on train and ranks all models."""
from typing import Any, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, silhouette_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score
from app.agents import model_agent


def _suggest_params(trial: Any, model_name: str) -> dict[str, Any]:
    if model_name == "LogisticRegression":
        return {"C": trial.suggest_float("C", 0.05, 10.0, log=True)}
    if model_name == "Ridge":
        return {"alpha": trial.suggest_float("alpha", 0.05, 20.0, log=True)}
    if model_name in {"RandomForestClassifier", "RandomForestRegressor"}:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 220, step=20),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 3),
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


def _pick_binary_threshold(est_pipe, X_train: pd.DataFrame, y_arr: np.ndarray, cv, metric: str) -> float:
    """Tune binary cutoff strictly on OOF CV train probabilities (0.5 default for ROC-AUC)."""
    if metric == "roc_auc":
        return 0.5
    inner_model = est_pipe.named_steps["model"] if hasattr(est_pipe, "named_steps") and "model" in est_pipe.named_steps else est_pipe
    if not hasattr(inner_model, "predict_proba"):
        return 0.5
    proba = cross_val_predict(est_pipe, X_train, y_arr, cv=cv, method="predict_proba")[:, 1]
    scorer = accuracy_score if metric == "accuracy" else f1_score
    grid = np.arange(0.15, 0.86, 0.05)
    return round(float(max(grid, key=lambda t: scorer(y_arr, proba >= t))), 2)


def _extract_fitted_model(pipe):
    return pipe.named_steps["model"] if hasattr(pipe, "named_steps") and "model" in pipe.named_steps else pipe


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
    cleaning_plan: Optional[dict[str, Any]] = None,
    cv_seed: int = 42,
) -> dict[str, Any]:
    """Tune top CV models with Optuna on X_train only (fold-local prep) and fit winner."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    _, higher_is_better = model_agent.choose_target_metric(problem_type, override=target_metric)
    direction = "maximize" if higher_is_better else "minimize"
    tuned_entries: list[dict[str, Any]] = []

    if problem_type == "clustering":
        max_k = min(8, max(2, len(X_train) // 3))
        n_splits = min(cv_folds, max(2, len(X_train) // 10))
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))

        def obj_cluster(trial) -> float:
            k = trial.suggest_int("n_clusters", 2, max_k)
            fold_scores: list[float] = []
            for tr_idx, va_idx in kf.split(X_train):
                X_tr_f, X_va_f = X_train.iloc[tr_idx], X_train.iloc[va_idx]
                pipe = model_agent.build_fold_pipeline(
                    "KMeans_k3", "clustering", params={"n_clusters": k}, seed=seed, cleaning_plan=cleaning_plan
                )
                pipe.fit(X_tr_f)
                X_va_t = pipe.named_steps["prep"].transform(X_va_f) if hasattr(pipe, "named_steps") else X_va_f
                labels = pipe.predict(X_va_f)
                if len(set(labels)) >= 2 and len(X_va_t) > len(set(labels)):
                    fold_scores.append(float(silhouette_score(X_va_t, labels)))
            return float(np.mean(fold_scores)) if fold_scores else -1.0

        study.optimize(obj_cluster, n_trials=min(n_trials, max(2, max_k - 1)))
        best_k = int(study.best_params["n_clusters"])
        tuned_name = f"KMeans_k{best_k}"
        tuned_entries.append({
            "entry_id": f"{tuned_name}::optuna_tuned::0",
            "model_name": tuned_name,
            "stage": "optuna_tuned",
            "cv_score": round(float(study.best_value), 4),
            "metric": "silhouette",
            "higher_is_better": True,
            "benchmark_only": False,
            "params": {"n_clusters": best_k},
        })
        leaderboard = sorted(benchmark_board + tuned_entries, key=lambda r: r["cv_score"], reverse=True)
        predictable = [r for r in leaderboard if not r.get("benchmark_only") and r["model_name"].startswith("KMeans")]
        winner = predictable[0] if predictable else leaderboard[0]
        best_pipe = model_agent.build_fold_pipeline(
            winner["model_name"], "clustering", params=winner["params"], seed=seed, cleaning_plan=cleaning_plan
        )
        best_pipe.fit(X_train)
        return {
            "leaderboard": leaderboard,
            "best_model_name": winner["model_name"],
            "best_params": winner["params"],
            "best_pipeline": best_pipe,
            "best_model": _extract_fitted_model(best_pipe),
            "label_encoder": None,
            "threshold": None,
            "higher_is_better": True,
        }

    if y_train is None:
        raise ValueError("y_train is required for supervised tuning")

    if problem_type == "classification":
        y_arr, le = model_agent.encode_target_if_needed(y_train)
        n_classes = int(pd.Series(y_arr).nunique())
        min_class = int(pd.Series(y_arr).value_counts().min())
        if min_class < 2:
            raise ValueError(f"Smallest training class has only {min_class} sample(s); need >= 2 for StratifiedKFold CV.")
        n_splits = min(cv_folds, max(2, min_class))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
        spw = model_agent._xgb_scale_pos_weight(y_arr, balance_strategy)
    else:
        y_arr, le = y_train.to_numpy(), None
        n_classes = 0
        n_splits = min(cv_folds, max(2, len(X_train) // 5))
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
        spw = 1.0

    scorer, negate = model_agent._sklearn_scorer(target_metric, n_classes)
    to_tune: list[str] = []
    for row in benchmark_board:
        if not row.get("benchmark_only") and row["model_name"] not in to_tune:
            to_tune.append(row["model_name"])
        if len(to_tune) >= top_k:
            break

    smote_k = model_agent.fold_smote_k(y_arr, n_splits) if problem_type == "classification" else 5
    trials_each = max(2, min(16, n_trials // max(len(to_tune), 1)))
    for idx, name in enumerate(to_tune):
        study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=seed))

        def objective(trial, m_name: str = name) -> float:
            params = _suggest_params(trial, m_name)
            pipe = model_agent.build_fold_pipeline(
                m_name, problem_type, balance_strategy=balance_strategy, params=params,
                seed=seed, cleaning_plan=cleaning_plan, scale_pos_weight=spw, smote_k=smote_k,
            )
            score = float(cross_val_score(pipe, X_train, y_arr, cv=cv, scoring=scorer).mean())
            return -score if negate else score

        study.optimize(objective, n_trials=trials_each)
        tuned_entries.append({
            "entry_id": f"{name}::optuna_tuned::{idx}",
            "model_name": name,
            "stage": "optuna_tuned",
            "cv_score": round(float(study.best_value), 4),
            "metric": target_metric,
            "higher_is_better": higher_is_better,
            "benchmark_only": False,
            "params": dict(study.best_params),
        })

    leaderboard = sorted(benchmark_board + tuned_entries, key=lambda r: r["cv_score"], reverse=higher_is_better)
    selectable = [r for r in leaderboard if not r.get("benchmark_only")]
    winner = selectable[0] if selectable else leaderboard[0]
    best_pipe = model_agent.build_fold_pipeline(
        winner["model_name"], problem_type, balance_strategy=balance_strategy,
        params=winner["params"], seed=seed, cleaning_plan=cleaning_plan, scale_pos_weight=spw, smote_k=smote_k,
    )

    threshold = _pick_binary_threshold(best_pipe, X_train, y_arr, cv, target_metric) if (
        problem_type == "classification" and n_classes == 2
    ) else None

    best_pipe.fit(X_train, y_arr)
    return {
        "leaderboard": leaderboard,
        "best_model_name": winner["model_name"],
        "best_params": winner["params"],
        "best_pipeline": best_pipe,
        "best_model": _extract_fitted_model(best_pipe),
        "label_encoder": le,
        "threshold": threshold,
        "higher_is_better": higher_is_better,
    }
