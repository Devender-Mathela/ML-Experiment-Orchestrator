"""Model Benchmark & Feedback Agent: compares core models via CV on train only with fold-local preprocessing."""
import re
from typing import Any, Optional
import numpy as np
import pandas as pd
from langchain_core.tools import tool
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from app.agents import feature_agent, llm_tools

MODEL_CAPABILITIES: dict[str, dict[str, Any]] = {
    "LogisticRegression": {"family": "linear", "benchmark_only": False},
    "RandomForestClassifier": {"family": "bagging", "benchmark_only": False},
    "HistGradientBoostingClassifier": {"family": "boosting", "benchmark_only": False},
    "XGBClassifier": {"family": "boosting", "benchmark_only": False},
    "Ridge": {"family": "linear", "benchmark_only": False},
    "RandomForestRegressor": {"family": "bagging", "benchmark_only": False},
    "HistGradientBoostingRegressor": {"family": "boosting", "benchmark_only": False},
    "XGBRegressor": {"family": "boosting", "benchmark_only": False},
    "KMeans_k3": {"family": "clustering", "benchmark_only": False},
    "KMeans_k2": {"family": "clustering", "benchmark_only": False},
    "KMeans_k4": {"family": "clustering", "benchmark_only": False},
    "KMeans_k5": {"family": "clustering", "benchmark_only": False},
    "Agglomerative_k3": {"family": "clustering", "benchmark_only": True},
}


def metric_resolution_details(problem_type: str, goal: str = "", override: Optional[str] = None) -> dict[str, Any]:
    """Resolve (metric, higher_is_better, source) using word-boundary parsing."""
    ov = (override or "").strip().lower()
    g = (goal or "").strip().lower()
    source = "manual" if ov else "goal"
    text = ov or g

    if problem_type == "clustering":
        return {"metric": "silhouette", "higher_is_better": True, "source": "manual" if ov else "default"}

    if problem_type == "regression":
        explicit = re.search(r"(?:metric|optimize|use|target)\s*[:=]?\s*(r2|mae|rmse)\b", text)
        token = explicit.group(1) if explicit else None
        if token == "r2" or (not token and re.search(r"\br2\b|\br\^2\b", text)):
            return {"metric": "r2", "higher_is_better": True, "source": source if text else "default"}
        if token == "mae" or (not token and re.search(r"\bmae\b", text)):
            return {"metric": "mae", "higher_is_better": False, "source": source if text else "default"}
        if token == "rmse" or re.search(r"\brmse\b", text):
            return {"metric": "rmse", "higher_is_better": False, "source": source}
        return {"metric": "rmse", "higher_is_better": False, "source": "default"}

    explicit = re.search(r"(?:metric|optimize|use|target)\s*[:=]?\s*(f1|roc[-_ ]?auc|auc|accuracy|acc)\b", text)
    tok = explicit.group(1) if explicit else ""
    if tok.startswith("roc") or tok == "auc":
        return {"metric": "roc_auc", "higher_is_better": True, "source": source}
    if tok in {"accuracy", "acc"}:
        return {"metric": "accuracy", "higher_is_better": True, "source": source}
    if tok == "f1" or re.search(r"\bf1(?:[-_ ]?(?:score|weighted|macro))?\b", text):
        return {"metric": "f1", "higher_is_better": True, "source": source if ov or "f1" in text else "default"}
    if re.search(r"\broc[-_ ]?auc\b|\bauc\b|\broc\b", text):
        return {"metric": "roc_auc", "higher_is_better": True, "source": source}
    if re.search(r"\baccuracy\b|\bacc\b", text):
        return {"metric": "accuracy", "higher_is_better": True, "source": source}
    return {"metric": "f1", "higher_is_better": True, "source": "default"}


def choose_target_metric(problem_type: str, goal: str = "", override: Optional[str] = None) -> tuple[str, bool]:
    """Select (metric_name, higher_is_better) from override, goal text, or problem_type."""
    info = metric_resolution_details(problem_type, goal, override)
    return info["metric"], info["higher_is_better"]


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
    params: Optional[dict[str, Any]] = None,
    seed: int = 42,
):
    """Instantiate an sklearn or XGBoost estimator by name."""
    p = dict(params or {})

    if problem_type == "classification":
        if model_name == "LogisticRegression":
            return LogisticRegression(max_iter=1000, random_state=seed, **p)
        if model_name == "RandomForestClassifier":
            return RandomForestClassifier(n_estimators=p.pop("n_estimators", 150), random_state=seed, **p)
        if model_name == "HistGradientBoostingClassifier":
            return HistGradientBoostingClassifier(random_state=seed, **p)
        if model_name == "XGBClassifier":
            from xgboost import XGBClassifier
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
            from xgboost import XGBRegressor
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

    raise ValueError(f"Unsupported model '{model_name}' for problem_type '{problem_type}'")


def encode_target_if_needed(y: pd.Series) -> tuple[np.ndarray, Optional[LabelEncoder]]:
    """Encode non-numeric or non-zero-indexed classification targets to 0..K-1."""
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        le = LabelEncoder()
        return le.fit_transform(y.astype(str)), le
    vals = sorted(pd.Series(y).dropna().unique().tolist())
    if vals != list(range(len(vals))):
        le = LabelEncoder()
        return le.fit_transform(y), le
    return y.to_numpy(), None


def build_fold_pipeline(
    model_name: str,
    problem_type: str,
    params: Optional[dict[str, Any]] = None,
    seed: int = 42,
) -> Pipeline:
    """Wrap fold-local TabularPreprocessor and estimator inside one sklearn Pipeline."""
    est = make_estimator(model_name, problem_type, params=params, seed=seed)
    return Pipeline([("prep", feature_agent.TabularPreprocessor()), ("model", est)])


def _cv_clustering_silhouette(est_name: str, X_train: pd.DataFrame, cv_seed: int) -> tuple[float, bool]:
    """Compute out-of-sample CV silhouette for predictable clustering models; mark others benchmark-only."""
    est = make_estimator(est_name, "clustering", seed=cv_seed)
    n_clusters = getattr(est, "n_clusters", 2)
    if n_clusters >= max(2, len(X_train) // 2):
        return -1.0, True

    if not hasattr(est, "predict"):
        X_t = feature_agent.TabularPreprocessor().fit_transform(X_train)
        labels = est.fit_predict(X_t)
        return (float(silhouette_score(X_t, labels)) if len(set(labels)) >= 2 else -1.0), True

    n_splits = min(5, max(2, len(X_train) // 10))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
    scores: list[float] = []
    for tr_idx, va_idx in kf.split(X_train):
        X_tr_f, X_va_f = X_train.iloc[tr_idx], X_train.iloc[va_idx]
        pipe = build_fold_pipeline(est_name, "clustering", seed=cv_seed)
        pipe.fit(X_tr_f)
        X_va_t = pipe.named_steps["prep"].transform(X_va_f)
        labels = pipe.predict(X_va_f)
        if len(set(labels)) >= 2 and len(X_va_t) > len(set(labels)):
            scores.append(float(silhouette_score(X_va_t, labels)))
    if not scores:
        return -1.0, True
    return float(np.mean(scores)), False


def benchmark_models(
    X_train: pd.DataFrame,
    y_train: Optional[pd.Series],
    problem_type: str,
    target_metric: str,
    cv_folds: int = 5,
    seed: int = 42,
    selected_models: Optional[list[str]] = None,
    cv_seed: int = 42,
) -> tuple[list[dict[str, Any]], bool]:
    """Run baseline + candidate models strictly on X_train with fold-local preprocessing. Never touches X_test."""
    _, higher_is_better = choose_target_metric(problem_type, override=target_metric)
    entries: list[dict[str, Any]] = []
    full_pool = candidate_names(problem_type)
    allowed = [m for m in full_pool if m in selected_models] if selected_models else full_pool
    if not allowed:
        allowed = full_pool

    if problem_type == "clustering":
        for idx, name in enumerate(allowed):
            est = make_estimator(name, "clustering", seed=seed)
            n_clusters = getattr(est, "n_clusters", 2)
            score, bench_only = _cv_clustering_silhouette(name, X_train, cv_seed)
            if score < -0.99:
                continue
            entries.append({
                "entry_id": f"{name}::{'baseline' if idx == 0 else 'benchmark'}::{idx}",
                "model_name": name,
                "stage": "baseline" if idx == 0 else "benchmark",
                "cv_score": round(score, 4),
                "metric": "silhouette",
                "higher_is_better": True,
                "benchmark_only": bench_only,
                "params": {"n_clusters": n_clusters},
            })
        entries.sort(key=lambda r: r["cv_score"], reverse=True)
        return entries, True

    if y_train is None:
        raise ValueError("y_train is required for supervised benchmarking")

    if problem_type == "classification":
        y_arr, _ = encode_target_if_needed(y_train)
        n_classes = int(pd.Series(y_arr).nunique())
        min_class = int(pd.Series(y_arr).value_counts().min())
        if min_class < 2:
            raise ValueError(f"Smallest training class has only {min_class} sample(s); need >= 2 for StratifiedKFold CV.")
        n_splits = min(cv_folds, max(2, min_class))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
    else:
        y_arr = y_train.to_numpy()
        n_classes = 0
        n_splits = min(cv_folds, max(2, len(X_train) // 5))
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)

    scorer, negate = _sklearn_scorer(target_metric, n_classes)
    for idx, name in enumerate(allowed):
        pipe = build_fold_pipeline(name, problem_type, seed=seed)
        scores = cross_val_score(pipe, X_train, y_arr, cv=cv, scoring=scorer)
        mean_score = float(scores.mean())
        if negate:
            mean_score = -mean_score
        entries.append({
            "entry_id": f"{name}::{'baseline' if idx == 0 else 'benchmark'}::{idx}",
            "model_name": name,
            "stage": "baseline" if idx == 0 else "benchmark",
            "cv_score": round(mean_score, 4),
            "metric": target_metric,
            "higher_is_better": higher_is_better,
            "benchmark_only": False,
            "params": {},
        })

    entries.sort(key=lambda r: r["cv_score"], reverse=higher_is_better)
    return entries, higher_is_better


def _tavily_advisory(problem_type: str, feedback: str) -> dict[str, Any]:
    """Use Tavily web search as a read-only advisory fallback when feedback matches no orchestrator action."""
    candidates = ", ".join(candidate_names(problem_type))
    results = llm_tools.search_web_tavily(f"{problem_type} tabular ML {feedback[:140]}", max_results=2)
    if results:
        tips = "; ".join(f"{r['title']}: {r['content'][:160]}" for r in results)
        msg = (
            f"No direct orchestrator setting changed. Tavily guidance: {tips} "
            f"(Supported models: {candidates}. Specify a metric, trial count, or candidate name to retrain.)"
        )
    else:
        msg = (
            f"No actionable change detected from '{feedback}'. "
            f"Supported controls: target metric, trial count (e.g. '20 trials'), candidate models ({candidates}), or pick a leaderboard row."
        )
    return {"action": "advisory", "reasoning": msg, "web_research": results}


def _fallback_phase2_feedback(
    problem_type: str,
    feedback: str,
    leaderboard: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministic fallback parser when Gemini is offline or returns no tool calls."""
    t = feedback.lower()
    out: dict[str, Any] = {"action": "revise", "reasoning": ""}
    if not t.strip():
        return out

    mentioned_rows = [r for r in leaderboard if r.get("model_name", "").lower() in t]
    wants_pick = any(k in t for k in ("pick ", "select ", "choose ", "switch to ", "use leaderboard"))
    wants_retrain = any(k in t for k in ("retrain", "trial", "tune", "roc", "auc", "f1", "accuracy", "rmse", "mae", "r2"))
    if mentioned_rows and wants_pick and not wants_retrain:
        tuned = [r for r in mentioned_rows if r.get("stage") == "optuna_tuned"]
        chosen = (tuned or mentioned_rows)[0]
        return {"action": "select_model", "picked_entry_id": chosen.get("entry_id"), "reasoning": f"Selected {chosen.get('model_name')} from leaderboard."}

    matched = False
    if problem_type == "classification":
        if re.search(r"\broc[-_ ]?auc\b|\bauc\b", t):
            out["target_metric"] = "roc_auc"
            matched = True
        elif re.search(r"\baccuracy\b", t):
            out["target_metric"] = "accuracy"
            matched = True
        elif re.search(r"\bf1\b", t):
            out["target_metric"] = "f1"
            matched = True
    elif problem_type == "regression":
        if re.search(r"\br2\b", t):
            out["target_metric"] = "r2"
            matched = True
        elif re.search(r"\bmae\b", t):
            out["target_metric"] = "mae"
            matched = True
        elif re.search(r"\brmse\b", t):
            out["target_metric"] = "rmse"
            matched = True

    m_trials = re.search(r"\b(\d{1,3})\s*trials?\b", t)
    if m_trials:
        out["n_trials"] = max(2, min(100, int(m_trials.group(1))))
        matched = True

    cand = [m for m in candidate_names(problem_type) if m.lower() in t]
    if cand:
        out["selected_models"] = cand
        matched = True

    if matched or wants_retrain:
        changes = []
        if "target_metric" in out:
            changes.append(f"metric={out['target_metric']}")
        if "n_trials" in out:
            changes.append(f"trials={out['n_trials']}")
        if "selected_models" in out:
            changes.append(f"models={', '.join(out['selected_models'])}")
        out["reasoning"] = (
            f"Applied feedback ({', '.join(changes)})."
            if changes
            else "Retraining with current settings on CV validation folds."
        )
        return out
    return _tavily_advisory(problem_type, feedback)


def interpret_phase2_feedback(
    problem_type: str,
    feedback: str,
    current_metric: Optional[str],
    current_threshold: Optional[float],
    current_n_trials: int,
    leaderboard: list[dict[str, Any]],
    selected_models: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Route deploy-checkpoint human feedback via Gemini tools (with keyword fallback when offline)."""
    fb = (feedback or "").strip()
    if not fb:
        return {"action": "revise", "reasoning": ""}

    llm = llm_tools.get_llm()
    if llm is None or not hasattr(llm, "bind_tools"):
        return _fallback_phase2_feedback(problem_type, fb, leaderboard)

    candidates = candidate_names(problem_type)
    state_box: dict[str, Any] = {"action": None, "retrain_touched": False}
    reasons: list[str] = []

    @tool
    def set_target_metric(metric: str, target_threshold: Optional[float] = None, reason: str = "") -> str:
        """Update the target evaluation metric and optional retry threshold."""
        state_box["target_metric"] = metric.strip().lower()
        if target_threshold is not None:
            state_box["target_threshold"] = float(target_threshold)
        state_box["retrain_touched"] = True
        if reason:
            reasons.append(reason)
        return f"target_metric={state_box['target_metric']}"

    @tool
    def set_tuning_budget(n_trials: int, top_k: Optional[int] = None, reason: str = "") -> str:
        """Update Optuna trial budget and how many top candidate models to tune."""
        state_box["n_trials"] = max(2, min(100, int(n_trials)))
        if top_k is not None:
            state_box["top_k"] = max(1, min(6, int(top_k)))
        state_box["retrain_touched"] = True
        if reason:
            reasons.append(reason)
        return f"n_trials={state_box['n_trials']}"

    @tool
    def select_candidate_models(models: list[str], reason: str = "") -> str:
        """Restrict benchmarking and tuning to specific candidate model names."""
        valid = [m for m in models if m in candidates]
        if valid:
            state_box["selected_models"] = valid
            state_box["retrain_touched"] = True
        if reason:
            reasons.append(reason)
        return f"selected_models={valid}"

    @tool
    def pick_leaderboard_model(model_name: str, stage: Optional[str] = None, reason: str = "") -> str:
        """Switch the winning model directly to a model already on the leaderboard without full retraining."""
        matches = [r for r in leaderboard if r.get("model_name") == model_name and (not stage or r.get("stage") == stage)]
        if not matches:
            matches = [r for r in leaderboard if r.get("model_name") == model_name]
        if matches:
            tuned = [r for r in matches if r.get("stage") == "optuna_tuned"]
            state_box["picked_entry_id"] = (tuned or matches)[0].get("entry_id")
            state_box["action"] = "select_model"
        if reason:
            reasons.append(reason)
        return f"picked={model_name}"

    @tool
    def retrain_with_current_settings(reason: str = "") -> str:
        """Trigger retraining keeping current metric, models, and tuning settings."""
        state_box["retrain_touched"] = True
        if reason:
            reasons.append(reason)
        return "retrain"

    tools = [
        set_target_metric,
        set_tuning_budget,
        select_candidate_models,
        pick_leaderboard_model,
        retrain_with_current_settings,
    ]
    tool_map = {t.name: t for t in tools}
    board_summary = [
        {"model": r.get("model_name"), "stage": r.get("stage"), "cv_score": r.get("cv_score")}
        for r in leaderboard[:8]
    ]
    prompt = (
        "You are the ML Experiment Orchestrator reviewing human feedback at the model review checkpoint.\n"
        f"Problem type: {problem_type}\n"
        f"Current settings: target_metric={current_metric}, target_threshold={current_threshold}, "
        f"n_trials={current_n_trials}, selected_models={selected_models or candidates}\n"
        f"Available candidate models: {candidates}\n"
        f"Current leaderboard: {board_summary}\n"
        f"Human feedback: {fb!r}\n\n"
        "Call pick_leaderboard_model if the user only wants to select a model already on the leaderboard; "
        "otherwise call the retraining tools for whatever settings they asked to change."
    )
    try:
        msg = llm.bind_tools(tools).invoke(prompt)
        calls = getattr(msg, "tool_calls", None) or []
        for call in calls:
            fn = tool_map.get(call.get("name"))
            if fn is not None:
                fn.invoke(call.get("args") or {})
        if not calls:
            return _fallback_phase2_feedback(problem_type, fb, leaderboard)
        if not state_box.get("retrain_touched") and state_box.get("action") != "select_model":
            return _tavily_advisory(problem_type, fb)
        if state_box.get("retrain_touched") or state_box.get("action") != "select_model":
            state_box["action"] = "revise"
        raw_content = getattr(msg, "content", "")
        text_reason = (
            " ".join(b.get("text", "") for b in raw_content if isinstance(b, dict)).strip()
            if isinstance(raw_content, list)
            else str(raw_content or "").strip()
        )
        state_box["reasoning"] = " ".join(reasons).strip() or text_reason
        return state_box
    except Exception:
        return _fallback_phase2_feedback(problem_type, fb, leaderboard)
