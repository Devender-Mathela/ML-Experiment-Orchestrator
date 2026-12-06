"""Evaluation & Retry Agent: scores best_model on X_test, builds eval charts, and manages max-3 retries."""
import json
from typing import Any, Optional
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
    silhouette_score,
)
from app.agents import model_agent, tuning_agent

MAX_RETRIES = 3


def default_threshold(problem_type: str, target_metric: str) -> Optional[float]:
    if problem_type == "clustering":
        return 0.35
    if problem_type == "classification":
        return 0.70
    if target_metric == "r2":
        return 0.60
    return None


def _fig_to_dict(fig: go.Figure) -> dict:
    fig.update_layout(template="plotly_white", margin=dict(l=40, r=20, t=50, b=40))
    return json.loads(fig.to_json())


def target_met(score: float, threshold: Optional[float], higher_is_better: bool) -> bool:
    if threshold is None:
        return True
    return score >= threshold if higher_is_better else score <= threshold


def should_retry(
    score: float,
    threshold: Optional[float],
    higher_is_better: bool,
    retry_count: int,
) -> bool:
    return (retry_count < MAX_RETRIES) and not target_met(score, threshold, higher_is_better)


def next_retry_config(
    retry_count: int,
    problem_type: str,
    balance_strategy: str,
    n_trials: int,
) -> dict[str, Any]:
    """Propose the next tuning/balancing adjustment for a retry round."""
    if retry_count == 0:
        return {"n_trials": max(n_trials + 8, 18), "top_k": 3, "balance_strategy": balance_strategy}
    if retry_count == 1 and problem_type == "classification":
        alt_balance = "smote" if balance_strategy != "smote" else "class_weight"
        return {"n_trials": max(n_trials + 8, 20), "top_k": 3, "balance_strategy": alt_balance}
    return {"n_trials": max(n_trials + 12, 24), "top_k": 4, "balance_strategy": balance_strategy}


def evaluate_on_test(
    best_model,
    X_test: pd.DataFrame,
    y_test: Optional[pd.Series],
    problem_type: str,
    label_encoder=None,
    threshold: Optional[float] = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Score the fitted winner once on X_test and build Plotly evaluation charts."""
    charts: dict[str, Any] = {}

    if problem_type == "clustering":
        labels = best_model.predict(X_test)
        uniq = set(labels)
        sil = float(silhouette_score(X_test, labels)) if len(uniq) >= 2 and len(X_test) > len(uniq) else 0.0
        sizes = {str(k): int(v) for k, v in pd.Series(labels).value_counts().items()}
        if X_test.shape[1] >= 2:
            coords = PCA(n_components=2, random_state=42).fit_transform(X_test)
            fig = px.scatter(x=coords[:, 0], y=coords[:, 1], color=pd.Series(labels).astype(str),
                             title="Test Clusters (PCA 2D)", labels={"x": "PC1", "y": "PC2", "color": "Cluster"})
            charts["cluster_scatter"] = _fig_to_dict(fig)
        return {"silhouette": round(sil, 4), "n_clusters": len(uniq), "cluster_sizes": sizes, "test_rows": len(X_test)}, charts

    if y_test is None:
        raise ValueError("y_test is required for supervised evaluation")

    if problem_type == "regression":
        y_true = y_test.to_numpy(dtype=float)
        pred = best_model.predict(X_test)
        metrics = {
            "rmse": round(float(root_mean_squared_error(y_true, pred)), 4),
            "mae": round(float(mean_absolute_error(y_true, pred)), 4),
            "r2": round(float(r2_score(y_true, pred)), 4),
            "test_rows": len(X_test),
        }
        fig = px.scatter(x=y_true, y=pred, title="Predicted vs Actual (Test)", labels={"x": "Actual", "y": "Predicted"})
        lo, hi = float(min(y_true.min(), pred.min())), float(max(y_true.max(), pred.max()))
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal", line=dict(dash="dash", color="gray")))
        charts["predicted_vs_actual"] = _fig_to_dict(fig)
        return metrics, charts

    # classification
    y_true = label_encoder.transform(y_test) if label_encoder is not None else y_test.to_numpy()
    n_classes = int(pd.Series(y_true).nunique())
    class_names = [str(c) for c in (label_encoder.classes_ if label_encoder is not None else sorted(pd.Series(y_true).unique()))]

    proba_all = best_model.predict_proba(X_test) if hasattr(best_model, "predict_proba") else None
    if n_classes == 2 and proba_all is not None:
        cutoff = threshold if threshold is not None else 0.5
        proba_pos = proba_all[:, 1]
        pred = (proba_pos >= cutoff).astype(int)
        auc = float(roc_auc_score(y_true, proba_pos))
        fpr, tpr, _ = roc_curve(y_true, proba_pos)
        roc_fig = px.area(x=fpr, y=tpr, title=f"ROC Curve (AUC = {auc:.3f})", labels={"x": "False Positive Rate", "y": "True Positive Rate"})
        roc_fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"))
        charts["roc_curve"] = _fig_to_dict(roc_fig)
    else:
        cutoff = None
        pred = best_model.predict(X_test)
        auc = float(roc_auc_score(y_true, proba_all, multi_class="ovr", average="weighted")) if proba_all is not None else None

    avg = "binary" if n_classes == 2 else "weighted"
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "f1": round(float(f1_score(y_true, pred, average=avg, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, pred, average=avg, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, average=avg, zero_division=0)), 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "threshold": cutoff,
        "test_rows": len(X_test),
    }

    cm = confusion_matrix(y_true, pred)
    cm_fig = px.imshow(cm, x=class_names, y=class_names, text_auto=True, title="Confusion Matrix (Test)",
                       labels={"x": "Predicted", "y": "Actual"}, color_continuous_scale="Blues")
    charts["confusion_matrix"] = _fig_to_dict(cm_fig)
    return metrics, charts


def run_eval_and_retry_loop(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: Optional[pd.Series],
    y_test: Optional[pd.Series],
    problem_type: str,
    target_metric: str,
    target_threshold: Optional[float],
    balance_strategy: str = "none",
    n_trials: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Run benchmark -> Optuna tune -> test eval, retrying up to MAX_RETRIES (3) when below target."""
    _, higher_is_better = model_agent.choose_target_metric(problem_type, override=target_metric)
    cur_balance, cur_trials, top_k = balance_strategy, n_trials, 2
    best_result: Optional[dict[str, Any]] = None

    for round_idx in range(MAX_RETRIES + 1):
        bench_board, _ = model_agent.benchmark_models(
            X_train, y_train, problem_type, target_metric, balance_strategy=cur_balance, seed=seed + round_idx
        )
        tuned = tuning_agent.tune_and_select(
            X_train, y_train, problem_type, target_metric, bench_board,
            balance_strategy=cur_balance, n_trials=cur_trials, top_k=top_k, seed=seed + round_idx
        )
        test_metrics, eval_charts = evaluate_on_test(
            tuned["best_model"], X_test, y_test, problem_type,
            label_encoder=tuned["label_encoder"], threshold=tuned["threshold"]
        )
        primary_score = float(test_metrics.get(target_metric) or 0.0)
        candidate = {
            **tuned,
            "test_metrics": test_metrics,
            "eval_charts": eval_charts,
            "primary_score": primary_score,
            "retry_count": round_idx,
            "target_met": target_met(primary_score, target_threshold, higher_is_better),
        }

        if best_result is None or (
            candidate["primary_score"] > best_result["primary_score"] if higher_is_better
            else candidate["primary_score"] < best_result["primary_score"]
        ):
            best_result = candidate

        if not should_retry(primary_score, target_threshold, higher_is_better, round_idx):
            best_result["retry_count"] = round_idx
            break

        cfg = next_retry_config(round_idx, problem_type, cur_balance, cur_trials)
        cur_balance, cur_trials, top_k = cfg["balance_strategy"], cfg["n_trials"], cfg["top_k"]

    return best_result
