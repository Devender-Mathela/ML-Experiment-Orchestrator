"""Evaluation & Retry Agent: OOF validation for selection/retries, and one-time holdout eval after human lock."""
import json
from typing import Any, Optional
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.base import clone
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
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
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
    locked_no_smote: bool = False,
) -> dict[str, Any]:
    """Bounded adaptive search adjustments driven strictly by validation performance and human locks."""
    bounded = lambda t: min(32, max(t, 12))
    if retry_count == 0:
        return {
            "n_trials": bounded(n_trials + 6),
            "top_k": 3,
            "balance_strategy": balance_strategy,
            "search_mode": "wide",
            "include_extended": True,
            "enable_stacking": True,
        }
    if retry_count == 1 and problem_type == "classification":
        if locked_no_smote:
            alt_balance = "class_weight" if balance_strategy == "none" else balance_strategy
        else:
            alt_balance = "smote" if balance_strategy != "smote" else "class_weight"
        return {
            "n_trials": bounded(n_trials + 8),
            "top_k": 3,
            "balance_strategy": alt_balance,
            "search_mode": "wide",
            "include_extended": True,
            "enable_stacking": True,
        }
    return {
        "n_trials": bounded(n_trials + 12),
        "top_k": 4,
        "balance_strategy": balance_strategy,
        "search_mode": "wide",
        "include_extended": True,
        "enable_stacking": True,
    }


def _score_predictions(
    problem_type: str,
    y_true: np.ndarray,
    pred: np.ndarray,
    proba_all: Optional[np.ndarray],
    class_names: list[str],
    cutoff: Optional[float],
    scope_label: str,
    row_count: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build metrics dict and Plotly evaluation figures from true vs predicted arrays."""
    charts: dict[str, Any] = {}
    if problem_type == "regression":
        metrics = {
            "evaluation_scope": scope_label,
            "rmse": round(float(root_mean_squared_error(y_true, pred)), 4),
            "mae": round(float(mean_absolute_error(y_true, pred)), 4),
            "r2": round(float(r2_score(y_true, pred)), 4),
            "eval_rows": int(row_count),
        }
        fig = px.scatter(x=y_true, y=pred, title=f"Predicted vs Actual ({scope_label})", labels={"x": "Actual", "y": "Predicted"})
        lo, hi = float(min(y_true.min(), pred.min())), float(max(y_true.max(), pred.max()))
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal", line=dict(dash="dash", color="gray")))
        charts["predicted_vs_actual"] = _fig_to_dict(fig)
        return metrics, charts

    n_classes = int(pd.Series(y_true).nunique())
    if n_classes == 2 and proba_all is not None:
        proba_pos = proba_all[:, 1]
        auc = float(roc_auc_score(y_true, proba_pos))
        fpr, tpr, _ = roc_curve(y_true, proba_pos)
        roc_fig = px.area(x=fpr, y=tpr, title=f"ROC Curve ({scope_label} · AUC = {auc:.3f})", labels={"x": "False Positive Rate", "y": "True Positive Rate"})
        roc_fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"))
        charts["roc_curve"] = _fig_to_dict(roc_fig)
    else:
        auc = float(roc_auc_score(y_true, proba_all, multi_class="ovr", average="weighted")) if proba_all is not None else None

    avg = "binary" if n_classes == 2 else "weighted"
    metrics = {
        "evaluation_scope": scope_label,
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "f1": round(float(f1_score(y_true, pred, average=avg, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, pred, average=avg, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, average=avg, zero_division=0)), 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "threshold": cutoff,
        "eval_rows": int(row_count),
    }
    cm = confusion_matrix(y_true, pred)
    cm_fig = px.imshow(cm, x=class_names, y=class_names, text_auto=True, title=f"Confusion Matrix ({scope_label})",
                       labels={"x": "Predicted", "y": "Actual"}, color_continuous_scale="Blues")
    charts["confusion_matrix"] = _fig_to_dict(cm_fig)
    return metrics, charts


def evaluate_oof_validation(
    best_pipe,
    X_train: pd.DataFrame,
    y_train: Optional[pd.Series],
    problem_type: str,
    label_encoder=None,
    threshold: Optional[float] = None,
    target_metric: Optional[str] = None,
    cv_folds: int = 5,
    cv_seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate strictly via OOF CV on X_train (never touching X_test), including train-vs-val gap."""
    charts: dict[str, Any] = {}
    if problem_type == "clustering":
        n_splits = min(cv_folds, max(2, len(X_train) // 10))
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
        val_feats: list[pd.DataFrame] = []
        val_labels: list[np.ndarray] = []
        fold_sils: list[float] = []
        for tr_idx, va_idx in kf.split(X_train):
            p = clone(best_pipe)
            X_tr_f, X_va_f = X_train.iloc[tr_idx], X_train.iloc[va_idx]
            p.fit(X_tr_f)
            X_va_t = p.named_steps["prep"].transform(X_va_f) if hasattr(p, "named_steps") and "prep" in p.named_steps else X_va_f
            lbls = p.predict(X_va_f)
            if len(set(lbls)) >= 2 and len(X_va_t) > len(set(lbls)):
                fold_sils.append(float(silhouette_score(X_va_t, lbls)))
            val_feats.append(pd.DataFrame(X_va_t))
            val_labels.append(lbls)
        sil = float(np.mean(fold_sils)) if fold_sils else 0.0
        all_t = pd.concat(val_feats, ignore_index=True)
        all_l = np.concatenate(val_labels)
        sizes = {str(k): int(v) for k, v in pd.Series(all_l).value_counts().items()}
        if all_t.shape[1] >= 2:
            coords = PCA(n_components=2, random_state=42).fit_transform(all_t)
            fig = px.scatter(x=coords[:, 0], y=coords[:, 1], color=pd.Series(all_l).astype(str),
                             title="Validation Clusters (OOF PCA 2D)", labels={"x": "PC1", "y": "PC2", "color": "Cluster"})
            charts["cluster_scatter"] = _fig_to_dict(fig)
        return {"evaluation_scope": "validation_oof", "silhouette": round(sil, 4), "n_clusters": len(sizes), "cluster_sizes": sizes, "eval_rows": len(X_train)}, charts

    if y_train is None:
        raise ValueError("y_train is required for supervised OOF validation")

    inner = best_pipe.named_steps["model"] if hasattr(best_pipe, "named_steps") and "model" in best_pipe.named_steps else best_pipe
    if problem_type == "regression":
        y_true = y_train.to_numpy(dtype=float)
        n_splits = min(cv_folds, max(2, len(X_train) // 5))
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
        oof_pred = cross_val_predict(clone(best_pipe), X_train, y_true, cv=cv)
        val_metrics, charts = _score_predictions(problem_type, y_true, oof_pred, None, [], None, "Validation OOF", len(X_train))
        train_pred = best_pipe.predict(X_train)
        metric_key = target_metric or "rmse"
        tr_score = (
            float(r2_score(y_true, train_pred)) if metric_key == "r2"
            else (float(mean_absolute_error(y_true, train_pred)) if metric_key == "mae" else float(root_mean_squared_error(y_true, train_pred)))
        )
        val_metrics["train_score"] = round(tr_score, 4)
        val_metrics["train_val_gap"] = round(tr_score - float(val_metrics.get(metric_key) or 0.0), 4)
        return val_metrics, charts

    # classification
    y_true = label_encoder.transform(y_train) if label_encoder is not None else y_train.to_numpy()
    n_classes = int(pd.Series(y_true).nunique())
    class_names = [str(c) for c in (label_encoder.classes_ if label_encoder is not None else sorted(pd.Series(y_true).unique()))]
    min_class = int(pd.Series(y_true).value_counts().min())
    n_splits = min(cv_folds, max(2, min_class))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)

    has_proba = hasattr(inner, "predict_proba")
    oof_proba = cross_val_predict(clone(best_pipe), X_train, y_true, cv=cv, method="predict_proba") if has_proba else None
    if n_classes == 2 and oof_proba is not None:
        cutoff = threshold if threshold is not None else 0.5
        oof_pred = (oof_proba[:, 1] >= cutoff).astype(int)
    else:
        cutoff = None
        oof_pred = cross_val_predict(clone(best_pipe), X_train, y_true, cv=cv)

    val_metrics, charts = _score_predictions(problem_type, y_true, oof_pred, oof_proba, class_names, cutoff, "Validation OOF", len(X_train))
    metric_key = target_metric or "f1"
    tr_proba = best_pipe.predict_proba(X_train) if has_proba else None
    if n_classes == 2 and tr_proba is not None:
        tr_pred = (tr_proba[:, 1] >= (cutoff if cutoff is not None else 0.5)).astype(int)
    else:
        tr_pred = best_pipe.predict(X_train)
    avg = "binary" if n_classes == 2 else "weighted"
    if metric_key == "roc_auc" and tr_proba is not None:
        tr_score = float(roc_auc_score(y_true, tr_proba[:, 1])) if n_classes == 2 else float(roc_auc_score(y_true, tr_proba, multi_class="ovr", average="weighted"))
    elif metric_key == "accuracy":
        tr_score = float(accuracy_score(y_true, tr_pred))
    else:
        tr_score = float(f1_score(y_true, tr_pred, average=avg, zero_division=0))
    val_metrics["train_score"] = round(tr_score, 4)
    val_metrics["train_val_gap"] = round(tr_score - float(val_metrics.get(metric_key) or 0.0), 4)
    return val_metrics, charts


def evaluate_on_test(
    best_model,
    X_test: pd.DataFrame,
    y_test: Optional[pd.Series],
    problem_type: str,
    label_encoder=None,
    threshold: Optional[float] = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Score the locked fitted pipeline/model ONCE on untouched holdout X_test and build holdout charts."""
    charts: dict[str, Any] = {}

    if problem_type == "clustering":
        labels = best_model.predict(X_test)
        X_t = best_model.named_steps["prep"].transform(X_test) if hasattr(best_model, "named_steps") and "prep" in best_model.named_steps else X_test
        uniq = set(labels)
        sil = float(silhouette_score(X_t, labels)) if len(uniq) >= 2 and len(X_t) > len(uniq) else 0.0
        sizes = {str(k): int(v) for k, v in pd.Series(labels).value_counts().items()}
        if X_t.shape[1] >= 2:
            coords = PCA(n_components=2, random_state=42).fit_transform(X_t)
            fig = px.scatter(x=coords[:, 0], y=coords[:, 1], color=pd.Series(labels).astype(str),
                             title="Holdout Test Clusters (PCA 2D)", labels={"x": "PC1", "y": "PC2", "color": "Cluster"})
            charts["cluster_scatter"] = _fig_to_dict(fig)
        return {"evaluation_scope": "holdout_test", "silhouette": round(sil, 4), "n_clusters": len(uniq), "cluster_sizes": sizes, "test_rows": len(X_test)}, charts

    if y_test is None:
        raise ValueError("y_test is required for supervised evaluation")

    if problem_type == "regression":
        y_true = y_test.to_numpy(dtype=float)
        pred = best_model.predict(X_test)
        metrics, charts = _score_predictions(problem_type, y_true, pred, None, [], None, "Holdout Test", len(X_test))
        metrics["test_rows"] = len(X_test)
        return metrics, charts

    y_true = label_encoder.transform(y_test) if label_encoder is not None else y_test.to_numpy()
    n_classes = int(pd.Series(y_true).nunique())
    class_names = [str(c) for c in (label_encoder.classes_ if label_encoder is not None else sorted(pd.Series(y_true).unique()))]
    inner = best_model.named_steps["model"] if hasattr(best_model, "named_steps") and "model" in best_model.named_steps else best_model
    proba_all = best_model.predict_proba(X_test) if hasattr(inner, "predict_proba") else None
    if n_classes == 2 and proba_all is not None:
        cutoff = threshold if threshold is not None else 0.5
        pred = (proba_all[:, 1] >= cutoff).astype(int)
    else:
        cutoff = None
        pred = best_model.predict(X_test)
    metrics, charts = _score_predictions(problem_type, y_true, pred, proba_all, class_names, cutoff, "Holdout Test", len(X_test))
    metrics["test_rows"] = len(X_test)
    return metrics, charts


def run_eval_and_retry_loop(
    X_train: pd.DataFrame,
    y_train: Optional[pd.Series],
    problem_type: str,
    target_metric: str,
    target_threshold: Optional[float],
    balance_strategy: str = "none",
    n_trials: int = 12,
    seed: int = 42,
    cleaning_plan: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run benchmark -> Optuna tune -> OOF validation eval (never touching X_test), retrying up to MAX_RETRIES."""
    _, higher_is_better = model_agent.choose_target_metric(problem_type, override=target_metric)
    cur_balance, cur_trials, top_k = balance_strategy, n_trials, 2
    best_result: Optional[dict[str, Any]] = None

    for round_idx in range(MAX_RETRIES + 1):
        bench_board, _ = model_agent.benchmark_models(
            X_train, y_train, problem_type, target_metric,
            balance_strategy=cur_balance, seed=seed + round_idx, cleaning_plan=cleaning_plan, cv_seed=seed,
        )
        tuned = tuning_agent.tune_and_select(
            X_train, y_train, problem_type, target_metric, bench_board,
            balance_strategy=cur_balance, n_trials=cur_trials, top_k=top_k,
            seed=seed + round_idx, cleaning_plan=cleaning_plan, cv_seed=seed,
        )
        val_metrics, eval_charts = evaluate_oof_validation(
            tuned["best_pipeline"], X_train, y_train, problem_type,
            label_encoder=tuned["label_encoder"], threshold=tuned["threshold"],
            target_metric=target_metric, cv_seed=seed,
        )
        primary_score = float(val_metrics.get(target_metric) or 0.0)
        candidate = {
            **tuned,
            "val_metrics": val_metrics,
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
