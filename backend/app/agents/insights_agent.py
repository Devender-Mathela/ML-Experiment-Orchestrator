"""Insights & SHAP Agent: computes feature attributions, plain-English report, and logs runs to MLflow."""
import json
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.inspection import permutation_importance

from app.agents import llm_tools


def _mean_abs_shap(vals: Any) -> np.ndarray:
    """Normalize SHAP output across 2D, 3D, and list-of-arrays shapes to 1D per-feature importance."""
    if isinstance(vals, list):
        stacked = np.stack([np.abs(np.asarray(v)) for v in vals], axis=-1)
        return stacked.mean(axis=(0, -1))
    arr = np.asarray(vals)
    if arr.ndim == 3:
        return np.abs(arr).mean(axis=(0, 2))
    return np.abs(arr).mean(axis=0)


def compute_shap_summary(
    best_model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: Optional[pd.Series],
    problem_type: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute SHAP (or centroid/permutation fallback) attributions and a Plotly bar chart."""
    cols = list(X_test.columns)
    bg = X_train.iloc[: min(50, len(X_train))]
    sample = X_test.iloc[: min(60, len(X_test))]
    method = "shap"

    if problem_type == "clustering" and hasattr(best_model, "cluster_centers_"):
        importances = np.std(best_model.cluster_centers_, axis=0)
        method = "cluster_centroid_spread"
    else:
        try:
            import shap
            name = type(best_model).__name__
            if name in {"LogisticRegression", "Ridge"}:
                explainer = shap.LinearExplainer(best_model, bg)
                shap_vals = explainer.shap_values(sample)
            else:
                explainer = shap.TreeExplainer(best_model)
                shap_vals = explainer.shap_values(sample)
            importances = _mean_abs_shap(shap_vals)
        except Exception:
            method = "permutation_or_model"
            if hasattr(best_model, "feature_importances_"):
                importances = np.asarray(best_model.feature_importances_, dtype=float)
            elif hasattr(best_model, "coef_"):
                importances = np.abs(np.asarray(best_model.coef_, dtype=float)).ravel()[: len(cols)]
            elif y_test is not None:
                perm = permutation_importance(best_model, sample, y_test.iloc[: len(sample)], n_repeats=3, random_state=42)
                importances = np.maximum(0.0, perm.importances_mean)
            else:
                importances = np.zeros(len(cols), dtype=float)

    total = float(np.sum(importances)) or 1.0
    drivers = []
    for col, val in zip(cols, importances):
        v = float(val)
        drivers.append({
            "feature": col,
            "importance": round(v, 4),
            "share_pct": round(100.0 * v / total, 1),
        })
    drivers.sort(key=lambda d: d["importance"], reverse=True)

    top_df = pd.DataFrame(drivers[:10][::-1])
    fig = px.bar(
        top_df,
        x="importance",
        y="feature",
        orientation="h",
        title=f"Top Feature Drivers ({method})",
        labels={"importance": "Mean |Attribution|", "feature": "Feature"},
    )
    fig.update_layout(template="plotly_white", margin=dict(l=40, r=20, t=50, b=40))
    chart = json.loads(fig.to_json())

    return {"method": method, "top_drivers": drivers[:10]}, chart


def generate_insights_report(
    problem_type: str,
    target_metric: str,
    best_model_name: str,
    val_metrics: dict[str, Any],
    leaderboard: list[dict[str, Any]],
    shap_summary: dict[str, Any],
    goal: str = "",
    retry_count: int = 0,
    evaluation_mode: str = "standard",
) -> str:
    """Turn OOF validation metrics, leaderboard comparison, and SHAP drivers into plain business language."""
    primary_val = val_metrics.get(target_metric)
    baseline_rows = [r for r in leaderboard if r.get("stage") == "baseline"]
    baseline_note = ""
    if baseline_rows:
        b = baseline_rows[0]
        baseline_note = f" (baseline {b['model_name']} CV {target_metric}={b['cv_score']})"

    drivers = shap_summary.get("top_drivers", [])[:3]
    driver_text = ", ".join(f"{d['feature']} ({d['share_pct']}%)" for d in drivers) or "N/A"
    mode_note = " [EXPLORATORY: rerun after holdout already revealed]" if evaluation_mode == "exploratory" else ""

    lines = [
        f"Goal: {goal or problem_type}{mode_note}",
        f"Selected Candidate: {best_model_name} achieved Validation OOF {target_metric}={primary_val}{baseline_note} (untouched holdout X_test runs once after human approval).",
        f"Tuning & Retries: Evaluated {len(leaderboard)} leaderboard entries across {retry_count} retry round(s).",
        f"Top Key Drivers ({shap_summary.get('method', 'shap')}): {driver_text}.",
        "Next Step: Review validation leaderboard, OOF evaluation charts, and drivers, then approve to run final holdout test once & package full_model.joblib.",
    ]
    base_report = "\n".join(lines)

    llm = llm_tools.get_llm()
    if llm is None:
        return base_report
    try:
        prompt = (
            "Write a concise, plain-English 4-bullet executive summary for a non-technical stakeholder "
            f"using ONLY these verified validation numbers and drivers (always mention the exact model name '{best_model_name}', label scores as Validation OOF, and do not invent any numbers):\n"
            f"{base_report}\nAll validation metrics: {val_metrics}"
        )
        msg = llm.invoke(prompt)
        text = getattr(msg, "text", None)
        if not text:
            content = getattr(msg, "content", "")
            if isinstance(content, list):
                text = "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
            else:
                text = str(content)
        return text.strip() if text and text.strip() else base_report
    except Exception:
        return base_report


def log_to_mlflow(
    run_id: str,
    mlruns_dir: Path,
    problem_type: str,
    target_metric: str,
    best_model_name: str,
    best_params: dict[str, Any],
    val_metrics: Optional[dict[str, Any]] = None,
    leaderboard: list[dict[str, Any]] | None = None,
    shap_summary: dict[str, Any] | None = None,
    insights_report: str = "",
    retry_count: int = 0,
    model_artifact_path: Optional[Path] = None,
    test_metrics: Optional[dict[str, Any]] = None,
    evaluation_mode: str = "standard",
) -> str:
    """Log Phase 2 params, separate val vs holdout test metrics, leaderboard, SHAP summary, and model to MLflow."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlruns_dir.mkdir(parents=True, exist_ok=True)
    # Keep MLflow tracking container-local so Windows D:/ and Linux /opt/ paths never collide in shared Postgres
    mlflow.set_tracking_uri(f"sqlite:///{(mlruns_dir / 'mlflow.db').resolve().as_posix()}")
    exp_name = "ml_experiment_orchestrator"
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(exp_name, artifact_location=(mlruns_dir / "artifacts").resolve().as_uri())
    mlflow.set_experiment(exp_name)

    with mlflow.start_run(run_name=f"run_{run_id}") as ml_run:
        mlflow.log_params({
            "run_id": run_id,
            "problem_type": problem_type,
            "target_metric": target_metric,
            "best_model_name": best_model_name,
            "retry_count": retry_count,
            "evaluation_mode": evaluation_mode,
            **{f"best_{k}": v for k, v in best_params.items()},
        })
        ml_metrics: dict[str, float] = {}
        for k, v in (val_metrics or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                ml_metrics[f"val_{k}"] = float(v)
        for k, v in (test_metrics or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                ml_metrics[f"test_{k}"] = float(v)
        if ml_metrics:
            mlflow.log_metrics(ml_metrics)
        mlflow.log_dict({"leaderboard": leaderboard}, "leaderboard.json")
        mlflow.log_dict(shap_summary, "shap_summary.json")
        mlflow.log_text(insights_report, "insights_report.txt")
        if model_artifact_path and model_artifact_path.exists():
            mlflow.log_artifact(str(model_artifact_path))
        return ml_run.info.run_id
