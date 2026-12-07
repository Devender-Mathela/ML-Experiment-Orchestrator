"""End-to-end LangGraph StateGraph for the Pure ML Experiment Orchestrator."""
import importlib.metadata
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, TypedDict

import joblib
import pandas as pd
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app import db
from app.agents import evaluation_agent, feature_agent, insights_agent, llm_tools, model_agent, tuning_agent
from app.pipeline import runner, validation


class OrchestratorState(TypedDict, total=False):
    run_id: str
    out_dir: str
    target: Optional[str]
    goal: str
    auto_train: bool

    problem_type: Optional[str]
    status: str
    error: Optional[str]

    split_info: dict[str, Any]
    revision_notes: list[str]
    reasoning: str
    web_research: list[dict[str, Any]]

    model_plan: dict[str, Any]
    target_metric: Optional[str]
    target_threshold: Optional[float]
    n_trials: int
    top_k: int
    top_k_override: Optional[int]
    selected_models: list[str]
    picked_entry_id: Optional[str]
    phase2_diff: list[dict[str, Any]]
    cur_trials: int

    benchmark_board: list[dict[str, Any]]
    leaderboard: list[dict[str, Any]]
    best_model_name: Optional[str]
    best_params: dict[str, Any]
    threshold: Optional[float]
    higher_is_better: bool
    val_metrics: dict[str, Any]
    val_charts: dict[str, Any]
    test_metrics: dict[str, Any]
    eval_charts: dict[str, Any]
    holdout_evaluated: bool
    evaluation_mode: str
    retry_count: int
    best_round_score: Optional[float]
    best_round_snapshot: dict[str, Any]

    shap_summary: dict[str, Any]
    insights_report: str
    mlflow_run_id: Optional[str]
    deploy_approved: bool
    packaged: bool
    deploy_action: str
    artifacts: dict[str, Any]
    events: list[dict[str, Any]]


def _append_event(state: OrchestratorState, step: str, message: str, status: str = "info") -> list[dict[str, Any]]:
    events = list(state.get("events", []))
    ev = db.append_event(state["run_id"], step, message, status=status) if state.get("run_id") else {}
    events.append({
        "event_id": ev.get("event_id"),
        "step": step,
        "message": message,
        "status": status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    return events


def _run_out_dir(state: OrchestratorState) -> Path:
    """Resolve host-native run directory, ignoring foreign OS paths from cross-host checkpoints."""
    raw = str(state.get("out_dir") or "").strip()
    is_foreign = bool(
        (os.name != "nt" and ("\\" in raw or (len(raw) > 1 and raw[1] == ":")))
        or (os.name == "nt" and raw.startswith("/"))
    )
    d = Path(raw) if (raw and not is_foreign) else (runner.RUNS_DIR / state["run_id"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def _artifact_file(state: OrchestratorState, key: str) -> Path:
    val = state["artifacts"][key]
    p = Path(str(val))
    if p.exists():
        return p
    resolved = runner.resolve_artifact_path(state["run_id"], val)
    if resolved.exists():
        return resolved
    out_dir = _run_out_dir(state)
    candidate = out_dir / runner.artifact_filename(val)
    if candidate.exists():
        return candidate
    if state.get("run_id"):
        db.load_run(state["run_id"], out_dir=out_dir)
    return candidate if candidate.exists() else resolved


def _split_df_xy(state: OrchestratorState, artifact_key: str) -> tuple[pd.DataFrame, Optional[pd.Series]]:
    df = pd.read_csv(_artifact_file(state, artifact_key))
    target = state.get("target")
    if target and target in df.columns and state.get("problem_type") != "clustering":
        return df.drop(columns=[target]), df[target]
    return df, None


def _package_versions() -> dict[str, str]:
    pkgs = ["pandas", "scikit-learn", "xgboost", "optuna", "shap", "pandera", "langgraph"]
    versions = {"python": sys.version.split()[0]}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def validate_and_split_node(state: OrchestratorState) -> dict[str, Any]:
    """Validate uploaded CSV and immediately split into train_raw / test_raw before any fitting."""
    events = _append_event(state, "validate", "Validating CSV schema and splitting train/test")
    out_dir = _run_out_dir(state)
    try:
        df = pd.read_csv(_artifact_file(state, "raw_csv"))
        target = state.get("target")
        ptype = validation.validate_before(df, target, state.get("goal", ""))
        X_train, X_test, y_train, y_test, stratified = feature_agent.split_data(df, target, ptype, seed=42)

        train_df = X_train.copy()
        test_df = X_test.copy()
        if y_train is not None and target:
            train_df[target] = y_train
            test_df[target] = y_test

        train_path = out_dir / "train_raw.csv"
        test_path = out_dir / "test_raw.csv"
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)

        artifacts = dict(state.get("artifacts", {}))
        artifacts["train_raw"] = str(train_path)
        artifacts["test_raw"] = str(test_path)

        split_info = {
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "stratified": stratified,
            "feature_columns": list(X_train.columns),
        }
        events = _append_event(
            {**state, "events": events}, "validate",
            f"Validated ({ptype}) & split {len(train_df)} train / {len(test_df)} holdout test rows",
            status="done",
        )
        return {
            "problem_type": ptype,
            "split_info": split_info,
            "artifacts": artifacts,
            "status": "ready",
            "events": events,
        }
    except Exception as exc:
        events = _append_event({**state, "events": events}, "rejected", f"Run rejected: {exc}", status="error")
        return {"status": "rejected", "error": str(exc), "events": events}


def train_ready_gate(state: OrchestratorState) -> dict[str, Any]:
    """Pause after upload & split unless auto_train=True, then inject training settings."""
    if state.get("auto_train"):
        return {}
    resume = interrupt({"checkpoint": "ready_to_train", "run_id": state["run_id"]}) or {}
    return {
        "target_metric": resume.get("target_metric", state.get("target_metric")),
        "target_threshold": resume.get("target_threshold", state.get("target_threshold")),
        "n_trials": int(resume.get("n_trials") or state.get("n_trials") or 12),
        "selected_models": list(resume.get("selected_models") or state.get("selected_models") or []),
    }


def ml_plan_node(state: OrchestratorState) -> dict[str, Any]:
    ptype = state.get("problem_type") or "classification"
    metric_info = model_agent.metric_resolution_details(ptype, state.get("goal", ""), override=state.get("target_metric"))
    metric, hib, metric_source = metric_info["metric"], metric_info["higher_is_better"], metric_info["source"]
    thresh = state.get("target_threshold")
    if thresh is None:
        thresh = evaluation_agent.default_threshold(ptype, metric)
    n_trials = int(state.get("n_trials") or 12)
    top_k = int(state.get("top_k_override") or 2)
    selected_models = list(state.get("selected_models") or [])
    eval_mode = "exploratory" if state.get("holdout_evaluated") else state.get("evaluation_mode", "standard")

    research = list(state.get("web_research", []))
    if not research:
        research = llm_tools.search_web_tavily(f"{ptype} tabular model tuning {metric} best practices", max_results=2)

    events = _append_event(
        state, "train_plan",
        f"Training started on fold-local train_raw (metric={metric} [{metric_source}], threshold={thresh}, trials={n_trials}, mode={eval_mode})",
    )
    return {
        "status": "running",
        "target_metric": metric,
        "target_threshold": thresh,
        "higher_is_better": hib,
        "model_plan": {
            "metric": metric,
            "metric_source": metric_source,
            "threshold": thresh,
            "n_trials": n_trials,
            "selected_models": selected_models,
            "last_diff": list(state.get("phase2_diff") or []),
        },
        "retry_count": 0,
        "cur_trials": n_trials,
        "top_k": top_k,
        "evaluation_mode": eval_mode,
        "best_round_score": None,
        "best_round_snapshot": {},
        "web_research": research,
        "events": events,
    }


def benchmark_node(state: OrchestratorState) -> dict[str, Any]:
    X_train, y_train = _split_df_xy(state, "train_raw")
    seed = 42 + int(state.get("retry_count", 0))
    board, hib = model_agent.benchmark_models(
        X_train, y_train, state["problem_type"], state["target_metric"],
        seed=seed, selected_models=state.get("selected_models") or None, cv_seed=42,
    )
    return {"benchmark_board": board, "higher_is_better": hib}


def tune_node(state: OrchestratorState) -> dict[str, Any]:
    out_dir = _run_out_dir(state)
    X_train, y_train = _split_df_xy(state, "train_raw")
    seed = 42 + int(state.get("retry_count", 0))
    res = tuning_agent.tune_and_select(
        X_train, y_train, state["problem_type"], state["target_metric"], state["benchmark_board"],
        n_trials=int(state.get("cur_trials", 12)),
        top_k=int(state.get("top_k", 2)),
        seed=seed, cv_seed=42,
    )
    round_model = out_dir / "round_model.joblib"
    round_bundle = out_dir / "round_bundle.joblib"
    joblib.dump(res["best_model"], round_model)
    joblib.dump({
        "pipeline": res["best_pipeline"],
        "model": res["best_model"],
        "label_encoder": res["label_encoder"],
        "threshold": res["threshold"],
    }, round_bundle)

    artifacts = dict(state.get("artifacts", {}))
    artifacts["round_model"] = str(round_model)
    artifacts["round_bundle"] = str(round_bundle)
    return {
        "leaderboard": res["leaderboard"],
        "best_model_name": res["best_model_name"],
        "best_params": res["best_params"],
        "threshold": res["threshold"],
        "artifacts": artifacts,
    }


def evaluate_node(state: OrchestratorState) -> dict[str, Any]:
    """Compute strictly OOF validation metrics & charts on train_raw (NEVER touches test_raw)."""
    out_dir = _run_out_dir(state)
    X_train, y_train = _split_df_xy(state, "train_raw")
    bundle = joblib.load(_artifact_file(state, "round_bundle"))

    val_metrics, charts = evaluation_agent.evaluate_oof_validation(
        bundle["pipeline"], X_train, y_train, state["problem_type"],
        label_encoder=bundle["label_encoder"], threshold=bundle["threshold"],
        target_metric=state["target_metric"], cv_seed=42,
    )
    primary = float(val_metrics.get(state["target_metric"]) or 0.0)
    hib = bool(state.get("higher_is_better", True))
    prev_best = state.get("best_round_score")
    is_better = prev_best is None or (primary > prev_best if hib else primary < prev_best)

    artifacts = dict(state.get("artifacts", {}))
    snapshot = dict(state.get("best_round_snapshot", {}))
    best_score = prev_best
    if is_better:
        best_score = primary
        best_model_path = out_dir / "best_model.joblib"
        best_bundle_path = out_dir / "best_bundle.joblib"
        joblib.dump(bundle["model"], best_model_path)
        joblib.dump(bundle, best_bundle_path)
        artifacts["best_model"] = str(best_model_path)
        artifacts["best_bundle"] = str(best_bundle_path)
        snapshot = {
            "leaderboard": state["leaderboard"],
            "best_model_name": state["best_model_name"],
            "best_params": state["best_params"],
            "threshold": state.get("threshold"),
            "val_metrics": val_metrics,
            "val_charts": charts,
        }

    events = _append_event(
        state, "model_eval",
        f"Validation Round {state.get('retry_count', 0)}: {state['best_model_name']} (OOF {state['target_metric']}={primary})",
        status="done",
    )
    return {
        "val_metrics": snapshot["val_metrics"],
        "val_charts": snapshot["val_charts"],
        "eval_charts": snapshot["val_charts"],
        "test_metrics": {},
        "leaderboard": snapshot["leaderboard"],
        "best_model_name": snapshot["best_model_name"],
        "best_params": snapshot["best_params"],
        "threshold": snapshot["threshold"],
        "best_round_score": best_score,
        "best_round_snapshot": snapshot,
        "artifacts": artifacts,
        "events": events,
    }


def retry_adjust_node(state: OrchestratorState) -> dict[str, Any]:
    r_idx = int(state.get("retry_count", 0))
    cfg = evaluation_agent.next_retry_config(r_idx, int(state.get("cur_trials", 12)))
    events = _append_event(state, "retry", f"Validation score below target; retry {r_idx + 1}/3")
    return {
        "retry_count": r_idx + 1,
        "cur_trials": cfg["n_trials"],
        "top_k": cfg["top_k"],
        "events": events,
    }


def insights_node(state: OrchestratorState) -> dict[str, Any]:
    """Compute SHAP drivers and plain-English validation insights strictly on train_raw (never test_raw)."""
    out_dir = _run_out_dir(state)
    X_train_raw, y_train_raw = _split_df_xy(state, "train_raw")
    bundle = joblib.load(_artifact_file(state, "best_bundle"))
    pipe = bundle["pipeline"]
    X_train_t = pipe.named_steps["prep"].transform(X_train_raw) if hasattr(pipe, "named_steps") and "prep" in pipe.named_steps else X_train_raw
    best_model = bundle["model"]

    shap_summary, shap_chart = insights_agent.compute_shap_summary(
        best_model, X_train_t, X_train_t, y_train_raw, state["problem_type"]
    )
    eval_charts = dict(state.get("val_charts") or state.get("eval_charts", {}))
    eval_charts["shap_importance"] = shap_chart

    report = insights_agent.generate_insights_report(
        state["problem_type"], state["target_metric"], state["best_model_name"],
        state["val_metrics"], state["leaderboard"], shap_summary,
        goal=state.get("goal", ""), retry_count=int(state.get("retry_count", 0)),
        evaluation_mode=state.get("evaluation_mode", "standard"),
    )
    ml_id = insights_agent.log_to_mlflow(
        run_id=state["run_id"],
        mlruns_dir=out_dir.parents[1] / "mlruns",
        problem_type=state["problem_type"],
        target_metric=state["target_metric"],
        best_model_name=state["best_model_name"],
        best_params=state["best_params"],
        val_metrics=state["val_metrics"],
        leaderboard=state["leaderboard"],
        shap_summary=shap_summary,
        insights_report=report,
        retry_count=int(state.get("retry_count", 0)),
        model_artifact_path=_artifact_file(state, "best_model"),
        evaluation_mode=state.get("evaluation_mode", "standard"),
    )
    events = _append_event(state, "insights", "Computed validation SHAP attributions & review report", status="done")
    events = _append_event(
        {**state, "events": events}, "deploy_checkpoint",
        "Waiting for human model approval to score holdout test once & package full_model.joblib",
        status="waiting",
    )
    return {
        "shap_summary": shap_summary,
        "eval_charts": eval_charts,
        "insights_report": report,
        "mlflow_run_id": ml_id,
        "deploy_approved": False,
        "packaged": False,
        "status": "waiting_deploy_approval",
        "events": events,
    }


def deploy_checkpoint(state: OrchestratorState) -> dict[str, Any]:
    resume = interrupt({"checkpoint": "deploy_approval", "run_id": state["run_id"]}) or {}
    action = resume.get("action", "approve")
    if action == "revise":
        notes = list(state.get("revision_notes", []))
        fb = str(resume.get("feedback", "")).strip()
        if fb:
            notes.append(fb)

        parsed = model_agent.interpret_phase2_feedback(
            problem_type=state.get("problem_type") or "classification",
            feedback=fb,
            current_metric=state.get("target_metric"),
            current_threshold=state.get("target_threshold"),
            current_n_trials=int(state.get("n_trials") or 12),
            leaderboard=state.get("leaderboard", []),
            selected_models=state.get("selected_models") or None,
        )
        sub_action = parsed.get("action", "revise")
        if resume.get("picked_entry_id"):
            sub_action = "select_model"
            parsed["picked_entry_id"] = resume.get("picked_entry_id")

        note_reason = parsed.get("reasoning") or fb or "updated tuning settings"
        eval_mode = "exploratory" if state.get("holdout_evaluated") else state.get("evaluation_mode", "standard")
        if sub_action == "advisory" and not (
            resume.get("target_metric") or resume.get("target_threshold") is not None or resume.get("selected_models")
        ):
            web_res = list(parsed.get("web_research") or state.get("web_research") or [])
            events = _append_event(state, "advisory", note_reason, status="waiting")
            return {
                "deploy_action": "advisory",
                "revision_notes": notes,
                "reasoning": note_reason,
                "web_research": web_res,
                "events": events,
            }
        if sub_action == "select_model" and parsed.get("picked_entry_id"):
            picked = parsed["picked_entry_id"]
            events = _append_event(state, "model_select", f"Switched validation candidate to {picked}: {note_reason}")
            return {
                "deploy_action": "select_model",
                "revision_notes": notes,
                "picked_entry_id": picked,
                "evaluation_mode": eval_mode,
                "reasoning": note_reason,
                "events": events,
            }

        new_metric = resume.get("target_metric") or parsed.get("target_metric") or state.get("target_metric")
        new_thresh = (
            resume["target_threshold"]
            if resume.get("target_threshold") is not None
            else (parsed["target_threshold"] if parsed.get("target_threshold") is not None else state.get("target_threshold"))
        )
        new_trials = int(parsed.get("n_trials") or resume.get("n_trials") or state.get("n_trials") or 16)
        new_models = resume.get("selected_models") or parsed.get("selected_models") or state.get("selected_models") or []
        diff = []
        for field, old_v, new_v in [
            ("target_metric", state.get("target_metric"), new_metric),
            ("target_threshold", state.get("target_threshold"), new_thresh),
            ("n_trials", state.get("n_trials"), new_trials),
            ("selected_models", state.get("selected_models") or [], new_models),
        ]:
            if old_v != new_v:
                diff.append({"field": field, "before": old_v, "after": new_v})

        diff_summary = ", ".join(f"{d['field']}={d['after']}" for d in diff)
        if not parsed.get("reasoning"):
            note_reason = f"Retraining ({diff_summary})" if diff_summary else (fb or "Retraining with updated tuning settings")

        events = _append_event(state, "train_revision", f"Retraining on validation folds: {note_reason}")
        return {
            "deploy_action": "revise",
            "revision_notes": notes,
            "target_metric": new_metric,
            "target_threshold": new_thresh,
            "n_trials": new_trials,
            "top_k_override": parsed.get("top_k") or state.get("top_k_override"),
            "selected_models": new_models,
            "phase2_diff": diff,
            "evaluation_mode": eval_mode,
            "reasoning": note_reason,
            "events": events,
        }
    return {"deploy_action": "approve"}


def advisory_node(state: OrchestratorState) -> dict[str, Any]:
    """Pause again cleanly after recording Tavily advisory guidance for unsupported feedback."""
    return {"status": "packaged" if state.get("packaged") else "waiting_deploy_approval"}


def select_model_node(state: OrchestratorState) -> dict[str, Any]:
    """Fit and OOF-evaluate a selected leaderboard entry by entry_id on train_raw (never test_raw)."""
    from sklearn.model_selection import StratifiedKFold

    out_dir = _run_out_dir(state)
    ptype = state.get("problem_type") or "classification"
    board = state.get("leaderboard", [])
    target_id = state.get("picked_entry_id")

    matches = [r for r in board if target_id and r.get("entry_id") == target_id]
    if not matches:
        raise ValueError(f"Requested model '{target_id}' was not found on the leaderboard.")
    entry = matches[0]
    if entry.get("benchmark_only"):
        raise ValueError(f"Model '{entry['model_name']}' is benchmark-only and cannot be packaged for prediction.")

    X_train_raw, y_train_raw = _split_df_xy(state, "train_raw")
    params = dict(entry.get("params") or {})
    pipe = model_agent.build_fold_pipeline(entry["model_name"], ptype, params=params, seed=42)

    if ptype == "clustering":
        pipe.fit(X_train_raw)
        le, cutoff = None, None
    elif ptype == "classification":
        y_arr, le = model_agent.encode_target_if_needed(y_train_raw)
        n_classes = int(pd.Series(y_arr).nunique())
        n_splits = min(5, max(2, int(pd.Series(y_arr).value_counts().min())))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cutoff = tuning_agent._pick_binary_threshold(pipe, X_train_raw, y_arr, cv, state["target_metric"]) if n_classes == 2 else None
        pipe.fit(X_train_raw, y_arr)
    else:
        y_arr, le, cutoff = y_train_raw.to_numpy(), None, None
        pipe.fit(X_train_raw, y_arr)

    best_model = tuning_agent._extract_fitted_model(pipe)
    best_model_path = out_dir / "best_model.joblib"
    best_bundle_path = out_dir / "best_bundle.joblib"
    bundle = {"pipeline": pipe, "model": best_model, "label_encoder": le, "threshold": cutoff}
    joblib.dump(best_model, best_model_path)
    joblib.dump(bundle, best_bundle_path)
    artifacts = dict(state.get("artifacts", {}))
    artifacts["best_model"] = str(best_model_path)
    artifacts["best_bundle"] = str(best_bundle_path)

    val_metrics, charts = evaluation_agent.evaluate_oof_validation(
        pipe, X_train_raw, y_train_raw, ptype, label_encoder=le, threshold=cutoff,
        target_metric=state["target_metric"], cv_seed=42,
    )
    metric_name = state.get("target_metric") or "f1"
    events = _append_event(
        state, "model_eval",
        f"Selected leaderboard model {entry['model_name']} (OOF {metric_name}={val_metrics.get(metric_name)})",
        status="done",
    )
    return {
        "best_model_name": entry["model_name"],
        "best_params": params,
        "threshold": cutoff,
        "val_metrics": val_metrics,
        "val_charts": charts,
        "eval_charts": charts,
        "artifacts": artifacts,
        "events": events,
    }


def deploy_package_node(state: OrchestratorState) -> dict[str, Any]:
    """Refit locked pipeline on all train_raw, score untouched test_raw ONCE, verify parity, and package."""
    from app.agents import orchestrator

    out_dir = _run_out_dir(state)
    ptype = state.get("problem_type") or "classification"
    best_name = state.get("best_model_name")
    best_params = dict(state.get("best_params") or {})
    cutoff = state.get("threshold")
    bundle_prev = joblib.load(_artifact_file(state, "best_bundle"))
    le = bundle_prev.get("label_encoder")

    X_train_raw, y_train_raw = _split_df_xy(state, "train_raw")
    X_test_raw, y_test_raw = _split_df_xy(state, "test_raw")

    final_pipe = model_agent.build_fold_pipeline(best_name, ptype, params=best_params, seed=42)
    if ptype == "classification":
        y_arr, le = model_agent.encode_target_if_needed(y_train_raw)
        final_pipe.fit(X_train_raw, y_arr)
    elif ptype == "regression":
        final_pipe.fit(X_train_raw, y_train_raw.to_numpy())
    else:
        final_pipe.fit(X_train_raw)

    # Evaluate untouched holdout ONCE
    test_metrics, holdout_charts = evaluation_agent.evaluate_on_test(
        final_pipe, X_test_raw, y_test_raw, ptype, label_encoder=le, threshold=cutoff
    )

    fitted_prep = (
        final_pipe.named_steps["prep"].ct_
        if hasattr(final_pipe, "named_steps") and "prep" in final_pipe.named_steps
        else None
    )
    fitted_model = tuning_agent._extract_fitted_model(final_pipe)
    raw_features = list(X_train_raw.columns)
    numeric_cols = X_train_raw.select_dtypes("number").columns.tolist()
    categorical_cols = [c for c in raw_features if c not in numeric_cols]

    full_bundle = {
        "prep_pipeline": fitted_prep,
        "model": fitted_model,
        "label_encoder": le,
        "threshold": cutoff,
        "problem_type": ptype,
        "target": state.get("target"),
        "raw_features": raw_features,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "evaluation_mode": state.get("evaluation_mode", "standard"),
    }

    sample_row = json.loads(X_train_raw.iloc[[0]].to_json(orient="records"))[0]
    parity_out = orchestrator.predict_record(full_bundle, sample_row)
    if "prediction" not in parity_out:
        raise ValueError("Packaged model failed raw-row parity verification.")

    full_path = out_dir / "full_model.joblib"
    joblib.dump(full_bundle, full_path)

    eval_charts = dict(state.get("eval_charts", {}))
    eval_charts.update(holdout_charts)
    ml_id = insights_agent.log_to_mlflow(
        run_id=state["run_id"],
        mlruns_dir=out_dir.parents[1] / "mlruns",
        problem_type=ptype,
        target_metric=state["target_metric"],
        best_model_name=best_name,
        best_params=best_params,
        val_metrics=state.get("val_metrics", {}),
        leaderboard=state.get("leaderboard", []),
        shap_summary=state.get("shap_summary", {}),
        insights_report=state.get("insights_report", ""),
        retry_count=int(state.get("retry_count", 0)),
        model_artifact_path=full_path,
        test_metrics=test_metrics,
        evaluation_mode=state.get("evaluation_mode", "standard"),
    )

    run_log_path = out_dir / "run_log.json"
    run_log_path.write_text(json.dumps({
        "run_id": state["run_id"],
        "problem_type": ptype,
        "target": state.get("target"),
        "split_info": state.get("split_info", {}),
        "best_model_name": best_name,
        "best_params": best_params,
        "val_metrics": state.get("val_metrics", {}),
        "test_metrics": test_metrics,
        "evaluation_mode": state.get("evaluation_mode", "standard"),
        "versions": _package_versions(),
    }, indent=2), encoding="utf-8")

    artifacts = dict(state.get("artifacts", {}))
    artifacts["full_model"] = str(full_path)
    artifacts["run_log"] = str(run_log_path)
    primary_key = state.get("target_metric")
    events = _append_event(
        state, "packaged",
        f"Locked & packaged {best_name} into full_model.joblib (Holdout {primary_key}={test_metrics.get(primary_key)})",
        status="done",
    )
    return {
        "artifacts": artifacts,
        "test_metrics": test_metrics,
        "eval_charts": eval_charts,
        "mlflow_run_id": ml_id,
        "holdout_evaluated": True,
        "deploy_approved": True,
        "packaged": True,
        "status": "packaged",
        "events": events,
    }


def _route_after_validate(state: OrchestratorState) -> str:
    return END if state.get("status") == "rejected" else "train_ready_gate"


def _route_after_evaluate(state: OrchestratorState) -> str:
    primary = float(state["val_metrics"].get(state["target_metric"]) or 0.0)
    if evaluation_agent.should_retry(
        primary, state.get("target_threshold"), bool(state.get("higher_is_better", True)), int(state.get("retry_count", 0))
    ):
        return "retry_adjust"
    return "insights"


def _route_after_deploy_checkpoint(state: OrchestratorState) -> str:
    act = state.get("deploy_action")
    if act == "advisory":
        return "advisory"
    if act == "revise":
        return "ml_plan"
    if act == "select_model":
        return "select_model"
    return "deploy_package"


def build_orchestrator_graph(checkpointer=None):
    """Build and compile the Pure ML Experiment Orchestrator LangGraph StateGraph."""
    builder = StateGraph(OrchestratorState)

    builder.add_node("validate_and_split", validate_and_split_node)
    builder.add_node("train_ready_gate", train_ready_gate)
    builder.add_node("ml_plan", ml_plan_node)
    builder.add_node("benchmark", benchmark_node)
    builder.add_node("tune", tune_node)
    builder.add_node("evaluate", evaluate_node)
    builder.add_node("retry_adjust", retry_adjust_node)
    builder.add_node("insights", insights_node)
    builder.add_node("deploy_checkpoint", deploy_checkpoint)
    builder.add_node("advisory", advisory_node)
    builder.add_node("select_model", select_model_node)
    builder.add_node("deploy_package", deploy_package_node)

    builder.add_edge(START, "validate_and_split")
    builder.add_conditional_edges("validate_and_split", _route_after_validate, {"train_ready_gate": "train_ready_gate", END: END})
    builder.add_edge("train_ready_gate", "ml_plan")
    builder.add_edge("ml_plan", "benchmark")
    builder.add_edge("benchmark", "tune")
    builder.add_edge("tune", "evaluate")
    builder.add_conditional_edges("evaluate", _route_after_evaluate, {"retry_adjust": "retry_adjust", "insights": "insights"})
    builder.add_edge("retry_adjust", "benchmark")
    builder.add_edge("insights", "deploy_checkpoint")
    builder.add_conditional_edges(
        "deploy_checkpoint",
        _route_after_deploy_checkpoint,
        {"advisory": "advisory", "ml_plan": "ml_plan", "select_model": "select_model", "deploy_package": "deploy_package"},
    )
    builder.add_edge("advisory", "deploy_checkpoint")
    builder.add_edge("select_model", "insights")
    builder.add_edge("deploy_package", END)

    return builder.compile(checkpointer=checkpointer)
