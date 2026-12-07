"""Single end-to-end LangGraph StateGraph connecting all Phase 1 and Phase 2 agents."""
import importlib.metadata
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, TypedDict

import joblib
import pandas as pd
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app import db
from app.agents import (
    cleaning_agent,
    eda_agent,
    evaluation_agent,
    insights_agent,
    llm_tools,
    model_agent,
    quality_agent,
    tuning_agent,
)
from app.pipeline import modeling, preprocessing, runner, validation


class OrchestratorState(TypedDict, total=False):
    run_id: str
    out_dir: str
    target: Optional[str]
    goal: str
    run_profile: bool

    problem_type: Optional[str]
    status: str
    error: Optional[str]

    quality_report: dict[str, Any]
    eda_charts: dict[str, Any]
    cleaning_plan: dict[str, Any]
    canonical_lists: dict[str, list[str]]
    canonical_overrides: dict[str, list[str]]
    typed_cleaning_overrides: dict[str, Any]
    revision_notes: list[str]
    reasoning: str
    web_research: list[dict[str, Any]]

    apply_transforms: bool
    train_baseline: bool
    auto_train: bool
    pre_action: str

    clean_diff: dict[str, Any]
    split_info: dict[str, Any]
    post_validation: dict[str, Any]
    artifacts: dict[str, Any]
    metrics: dict[str, Any]

    model_plan: dict[str, Any]
    target_metric: Optional[str]
    target_threshold: Optional[float]
    n_trials: int
    top_k: int
    top_k_override: Optional[int]
    selected_models: list[str]
    balance_override: Optional[str]
    picked_entry_id: Optional[str]
    phase2_diff: list[dict[str, Any]]
    cur_balance: str
    cur_trials: int
    search_mode: str
    include_extended: bool
    enable_stacking: bool
    locked_no_smote: bool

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


def _artifact_file(state: OrchestratorState, key: str) -> Path:
    val = state["artifacts"][key]
    p = Path(str(val))
    if p.exists():
        return p
    return runner.resolve_artifact_path(state["run_id"], val)


def _raw_df(state: OrchestratorState) -> pd.DataFrame:
    return pd.read_csv(_artifact_file(state, "raw_csv"))


def _split_df_xy(state: OrchestratorState, artifact_key: str) -> tuple[pd.DataFrame, Optional[pd.Series]]:
    df = pd.read_csv(_artifact_file(state, artifact_key))
    target = state.get("target")
    if target and target in df.columns and state.get("problem_type") != "clustering":
        return df.drop(columns=[target]), df[target]
    return df, None


def _has_no_smote_lock(goal: str, notes: list[str], cleaning_plan: dict[str, Any] | None) -> bool:
    texts = [goal, *notes]
    for txt in reversed(texts):
        t = str(txt or "").lower()
        if cleaning_agent.is_no_smote(t):
            return True
        if "smote" in t:
            return False
    return bool((cleaning_plan or {}).get("balancing", {}).get("strategy") == "none" and notes)


def _package_versions() -> dict[str, str]:
    pkgs = ["pandas", "scikit-learn", "feature-engine", "imbalanced-learn", "pandera", "rapidfuzz", "langgraph"]
    versions = {"python": sys.version.split()[0]}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def validate_node(state: OrchestratorState) -> dict[str, Any]:
    events = _append_event(state, "validate", "Running Pandera input validation and problem-type detection")
    try:
        df = _raw_df(state)
        ptype = validation.validate_before(df, state.get("target"), state.get("goal", ""))
        events = _append_event({**state, "events": events}, "validate", f"Validation passed (problem_type={ptype})", status="done")
        return {"problem_type": ptype, "status": "running_phase1a", "events": events}
    except Exception as exc:
        events = _append_event({**state, "events": events}, "rejected", f"Run rejected: {exc}", status="error")
        return {"status": "rejected", "error": str(exc), "events": events}


def quality_node(state: OrchestratorState) -> dict[str, Any]:
    df = _raw_df(state)
    out_dir = Path(state["out_dir"])
    events = _append_event(state, "quality", "Profiling dataset and computing 0-100 quality score")
    q = quality_agent.evaluate_quality(
        df, out_dir, target=state.get("target"), problem_type=state.get("problem_type"),
        run_profile=state.get("run_profile", True),
    )
    artifacts = dict(state.get("artifacts", {}))
    if q["profile"].get("html"):
        artifacts["profile_html"] = q["profile"]["html"]
    events = _append_event({**state, "events": events}, "quality", f"Quality score: {q['score']}/100 ({q['grade']})", status="done")
    return {"quality_report": q, "artifacts": artifacts, "events": events}


def eda_node(state: OrchestratorState) -> dict[str, Any]:
    df = _raw_df(state)
    events = _append_event(state, "eda", "Generating interactive Plotly EDA charts and summary tables")
    eda = eda_agent.generate_eda(df, target=state.get("target"), problem_type=state.get("problem_type"))
    events = _append_event({**state, "events": events}, "eda", f"Generated {len(eda.get('charts', {}))} EDA charts", status="done")
    return {"eda_charts": eda, "events": events}


def cleaning_plan_node(state: OrchestratorState) -> dict[str, Any]:
    df = _raw_df(state)
    events = _append_event(state, "cleaning_agent", "Data Cleaning Agent preparing pre-approval plan")
    plan, canonical_lists = cleaning_agent.build_cleaning_plan(
        df,
        state["quality_report"],
        target=state.get("target"),
        problem_type=state.get("problem_type"),
        goal=state.get("goal", ""),
        revision_notes=state.get("revision_notes", []),
        canonical_overrides=state.get("canonical_overrides") or None,
        current_plan=state.get("cleaning_plan") or None,
        typed_overrides=state.get("typed_cleaning_overrides") or None,
    )
    events = _append_event({**state, "events": events}, "cleaning_agent", "Cleaning plan ready (raw data untouched)", status="done")
    events = _append_event({**state, "events": events}, "checkpoint", "Waiting for human pre-transform approval", status="waiting")
    return {
        "cleaning_plan": plan,
        "canonical_lists": canonical_lists,
        "typed_cleaning_overrides": {},
        "reasoning": plan.get("reasoning", ""),
        "web_research": plan.get("web_research", []),
        "status": "waiting_approval",
        "events": events,
    }


def pre_transform_checkpoint(state: OrchestratorState) -> dict[str, Any]:
    """Pause graph for human pre-transform approval or revision feedback."""
    resume = interrupt({"checkpoint": "pre_transform", "run_id": state["run_id"]}) or {}
    action = resume.get("action", "approve")

    if action == "revise":
        notes = list(state.get("revision_notes", []))
        fb = str(resume.get("feedback", "")).strip()
        if fb:
            notes.append(fb)
        overrides = dict(state.get("canonical_lists", {}))
        if resume.get("canonical_lists"):
            overrides.update(resume["canonical_lists"])
        events = _append_event(state, "revision", f"Revising cleaning plan: {fb or 'canonical edits'}")
        return {
            "pre_action": "revise",
            "status": "changes_requested",
            "revision_notes": notes,
            "canonical_overrides": overrides,
            "typed_cleaning_overrides": dict(resume.get("typed_overrides") or {}),
            "events": events,
        }

    canon = dict(state.get("canonical_lists", {}))
    if resume.get("canonical_lists"):
        canon.update(resume["canonical_lists"])
    apply_tf = bool(resume.get("apply_transforms", True))
    events = _append_event(state, "approved", "Human approved pre-transform cleaning plan", status="done")
    out_updates: dict[str, Any] = {
        "pre_action": "approve",
        "canonical_lists": canon,
        "apply_transforms": apply_tf,
        "train_baseline": bool(resume.get("train_baseline", False)),
        "auto_train": bool(resume.get("auto_train", False)),
        "status": "running" if apply_tf else "approved",
        "events": events,
    }
    for k in ("target_metric", "target_threshold", "n_trials", "selected_models"):
        if k in resume and resume[k] is not None:
            out_updates[k] = resume[k]
    return out_updates


def preprocessing_and_split_node(state: OrchestratorState) -> dict[str, Any]:
    out_dir = Path(state["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    df = _raw_df(state)
    events = _append_event(state, "preprocessing", "Applying split-safe cleaning & fit-on-train preview exports")

    try:
        res = preprocessing.run_preprocessing(
            df,
            target=state.get("target"),
            problem_type=state.get("problem_type"),
            cleaning_plan=state.get("cleaning_plan", {}),
            canonical_lists=state.get("canonical_lists", {}),
        )
        keep_dupes = state.get("cleaning_plan", {}).get("duplicates", {}).get("action") == "skip_duplicates"
        validation.validate_after(res["cleaned_df"], state.get("target"), allow_duplicates=keep_dupes)
        pv = validation.validate_transformed(res["X_train_ready"], res["X_test_ready"])

        artifacts = dict(state.get("artifacts", {}))
        paths = {
            "train_raw": out_dir / "train_raw.csv",
            "test_raw": out_dir / "test_raw.csv",
            "X_train_ready": out_dir / "X_train_ready.csv",
            "X_test_ready": out_dir / "X_test_ready.csv",
            "prep_pipeline": out_dir / "prep_pipeline.joblib",
            "run_log": out_dir / "run_log.json",
        }
        res["train_raw"].to_csv(paths["train_raw"], index=False)
        res["test_raw"].to_csv(paths["test_raw"], index=False)
        res["X_train_ready"].to_csv(paths["X_train_ready"], index=False)
        res["X_test_ready"].to_csv(paths["X_test_ready"], index=False)
        if res["y_train_ready"] is not None:
            paths["y_train"] = out_dir / "y_train.csv"
            paths["y_test"] = out_dir / "y_test.csv"
            res["y_train_ready"].to_csv(paths["y_train"], index=False)
            res["y_test_ready"].to_csv(paths["y_test"], index=False)
        joblib.dump(res["pipeline"], paths["prep_pipeline"])

        metrics = dict(state.get("metrics", {}))
        if state.get("train_baseline") and state.get("problem_type") == "classification" and state.get("target"):
            X_tr_raw, y_tr_raw = res["train_raw"].drop(columns=[state["target"]]), res["train_raw"][state["target"]]
            base_pipe, metrics = modeling.train_and_score(X_tr_raw, None, y_tr_raw, None)
            paths["pipeline"] = out_dir / "pipeline.joblib"
            joblib.dump(base_pipe, paths["pipeline"])

        for k, p in paths.items():
            artifacts[k] = str(p)

        events = _append_event(
            {**state, "events": events}, "post_validate",
            f"Post-validation passed ({pv['feature_count']} features, 0 NaNs)", status="done",
        )
        events = _append_event(
            {**state, "events": events}, "handoff",
            "Phase 1B complete — split-safe train_raw ready for fold-local Phase 2 tuning", status="done",
        )
        run_log = {
            "run_id": state["run_id"],
            "problem_type": state.get("problem_type"),
            "goal": state.get("goal", ""),
            "target": state.get("target"),
            "versions": _package_versions(),
            "cleaning_plan": state.get("cleaning_plan", {}),
            "canonical_lists": state.get("canonical_lists", {}),
            "clean_diff": res["clean_diff"],
            "split_info": res["split_info"],
            "post_validation": pv,
            "events": events,
        }
        paths["run_log"].write_text(json.dumps(run_log, indent=2), encoding="utf-8")

        return {
            "clean_diff": res["clean_diff"],
            "split_info": res["split_info"],
            "post_validation": pv,
            "artifacts": artifacts,
            "metrics": metrics,
            "status": "done",
            "events": events,
        }
    except Exception as exc:
        events = _append_event({**state, "events": events}, "failed", f"Phase 1B failed: {exc}", status="error")
        return {"status": "failed", "error": str(exc), "events": events}


def training_handoff_gate(state: OrchestratorState) -> dict[str, Any]:
    """Pause after Phase 1B unless auto_train=True, then collect Phase 2 training parameters."""
    if state.get("auto_train"):
        return {}
    resume = interrupt({"checkpoint": "training_handoff", "run_id": state["run_id"]}) or {}
    updates: dict[str, Any] = {}
    for k in ("target_metric", "target_threshold", "n_trials", "selected_models"):
        if k in resume and resume[k] is not None:
            updates[k] = resume[k]
    return updates


def phase2_plan_node(state: OrchestratorState) -> dict[str, Any]:
    ptype = state.get("problem_type") or "classification"
    metric_info = model_agent.metric_resolution_details(ptype, state.get("goal", ""), override=state.get("target_metric"))
    metric, hib, metric_source = metric_info["metric"], metric_info["higher_is_better"], metric_info["source"]
    thresh = state.get("target_threshold")
    if thresh is None:
        thresh = evaluation_agent.default_threshold(ptype, metric)
    n_trials = int(state.get("n_trials") or 12)
    top_k = int(state.get("top_k_override") or 2)
    plan_bal = state.get("cleaning_plan", {}).get("balancing", {}).get("strategy")
    bal = state.get("balance_override") or plan_bal or state.get("split_info", {}).get("balance_strategy", "none")
    selected_models = list(state.get("selected_models") or [])
    locked_no_smote = _has_no_smote_lock(
        state.get("goal", ""), list(state.get("revision_notes", [])), state.get("cleaning_plan")
    )
    if locked_no_smote and bal == "smote":
        bal = "none"
    eval_mode = "exploratory" if state.get("holdout_evaluated") else state.get("evaluation_mode", "standard")

    research = list(state.get("web_research", []))
    if not research:
        research = llm_tools.search_web_tavily(f"{ptype} tabular model tuning {metric} best practices", max_results=2)

    events = _append_event(
        state, "phase2_plan",
        f"Phase 2 started on fold-local train_raw (metric={metric} [{metric_source}], threshold={thresh}, trials={n_trials}, mode={eval_mode})",
    )
    return {
        "status": "running_phase2",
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
        "cur_balance": bal,
        "search_mode": "standard",
        "include_extended": False,
        "enable_stacking": True,
        "locked_no_smote": locked_no_smote,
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
        balance_strategy=state.get("cur_balance", "none"), seed=seed,
        selected_models=state.get("selected_models") or None,
        cleaning_plan=state.get("cleaning_plan"), cv_seed=42,
        include_extended=bool(state.get("include_extended", False)),
    )
    return {"benchmark_board": board, "higher_is_better": hib}


def tune_node(state: OrchestratorState) -> dict[str, Any]:
    out_dir = Path(state["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    X_train, y_train = _split_df_xy(state, "train_raw")
    seed = 42 + int(state.get("retry_count", 0))
    sel = list(state.get("selected_models") or [])
    stack_on = bool(state.get("enable_stacking", True)) and (not sel or "StackingEnsemble" in sel)

    res = tuning_agent.tune_and_select(
        X_train, y_train, state["problem_type"], state["target_metric"], state["benchmark_board"],
        balance_strategy=state.get("cur_balance", "none"),
        n_trials=int(state.get("cur_trials", 12)),
        top_k=int(state.get("top_k", 2)),
        seed=seed,
        cleaning_plan=state.get("cleaning_plan"),
        cv_seed=42,
        search_mode=state.get("search_mode", "standard"),
        enable_stacking=stack_on,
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
    out_dir = Path(state["out_dir"])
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
        "test_metrics": {} if not state.get("holdout_evaluated") else state.get("test_metrics", {}),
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
    cfg = evaluation_agent.next_retry_config(
        r_idx,
        state["problem_type"],
        state.get("cur_balance", "none"),
        int(state.get("cur_trials", 12)),
        locked_no_smote=bool(state.get("locked_no_smote", False)),
    )
    events = _append_event(
        state, "retry",
        f"Validation score below target; adaptive retry {r_idx + 1}/3 (wide search, extended models + OOF stacking)"
    )
    return {
        "retry_count": r_idx + 1,
        "cur_balance": cfg["balance_strategy"],
        "cur_trials": cfg["n_trials"],
        "top_k": cfg["top_k"],
        "search_mode": cfg.get("search_mode", "wide"),
        "include_extended": bool(cfg.get("include_extended", True)),
        "enable_stacking": bool(cfg.get("enable_stacking", True)),
        "events": events,
    }


def insights_node(state: OrchestratorState) -> dict[str, Any]:
    """Compute SHAP drivers and plain-English validation insights strictly on train_raw (never X_test)."""
    out_dir = Path(state["out_dir"])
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
        "Waiting for human model lock to evaluate holdout X_test once & package full_model.joblib",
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
            current_balance=state.get("cur_balance", "none"),
            leaderboard=state.get("leaderboard", []),
            selected_models=state.get("selected_models") or None,
        )
        sub_action = parsed.get("action", "revise")
        if resume.get("picked_entry_id"):
            sub_action = "select_model"
            parsed["picked_entry_id"] = resume.get("picked_entry_id")

        note_reason = parsed.get("reasoning") or fb or "updated tuning settings"
        eval_mode = "exploratory" if state.get("holdout_evaluated") else state.get("evaluation_mode", "standard")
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
        new_bal = parsed.get("balance_strategy") or state.get("balance_override")
        if state.get("locked_no_smote") and new_bal == "smote" and not resume.get("allow_smote"):
            new_bal = "none"
        diff = []
        for field, old_v, new_v in [
            ("target_metric", state.get("target_metric"), new_metric),
            ("target_threshold", state.get("target_threshold"), new_thresh),
            ("n_trials", state.get("n_trials"), new_trials),
            ("selected_models", state.get("selected_models") or [], new_models),
            ("balance_strategy", state.get("cur_balance"), new_bal or state.get("cur_balance")),
        ]:
            if old_v != new_v:
                diff.append({"field": field, "before": old_v, "after": new_v})

        events = _append_event(state, "phase2_revision", f"Retraining Phase 2 on validation folds: {note_reason}")
        return {
            "deploy_action": "revise",
            "revision_notes": notes,
            "target_metric": new_metric,
            "target_threshold": new_thresh,
            "n_trials": new_trials,
            "top_k_override": parsed.get("top_k") or state.get("top_k_override"),
            "selected_models": new_models,
            "balance_override": new_bal,
            "phase2_diff": diff,
            "evaluation_mode": eval_mode,
            "reasoning": note_reason,
            "events": events,
        }
    return {"deploy_action": "approve"}


def select_model_node(state: OrchestratorState) -> dict[str, Any]:
    """Fit and OOF-evaluate a manually/LLM-selected leaderboard candidate on train_raw (never X_test)."""
    from sklearn.model_selection import StratifiedKFold

    out_dir = Path(state["out_dir"])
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
    bal = state.get("cur_balance", "none")
    params = dict(entry.get("params") or {})
    spw = 1.0
    smote_k = 5
    if ptype == "classification":
        y_enc, _ = model_agent.encode_target_if_needed(y_train_raw)
        spw = model_agent._xgb_scale_pos_weight(y_enc, bal)
        n_splits_sel = min(5, max(2, int(pd.Series(y_enc).value_counts().min())))
        smote_k = model_agent.fold_smote_k(y_enc, n_splits_sel)
    pipe = model_agent.build_fold_pipeline(
        entry["model_name"], ptype, balance_strategy=bal, params=params, seed=42,
        cleaning_plan=state.get("cleaning_plan"), scale_pos_weight=spw, smote_k=smote_k,
    )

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
    """Phase 2B: Lock winner, refit on all train_raw, score untouched test_raw ONCE, assert parity, and package."""
    from app.agents import orchestrator

    out_dir = Path(state["out_dir"])
    ptype = state.get("problem_type") or "classification"
    best_name = state.get("best_model_name")
    best_params = dict(state.get("best_params") or {})
    bal = state.get("cur_balance", "none")
    cutoff = state.get("threshold")
    cleaning_plan = state.get("cleaning_plan", {})
    bundle_prev = joblib.load(_artifact_file(state, "best_bundle"))
    le = bundle_prev.get("label_encoder")

    X_train_raw, y_train_raw = _split_df_xy(state, "train_raw")
    X_test_raw, y_test_raw = _split_df_xy(state, "test_raw")

    spw = 1.0
    smote_k = 5
    if ptype == "classification":
        y_arr, le = model_agent.encode_target_if_needed(y_train_raw)
        spw = model_agent._xgb_scale_pos_weight(y_arr, bal)
        smote_k = model_agent.fold_smote_k(y_arr, n_splits=1)

    # Fit exact locked pipeline on 100% of training rows only
    final_pipe = model_agent.build_fold_pipeline(
        best_name, ptype, balance_strategy=bal, params=best_params, seed=42,
        cleaning_plan=cleaning_plan, scale_pos_weight=spw, smote_k=smote_k,
    )
    if ptype == "classification":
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
        "canonical_lists": state.get("canonical_lists", {}),
        "raw_features": raw_features,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "evaluation_mode": state.get("evaluation_mode", "standard"),
    }

    # Assert raw-row inference parity before finalizing package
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

    artifacts = dict(state.get("artifacts", {}))
    artifacts["full_model"] = str(full_path)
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
    return END if state.get("status") == "rejected" else "quality"


def _route_after_pre_checkpoint(state: OrchestratorState) -> str:
    if state.get("pre_action") == "revise":
        return "cleaning_plan"
    return "preprocessing_and_split" if state.get("apply_transforms", True) else END


def _route_after_preprocessing(state: OrchestratorState) -> str:
    return END if state.get("status") == "failed" else "training_handoff_gate"


def _route_after_evaluate(state: OrchestratorState) -> str:
    primary = float(state["val_metrics"].get(state["target_metric"]) or 0.0)
    if evaluation_agent.should_retry(
        primary, state.get("target_threshold"), bool(state.get("higher_is_better", True)), int(state.get("retry_count", 0))
    ):
        return "retry_adjust"
    return "insights"


def _route_after_deploy_checkpoint(state: OrchestratorState) -> str:
    act = state.get("deploy_action")
    if act == "revise":
        return "phase2_plan"
    if act == "select_model":
        return "select_model"
    return "deploy_package"


def build_orchestrator_graph(checkpointer=None):
    """Build and compile ONE end-to-end LangGraph StateGraph covering all Phase 1 & Phase 2 agents."""
    builder = StateGraph(OrchestratorState)

    builder.add_node("validate", validate_node)
    builder.add_node("quality", quality_node)
    builder.add_node("eda", eda_node)
    builder.add_node("cleaning_plan", cleaning_plan_node)
    builder.add_node("pre_transform_checkpoint", pre_transform_checkpoint)
    builder.add_node("preprocessing_and_split", preprocessing_and_split_node)
    builder.add_node("training_handoff_gate", training_handoff_gate)
    builder.add_node("phase2_plan", phase2_plan_node)
    builder.add_node("benchmark", benchmark_node)
    builder.add_node("tune", tune_node)
    builder.add_node("evaluate", evaluate_node)
    builder.add_node("retry_adjust", retry_adjust_node)
    builder.add_node("insights", insights_node)
    builder.add_node("deploy_checkpoint", deploy_checkpoint)
    builder.add_node("select_model", select_model_node)
    builder.add_node("deploy_package", deploy_package_node)

    builder.add_edge(START, "validate")
    builder.add_conditional_edges("validate", _route_after_validate, {"quality": "quality", END: END})
    builder.add_edge("quality", "eda")
    builder.add_edge("eda", "cleaning_plan")
    builder.add_edge("cleaning_plan", "pre_transform_checkpoint")
    builder.add_conditional_edges(
        "pre_transform_checkpoint",
        _route_after_pre_checkpoint,
        {"cleaning_plan": "cleaning_plan", "preprocessing_and_split": "preprocessing_and_split", END: END},
    )
    builder.add_conditional_edges(
        "preprocessing_and_split",
        _route_after_preprocessing,
        {"training_handoff_gate": "training_handoff_gate", END: END},
    )
    builder.add_edge("training_handoff_gate", "phase2_plan")
    builder.add_edge("phase2_plan", "benchmark")
    builder.add_edge("benchmark", "tune")
    builder.add_edge("tune", "evaluate")
    builder.add_conditional_edges(
        "evaluate",
        _route_after_evaluate,
        {"retry_adjust": "retry_adjust", "insights": "insights"},
    )
    builder.add_edge("retry_adjust", "benchmark")
    builder.add_edge("insights", "deploy_checkpoint")
    builder.add_conditional_edges(
        "deploy_checkpoint",
        _route_after_deploy_checkpoint,
        {"phase2_plan": "phase2_plan", "select_model": "select_model", "deploy_package": "deploy_package"},
    )
    builder.add_edge("select_model", "insights")
    builder.add_edge("deploy_package", END)

    return builder.compile(checkpointer=checkpointer)
