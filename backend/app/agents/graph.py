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
from app.pipeline import modeling, preprocessing, validation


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
    cur_balance: str
    cur_trials: int

    benchmark_board: list[dict[str, Any]]
    leaderboard: list[dict[str, Any]]
    best_model_name: Optional[str]
    best_params: dict[str, Any]
    threshold: Optional[float]
    higher_is_better: bool
    test_metrics: dict[str, Any]
    eval_charts: dict[str, Any]
    retry_count: int
    best_round_score: Optional[float]
    best_round_snapshot: dict[str, Any]

    shap_summary: dict[str, Any]
    insights_report: str
    mlflow_run_id: Optional[str]
    deploy_approved: bool
    deploy_action: str
    events: list[dict[str, Any]]


def _append_event(state: OrchestratorState, step: str, message: str, status: str = "info") -> list[dict[str, Any]]:
    events = list(state.get("events", []))
    events.append({
        "step": step,
        "message": message,
        "status": status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    return events


def _raw_df(state: OrchestratorState) -> pd.DataFrame:
    return pd.read_csv(state["artifacts"]["raw_csv"])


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
    )
    events = _append_event({**state, "events": events}, "cleaning_agent", "Cleaning plan ready (raw data untouched)", status="done")
    events = _append_event({**state, "events": events}, "checkpoint", "Waiting for human pre-transform approval", status="waiting")
    return {
        "cleaning_plan": plan,
        "canonical_lists": canonical_lists,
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
            "events": events,
        }

    canon = dict(state.get("canonical_lists", {}))
    if resume.get("canonical_lists"):
        canon.update(resume["canonical_lists"])
    apply_tf = bool(resume.get("apply_transforms", True))
    events = _append_event(state, "approved", "Human approved pre-transform cleaning plan", status="done")
    return {
        "pre_action": "approve",
        "canonical_lists": canon,
        "apply_transforms": apply_tf,
        "train_baseline": bool(resume.get("train_baseline", False)),
        "auto_train": bool(resume.get("auto_train", False)),
        "status": "running" if apply_tf else "approved",
        "events": events,
    }


def preprocessing_and_split_node(state: OrchestratorState) -> dict[str, Any]:
    out_dir = Path(state["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    df = _raw_df(state)
    events = _append_event(state, "preprocessing", "Applying approved cleaning, split, and fit-on-train pipeline")

    try:
        res = preprocessing.run_preprocessing(
            df,
            target=state.get("target"),
            problem_type=state.get("problem_type"),
            cleaning_plan=state.get("cleaning_plan", {}),
            canonical_lists=state.get("canonical_lists", {}),
        )
        validation.validate_after(res["cleaned_df"], state.get("target"))
        pv = validation.validate_transformed(res["X_train_ready"], res["X_test_ready"])

        artifacts = dict(state.get("artifacts", {}))
        paths = {
            "X_train_ready": out_dir / "X_train_ready.csv",
            "X_test_ready": out_dir / "X_test_ready.csv",
            "prep_pipeline": out_dir / "prep_pipeline.joblib",
            "run_log": out_dir / "run_log.json",
        }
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
            X_tr, X_te, y_tr, y_te = modeling.split(res["cleaned_df"], state["target"])
            base_pipe, metrics = modeling.train_and_score(X_tr, X_te, y_tr, y_te)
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
            "Phase 1B complete — cleaned datasets & pipeline ready for training", status="done",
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
    for k in ("target_metric", "target_threshold", "n_trials"):
        if k in resume and resume[k] is not None:
            updates[k] = resume[k]
    return updates


def phase2_plan_node(state: OrchestratorState) -> dict[str, Any]:
    ptype = state.get("problem_type") or "classification"
    metric, hib = model_agent.choose_target_metric(ptype, state.get("goal", ""), override=state.get("target_metric"))
    thresh = state.get("target_threshold")
    if thresh is None:
        thresh = evaluation_agent.default_threshold(ptype, metric)
    n_trials = int(state.get("n_trials") or 12)
    bal = state.get("split_info", {}).get("balance_strategy", "none")

    research = list(state.get("web_research", []))
    if not research:
        research = llm_tools.search_web_tavily(f"{ptype} tabular model tuning {metric} best practices", max_results=2)

    events = _append_event(state, "phase2_plan", f"Phase 2 started (metric={metric}, threshold={thresh}, trials={n_trials})")
    return {
        "status": "running_phase2",
        "target_metric": metric,
        "target_threshold": thresh,
        "higher_is_better": hib,
        "model_plan": {"metric": metric, "threshold": thresh, "n_trials": n_trials},
        "retry_count": 0,
        "cur_trials": n_trials,
        "top_k": 2,
        "cur_balance": bal,
        "best_round_score": None,
        "best_round_snapshot": {},
        "web_research": research,
        "events": events,
    }


def benchmark_node(state: OrchestratorState) -> dict[str, Any]:
    X_train = pd.read_csv(state["artifacts"]["X_train_ready"])
    y_train = pd.read_csv(state["artifacts"]["y_train"]).iloc[:, 0] if "y_train" in state["artifacts"] else None
    seed = 42 + int(state.get("retry_count", 0))
    board, hib = model_agent.benchmark_models(
        X_train, y_train, state["problem_type"], state["target_metric"],
        balance_strategy=state.get("cur_balance", "none"), seed=seed,
    )
    return {"benchmark_board": board, "higher_is_better": hib}


def tune_node(state: OrchestratorState) -> dict[str, Any]:
    out_dir = Path(state["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    X_train = pd.read_csv(state["artifacts"]["X_train_ready"])
    y_train = pd.read_csv(state["artifacts"]["y_train"]).iloc[:, 0] if "y_train" in state["artifacts"] else None
    seed = 42 + int(state.get("retry_count", 0))

    res = tuning_agent.tune_and_select(
        X_train, y_train, state["problem_type"], state["target_metric"], state["benchmark_board"],
        balance_strategy=state.get("cur_balance", "none"),
        n_trials=int(state.get("cur_trials", 12)),
        top_k=int(state.get("top_k", 2)),
        seed=seed,
    )
    round_model = out_dir / "round_model.joblib"
    round_bundle = out_dir / "round_bundle.joblib"
    joblib.dump(res["best_model"], round_model)
    joblib.dump({"model": res["best_model"], "label_encoder": res["label_encoder"], "threshold": res["threshold"]}, round_bundle)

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
    out_dir = Path(state["out_dir"])
    X_test = pd.read_csv(state["artifacts"]["X_test_ready"])
    y_test = pd.read_csv(state["artifacts"]["y_test"]).iloc[:, 0] if "y_test" in state["artifacts"] else None
    bundle = joblib.load(state["artifacts"]["round_bundle"])

    metrics, charts = evaluation_agent.evaluate_on_test(
        bundle["model"], X_test, y_test, state["problem_type"],
        label_encoder=bundle["label_encoder"], threshold=bundle["threshold"],
    )
    primary = float(metrics.get(state["target_metric"]) or 0.0)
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
            "test_metrics": metrics,
            "eval_charts": charts,
        }

    events = _append_event(
        state, "model_eval",
        f"Round {state.get('retry_count', 0)}: {state['best_model_name']} ({state['target_metric']}={primary})",
        status="done",
    )
    return {
        "test_metrics": snapshot["test_metrics"],
        "eval_charts": snapshot["eval_charts"],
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
        r_idx, state["problem_type"], state.get("cur_balance", "none"), int(state.get("cur_trials", 12))
    )
    events = _append_event(state, "retry", f"Score below target; starting retry round {r_idx + 1}/3")
    return {
        "retry_count": r_idx + 1,
        "cur_balance": cfg["balance_strategy"],
        "cur_trials": cfg["n_trials"],
        "top_k": cfg["top_k"],
        "events": events,
    }


def insights_node(state: OrchestratorState) -> dict[str, Any]:
    out_dir = Path(state["out_dir"])
    X_train = pd.read_csv(state["artifacts"]["X_train_ready"])
    X_test = pd.read_csv(state["artifacts"]["X_test_ready"])
    y_test = pd.read_csv(state["artifacts"]["y_test"]).iloc[:, 0] if "y_test" in state["artifacts"] else None
    best_model = joblib.load(state["artifacts"]["best_model"])

    shap_summary, shap_chart = insights_agent.compute_shap_summary(
        best_model, X_train, X_test, y_test, state["problem_type"]
    )
    eval_charts = dict(state.get("eval_charts", {}))
    eval_charts["shap_importance"] = shap_chart

    report = insights_agent.generate_insights_report(
        state["problem_type"], state["target_metric"], state["best_model_name"],
        state["test_metrics"], state["leaderboard"], shap_summary,
        goal=state.get("goal", ""), retry_count=int(state.get("retry_count", 0)),
    )
    ml_id = insights_agent.log_to_mlflow(
        run_id=state["run_id"],
        mlruns_dir=out_dir.parents[1] / "mlruns",
        problem_type=state["problem_type"],
        target_metric=state["target_metric"],
        best_model_name=state["best_model_name"],
        best_params=state["best_params"],
        test_metrics=state["test_metrics"],
        leaderboard=state["leaderboard"],
        shap_summary=shap_summary,
        insights_report=report,
        retry_count=int(state.get("retry_count", 0)),
        model_artifact_path=Path(state["artifacts"]["best_model"]),
    )
    events = _append_event(state, "insights", "Computed SHAP attributions & business insights report", status="done")
    events = _append_event({**state, "events": events}, "deploy_checkpoint", "Waiting for human approval to package & deploy model", status="waiting")
    return {
        "shap_summary": shap_summary,
        "eval_charts": eval_charts,
        "insights_report": report,
        "mlflow_run_id": ml_id,
        "deploy_approved": False,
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
        events = _append_event(state, "phase2_revision", f"Retraining Phase 2 with feedback: {fb or 'updated tuning settings'}")
        return {
            "deploy_action": "revise",
            "revision_notes": notes,
            "target_metric": resume.get("target_metric") or state.get("target_metric"),
            "target_threshold": resume.get("target_threshold") if resume.get("target_threshold") is not None else state.get("target_threshold"),
            "n_trials": int(resume.get("n_trials") or state.get("n_trials") or 16),
            "events": events,
        }
    return {"deploy_action": "approve"}


def deploy_package_node(state: OrchestratorState) -> dict[str, Any]:
    out_dir = Path(state["out_dir"])
    prep_pipe = joblib.load(state["artifacts"]["prep_pipeline"])
    model_bundle = joblib.load(state["artifacts"]["best_bundle"])
    df = _raw_df(state)
    raw_features = [c for c in df.columns if c != state.get("target")]

    full_bundle = {
        "prep_pipeline": prep_pipe,
        "model": model_bundle["model"],
        "label_encoder": model_bundle["label_encoder"],
        "threshold": model_bundle["threshold"],
        "problem_type": state.get("problem_type"),
        "target": state.get("target"),
        "canonical_lists": state.get("canonical_lists", {}),
        "raw_features": raw_features,
    }
    full_path = out_dir / "full_model.joblib"
    joblib.dump(full_bundle, full_path)

    artifacts = dict(state.get("artifacts", {}))
    artifacts["full_model"] = str(full_path)
    events = _append_event(state, "deployed", "Model approved & packaged as full_model.joblib", status="done")
    return {"artifacts": artifacts, "deploy_approved": True, "status": "deployed", "events": events}


def _route_after_validate(state: OrchestratorState) -> str:
    return END if state.get("status") == "rejected" else "quality"


def _route_after_pre_checkpoint(state: OrchestratorState) -> str:
    if state.get("pre_action") == "revise":
        return "cleaning_plan"
    return "preprocessing_and_split" if state.get("apply_transforms", True) else END


def _route_after_preprocessing(state: OrchestratorState) -> str:
    return END if state.get("status") == "failed" else "training_handoff_gate"


def _route_after_evaluate(state: OrchestratorState) -> str:
    primary = float(state["test_metrics"].get(state["target_metric"]) or 0.0)
    if evaluation_agent.should_retry(
        primary, state.get("target_threshold"), bool(state.get("higher_is_better", True)), int(state.get("retry_count", 0))
    ):
        return "retry_adjust"
    return "insights"


def _route_after_deploy_checkpoint(state: OrchestratorState) -> str:
    return "phase2_plan" if state.get("deploy_action") == "revise" else "deploy_package"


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
        {"phase2_plan": "phase2_plan", "deploy_package": "deploy_package"},
    )
    builder.add_edge("deploy_package", END)

    return builder.compile(checkpointer=checkpointer)
