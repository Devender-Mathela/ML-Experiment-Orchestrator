"""Orchestrator (Supervisor) Agent backed by a single end-to-end LangGraph StateGraph + Postgres."""
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from langgraph.types import Command

from app import db
from app.agents import graph as lg
from app.pipeline import cleaning
from app.state import RunState

_SYNC_FIELDS = (
    "problem_type", "status", "error", "quality_report", "eda_charts",
    "cleaning_plan", "canonical_lists", "revision_notes", "reasoning", "web_research",
    "clean_diff", "split_info", "post_validation", "artifacts", "metrics",
    "model_plan", "target_metric", "target_threshold", "leaderboard",
    "best_model_name", "best_params", "test_metrics", "retry_count",
    "shap_summary", "insights_report", "eval_charts", "mlflow_run_id",
    "deploy_approved", "events",
)


def _sync_legacy_plan(state: RunState) -> None:
    """Populate `state.plan` for backwards compatibility with existing Phase 1 consumers."""
    city_col = cleaning.find_text_column(state.df, state.target) if state.df is not None else None
    suggested = state.canonical_lists.get(city_col, []) if city_col else []
    state.plan = {
        "problem_type": state.problem_type,
        "profile": state.quality_report.get("profile", {}),
        "quality_score": state.quality_report.get("score"),
        "city_column": city_col,
        "suggested_cities": suggested,
        "cleaning_plan": state.cleaning_plan,
        "steps_after_approval": [
            "strip + lowercase text",
            "rapidfuzz canonical map",
            "drop duplicates",
            "train/test split",
            "pipeline: winsorizer, iterative imputer, encoder, balancing",
            "pandera validation (after)",
        ],
    }


def _apply_graph_output(state: RunState, result: dict[str, Any]) -> RunState:
    for key in _SYNC_FIELDS:
        if key in result and result[key] is not None:
            setattr(state, key, result[key])
    state.log = [f"[{e['step']}] {e['message']}" for e in state.events]
    _sync_legacy_plan(state)
    db.save_run(state)
    return state


def _thread_cfg(state: RunState) -> dict[str, Any]:
    return {"configurable": {"thread_id": state.run_id}}


def run_phase1a(state: RunState, out_dir: Path, run_profile: bool = True) -> RunState:
    """Start the unified LangGraph flow and pause at the pre-transform approval checkpoint."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.csv"
    if state.df is not None:
        state.df.to_csv(raw_path, index=False)
        state.artifacts["raw_csv"] = str(raw_path)

    initial_state: lg.OrchestratorState = {
        "run_id": state.run_id,
        "out_dir": str(out_dir),
        "target": state.target,
        "goal": state.goal,
        "run_profile": run_profile,
        "artifacts": dict(state.artifacts),
        "revision_notes": list(state.revision_notes),
        "events": list(state.events),
    }
    with db.open_checkpointer() as cp:
        compiled = lg.build_orchestrator_graph(cp)
        res = compiled.invoke(initial_state, config=_thread_cfg(state))
    return _apply_graph_output(state, res)


def revise_phase1a(
    state: RunState,
    feedback: str = "",
    canonical_overrides: dict[str, list[str]] | None = None,
) -> RunState:
    """Resume pre_transform_checkpoint with action='revise' to loop back to Data Cleaning Agent."""
    if state.status not in {"waiting_approval", "changes_requested"}:
        raise ValueError(f"cannot request changes while status is '{state.status}'")

    with db.open_checkpointer() as cp:
        compiled = lg.build_orchestrator_graph(cp)
        res = compiled.invoke(
            Command(resume={"action": "revise", "feedback": feedback, "canonical_lists": canonical_overrides}),
            config=_thread_cfg(state),
        )
    return _apply_graph_output(state, res)


def approve_plan_only(state: RunState, canonical_lists: dict[str, list[str]] | None = None) -> RunState:
    """Resume pre_transform_checkpoint with apply_transforms=False (Phase 1A gate only)."""
    if state.status != "waiting_approval":
        raise ValueError(f"run is '{state.status}', not waiting for approval")

    with db.open_checkpointer() as cp:
        compiled = lg.build_orchestrator_graph(cp)
        res = compiled.invoke(
            Command(resume={"action": "approve", "apply_transforms": False, "canonical_lists": canonical_lists}),
            config=_thread_cfg(state),
        )
    return _apply_graph_output(state, res)


def run_phase1b(
    state: RunState,
    out_dir: Path,
    train_baseline: bool = False,
    auto_train: bool = False,
    canonical_lists: dict[str, list[str]] | None = None,
) -> RunState:
    """Resume pre_transform_checkpoint to execute Phase 1B (and optionally auto-continue into Phase 2)."""
    with db.open_checkpointer() as cp:
        compiled = lg.build_orchestrator_graph(cp)
        res = compiled.invoke(
            Command(resume={
                "action": "approve",
                "apply_transforms": True,
                "train_baseline": train_baseline,
                "auto_train": auto_train,
                "canonical_lists": canonical_lists or state.canonical_lists,
            }),
            config=_thread_cfg(state),
        )
    return _apply_graph_output(state, res)


def run_phase2(
    state: RunState,
    out_dir: Path,
    target_metric: Optional[str] = None,
    target_threshold: Optional[float] = None,
    n_trials: int = 12,
) -> RunState:
    """Resume training_handoff_gate in LangGraph to run Phase 2 through deploy_checkpoint."""
    from app.pipeline import validation
    validation.validate_training_ready(state)

    with db.open_checkpointer() as cp:
        compiled = lg.build_orchestrator_graph(cp)
        res = compiled.invoke(
            Command(resume={"target_metric": target_metric, "target_threshold": target_threshold, "n_trials": n_trials}),
            config=_thread_cfg(state),
        )
    return _apply_graph_output(state, res)


def revise_phase2(
    state: RunState,
    out_dir: Path,
    feedback: str = "",
    target_metric: Optional[str] = None,
    target_threshold: Optional[float] = None,
    n_trials: int = 16,
) -> RunState:
    """Resume deploy_checkpoint with action='revise' to retrain Phase 2."""
    if state.status != "waiting_deploy_approval":
        raise ValueError(f"cannot revise Phase 2 while status is '{state.status}'")

    with db.open_checkpointer() as cp:
        compiled = lg.build_orchestrator_graph(cp)
        res = compiled.invoke(
            Command(resume={
                "action": "revise",
                "feedback": feedback,
                "target_metric": target_metric,
                "target_threshold": target_threshold,
                "n_trials": n_trials,
            }),
            config=_thread_cfg(state),
        )
    return _apply_graph_output(state, res)


def approve_deploy(state: RunState, out_dir: Path) -> RunState:
    """Resume deploy_checkpoint with action='approve' to package full_model.joblib."""
    if state.status != "waiting_deploy_approval":
        raise ValueError(f"run is '{state.status}', not waiting for deploy approval")

    with db.open_checkpointer() as cp:
        compiled = lg.build_orchestrator_graph(cp)
        res = compiled.invoke(Command(resume={"action": "approve"}), config=_thread_cfg(state))
    return _apply_graph_output(state, res)


def predict_record(full_bundle: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Run raw-row inference through canonical cleaning + prep_pipeline + winning model."""
    row = pd.DataFrame([record])
    for col in full_bundle.get("raw_features", []):
        if col not in row.columns:
            row[col] = None

    canonical_lists = full_bundle.get("canonical_lists", {})
    for col in row.select_dtypes(exclude="number").columns:
        if col in canonical_lists:
            row[col] = cleaning.map_to_canonical(row[col], canonical_lists[col]).astype(object)
        else:
            row[col] = cleaning.basic_clean(row[col]).astype(object)

    prep = full_bundle["prep_pipeline"]
    transformer = prep.named_steps["prep"] if hasattr(prep, "named_steps") and "prep" in prep.named_steps else prep
    X_ready = transformer.transform(row)

    model = full_bundle["model"]
    le = full_bundle.get("label_encoder")
    cutoff = full_bundle.get("threshold")
    problem_type = full_bundle.get("problem_type")

    if problem_type == "classification" and hasattr(model, "predict_proba"):
        proba_all = model.predict_proba(X_ready)[0]
        if len(proba_all) == 2 and cutoff is not None:
            prob = float(proba_all[1])
            pred_idx = int(prob >= cutoff)
        else:
            pred_idx = int(proba_all.argmax())
            prob = float(proba_all[pred_idx])
        pred_val = le.inverse_transform([pred_idx])[0] if le is not None else pred_idx
        if hasattr(pred_val, "item"):
            pred_val = pred_val.item()
        return {"prediction": pred_val, "probability": round(prob, 4)}

    pred_raw = model.predict(X_ready)[0]
    pred_val = le.inverse_transform([int(pred_raw)])[0] if le is not None else pred_raw
    if hasattr(pred_val, "item"):
        pred_val = pred_val.item()
    return {"prediction": pred_val}
