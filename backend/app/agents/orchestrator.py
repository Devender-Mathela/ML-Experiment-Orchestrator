"""Pure ML Orchestrator backed by LangGraph StateGraph + Postgres checkpoints."""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from langgraph.types import Command

from app import db
from app.agents import graph as lg
from app.pipeline import validation
from app.state import RunState

_SYNC_FIELDS = (
    "problem_type", "status", "error", "split_info", "revision_notes",
    "reasoning", "web_research", "artifacts", "model_plan",
    "target_metric", "target_threshold", "leaderboard", "best_model_name",
    "best_params", "val_metrics", "val_charts", "test_metrics",
    "holdout_evaluated", "evaluation_mode", "retry_count", "shap_summary",
    "insights_report", "eval_charts", "mlflow_run_id", "deploy_approved",
    "packaged", "events",
)


def _sync_plan_metadata(state: RunState) -> None:
    """Populate `state.plan` with metric info, split summary, and available candidate models."""
    from app.agents import model_agent

    ptype = state.problem_type or "classification"
    cands = [
        {"name": m, **model_agent.MODEL_CAPABILITIES.get(m, {"family": "other", "benchmark_only": False})}
        for m in model_agent.candidate_names(ptype)
    ]
    state.plan = {
        "problem_type": state.problem_type,
        "split_info": state.split_info,
        "suggested_metric": model_agent.metric_resolution_details(ptype, state.goal),
        "available_models": cands,
    }


def _apply_graph_output(state: RunState, result: dict[str, Any]) -> RunState:
    for key in _SYNC_FIELDS:
        if key in result and result[key] is not None:
            setattr(state, key, result[key])
    state.log = [f"[{e['step']}] {e['message']}" for e in state.events]
    _sync_plan_metadata(state)
    db.save_run(state)
    return state


def _thread_cfg(state: RunState) -> dict[str, Any]:
    return {"configurable": {"thread_id": state.run_id}}


def create_and_split(
    state: RunState,
    out_dir: Path,
    auto_train: bool = False,
    target_metric: Optional[str] = None,
    target_threshold: Optional[float] = None,
    n_trials: int = 12,
    selected_models: Optional[list[str]] = None,
) -> RunState:
    """Validate uploaded CSV, split raw train/test first, and pause ready for training (or auto-train)."""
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
        "auto_train": auto_train,
        "target_metric": target_metric,
        "target_threshold": target_threshold,
        "n_trials": n_trials,
        "selected_models": list(selected_models or []),
        "artifacts": dict(state.artifacts),
        "revision_notes": list(state.revision_notes),
        "events": list(state.events),
    }
    with db.open_checkpointer() as cp:
        compiled = lg.build_orchestrator_graph(cp)
        res = compiled.invoke(initial_state, config=_thread_cfg(state))
    return _apply_graph_output(state, res)


def start_training(
    state: RunState,
    out_dir: Path,
    target_metric: Optional[str] = None,
    target_threshold: Optional[float] = None,
    n_trials: int = 12,
    selected_models: Optional[list[str]] = None,
) -> RunState:
    """Resume train_ready_gate to benchmark, Optuna-tune, OOF-evaluate, and pause for approval."""
    validation.validate_training_ready(state)
    if state.status != "ready":
        raise ValueError(f"cannot start training while status is '{state.status}'")

    with db.open_checkpointer() as cp:
        compiled = lg.build_orchestrator_graph(cp)
        res = compiled.invoke(
            Command(resume={
                "target_metric": target_metric,
                "target_threshold": target_threshold,
                "n_trials": n_trials,
                "selected_models": selected_models,
            }),
            config=_thread_cfg(state),
        )
    return _apply_graph_output(state, res)


def _reenter_from_packaged(compiled, state: RunState, resume_payload: dict[str, Any]) -> dict[str, Any]:
    """Re-enter a finished graph at deploy_checkpoint as an exploratory rerun after holdout lock."""
    from app.agents import model_agent

    cfg = _thread_cfg(state)
    snap = compiled.get_state(cfg)
    cur_vals = dict(snap.values or {}) if snap else {}
    fb = str(resume_payload.get("feedback", "")).strip()
    notes = list(cur_vals.get("revision_notes", state.revision_notes))
    if fb:
        notes.append(fb)

    parsed = model_agent.interpret_phase2_feedback(
        problem_type=state.problem_type or "classification",
        feedback=fb,
        current_metric=state.target_metric,
        current_threshold=state.target_threshold,
        current_n_trials=int(cur_vals.get("n_trials") or 12),
        leaderboard=state.leaderboard,
        selected_models=cur_vals.get("selected_models") or None,
    )
    cur_events = list(cur_vals.get("events", state.events))
    base_ev_state = {"run_id": state.run_id, "events": cur_events}

    if resume_payload.get("picked_entry_id"):
        note_reason = f"Switched exploratory validation candidate to {resume_payload.get('picked_entry_id')}."
        events = lg._append_event(base_ev_state, "model_select", note_reason)
        updates = {
            "deploy_action": "select_model",
            "revision_notes": notes,
            "picked_entry_id": resume_payload.get("picked_entry_id"),
            "evaluation_mode": "exploratory",
            "holdout_evaluated": True,
            "reasoning": note_reason,
            "events": events,
        }
    elif parsed.get("action") == "advisory" and not (
        resume_payload.get("target_metric")
        or resume_payload.get("target_threshold") is not None
        or resume_payload.get("selected_models")
    ):
        note_reason = parsed.get("reasoning", "")
        events = lg._append_event(base_ev_state, "advisory", note_reason, status="waiting")
        updates = {
            "deploy_action": "advisory",
            "revision_notes": notes,
            "reasoning": note_reason,
            "web_research": list(parsed.get("web_research") or state.web_research),
            "events": events,
        }
    elif parsed.get("action") == "select_model" and parsed.get("picked_entry_id"):
        note_reason = parsed.get("reasoning") or f"Selected {parsed['picked_entry_id']} from leaderboard."
        events = lg._append_event(base_ev_state, "model_select", note_reason)
        updates = {
            "deploy_action": "select_model",
            "revision_notes": notes,
            "picked_entry_id": parsed["picked_entry_id"],
            "evaluation_mode": "exploratory",
            "holdout_evaluated": True,
            "reasoning": note_reason,
            "events": events,
        }
    else:
        new_metric = resume_payload.get("target_metric") or parsed.get("target_metric") or state.target_metric
        new_trials = int(parsed.get("n_trials") or resume_payload.get("n_trials") or cur_vals.get("n_trials") or 16)
        new_models = resume_payload.get("selected_models") or parsed.get("selected_models") or cur_vals.get("selected_models") or []
        note_reason = parsed.get("reasoning") or f"Exploratory retrain (metric={new_metric}, trials={new_trials})."
        events = lg._append_event(base_ev_state, "train_revision", note_reason)
        updates = {
            "deploy_action": "revise",
            "revision_notes": notes,
            "target_metric": new_metric,
            "target_threshold": (
                resume_payload["target_threshold"]
                if resume_payload.get("target_threshold") is not None
                else (parsed["target_threshold"] if parsed.get("target_threshold") is not None else state.target_threshold)
            ),
            "n_trials": new_trials,
            "top_k_override": parsed.get("top_k") or cur_vals.get("top_k_override"),
            "selected_models": new_models,
            "evaluation_mode": "exploratory",
            "holdout_evaluated": True,
            "reasoning": note_reason,
            "events": events,
        }
    compiled.update_state(cfg, updates, as_node="deploy_checkpoint")
    return compiled.invoke(None, config=cfg)


def revise_phase2(
    state: RunState,
    out_dir: Path,
    feedback: str = "",
    target_metric: Optional[str] = None,
    target_threshold: Optional[float] = None,
    n_trials: int = 16,
    selected_models: Optional[list[str]] = None,
) -> RunState:
    """Resume deploy_checkpoint with action='revise' to retrain or switch candidate."""
    if state.status not in {"waiting_deploy_approval", "packaged"}:
        raise ValueError(f"cannot revise training while status is '{state.status}'")

    payload = {
        "action": "revise",
        "feedback": feedback,
        "target_metric": target_metric,
        "target_threshold": target_threshold,
        "n_trials": n_trials,
        "selected_models": selected_models,
    }
    with db.open_checkpointer() as cp:
        compiled = lg.build_orchestrator_graph(cp)
        if state.status == "packaged":
            res = _reenter_from_packaged(compiled, state, payload)
        else:
            res = compiled.invoke(Command(resume=payload), config=_thread_cfg(state))
    return _apply_graph_output(state, res)


def select_model(state: RunState, out_dir: Path, entry_id: str) -> RunState:
    """Manually pick a model from the leaderboard by entry_id before final holdout evaluation & packaging."""
    if state.status not in {"waiting_deploy_approval", "packaged"}:
        raise ValueError(f"cannot select leaderboard model while status is '{state.status}'")

    board = state.leaderboard or []
    matches = [r for r in board if entry_id and r.get("entry_id") == entry_id]
    if not matches:
        raise ValueError(f"Requested model '{entry_id}' was not found on the leaderboard.")
    chosen = matches[0]
    if chosen.get("benchmark_only"):
        raise ValueError(f"Model '{chosen['model_name']}' is benchmark-only and cannot be packaged for prediction.")

    payload = {
        "action": "revise",
        "feedback": f"Manual selection: {chosen['model_name']} ({entry_id})",
        "picked_entry_id": entry_id,
    }
    with db.open_checkpointer() as cp:
        compiled = lg.build_orchestrator_graph(cp)
        if state.status == "packaged":
            res = _reenter_from_packaged(compiled, state, payload)
        else:
            res = compiled.invoke(Command(resume=payload), config=_thread_cfg(state))
    return _apply_graph_output(state, res)


def approve_deploy(state: RunState, out_dir: Path) -> RunState:
    """Human final lock: evaluates untouched holdout test_raw ONCE and packages full_model.joblib."""
    if state.status != "waiting_deploy_approval":
        raise ValueError(f"run is '{state.status}', not waiting for packaging approval")

    with db.open_checkpointer() as cp:
        compiled = lg.build_orchestrator_graph(cp)
        res = compiled.invoke(Command(resume={"action": "approve"}), config=_thread_cfg(state))
    return _apply_graph_output(state, res)


def _infer_bundle_columns(full_bundle: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Derive numeric vs categorical feature names from fitted bundle metadata or ColumnTransformer."""
    num_cols = list(full_bundle.get("numeric_cols") or [])
    cat_cols = list(full_bundle.get("categorical_cols") or [])
    if num_cols or cat_cols:
        return num_cols, cat_cols

    prep = full_bundle.get("prep_pipeline")
    transformer = prep.named_steps["prep"] if hasattr(prep, "named_steps") and "prep" in prep.named_steps else prep
    if hasattr(transformer, "transformers_"):
        for name, _tr, cols in transformer.transformers_:
            if name == "num":
                num_cols.extend(cols)
            elif name == "cat":
                cat_cols.extend(cols)
    return num_cols, cat_cols


def predict_record(full_bundle: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Run raw-row inference through the packaged ColumnTransformer + model."""
    if not isinstance(record, dict) or not record:
        raise ValueError("Prediction payload 'record' must be a non-empty JSON object.")

    raw_features = list(full_bundle.get("raw_features") or list(record.keys()))
    num_cols, cat_cols = _infer_bundle_columns(full_bundle)
    row_dict: dict[str, Any] = {}
    for col in raw_features:
        val = record.get(col, None)
        if col in num_cols:
            if val is None or (isinstance(val, str) and not val.strip()):
                row_dict[col] = np.nan
            elif isinstance(val, bool):
                raise ValueError(f"Field '{col}' must be numeric (or null), got boolean {val!r}.")
            else:
                try:
                    num_v = float(val)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Field '{col}' must be numeric (or null), got {val!r}.") from exc
                if not np.isfinite(num_v):
                    raise ValueError(f"Field '{col}' must be a finite number.")
                row_dict[col] = num_v
        else:
            row_dict[col] = np.nan if (val is None or (isinstance(val, str) and not val.strip())) else str(val)

    row = pd.DataFrame([row_dict])
    for col in num_cols:
        row[col] = pd.to_numeric(row[col], errors="coerce").astype(float)
    for col in (cat_cols or [c for c in row.columns if c not in num_cols]):
        row[col] = row[col].astype(object).where(row[col].notna(), np.nan)

    prep = full_bundle.get("prep_pipeline")
    if prep is None:
        X_ready = row
    else:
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
