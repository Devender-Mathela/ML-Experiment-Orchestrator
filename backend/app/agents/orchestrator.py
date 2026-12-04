"""Orchestrator (Supervisor) Agent: coordinates Phase 1A (pre-approval) and Phase 1B (post-approval)."""
import importlib.metadata
import json
import sys
from pathlib import Path
import joblib
from app.agents import cleaning_agent, eda_agent, quality_agent
from app.pipeline import cleaning, modeling, preprocessing, validation
from app.state import RunState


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


def run_phase1a(state: RunState, out_dir: Path, run_profile: bool = True) -> RunState:
    """Run Steps 1-5 up to the Human-in-the-Loop Pre-Transform Approval checkpoint."""
    state.status = "running_phase1a"
    try:
        state.add_event("validate", "Running Pandera input validation and problem-type detection")
        state.problem_type = validation.validate_before(state.df, state.target, state.goal)
        state.add_event("validate", f"Validation passed (problem_type={state.problem_type})", status="done")

        state.add_event("quality", "Profiling dataset and computing 0-100 quality score")
        state.quality_report = quality_agent.evaluate_quality(
            state.df, out_dir, target=state.target, problem_type=state.problem_type, run_profile=run_profile
        )
        if state.quality_report["profile"].get("html"):
            state.artifacts["profile_html"] = state.quality_report["profile"]["html"]
        state.add_event("quality", f"Quality score: {state.quality_report['score']}/100 ({state.quality_report['grade']})", status="done")

        state.add_event("eda", "Generating interactive Plotly EDA charts and summary tables")
        state.eda_charts = eda_agent.generate_eda(state.df, target=state.target, problem_type=state.problem_type)
        state.add_event("eda", f"Generated {len(state.eda_charts.get('charts', {}))} EDA charts", status="done")

        state.add_event("cleaning_agent", "Data Cleaning Agent preparing pre-approval plan")
        plan, canonical_lists = cleaning_agent.build_cleaning_plan(
            state.df,
            state.quality_report,
            target=state.target,
            problem_type=state.problem_type,
            goal=state.goal,
            revision_notes=state.revision_notes,
        )
        state.cleaning_plan = plan
        state.canonical_lists = canonical_lists
        _sync_legacy_plan(state)
        state.add_event("cleaning_agent", "Cleaning plan ready (raw data untouched)", status="done")

        state.status = "waiting_approval"
        state.add_event("checkpoint", "Waiting for human pre-transform approval", status="waiting")
        return state
    except Exception as exc:
        state.status = "rejected"
        state.error = str(exc)
        state.add_event("rejected", f"Run rejected: {exc}", status="error")
        return state


def revise_phase1a(
    state: RunState,
    feedback: str = "",
    canonical_overrides: dict[str, list[str]] | None = None,
) -> RunState:
    """Re-run the Data Cleaning Agent with human feedback before approval."""
    if state.status not in {"waiting_approval", "changes_requested"}:
        raise ValueError(f"cannot request changes while status is '{state.status}'")

    state.status = "changes_requested"
    if feedback.strip():
        state.revision_notes.append(feedback.strip())
    state.add_event("revision", f"Revising cleaning plan with human feedback: {feedback or 'canonical edits'}")

    merged_overrides = dict(state.canonical_lists)
    if canonical_overrides:
        merged_overrides.update(canonical_overrides)

    plan, canonical_lists = cleaning_agent.build_cleaning_plan(
        state.df,
        state.quality_report,
        target=state.target,
        problem_type=state.problem_type,
        goal=state.goal,
        revision_notes=state.revision_notes,
        canonical_overrides=merged_overrides,
    )
    state.cleaning_plan = plan
    state.canonical_lists = canonical_lists
    _sync_legacy_plan(state)

    state.status = "waiting_approval"
    state.add_event("checkpoint", "Updated cleaning plan ready for approval", status="waiting")
    return state


def _package_versions() -> dict[str, str]:
    pkgs = ["pandas", "scikit-learn", "feature-engine", "imbalanced-learn", "pandera", "rapidfuzz"]
    versions = {"python": sys.version.split()[0]}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def run_phase1b(state: RunState, out_dir: Path, train_baseline: bool = False) -> RunState:
    """Execute Phase 1B after approval: clean, split, fit-on-train pipeline, post-validate, and save artifacts."""
    state.status = "running"
    try:
        state.add_event("preprocessing", "Applying approved cleaning, split, and fit-on-train pipeline")
        res = preprocessing.run_preprocessing(
            state.df,
            target=state.target,
            problem_type=state.problem_type,
            cleaning_plan=state.cleaning_plan,
            canonical_lists=state.canonical_lists,
        )
        state.clean_diff = res["clean_diff"]
        state.split_info = res["split_info"]
        state.add_event(
            "preprocessing",
            f"Split {res['split_info']['train_rows_after_balance']} train / {res['split_info']['test_rows']} test "
            f"(balance={res['split_info']['balance_strategy']})",
            status="done",
        )

        state.add_event("post_validate", "Running Pandera post-cleaning validation")
        validation.validate_after(res["cleaned_df"], state.target)
        state.post_validation = validation.validate_transformed(res["X_train_ready"], res["X_test_ready"])
        state.add_event(
            "post_validate",
            f"Post-validation passed ({state.post_validation['feature_count']} features, 0 NaNs)",
            status="done",
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        files = {
            "X_train_ready": out_dir / "X_train_ready.csv",
            "X_test_ready": out_dir / "X_test_ready.csv",
            "prep_pipeline": out_dir / "prep_pipeline.joblib",
            "run_log": out_dir / "run_log.json",
        }
        res["X_train_ready"].to_csv(files["X_train_ready"], index=False)
        res["X_test_ready"].to_csv(files["X_test_ready"], index=False)
        if res["y_train_ready"] is not None:
            files["y_train"] = out_dir / "y_train.csv"
            files["y_test"] = out_dir / "y_test.csv"
            res["y_train_ready"].to_csv(files["y_train"], index=False)
            res["y_test_ready"].to_csv(files["y_test"], index=False)

        joblib.dump(res["pipeline"], files["prep_pipeline"])

        if train_baseline and state.problem_type == "classification" and state.target:
            X_tr, X_te, y_tr, y_te = modeling.split(res["cleaned_df"], state.target)
            base_pipe, metrics = modeling.train_and_score(X_tr, X_te, y_tr, y_te)
            state.metrics = metrics
            files["pipeline"] = out_dir / "pipeline.joblib"
            joblib.dump(base_pipe, files["pipeline"])

        for key, path in files.items():
            state.artifacts[key] = str(path)

        run_log = {
            "run_id": state.run_id,
            "problem_type": state.problem_type,
            "goal": state.goal,
            "target": state.target,
            "versions": _package_versions(),
            "cleaning_plan": state.cleaning_plan,
            "canonical_lists": state.canonical_lists,
            "clean_diff": state.clean_diff,
            "split_info": state.split_info,
            "post_validation": state.post_validation,
            "events": state.events,
        }
        files["run_log"].write_text(json.dumps(run_log, indent=2), encoding="utf-8")

        state.status = "done"
        state.add_event("handoff", "Phase 1B complete — cleaned datasets & pipeline ready for training", status="done")
        return state
    except Exception as exc:
        state.status = "failed"
        state.error = str(exc)
        state.add_event("failed", f"Phase 1B failed: {exc}", status="error")
        return state
