"""Orchestrator (Supervisor) Agent: coordinates Phase 1A validation, quality, EDA, and cleaning plan."""
from pathlib import Path
from app.agents import cleaning_agent, eda_agent, quality_agent
from app.pipeline import cleaning, validation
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
