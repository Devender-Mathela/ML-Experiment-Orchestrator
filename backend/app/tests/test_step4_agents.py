import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import orchestrator
from app.state import RunState
from sample_data import make_messy


def test_orchestrator_runs_phase1a_and_pauses_at_checkpoint():
    df = make_messy(120)
    raw_copy = df.copy()
    state = RunState(run_id="r1", target="churn", goal="Predict churn, metric = F1", df=df)

    orchestrator.run_phase1a(state, Path("runs/test_orch"), run_profile=False)

    assert state.status == "waiting_approval"
    assert state.problem_type == "classification"
    assert "city" in state.canonical_lists
    assert len(state.cleaning_plan["text_cleaning"]["previews"]["city"]) > 0
    assert state.df.equals(raw_copy)  # raw data must NOT be mutated before approval


def test_orchestrator_revision_loop_updates_plan():
    df = make_messy(120)
    state = RunState(run_id="r2", target="churn", goal="Predict churn", df=df)
    orchestrator.run_phase1a(state, Path("runs/test_rev"), run_profile=False)

    orchestrator.revise_phase1a(
        state,
        feedback="Use MAD for outliers and SMOTE for balancing",
        canonical_overrides={"city": ["delhi", "mumbai", "pune", "jaipur"]},
    )

    assert state.status == "waiting_approval"
    assert state.cleaning_plan["outliers"]["method"] == "mad"
    assert state.cleaning_plan["balancing"]["strategy"] == "smote"
    assert "jaipur" in state.canonical_lists["city"]


def test_orchestrator_rejects_bad_target_immediately():
    state = RunState(run_id="r3", target="nope", df=make_messy(120))
    orchestrator.run_phase1a(state, Path("runs/test_rej"), run_profile=False)

    assert state.status == "rejected"
    assert "not found" in (state.error or "")
