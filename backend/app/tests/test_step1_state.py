import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.state import RunState


def test_run_state_phase1a_fields_and_events():
    state = RunState(run_id="abc123", target="churn", goal="Predict churn, metric = F1")
    state.problem_type = "classification"
    state.add_event("validate", "Schema passed", status="done")

    assert state.events[0]["step"] == "validate"
    assert state.events[0]["message"] == "Schema passed"
    assert "[validate] Schema passed" in state.log

    view = state.to_view()
    assert view["goal"] == "Predict churn, metric = F1"
    assert view["problem_type"] == "classification"
    assert "df" not in view
