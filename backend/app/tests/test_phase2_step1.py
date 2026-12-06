import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline import validation
from app.state import RunState


def test_run_state_phase2_fields_and_view():
    state = RunState(run_id="p2", target="churn", problem_type="classification")
    state.target_metric = "f1"
    state.target_threshold = 0.7
    state.retry_count = 1
    state.best_model_name = "XGBClassifier"
    view = state.to_view()

    assert view["target_metric"] == "f1"
    assert view["target_threshold"] == 0.7
    assert view["retry_count"] == 1
    assert view["best_model_name"] == "XGBClassifier"
    assert view["deploy_approved"] is False


def test_validate_training_ready_checks_post_validation_and_artifacts(tmp_path):
    state = RunState(run_id="p2r", target="churn", problem_type="classification")
    with pytest.raises(ValueError, match="post-validation"):
        validation.validate_training_ready(state)

    state.post_validation = {"passed": True}
    with pytest.raises(ValueError, match="missing Phase 1B artifact"):
        validation.validate_training_ready(state)

    for key in ("train_raw", "test_raw", "X_train_ready", "X_test_ready", "prep_pipeline", "y_train", "y_test"):
        p = tmp_path / f"{key}.dat"
        p.write_text("ok", encoding="utf-8")
        state.artifacts[key] = str(p)

    assert validation.validate_training_ready(state) == "classification"
