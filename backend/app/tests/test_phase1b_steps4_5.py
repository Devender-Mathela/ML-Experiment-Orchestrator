import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import app
from app.pipeline import validation
from sample_data import make_messy


def test_validate_transformed_rejects_nan_and_column_mismatch():
    tr = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    te_nan = pd.DataFrame({"a": [1.0, np.nan], "b": [3.0, 4.0]})
    with pytest.raises(Exception):
        validation.validate_transformed(tr, te_nan)

    te_diff = pd.DataFrame({"a": [1.0, 2.0], "c": [3.0, 4.0]})
    with pytest.raises(ValueError, match="columns do not match"):
        validation.validate_transformed(tr, te_diff)


def test_phase1b_approve_creates_artifacts_and_download_endpoints():
    client = TestClient(app)
    csv = make_messy(120).to_csv(index=False)

    created = client.post(
        "/api/runs",
        files={"file": ("messy.csv", csv)},
        data={"target": "churn", "goal": "Predict churn with SMOTE"},
    ).json()
    rid = created["run_id"]
    assert created["status"] == "waiting_approval"

    # Default UI behavior: apply_transforms=True, train_baseline=False
    done = client.post(f"/api/runs/{rid}/approve", json={}).json()
    assert done["status"] == "done"
    assert done["metrics"] == {}
    assert done["post_validation"]["passed"] is True
    assert done["post_validation"]["null_count"] == 0
    assert done["split_info"]["balance_strategy"] == "smote"

    # Verify downloadable artifacts
    for name in ("X_train_ready", "X_test_ready", "y_train", "y_test", "prep_pipeline", "run_log"):
        dl = client.get(f"/api/runs/{rid}/download/{name}")
        assert dl.status_code == 200
        assert len(dl.content) > 0

    run_log = json.loads(client.get(f"/api/runs/{rid}/download/run_log").text)
    assert run_log["post_validation"]["passed"] is True
    assert "scikit-learn" in run_log["versions"]

    assert client.get(f"/api/runs/{rid}/download/does_not_exist").status_code == 404
