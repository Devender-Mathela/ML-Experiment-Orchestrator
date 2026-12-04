import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from app.main import app
from app.pipeline import cleaning, modeling
from sample_data import make_messy


def test_rapidfuzz_fixes_typos():
    s = pd.Series(["Delhi"] * 10 + ["Mumbai"] * 8 + ["delhi ", "Dehli", "Mumbay"])
    canon = cleaning.suggest_canonical(s)
    assert canon == ["delhi", "mumbai"]
    assert set(cleaning.map_to_canonical(s, canon).unique()) == {"delhi", "mumbai"}


def test_leakage_pipeline_learns_only_from_train():
    """The outlier caps and imputer must come from TRAIN rows only."""
    df = make_messy()
    df["city"] = cleaning.basic_clean(df["city"]).astype(object)
    df = cleaning.drop_duplicates(df)
    X_tr, X_te, y_tr, y_te = modeling.split(df, "churn")

    pipe = modeling.build_pipeline(X_tr).fit(X_tr, y_tr)
    caps = pipe.named_steps["prep"].named_transformers_["num"].named_steps["winsorizer"].right_tail_caps_

    # 1) caps equal the IQR rule computed on train alone
    q1, q3 = X_tr["income"].quantile([0.25, 0.75])
    assert np.isclose(caps["income"], q3 + 1.5 * (q3 - q1))

    # 2) making the TEST data crazy must not change anything that was learned
    X_te_bad = X_te.copy()
    X_te_bad["income"] = 10_000_000
    pipe2 = modeling.build_pipeline(X_tr).fit(X_tr, y_tr)
    caps2 = pipe2.named_steps["prep"].named_transformers_["num"].named_steps["winsorizer"].right_tail_caps_
    assert caps == caps2
    pipe2.predict_proba(X_te_bad)  # only transforms, never refits
    assert pipe2.named_steps["prep"].named_transformers_["num"].named_steps["winsorizer"].right_tail_caps_ == caps


def test_full_api_flow():
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    csv = make_messy().to_csv(index=False)
    r = client.post("/api/runs", files={"file": ("d.csv", csv)}, data={"target": "churn"}).json()
    assert r["status"] == "waiting_approval", r
    assert r["plan"]["suggested_cities"][:3] == ["delhi", "mumbai", "pune"]
    done = client.post(f"/api/runs/{r['run_id']}/approve", json={"train_baseline": True}).json()
    assert done["status"] == "done", done
    assert done["metrics"]["roc_auc"] > 0.6
    print(done["metrics"])


def test_bad_target_fails_cleanly():
    client = TestClient(app)
    r = client.post("/api/runs", files={"file": ("d.csv", make_messy().to_csv(index=False))},
                    data={"target": "nope"}).json()
    assert r["status"] in {"failed", "rejected"}
