import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from app import main
from app.agents import cleaning_agent, llm_tools
from sample_data import make_messy


def _tool_llm(tool_calls: list[dict], content: str = ""):
    """Build a minimal fake LLM implementing bind_tools() for deterministic tool-call tests."""
    return SimpleNamespace(
        bind_tools=lambda tools: SimpleNamespace(
            invoke=lambda _prompt: SimpleNamespace(tool_calls=tool_calls, content=content)
        )
    )


def test_hitl1_no_smote_and_revision_locking_offline(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("TAVILY_API_KEY", "")
    df = make_messy(80)
    q = {"score": 72, "warnings": ["outliers"], "breakdown": {"outlier_columns": {"income": 3}, "duplicate_rows": 1, "imbalance_ratio": 3.0}}

    p1, _ = cleaning_agent.build_cleaning_plan(
        df, q, target="churn", problem_type="classification", goal="Predict churn, use SMOTE"
    )
    assert p1["outliers"]["method"] == "iqr"
    assert p1["balancing"]["strategy"] == "smote"

    # Revising with "no SMOTE" must set balancing='none' and preserve outlier='iqr'
    p2, _ = cleaning_agent.build_cleaning_plan(
        df, q, target="churn", problem_type="classification", goal="Predict churn",
        revision_notes=["use SMOTE", "no SMOTE"], current_plan=p1,
    )
    assert p2["balancing"]["strategy"] == "none"
    assert p2["outliers"]["method"] == "iqr"

    # Revising with MAD later must preserve balancing='none'
    p3, _ = cleaning_agent.build_cleaning_plan(
        df, q, target="churn", problem_type="classification", goal="Predict churn",
        revision_notes=["use SMOTE", "no SMOTE", "Switch outliers to MAD"], current_plan=p2,
    )
    assert p3["outliers"]["method"] == "mad"
    assert p3["balancing"]["strategy"] == "none"


def test_hitl1_feedback_routes_to_llm_bind_tools(monkeypatch):
    fake = _tool_llm([
        {"name": "set_balance_strategy", "args": {"strategy": "none", "reason": "User explicitly asked for no SMOTE."}},
    ])
    monkeypatch.setattr(llm_tools, "get_llm", lambda: fake)
    monkeypatch.setattr(llm_tools, "search_web_tavily", lambda *_a, **_kw: [])

    df = make_messy(80)
    q = {"score": 72, "warnings": [], "breakdown": {"outlier_columns": {"income": 2}, "duplicate_rows": 0, "imbalance_ratio": 3.0}}
    current = {
        "outliers": {"method": "iqr"},
        "balancing": {"strategy": "smote"},
        "feature_engineering": {"rare_label_encoding": False},
        "reasoning": "Initial plan.",
        "web_research": [],
    }
    plan, _ = cleaning_agent.build_cleaning_plan(
        df, q, target="churn", problem_type="classification", goal="Predict churn",
        revision_notes=["please don't use smote"], current_plan=current,
    )
    assert plan["balancing"]["strategy"] == "none"
    assert plan["outliers"]["method"] == "iqr"
    assert "no SMOTE" in plan["reasoning"]


def test_hitl2_feedback_routes_to_llm_bind_tools_for_retrain_and_model_pick(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "")
    # Start offline for initial Phase 1A + Phase 2
    monkeypatch.setattr(llm_tools, "get_llm", lambda: None)
    client = TestClient(main.app)
    csv = make_messy(120).to_csv(index=False)

    created = client.post(
        "/api/runs",
        files={"file": ("sample.csv", csv)},
        data={"target": "churn", "goal": "Predict customer churn, metric = F1"},
    ).json()
    rid = created["run_id"]
    client.post(f"/api/runs/{rid}/approve", json={"apply_transforms": True})
    trained = client.post(f"/api/runs/{rid}/train", json={"n_trials": 4, "target_threshold": 0.0}).json()
    assert trained["status"] == "waiting_deploy_approval"

    # 1. HITL #2 feedback routed to LLM bind_tools -> retrain with ROC-AUC and restricted models
    retrain_llm = _tool_llm([
        {"name": "set_target_metric", "args": {"metric": "roc_auc", "target_threshold": 0.5, "reason": "Switch metric to ROC-AUC."}},
        {"name": "select_candidate_models", "args": {"models": ["LogisticRegression", "RandomForestClassifier"], "reason": "Compare LR and RF only."}},
        {"name": "set_tuning_budget", "args": {"n_trials": 4, "top_k": 2, "reason": "Run 4 trials."}},
    ])
    monkeypatch.setattr(llm_tools, "get_llm", lambda: retrain_llm)
    revised = client.post(
        f"/api/runs/{rid}/deploy-request-changes",
        json={"feedback": "Use ROC-AUC and compare only LogisticRegression and RandomForestClassifier", "n_trials": 16},
    ).json()
    assert revised["status"] == "waiting_deploy_approval"
    assert revised["target_metric"] == "roc_auc"
    assert {r["model_name"] for r in revised["leaderboard"]} == {"LogisticRegression", "RandomForestClassifier"}

    # 2. HITL #2 feedback routed to LLM bind_tools -> direct pick from leaderboard without retraining
    pick_llm = _tool_llm([
        {"name": "pick_leaderboard_model", "args": {"model_name": "LogisticRegression", "reason": "User asked to pick LogisticRegression directly."}},
    ])
    monkeypatch.setattr(llm_tools, "get_llm", lambda: pick_llm)
    picked = client.post(
        f"/api/runs/{rid}/deploy-request-changes",
        json={"feedback": "Switch to LogisticRegression from the leaderboard", "n_trials": 16},
    ).json()
    assert picked["status"] == "waiting_deploy_approval"
    assert picked["best_model_name"] == "LogisticRegression"
