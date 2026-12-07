import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from app import main
from app.agents import llm_tools
from sample_data import make_messy


def _tool_llm(tool_calls: list[dict], content: str = ""):
    """Build a minimal fake LLM implementing bind_tools() for deterministic tool-call tests."""
    return SimpleNamespace(
        bind_tools=lambda tools: SimpleNamespace(
            invoke=lambda _prompt: SimpleNamespace(tool_calls=tool_calls, content=content)
        )
    )


def test_hitl2_feedback_routes_to_llm_bind_tools_for_retrain_and_model_pick(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "")
    monkeypatch.setattr(llm_tools, "get_llm", lambda: None)
    client = TestClient(main.app)
    csv = make_messy(120).to_csv(index=False)

    created = client.post(
        "/api/runs",
        files={"file": ("sample.csv", csv)},
        data={"target": "churn", "goal": "Predict customer churn, metric = F1"},
    ).json()
    rid = created["run_id"]
    trained = client.post(f"/api/runs/{rid}/train", json={"n_trials": 4, "target_threshold": 0.0}).json()
    assert trained["status"] == "waiting_deploy_approval"

    # 1. Feedback routed to LLM bind_tools -> retrain with ROC-AUC and restricted models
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

    # 2. Feedback routed to LLM bind_tools -> direct pick from leaderboard without retraining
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

    # 3. Unsupported feedback -> Tavily advisory fallback without retraining
    monkeypatch.setattr(llm_tools, "get_llm", lambda: None)
    monkeypatch.setattr(
        llm_tools,
        "search_web_tavily",
        lambda *_a, **_kw: [{"title": "Boosting Guide", "url": "https://example.com", "content": "Use HistGradientBoosting or XGBoost for tabular data."}],
    )
    adv = client.post(
        f"/api/runs/{rid}/deploy-request-changes",
        json={"feedback": "use CatBoost instead"},
    ).json()
    assert adv["status"] == "waiting_deploy_approval"
    assert "Tavily guidance" in adv["reasoning"]
    assert len(adv["web_research"]) >= 1
    assert adv["best_model_name"] == "LogisticRegression"
