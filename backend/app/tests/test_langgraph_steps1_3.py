import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.memory import MemorySaver
from app import config, db
from app.agents import cleaning_agent, insights_agent, llm_tools
from app.state import RunState
from sample_data import make_messy


def test_config_and_offline_llm_tools(monkeypatch):
    assert config.sqlalchemy_database_url("postgresql://u:p@host:5432/db") == "postgresql+psycopg://u:p@host:5432/db"
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("TAVILY_API_KEY", "")
    assert llm_tools.get_llm() is None
    assert llm_tools.search_web_tavily("churn f1 best practices") == []


def test_db_save_load_list_and_memory_checkpointer(tmp_path, monkeypatch):
    db_uri = f"sqlite:///{(tmp_path / 'test_runs.db').as_posix()}"
    raw_csv = tmp_path / "raw.csv"
    df = make_messy(60)
    df.to_csv(raw_csv, index=False)

    state = RunState(run_id="db1", target="churn", goal="Predict churn", df=df)
    state.status = "waiting_approval"
    state.problem_type = "classification"
    state.reasoning = "Use IQR due to income spikes."
    state.artifacts["raw_csv"] = str(raw_csv)

    assert db.save_run(state, db_url=db_uri) is True
    loaded = db.load_run("db1", db_url=db_uri)
    assert loaded is not None
    assert loaded.status == "waiting_approval"
    assert loaded.reasoning == "Use IQR due to income spikes."
    assert loaded.df is not None and len(loaded.df) == len(df)

    history = db.list_runs(db_url=db_uri)
    assert len(history) == 1 and history[0]["run_id"] == "db1"

    monkeypatch.setenv("DATABASE_URL", "")
    with db.open_checkpointer() as cp:
        assert isinstance(cp, MemorySaver)


def test_cleaning_agent_uses_llm_and_tavily_with_revision_override(monkeypatch):
    fake_decision = cleaning_agent.CleaningDecision(
        outlier_method="mad",
        balance_strategy="smote",
        reasoning="MAD handles extreme income outliers and SMOTE balances minority churn.",
    )
    fake_llm = SimpleNamespace(with_structured_output=lambda _schema: SimpleNamespace(invoke=lambda _p: fake_decision))
    monkeypatch.setattr(llm_tools, "get_llm", lambda: fake_llm)
    monkeypatch.setattr(llm_tools, "search_web_tavily", lambda q, max_results=2: [
        {"title": "Churn Guide", "url": "https://example.com", "content": "Use SMOTE on train only."}
    ])

    df = make_messy(80)
    q = {"score": 70, "warnings": ["outliers"], "breakdown": {"outlier_columns": {"income": 3}, "duplicate_rows": 2, "imbalance_ratio": 3.0}}

    plan, _ = cleaning_agent.build_cleaning_plan(df, q, target="churn", problem_type="classification", goal="Predict churn")
    assert plan["outliers"]["method"] == "mad"
    assert plan["balancing"]["strategy"] == "smote"
    assert "MAD handles extreme" in plan["reasoning"]
    assert len(plan["web_research"]) == 1

    # Explicit human revision note still overrides LLM suggestion
    plan2, _ = cleaning_agent.build_cleaning_plan(
        df, q, target="churn", problem_type="classification", goal="Predict churn", revision_notes=["Switch back to IQR"]
    )
    assert plan2["outliers"]["method"] == "iqr"


def test_insights_agent_uses_llm_with_safe_fallback(monkeypatch):
    fake_llm = SimpleNamespace(invoke=lambda _p: SimpleNamespace(content="• Executive summary: XGBClassifier hit F1=0.81."))
    monkeypatch.setattr(llm_tools, "get_llm", lambda: fake_llm)

    report = insights_agent.generate_insights_report(
        "classification", "f1", "XGBClassifier", {"f1": 0.81},
        [{"stage": "baseline", "model_name": "LogisticRegression", "cv_score": 0.72}],
        {"method": "shap", "top_drivers": [{"feature": "income", "share_pct": 55.0}]},
        goal="Predict churn",
    )
    assert "Executive summary" in report
