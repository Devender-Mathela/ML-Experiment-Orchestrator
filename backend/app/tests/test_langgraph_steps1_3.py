import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.memory import MemorySaver
from app import config, db
from app.agents import insights_agent, llm_tools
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
    state.status = "ready"
    state.problem_type = "classification"
    state.artifacts["raw_csv"] = str(raw_csv)

    assert db.save_run(state, db_url=db_uri) is True
    loaded = db.load_run("db1", db_url=db_uri)
    assert loaded is not None
    assert loaded.status == "ready"
    assert loaded.df is not None and len(loaded.df) == len(df)

    history = db.list_runs(db_url=db_uri)
    assert len(history) == 1 and history[0]["run_id"] == "db1"

    monkeypatch.setenv("DATABASE_URL", "")
    with db.open_checkpointer() as cp:
        assert isinstance(cp, MemorySaver)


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
