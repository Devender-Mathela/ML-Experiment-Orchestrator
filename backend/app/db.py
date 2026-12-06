"""Persistence layer: Postgres RunState storage + LangGraph checkpointer (with clean local fallback)."""
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy import Column, DateTime, MetaData, String, Table, Text, create_engine, select
from app import config
from app.state import RunState

_METADATA = MetaData()
_RUNS_TABLE = Table(
    "orchestrator_runs",
    _METADATA,
    Column("run_id", String(64), primary_key=True),
    Column("status", String(64), nullable=False),
    Column("problem_type", String(64), nullable=True),
    Column("goal", Text, nullable=False, default=""),
    Column("target", String(128), nullable=True),
    Column("state_json", Text, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

_MEMORY_SAVER = MemorySaver()
_ENGINES: dict[str, Any] = {}


def _get_engine(db_url: Optional[str] = None):
    url = config.sqlalchemy_database_url(db_url)
    if not url:
        return None
    if url not in _ENGINES:
        eng = create_engine(url, pool_pre_ping=True)
        _METADATA.create_all(eng)
        _ENGINES[url] = eng
    return _ENGINES[url]


def save_run(state: RunState, db_url: Optional[str] = None) -> bool:
    """Persist RunState to SQLAlchemy/Postgres if configured; returns True when persisted."""
    eng = _get_engine(db_url)
    if eng is None:
        return False

    payload = json.dumps(state.to_view())
    now = datetime.now(timezone.utc)
    with eng.begin() as conn:
        exists = conn.execute(select(_RUNS_TABLE.c.run_id).where(_RUNS_TABLE.c.run_id == state.run_id)).first()
        values = {
            "status": state.status,
            "problem_type": state.problem_type,
            "goal": state.goal or "",
            "target": state.target,
            "state_json": payload,
            "updated_at": now,
        }
        if exists:
            conn.execute(_RUNS_TABLE.update().where(_RUNS_TABLE.c.run_id == state.run_id).values(**values))
        else:
            conn.execute(_RUNS_TABLE.insert().values(run_id=state.run_id, **values))
    return True


def load_run(run_id: str, db_url: Optional[str] = None) -> Optional[RunState]:
    """Rehydrate a RunState from Postgres/SQLAlchemy (including raw CSV DataFrame if saved)."""
    eng = _get_engine(db_url)
    if eng is None:
        return None
    with eng.connect() as conn:
        row = conn.execute(select(_RUNS_TABLE.c.state_json).where(_RUNS_TABLE.c.run_id == run_id)).first()
    if not row:
        return None

    data = json.loads(row[0])
    state = RunState(run_id=data["run_id"], target=data.get("target"), goal=data.get("goal", ""))
    for field_name in (
        "problem_type", "status", "plan", "quality_report", "cleaning_plan",
        "canonical_lists", "revision_notes", "clean_diff", "split_info",
        "post_validation", "model_plan", "target_metric", "target_threshold",
        "leaderboard", "best_model_name", "best_params", "test_metrics",
        "retry_count", "shap_summary", "insights_report", "mlflow_run_id",
        "deploy_approved", "reasoning", "web_research", "events", "metrics",
        "log", "error", "artifacts",
    ):
        if field_name in data and data[field_name] is not None:
            setattr(state, field_name, data[field_name])

    raw_csv = state.artifacts.get("raw_csv")
    if raw_csv and Path(raw_csv).exists():
        state.df = pd.read_csv(raw_csv)
    return state


def list_runs(limit: int = 20, db_url: Optional[str] = None) -> list[dict[str, Any]]:
    """Return recent run summaries from Postgres/SQLAlchemy ordered newest-first."""
    eng = _get_engine(db_url)
    if eng is None:
        return []
    with eng.connect() as conn:
        rows = conn.execute(
            select(
                _RUNS_TABLE.c.run_id,
                _RUNS_TABLE.c.status,
                _RUNS_TABLE.c.problem_type,
                _RUNS_TABLE.c.goal,
                _RUNS_TABLE.c.target,
                _RUNS_TABLE.c.updated_at,
            )
            .order_by(_RUNS_TABLE.c.updated_at.desc())
            .limit(limit)
        ).all()
    return [
        {
            "run_id": r[0],
            "status": r[1],
            "problem_type": r[2],
            "goal": r[3],
            "target": r[4],
            "updated_at": r[5].isoformat() if r[5] else None,
        }
        for r in rows
    ]


@contextmanager
def open_checkpointer(db_url: Optional[str] = None):
    """Yield PostgresSaver when DATABASE_URL is PostgreSQL, else the shared MemorySaver."""
    raw_url = (db_url if db_url is not None else config.database_url()).strip()
    if raw_url.startswith("postgresql"):
        from langgraph.checkpoint.postgres import PostgresSaver
        pg_uri = raw_url.replace("postgresql+psycopg://", "postgresql://", 1)
        with PostgresSaver.from_conn_string(pg_uri) as cp:
            cp.setup()
            yield cp
        return
    yield _MEMORY_SAVER
