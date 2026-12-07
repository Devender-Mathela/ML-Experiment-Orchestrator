"""Persistence layer: Postgres RunState, portable artifacts, persistent jobs/events, and LangGraph checkpointer."""
import base64
import json
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Optional

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy import Column, DateTime, Integer, MetaData, String, Table, Text, create_engine, select, text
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
_ARTIFACTS_TABLE = Table(
    "orchestrator_artifacts",
    _METADATA,
    Column("run_id", String(64), primary_key=True),
    Column("name", String(64), primary_key=True),
    Column("filename", String(128), nullable=False),
    Column("content_b64", Text, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)
_JOBS_TABLE = Table(
    "orchestrator_jobs",
    _METADATA,
    Column("job_id", String(64), primary_key=True),
    Column("run_id", String(64), nullable=False),
    Column("action", String(64), nullable=False),
    Column("status", String(32), nullable=False),
    Column("error", Text, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)
_EVENTS_TABLE = Table(
    "orchestrator_events",
    _METADATA,
    Column("event_id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(64), nullable=False),
    Column("job_id", String(64), nullable=True),
    Column("step", String(64), nullable=False),
    Column("message", Text, nullable=False),
    Column("status", String(32), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

_MEMORY_SAVER = MemorySaver()
_ENGINES: dict[str, Any] = {}
_SETUP_URIS: set[str] = set()
_LOCK = threading.Lock()
_MEM_JOBS: dict[str, dict[str, Any]] = {}
_MEM_EVENTS: dict[str, list[dict[str, Any]]] = {}


def _get_engine(db_url: Optional[str] = None):
    url = config.sqlalchemy_database_url(db_url)
    if not url:
        return None
    if url not in _ENGINES:
        eng = create_engine(url, pool_pre_ping=True, pool_recycle=300)
        _METADATA.create_all(eng)
        _ENGINES[url] = eng
    return _ENGINES[url]


def _default_run_dir(run_id: str) -> Path:
    from app.pipeline import runner
    d = runner.RUNS_DIR / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def db_status() -> dict[str, Any]:
    """Return actual DB & LangGraph checkpointer health so UI can warn if durability is off."""
    raw = config.database_url()
    configured = bool(raw)
    if not configured:
        return {
            "db_configured": False,
            "db_connected": False,
            "checkpointer": "MemorySaver",
            "tables_ready": False,
        }
    try:
        eng = _get_engine(raw)
        with eng.connect() as conn:
            conn.execute(text("SELECT 1")).scalar()
        cp_name = "PostgresSaver" if raw.startswith("postgresql") else "MemorySaver"
        return {
            "db_configured": True,
            "db_connected": True,
            "checkpointer": cp_name,
            "tables_ready": True,
        }
    except Exception:
        return {
            "db_configured": True,
            "db_connected": False,
            "checkpointer": "unavailable",
            "tables_ready": False,
        }


def _save_artifacts_db(eng, state: RunState) -> None:
    now = datetime.now(timezone.utc)
    with eng.begin() as conn:
        for key, raw_path in (state.artifacts or {}).items():
            if not raw_path:
                continue
            p = Path(str(raw_path))
            if not p.exists():
                p = _default_run_dir(state.run_id) / p.name
            if not p.exists() or not p.is_file():
                continue
            # Keep DB rows bounded (~12MB max per artifact) for safe Supabase free-tier storage
            raw_bytes = p.read_bytes()
            if len(raw_bytes) > 12 * 1024 * 1024:
                continue
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            exists = conn.execute(
                select(_ARTIFACTS_TABLE.c.run_id).where(
                    (_ARTIFACTS_TABLE.c.run_id == state.run_id) & (_ARTIFACTS_TABLE.c.name == key)
                )
            ).first()
            vals = {"filename": p.name, "content_b64": b64, "updated_at": now}
            if exists:
                conn.execute(
                    _ARTIFACTS_TABLE.update()
                    .where((_ARTIFACTS_TABLE.c.run_id == state.run_id) & (_ARTIFACTS_TABLE.c.name == key))
                    .values(**vals)
                )
            else:
                conn.execute(_ARTIFACTS_TABLE.insert().values(run_id=state.run_id, name=key, **vals))


def _restore_artifacts_db(eng, run_id: str, artifacts_map: dict[str, str], out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with eng.connect() as conn:
        rows = conn.execute(
            select(_ARTIFACTS_TABLE.c.name, _ARTIFACTS_TABLE.c.filename, _ARTIFACTS_TABLE.c.content_b64)
            .where(_ARTIFACTS_TABLE.c.run_id == run_id)
        ).all()
    restored: dict[str, str] = {}
    for name, fname, b64 in rows:
        dest = out_dir / fname
        if not dest.exists():
            dest.write_bytes(base64.b64decode(b64))
        restored[name] = str(dest)
    for k, val in (artifacts_map or {}).items():
        if k not in restored and val:
            candidate = Path(str(val))
            if not candidate.exists():
                candidate = out_dir / PurePosixPath(str(val).replace("\\", "/")).name
            if candidate.exists():
                restored[k] = str(candidate)
    return restored


def save_run(state: RunState, db_url: Optional[str] = None) -> bool:
    """Persist RunState (with portable artifact keys) and artifact blobs to Postgres if configured."""
    eng = _get_engine(db_url)
    if eng is None:
        return False

    view = state.to_view()
    # Store portable relative filenames in DB JSON so paths never depend on container host OS
    view["artifacts"] = {
        k: PurePosixPath(str(v).replace("\\", "/")).name
        for k, v in (state.artifacts or {}).items()
        if v
    }
    payload = json.dumps(view)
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
    _save_artifacts_db(eng, state)
    return True


def load_run(run_id: str, db_url: Optional[str] = None, out_dir: Optional[Path] = None) -> Optional[RunState]:
    """Rehydrate a RunState from Postgres (restoring missing disk artifacts, charts, and DataFrame)."""
    eng = _get_engine(db_url)
    if eng is None:
        return None
    with eng.connect() as conn:
        row = conn.execute(select(_RUNS_TABLE.c.state_json).where(_RUNS_TABLE.c.run_id == run_id)).first()
    if not row:
        return None

    data = json.loads(row[0])
    state = RunState(run_id=data["run_id"], client_id=data.get("client_id"), target=data.get("target"), goal=data.get("goal", ""))
    for field_name in (
        "client_id", "problem_type", "status", "plan", "revision_notes", "split_info",
        "model_plan", "target_metric", "target_threshold",
        "leaderboard", "best_model_name", "best_params", "val_metrics",
        "test_metrics", "holdout_evaluated", "evaluation_mode", "retry_count",
        "shap_summary", "insights_report", "val_charts", "eval_charts",
        "mlflow_run_id", "deploy_approved", "packaged", "reasoning",
        "web_research", "active_job_id", "events", "metrics", "log",
        "error", "artifacts",
    ):
        if field_name in data and data[field_name] is not None:
            setattr(state, field_name, data[field_name])

    target_dir = out_dir or _default_run_dir(run_id)
    state.artifacts = _restore_artifacts_db(eng, run_id, state.artifacts, target_dir)
    if not state.log and state.events:
        state.log = [f"[{e['step']}] {e['message']}" for e in state.events]

    raw_csv = state.artifacts.get("raw_csv")
    if raw_csv and Path(raw_csv).exists():
        state.df = pd.read_csv(raw_csv)
    return state


def list_runs(limit: int = 20, db_url: Optional[str] = None, client_id: Optional[str] = None) -> list[dict[str, Any]]:
    """Return recent run summaries from Postgres ordered newest-first (optionally scoped by client_id)."""
    eng = _get_engine(db_url)
    if eng is None:
        return []
    fetch_limit = max(limit * 5, 100) if client_id else limit
    with eng.connect() as conn:
        rows = conn.execute(
            select(
                _RUNS_TABLE.c.run_id,
                _RUNS_TABLE.c.status,
                _RUNS_TABLE.c.problem_type,
                _RUNS_TABLE.c.goal,
                _RUNS_TABLE.c.target,
                _RUNS_TABLE.c.updated_at,
                _RUNS_TABLE.c.state_json,
            )
            .order_by(_RUNS_TABLE.c.updated_at.desc())
            .limit(fetch_limit)
        ).all()
    out: list[dict[str, Any]] = []
    for r in rows:
        if client_id:
            try:
                owner = json.loads(r[6] or "{}").get("client_id")
            except Exception:
                owner = None
            if owner != client_id:
                continue
        out.append({
            "run_id": r[0],
            "status": r[1],
            "problem_type": r[2],
            "goal": r[3],
            "target": r[4],
            "updated_at": r[5].isoformat() if r[5] else None,
        })
        if len(out) >= limit:
            break
    return out


def create_job(run_id: str, action: str, db_url: Optional[str] = None) -> dict[str, Any]:
    """Create a persistent job record before launching async background work."""
    job_id = uuid.uuid4().hex[:12]
    now = datetime.now(timezone.utc)
    rec = {"job_id": job_id, "run_id": run_id, "action": action, "status": "running", "error": None, "updated_at": now.isoformat()}
    eng = _get_engine(db_url)
    if eng is None:
        with _LOCK:
            _MEM_JOBS[job_id] = rec
        return rec
    with eng.begin() as conn:
        conn.execute(_JOBS_TABLE.insert().values(
            job_id=job_id, run_id=run_id, action=action, status="running", error=None, created_at=now, updated_at=now
        ))
    return rec


def finish_job(job_id: str, status: str, error: Optional[str] = None, db_url: Optional[str] = None) -> None:
    now = datetime.now(timezone.utc)
    eng = _get_engine(db_url)
    if eng is None:
        with _LOCK:
            if job_id in _MEM_JOBS:
                _MEM_JOBS[job_id].update({"status": status, "error": error, "updated_at": now.isoformat()})
        return
    with eng.begin() as conn:
        conn.execute(
            _JOBS_TABLE.update().where(_JOBS_TABLE.c.job_id == job_id).values(status=status, error=error, updated_at=now)
        )


def get_active_job(run_id: str, db_url: Optional[str] = None) -> Optional[dict[str, Any]]:
    eng = _get_engine(db_url)
    if eng is None:
        with _LOCK:
            for j in reversed(list(_MEM_JOBS.values())):
                if j["run_id"] == run_id and j["status"] == "running":
                    return dict(j)
        return None
    with eng.connect() as conn:
        row = conn.execute(
            select(_JOBS_TABLE.c.job_id, _JOBS_TABLE.c.run_id, _JOBS_TABLE.c.action, _JOBS_TABLE.c.status, _JOBS_TABLE.c.error, _JOBS_TABLE.c.updated_at)
            .where((_JOBS_TABLE.c.run_id == run_id) & (_JOBS_TABLE.c.status == "running"))
            .order_by(_JOBS_TABLE.c.created_at.desc())
            .limit(1)
        ).first()
    if not row:
        return None
    return {"job_id": row[0], "run_id": row[1], "action": row[2], "status": row[3], "error": row[4], "updated_at": row[5].isoformat() if row[5] else None}


def get_job(job_id: str, db_url: Optional[str] = None) -> Optional[dict[str, Any]]:
    eng = _get_engine(db_url)
    if eng is None:
        with _LOCK:
            return dict(_MEM_JOBS[job_id]) if job_id in _MEM_JOBS else None
    with eng.connect() as conn:
        row = conn.execute(
            select(_JOBS_TABLE.c.job_id, _JOBS_TABLE.c.run_id, _JOBS_TABLE.c.action, _JOBS_TABLE.c.status, _JOBS_TABLE.c.error, _JOBS_TABLE.c.updated_at)
            .where(_JOBS_TABLE.c.job_id == job_id)
        ).first()
    if not row:
        return None
    return {"job_id": row[0], "run_id": row[1], "action": row[2], "status": row[3], "error": row[4], "updated_at": row[5].isoformat() if row[5] else None}


def append_event(run_id: str, step: str, message: str, status: str = "info", job_id: Optional[str] = None, db_url: Optional[str] = None) -> dict[str, Any]:
    """Append a monotonically indexed event for replayable SSE reconnects."""
    now = datetime.now(timezone.utc)
    eng = _get_engine(db_url)
    if eng is None:
        with _LOCK:
            ev_list = _MEM_EVENTS.setdefault(run_id, [])
            ev = {
                "event_id": len(ev_list) + 1,
                "run_id": run_id,
                "job_id": job_id,
                "step": step,
                "message": message,
                "status": status,
                "timestamp": now.isoformat(),
            }
            ev_list.append(ev)
            return ev
    with eng.begin() as conn:
        res = conn.execute(
            _EVENTS_TABLE.insert().values(
                run_id=run_id, job_id=job_id, step=step, message=message, status=status, created_at=now
            )
        )
        ev_id = int(res.inserted_primary_key[0]) if res.inserted_primary_key else 0
    return {
        "event_id": ev_id,
        "run_id": run_id,
        "job_id": job_id,
        "step": step,
        "message": message,
        "status": status,
        "timestamp": now.isoformat(),
    }


def list_events(run_id: str, after_id: int = 0, db_url: Optional[str] = None) -> list[dict[str, Any]]:
    eng = _get_engine(db_url)
    if eng is None:
        with _LOCK:
            return [dict(e) for e in _MEM_EVENTS.get(run_id, []) if int(e.get("event_id", 0)) > after_id]
    with eng.connect() as conn:
        rows = conn.execute(
            select(_EVENTS_TABLE.c.event_id, _EVENTS_TABLE.c.job_id, _EVENTS_TABLE.c.step, _EVENTS_TABLE.c.message, _EVENTS_TABLE.c.status, _EVENTS_TABLE.c.created_at)
            .where((_EVENTS_TABLE.c.run_id == run_id) & (_EVENTS_TABLE.c.event_id > after_id))
            .order_by(_EVENTS_TABLE.c.event_id.asc())
        ).all()
    return [
        {
            "event_id": r[0],
            "run_id": run_id,
            "job_id": r[1],
            "step": r[2],
            "message": r[3],
            "status": r[4],
            "timestamp": r[5].isoformat() if r[5] else None,
        }
        for r in rows
    ]


@contextmanager
def open_checkpointer(db_url: Optional[str] = None):
    """Yield PostgresSaver when DATABASE_URL is PostgreSQL, else the shared MemorySaver."""
    raw_url = config.database_url() if db_url is None else db_url.strip()
    if raw_url.startswith("postgres://"):
        raw_url = "postgresql://" + raw_url[len("postgres://"):]
    if raw_url.startswith("postgresql"):
        from langgraph.checkpoint.postgres import PostgresSaver
        pg_uri = raw_url.replace("postgresql+psycopg://", "postgresql://", 1)
        with PostgresSaver.from_conn_string(pg_uri) as cp:
            if pg_uri not in _SETUP_URIS:
                cp.setup()
                _SETUP_URIS.add(pg_uri)
            yield cp
        return
    yield _MEMORY_SAVER
