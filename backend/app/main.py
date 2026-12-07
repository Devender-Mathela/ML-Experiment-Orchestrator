"""FastAPI app for the Pure ML Experiment Orchestrator. Run: uvicorn app.main:app --reload (from backend/)"""
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import joblib
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import db
from app.agents import orchestrator
from app.pipeline import runner, validation
from app.state import RunState

app = FastAPI(title="ML Experiment Orchestrator - LangGraph + Postgres")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://ml-experiment-orchestrator-frontend.vercel.app",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ],
    allow_origin_regex=r"^https://ml-experiment-orchestrator-frontend-[a-z0-9-]+\.vercel\.app$",
    allow_methods=["*"],
    allow_headers=["*"],
)

RUNS: dict[str, RunState] = {}
_WORKER_POOL = ThreadPoolExecutor(max_workers=2)
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception):
    """Ensure unexpected errors return sanitized JSON inside CORSMiddleware (never CORS-less 500s)."""
    return JSONResponse(status_code=500, content={"detail": f"Internal server error: {type(exc).__name__}"})


class TrainRequest(BaseModel):
    target_metric: str | None = None
    target_threshold: float | None = None
    n_trials: int = 12
    selected_models: list[str] | None = None


class DeployRevisionRequest(BaseModel):
    feedback: str = ""
    target_metric: str | None = None
    target_threshold: float | None = None
    n_trials: int = 16
    selected_models: list[str] | None = None


class SelectModelRequest(BaseModel):
    entry_id: str


class PredictRequest(BaseModel):
    record: dict[str, Any]


DOWNLOADABLE_ARTIFACTS = {
    "train_raw",
    "test_raw",
    "best_model",
    "full_model",
    "run_log",
}


def _get(run_id: str) -> RunState:
    if run_id not in RUNS:
        loaded = db.load_run(run_id)
        if loaded is not None:
            RUNS[run_id] = loaded
    if run_id not in RUNS:
        raise HTTPException(404, "run not found")
    return RUNS[run_id]


def _launch_job(state: RunState, action: str, fn) -> dict[str, Any]:
    active = db.get_active_job(state.run_id)
    if active:
        raise HTTPException(409, f"Job '{active['action']}' ({active['job_id']}) is already running for this run.")
    job = db.create_job(state.run_id, action)
    state.active_job_id = job["job_id"]
    state.add_event(action, f"Started {action} job ({job['job_id']})...", status="info")
    db.append_event(state.run_id, action, f"Started {action} job ({job['job_id']})...", status="info", job_id=job["job_id"])
    db.save_run(state)

    def _worker():
        try:
            fn()
            state.active_job_id = None
            db.save_run(state)
            db.finish_job(job["job_id"], "succeeded")
        except Exception as exc:
            state.error = str(exc)
            state.active_job_id = None
            state.add_event("failed", f"{action} failed: {exc}", status="error")
            db.append_event(state.run_id, "failed", f"{action} failed: {exc}", status="error", job_id=job["job_id"])
            db.save_run(state)
            db.finish_job(job["job_id"], "failed", error=str(exc))

    _WORKER_POOL.submit(_worker)
    return {"job_id": job["job_id"], "run_id": state.run_id, "action": action, "status": "running"}


@app.get("/health")
def health():
    return {"status": "ok", **db.db_status()}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    return job


@app.get("/api/runs")
def list_all_runs(client_id: Optional[str] = Query(None)):
    """Return recent run history from Postgres (or in-memory fallback), scoped to client_id when provided."""
    cid = client_id.strip()[:80] if client_id and client_id.strip() else None
    if db.db_status().get("db_configured"):
        return db.list_runs(client_id=cid)
    return [
        {
            "run_id": s.run_id,
            "status": s.status,
            "problem_type": s.problem_type,
            "goal": s.goal,
            "target": s.target,
            "updated_at": None,
        }
        for s in reversed(list(RUNS.values()))
        if not cid or s.client_id == cid
    ]


@app.post("/api/runs")
async def create_run(
    file: UploadFile = File(...),
    target: Optional[str] = Form(None),
    goal: str = Form(""),
    client_id: Optional[str] = Form(None),
    auto_train: bool = Form(False),
    target_metric: Optional[str] = Form(None),
    target_threshold: Optional[float] = Form(None),
    n_trials: int = Form(12),
    async_run: bool = Query(False),
):
    """Upload a CSV + optional target/goal. Validates and splits into train_raw/test_raw (or auto-trains)."""
    run_id = uuid.uuid4().hex[:8]
    clean_target = target.strip() if target and target.strip() else None
    clean_goal = (goal or "").strip()[:500]
    clean_client = client_id.strip()[:80] if client_id and client_id.strip() else None
    raw = await file.read()
    try:
        df = validation.validate_csv_bytes(raw, filename=file.filename)
    except ValueError as exc:
        state = RunState(run_id=run_id, client_id=clean_client, target=clean_target, goal=clean_goal, status="rejected", error=str(exc))
        state.add_event("rejected", f"Run rejected: {exc}", status="error")
        RUNS[run_id] = state
        db.save_run(state)
        return state.to_view()

    state = RunState(run_id=run_id, client_id=clean_client, target=clean_target, goal=clean_goal, df=df, status="uploading")
    RUNS[run_id] = state
    fn = lambda: orchestrator.create_and_split(
        state,
        runner.run_dir(state),
        auto_train=auto_train,
        target_metric=(target_metric.strip() if target_metric and target_metric.strip() else None),
        target_threshold=target_threshold,
        n_trials=n_trials,
    )
    if async_run:
        return _launch_job(state, "upload_split", fn)
    fn()
    return state.to_view()


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    return _get(run_id).to_view()


@app.get("/api/runs/{run_id}/events")
def stream_events(
    run_id: str,
    after_id: int = Query(0),
    last_event_id: Optional[str] = Header(None, alias="Last-Event-ID"),
):
    """Stream recorded timeline events as replayable Server-Sent Events (SSE)."""
    state = _get(run_id)
    cursor = after_id
    if last_event_id and str(last_event_id).isdigit():
        cursor = max(cursor, int(last_event_id))

    def event_stream():
        nonlocal cursor
        persisted = db.list_events(run_id, after_id=cursor)
        if persisted:
            for ev in persisted:
                cursor = max(cursor, int(ev["event_id"]))
                yield f"id: {ev['event_id']}\ndata: {json.dumps(ev)}\n\n"
        elif cursor == 0:
            for idx, ev in enumerate(state.events, start=1):
                yield f"id: {idx}\ndata: {json.dumps(ev)}\n\n"

        deadline = time.monotonic() + 120.0
        while db.get_active_job(run_id) is not None and time.monotonic() < deadline:
            time.sleep(0.4)
            new_events = db.list_events(run_id, after_id=cursor)
            for ev in new_events:
                cursor = max(cursor, int(ev["event_id"]))
                yield f"id: {ev['event_id']}\ndata: {json.dumps(ev)}\n\n"

        final_new = db.list_events(run_id, after_id=cursor)
        for ev in final_new:
            cursor = max(cursor, int(ev["event_id"]))
            yield f"id: {ev['event_id']}\ndata: {json.dumps(ev)}\n\n"
        yield "event: end\ndata: {}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/runs/{run_id}/train")
def train_models(run_id: str, body: TrainRequest, async_run: bool = Query(False)):
    """Run benchmark, Optuna tuning, OOF validation retry loop, SHAP insights, and MLflow logging."""
    state = _get(run_id)
    try:
        validation.validate_training_ready(state)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if state.status != "ready":
        raise HTTPException(409, f"cannot start training while status is '{state.status}'")

    if async_run:
        return _launch_job(
            state, "train",
            lambda: orchestrator.start_training(
                state, runner.run_dir(state),
                target_metric=body.target_metric,
                target_threshold=body.target_threshold,
                n_trials=body.n_trials,
                selected_models=body.selected_models,
            ),
        )
    try:
        orchestrator.start_training(
            state,
            runner.run_dir(state),
            target_metric=body.target_metric,
            target_threshold=body.target_threshold,
            n_trials=body.n_trials,
            selected_models=body.selected_models,
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return state.to_view()


@app.get("/api/runs/{run_id}/leaderboard")
def get_leaderboard(run_id: str):
    """Return CV leaderboard, OOF validation metrics, and final holdout test metrics (after lock)."""
    state = _get(run_id)
    if not state.leaderboard:
        raise HTTPException(404, "leaderboard not available")
    return {
        "leaderboard": state.leaderboard,
        "best_model_name": state.best_model_name,
        "best_params": state.best_params,
        "target_metric": state.target_metric,
        "val_metrics": state.val_metrics,
        "test_metrics": state.test_metrics,
        "holdout_evaluated": state.holdout_evaluated,
        "evaluation_mode": state.evaluation_mode,
        "retry_count": state.retry_count,
    }


@app.get("/api/runs/{run_id}/insights")
def get_insights(run_id: str):
    """Return SHAP attributions, validation/holdout Plotly charts, and plain-English report."""
    state = _get(run_id)
    if not state.insights_report:
        raise HTTPException(404, "insights not available")
    return {
        "shap_summary": state.shap_summary,
        "insights_report": state.insights_report,
        "val_charts": state.val_charts,
        "eval_charts": state.eval_charts,
        "mlflow_run_id": state.mlflow_run_id,
        "evaluation_mode": state.evaluation_mode,
    }


@app.post("/api/runs/{run_id}/select-model")
def select_leaderboard_model(run_id: str, body: SelectModelRequest):
    """Manually pick a candidate by entry_id from the leaderboard on validation metrics before holdout lock."""
    state = _get(run_id)
    try:
        orchestrator.select_model(state, runner.run_dir(state), entry_id=body.entry_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return state.to_view()


@app.post("/api/runs/{run_id}/deploy-request-changes")
def deploy_request_changes(run_id: str, body: DeployRevisionRequest, async_run: bool = Query(False)):
    """Retrain or switch candidate on validation splits via natural language feedback or typed settings."""
    state = _get(run_id)
    if state.status not in {"waiting_deploy_approval", "packaged"}:
        raise HTTPException(409, f"cannot revise training while status is '{state.status}'")
    if async_run:
        return _launch_job(
            state, "revise",
            lambda: orchestrator.revise_phase2(
                state, runner.run_dir(state),
                feedback=body.feedback,
                target_metric=body.target_metric,
                target_threshold=body.target_threshold,
                n_trials=body.n_trials,
                selected_models=body.selected_models,
            ),
        )
    try:
        orchestrator.revise_phase2(
            state,
            runner.run_dir(state),
            feedback=body.feedback,
            target_metric=body.target_metric,
            target_threshold=body.target_threshold,
            n_trials=body.n_trials,
            selected_models=body.selected_models,
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return state.to_view()


@app.post("/api/runs/{run_id}/deploy-approve")
def deploy_approve(run_id: str, async_run: bool = Query(False)):
    """Human lock: evaluates untouched holdout test_raw ONCE and packages full_model.joblib."""
    state = _get(run_id)
    if state.status != "waiting_deploy_approval":
        raise HTTPException(409, f"run is '{state.status}', not waiting for packaging approval")
    if async_run:
        return _launch_job(state, "package_model", lambda: orchestrator.approve_deploy(state, runner.run_dir(state)))
    try:
        orchestrator.approve_deploy(state, runner.run_dir(state))
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return state.to_view()


@app.post("/api/runs/{run_id}/predict")
def predict_one(run_id: str, body: PredictRequest):
    """Run local raw-row inference using the packaged full_model.joblib bundle."""
    state = _get(run_id)
    raw_val = state.artifacts.get("full_model")
    if state.status != "packaged" or not raw_val:
        raise HTTPException(409, "model is not packaged for local inference yet")
    full_path = Path(str(raw_val)) if Path(str(raw_val)).exists() else runner.resolve_artifact_path(run_id, raw_val)
    if not full_path.exists():
        raise HTTPException(409, "packaged model file is not available")
    bundle = joblib.load(full_path)
    try:
        return orchestrator.predict_record(bundle, body.record)
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/runs/{run_id}/download/{artifact_name}")
def download_artifact(run_id: str, artifact_name: str):
    """Download a saved artifact (train_raw, test_raw, best_model, full_model, run_log)."""
    if artifact_name not in DOWNLOADABLE_ARTIFACTS:
        raise HTTPException(404, "unknown artifact")
    state = _get(run_id)
    raw_val = state.artifacts.get(artifact_name)
    if not raw_val:
        raise HTTPException(404, "artifact not available")
    path = Path(str(raw_val)) if Path(str(raw_val)).exists() else runner.resolve_artifact_path(run_id, raw_val)
    if not path.exists():
        raise HTTPException(404, "artifact not available")
    return FileResponse(path, filename=path.name)


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
