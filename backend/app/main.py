"""FastAPI app for ML Experiment Orchestrator. Run: uvicorn app.main:app --reload (from backend/)"""
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import joblib
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import db
from app.agents import eda_agent, orchestrator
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


class RevisionRequest(BaseModel):
    feedback: str = ""
    canonical_lists: dict[str, list[str]] | None = None
    outlier_method: str | None = None
    balance_strategy: str | None = None
    drop_duplicates: bool | None = None


class Approval(BaseModel):
    cities: list[str] | None = None
    canonical_lists: dict[str, list[str]] | None = None
    apply_transforms: bool = True
    train_baseline: bool = False
    auto_train: bool = False
    target_metric: str | None = None
    target_threshold: float | None = None
    n_trials: int | None = None
    selected_models: list[str] | None = None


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
    model_name: str
    stage: str | None = None
    entry_id: str | None = None


class PredictRequest(BaseModel):
    record: dict[str, Any]


DOWNLOADABLE_ARTIFACTS = {
    "train_raw",
    "test_raw",
    "X_train_ready",
    "X_test_ready",
    "y_train",
    "y_test",
    "prep_pipeline",
    "pipeline",
    "best_model",
    "full_model",
    "run_log",
    "profile_html",
}


def _get(run_id: str) -> RunState:
    if run_id not in RUNS:
        loaded = db.load_run(run_id)
        if loaded is not None:
            RUNS[run_id] = loaded
    if run_id not in RUNS:
        raise HTTPException(404, "run not found")
    state = RUNS[run_id]
    if not state.eda_charts and state.df is not None and state.status != "rejected":
        state.eda_charts = eda_agent.generate_eda(state.df, target=state.target, problem_type=state.problem_type)
    return state


def _launch_job(state: RunState, action: str, fn) -> dict[str, Any]:
    active = db.get_active_job(state.run_id)
    if active:
        raise HTTPException(409, f"Job '{active['action']}' ({active['job_id']}) is already running for this run.")
    job = db.create_job(state.run_id, action)
    state.active_job_id = job["job_id"]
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
def list_all_runs():
    """Return recent run history from Postgres (or in-memory fallback)."""
    rows = db.list_runs()
    if rows:
        return rows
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
    ]


@app.post("/api/runs")
async def create_run(
    file: UploadFile = File(...),
    target: Optional[str] = Form(None),
    goal: str = Form(""),
    async_run: bool = Query(False),
):
    """Upload a CSV + optional target/goal. Runs Phase 1A up to pre-transform approval."""
    run_id = uuid.uuid4().hex[:8]
    clean_target = target.strip() if target and target.strip() else None
    raw = await file.read()
    try:
        df = validation.validate_csv_bytes(raw)
    except ValueError as exc:
        state = RunState(run_id=run_id, target=clean_target, goal=goal, status="rejected", error=str(exc))
        state.add_event("rejected", f"Run rejected: {exc}", status="error")
        RUNS[run_id] = state
        db.save_run(state)
        return state.to_view()

    state = RunState(run_id=run_id, target=clean_target, goal=goal, df=df, status="running_phase1a")
    RUNS[run_id] = state
    if async_run:
        return _launch_job(state, "phase1a", lambda: orchestrator.run_phase1a(state, runner.run_dir(state)))
    orchestrator.run_phase1a(state, runner.run_dir(state))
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

        # If a background job is currently active, tail events until it finishes (max 120s per SSE window)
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


@app.get("/api/runs/{run_id}/profile")
def get_profile(run_id: str):
    """Serve the generated ydata-profiling HTML report."""
    state = _get(run_id)
    raw_val = state.artifacts.get("profile_html")
    if not raw_val:
        raise HTTPException(404, "profile report not available")
    path = Path(str(raw_val)) if Path(str(raw_val)).exists() else runner.resolve_artifact_path(run_id, raw_val)
    if not path.exists():
        raise HTTPException(404, "profile report not available")
    return HTMLResponse(path.read_text(encoding="utf-8"))


@app.get("/api/runs/{run_id}/eda")
def get_eda(run_id: str):
    """Return Plotly EDA chart specs and summary tables (regenerates from restored raw CSV if reloaded)."""
    state = _get(run_id)
    if not state.eda_charts and state.df is not None:
        state.eda_charts = eda_agent.generate_eda(state.df, target=state.target, problem_type=state.problem_type)
    if not state.eda_charts:
        raise HTTPException(404, "EDA results not available")
    return state.eda_charts


@app.post("/api/runs/{run_id}/request-changes")
def request_changes(run_id: str, body: RevisionRequest, async_run: bool = Query(False)):
    """Loop back to the Orchestrator & Data Cleaning Agent with human feedback."""
    state = _get(run_id)
    if state.status not in {"waiting_approval", "changes_requested"}:
        raise HTTPException(409, f"cannot request changes while status is '{state.status}'")
    typed_ov = {
        k: v
        for k, v in {
            "outlier_method": body.outlier_method,
            "balance_strategy": body.balance_strategy,
            "drop_duplicates": body.drop_duplicates,
        }.items()
        if v is not None
    }
    if async_run:
        return _launch_job(
            state, "revise_phase1a",
            lambda: orchestrator.revise_phase1a(
                state, feedback=body.feedback, canonical_overrides=body.canonical_lists, typed_overrides=typed_ov
            ),
        )
    try:
        orchestrator.revise_phase1a(
            state, feedback=body.feedback, canonical_overrides=body.canonical_lists, typed_overrides=typed_ov
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return state.to_view()


@app.post("/api/runs/{run_id}/approve")
def approve(run_id: str, body: Approval, async_run: bool = Query(False)):
    """Human pre-transform approval checkpoint."""
    state = _get(run_id)
    if state.status != "waiting_approval":
        raise HTTPException(409, f"run is '{state.status}', not waiting for approval")

    if body.canonical_lists:
        state.canonical_lists.update(body.canonical_lists)

    city_col = state.plan.get("city_column")
    cities = body.cities or state.canonical_lists.get(city_col or "", []) or state.plan.get("suggested_cities", [])
    if city_col and cities:
        merged_canon = dict(state.canonical_lists)
        merged_canon[city_col] = cities
    else:
        merged_canon = dict(state.canonical_lists)

    if not body.apply_transforms:
        orchestrator.approve_plan_only(state, canonical_lists=merged_canon)
        return state.to_view()

    if async_run:
        return _launch_job(
            state, "phase1b",
            lambda: orchestrator.run_phase1b(
                state, runner.run_dir(state),
                train_baseline=body.train_baseline,
                auto_train=body.auto_train,
                canonical_lists=merged_canon,
                target_metric=body.target_metric,
                target_threshold=body.target_threshold,
                n_trials=body.n_trials,
                selected_models=body.selected_models,
            ),
        )
    orchestrator.run_phase1b(
        state,
        runner.run_dir(state),
        train_baseline=body.train_baseline,
        auto_train=body.auto_train,
        canonical_lists=merged_canon,
        target_metric=body.target_metric,
        target_threshold=body.target_threshold,
        n_trials=body.n_trials,
        selected_models=body.selected_models,
    )
    return state.to_view()


@app.post("/api/runs/{run_id}/train")
def train_phase2(run_id: str, body: TrainRequest, async_run: bool = Query(False)):
    """Run Phase 2A model benchmark, Optuna tuning, OOF validation retry loop, SHAP insights, and MLflow logging."""
    state = _get(run_id)
    try:
        validation.validate_training_ready(state)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc

    if async_run:
        return _launch_job(
            state, "phase2",
            lambda: orchestrator.run_phase2(
                state, runner.run_dir(state),
                target_metric=body.target_metric,
                target_threshold=body.target_threshold,
                n_trials=body.n_trials,
                selected_models=body.selected_models,
            ),
        )
    try:
        orchestrator.run_phase2(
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
    """Return Phase 2 CV leaderboard, OOF validation metrics, and final holdout test metrics (after lock)."""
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
    """Manually pick a candidate from the leaderboard on validation metrics before final holdout lock."""
    state = _get(run_id)
    try:
        orchestrator.select_model(
            state, runner.run_dir(state), model_name=body.model_name, stage=body.stage, entry_id=body.entry_id
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return state.to_view()


@app.post("/api/runs/{run_id}/deploy-request-changes")
def deploy_request_changes(run_id: str, body: DeployRevisionRequest, async_run: bool = Query(False)):
    """Route human feedback through LLM tool-calling to retrain or switch candidate on validation splits."""
    state = _get(run_id)
    if state.status not in {"waiting_deploy_approval", "packaged", "deployed"}:
        raise HTTPException(409, f"cannot revise Phase 2 while status is '{state.status}'")
    if async_run:
        return _launch_job(
            state, "revise_phase2",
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
    """Human lock: evaluates untouched holdout X_test once and packages full_model.joblib."""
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
    if state.status not in {"packaged", "deployed"} or not raw_val:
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
    """Download a saved Phase 1A/1B/2 artifact (CSV, joblib pipeline, run_log, or profile HTML)."""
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
