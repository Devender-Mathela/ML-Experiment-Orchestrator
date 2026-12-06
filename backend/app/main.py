"""FastAPI app for ML Experiment Orchestrator. Run: uvicorn app.main:app --reload (from backend/)"""
import json
import uuid
from pathlib import Path
from typing import Any, Optional

import joblib
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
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
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"


class RevisionRequest(BaseModel):
    feedback: str = ""
    canonical_lists: dict[str, list[str]] | None = None


class Approval(BaseModel):
    cities: list[str] | None = None
    canonical_lists: dict[str, list[str]] | None = None
    apply_transforms: bool = True
    train_baseline: bool = False
    auto_train: bool = False


class TrainRequest(BaseModel):
    target_metric: str | None = None
    target_threshold: float | None = None
    n_trials: int = 12


class DeployRevisionRequest(BaseModel):
    feedback: str = ""
    target_metric: str | None = None
    target_threshold: float | None = None
    n_trials: int = 16


class PredictRequest(BaseModel):
    record: dict[str, Any]


DOWNLOADABLE_ARTIFACTS = {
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
    return RUNS[run_id]


@app.get("/health")
def health():
    return {"status": "ok"}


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

    state = RunState(run_id=run_id, target=clean_target, goal=goal, df=df)
    RUNS[run_id] = state
    orchestrator.run_phase1a(state, runner.run_dir(state))
    return state.to_view()


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    return _get(run_id).to_view()


@app.get("/api/runs/{run_id}/events")
def stream_events(run_id: str):
    """Stream recorded timeline events as Server-Sent Events (SSE)."""
    state = _get(run_id)

    def event_stream():
        for ev in state.events:
            yield f"data: {json.dumps(ev)}\n\n"
        yield "event: end\ndata: {}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/api/runs/{run_id}/profile")
def get_profile(run_id: str):
    """Serve the generated ydata-profiling HTML report."""
    state = _get(run_id)
    html_path = state.artifacts.get("profile_html")
    if not html_path or not Path(html_path).exists():
        raise HTTPException(404, "profile report not available")
    return HTMLResponse(Path(html_path).read_text(encoding="utf-8"))


@app.get("/api/runs/{run_id}/eda")
def get_eda(run_id: str):
    """Return Plotly EDA chart specs and summary tables (regenerates from raw CSV if reloaded)."""
    state = _get(run_id)
    if not state.eda_charts and state.df is not None:
        state.eda_charts = eda_agent.generate_eda(state.df, target=state.target, problem_type=state.problem_type)
    if not state.eda_charts:
        raise HTTPException(404, "EDA results not available")
    return state.eda_charts


@app.post("/api/runs/{run_id}/request-changes")
def request_changes(run_id: str, body: RevisionRequest):
    """Loop back to the Orchestrator & Data Cleaning Agent with human feedback."""
    state = _get(run_id)
    try:
        orchestrator.revise_phase1a(state, feedback=body.feedback, canonical_overrides=body.canonical_lists)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return state.to_view()


@app.post("/api/runs/{run_id}/approve")
def approve(run_id: str, body: Approval):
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

    orchestrator.run_phase1b(
        state,
        runner.run_dir(state),
        train_baseline=body.train_baseline,
        auto_train=body.auto_train,
        canonical_lists=merged_canon,
    )
    return state.to_view()


@app.post("/api/runs/{run_id}/train")
def train_phase2(run_id: str, body: TrainRequest):
    """Run Phase 2 model benchmark, Optuna tuning, eval/retry loop, SHAP insights, and MLflow logging."""
    state = _get(run_id)
    try:
        orchestrator.run_phase2(
            state,
            runner.run_dir(state),
            target_metric=body.target_metric,
            target_threshold=body.target_threshold,
            n_trials=body.n_trials,
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return state.to_view()


@app.get("/api/runs/{run_id}/leaderboard")
def get_leaderboard(run_id: str):
    """Return Phase 2 model leaderboard and winning test metrics."""
    state = _get(run_id)
    if not state.leaderboard:
        raise HTTPException(404, "leaderboard not available")
    return {
        "leaderboard": state.leaderboard,
        "best_model_name": state.best_model_name,
        "best_params": state.best_params,
        "target_metric": state.target_metric,
        "test_metrics": state.test_metrics,
        "retry_count": state.retry_count,
    }


@app.get("/api/runs/{run_id}/insights")
def get_insights(run_id: str):
    """Return SHAP attributions, evaluation/SHAP Plotly charts, and plain-English report."""
    state = _get(run_id)
    if not state.insights_report:
        raise HTTPException(404, "insights not available")
    return {
        "shap_summary": state.shap_summary,
        "insights_report": state.insights_report,
        "eval_charts": state.eval_charts,
        "mlflow_run_id": state.mlflow_run_id,
    }


@app.post("/api/runs/{run_id}/deploy-request-changes")
def deploy_request_changes(run_id: str, body: DeployRevisionRequest):
    """Re-run Phase 2 training/tuning with human feedback before packaging."""
    state = _get(run_id)
    try:
        orchestrator.revise_phase2(
            state,
            runner.run_dir(state),
            feedback=body.feedback,
            target_metric=body.target_metric,
            target_threshold=body.target_threshold,
            n_trials=body.n_trials,
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return state.to_view()


@app.post("/api/runs/{run_id}/deploy-approve")
def deploy_approve(run_id: str):
    """Human final deploy approval: bundles prep_pipeline + best_model into full_model.joblib."""
    state = _get(run_id)
    try:
        orchestrator.approve_deploy(state, runner.run_dir(state))
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return state.to_view()


@app.post("/api/runs/{run_id}/predict")
def predict_one(run_id: str, body: PredictRequest):
    """Run live raw-row inference using the approved full_model.joblib bundle."""
    state = _get(run_id)
    full_path = state.artifacts.get("full_model")
    if not state.deploy_approved or not full_path or not Path(full_path).exists():
        raise HTTPException(409, "model is not deploy-approved yet")
    bundle = joblib.load(full_path)
    return orchestrator.predict_record(bundle, body.record)


@app.get("/api/runs/{run_id}/download/{artifact_name}")
def download_artifact(run_id: str, artifact_name: str):
    """Download a saved Phase 1A/1B artifact (CSV, joblib pipeline, run_log, or profile HTML)."""
    if artifact_name not in DOWNLOADABLE_ARTIFACTS:
        raise HTTPException(404, "unknown artifact")
    state = _get(run_id)
    path = state.artifacts.get(artifact_name)
    if not path or not Path(path).exists():
        raise HTTPException(404, "artifact not available")
    return FileResponse(path, filename=Path(path).name)


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
