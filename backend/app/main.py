"""FastAPI app for ML Experiment Orchestrator. Run: uvicorn app.main:app --reload (from backend/)"""
import json
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.agents import orchestrator
from app.pipeline import runner, validation
from app.state import RunState

app = FastAPI(title="ML Experiment Orchestrator - Phase 1A")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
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


DOWNLOADABLE_ARTIFACTS = {
    "X_train_ready",
    "X_test_ready",
    "y_train",
    "y_test",
    "prep_pipeline",
    "pipeline",
    "run_log",
    "profile_html",
}


def _get(run_id: str) -> RunState:
    if run_id not in RUNS:
        raise HTTPException(404, "run not found")
    return RUNS[run_id]


@app.get("/health")
def health():
    return {"status": "ok"}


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
    """Return Plotly EDA chart specs and summary tables."""
    state = _get(run_id)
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
        state.canonical_lists[city_col] = cities

    state.add_event("approved", "Human approved pre-transform cleaning plan", status="done")

    if not body.apply_transforms:
        state.status = "approved"
        return state.to_view()

    orchestrator.run_phase1b(state, runner.run_dir(state), train_baseline=body.train_baseline)
    return state.to_view()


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
