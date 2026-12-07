"""Run directory and portable artifact path helpers."""
from pathlib import Path
from app.state import RunState

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"


def run_dir(state: RunState) -> Path:
    d = RUNS_DIR / state.run_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def resolve_artifact_path(run_id: str, value: str | Path) -> Path:
    """Resolve stored artifact filenames inside RUNS_DIR / run_id."""
    return (RUNS_DIR / run_id) / Path(str(value)).name
