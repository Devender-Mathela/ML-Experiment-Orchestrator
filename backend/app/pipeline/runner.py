"""Glues the steps together. Two halves, with a human checkpoint in between."""
from pathlib import Path
import joblib
from app.state import RunState
from app.pipeline import cleaning, modeling, profiling, validation

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"


def run_dir(state: RunState) -> Path:
    d = RUNS_DIR / state.run_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def resolve_artifact_path(run_id: str, value: str | Path) -> Path:
    """Resolve portable relative keys or stored filenames inside RUNS_DIR / run_id."""
    return (RUNS_DIR / run_id) / Path(str(value)).name


def part1_until_checkpoint(state: RunState) -> None:
    """validate -> profile -> build a plan -> STOP and wait for the human."""
    df = state.df
    state.add_log("1. pandera validation (before)")
    state.problem_type = validation.validate_before(df, state.target, state.goal)

    state.add_log("2. profiling (full mode)")
    prof = profiling.profile(df, run_dir(state))
    state.artifacts["profile_html"] = prof["html"]

    city_col = cleaning.find_text_column(df, state.target)
    state.plan = {
        "profile": prof,
        "city_column": city_col,
        "suggested_cities": cleaning.suggest_canonical(df[city_col]) if city_col else [],
        "steps_after_approval": [
            "strip + lowercase text", "rapidfuzz city fix", "drop duplicates",
            "train/test split", "pipeline: winsorizer, iterative imputer, encoder, class_weight + threshold",
            "pandera validation (after)", "metrics + saved pipeline",
        ],
    }
    state.status = "waiting_approval"
    state.add_log("3. waiting for human approval (plan + city list)")


def part2_after_approval(state: RunState, cities: list[str]) -> None:
    """clean -> duplicates -> split -> train -> validate -> save."""
    df = state.df.copy()
    city_col = state.plan["city_column"]
    state.status = "running"

    state.add_log("4. text cleaning + rapidfuzz")
    for c in df.select_dtypes(exclude="number").columns:
        if c != state.target:
            df[c] = cleaning.basic_clean(df[c]).astype(object)
    if city_col:
        df[city_col] = cleaning.map_to_canonical(df[city_col], cities).astype(object)

    before = len(df)
    df = cleaning.drop_duplicates(df)
    state.add_log(f"5. dropped {before - len(df)} duplicate rows")

    validation.validate_after(df, state.target, city_col, cities)
    state.add_log("6. pandera validation (after)")

    X_train, X_test, y_train, y_test = modeling.split(df, state.target)
    state.add_log(f"7. split: {len(X_train)} train / {len(X_test)} test")

    pipe, metrics = modeling.train_and_score(X_train, X_test, y_train, y_test)
    state.metrics = metrics
    state.add_log(f"8. trained, metrics: {metrics}")

    path = run_dir(state) / "pipeline.joblib"
    joblib.dump(pipe, path)
    state.artifacts["pipeline"] = str(path)
    state.status = "done"
