"""Step 2: Pandera input validation (before/after) and problem-type detection."""
from pathlib import Path
import io
import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaError, SchemaErrors

MIN_ROWS = 50
MAX_FILE_MB = 50


def validate_csv_bytes(raw: bytes, max_mb: int = MAX_FILE_MB) -> pd.DataFrame:
    """Parse raw uploaded CSV bytes and reject empty, unreadable, header-only, or malformed files."""
    if not raw or not raw.strip():
        raise ValueError("Uploaded CSV file is empty.")
    if len(raw) > max_mb * 1024 * 1024:
        raise ValueError(f"File exceeds the {max_mb} MB upload limit.")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise ValueError(f"Unreadable CSV file: {exc}") from exc
    if df.empty:
        raise ValueError(f"CSV has headers only (0 data rows). At least {MIN_ROWS} rows are required.")
    if df.shape[1] < 2:
        raise ValueError("CSV must contain at least 2 columns (features + optional target).")
    return df


def detect_problem_type(df: pd.DataFrame, target: str | None, goal: str = "") -> str:
    """Detect whether the task is classification, regression, or clustering."""
    if not target:
        return "clustering"

    s = df[target].dropna()
    if s.nunique() < 2:
        raw_sample = s.iloc[0].item() if len(s) and hasattr(s.iloc[0], "item") else (s.iloc[0] if len(s) else "none")
        raise ValueError(
            f"Target column '{target}' has only {s.nunique()} distinct value ({raw_sample!r}). "
            "At least 2 distinct classes or values are required to train a model (or leave Target blank for clustering)."
        )

    # Non-numeric or boolean targets are always classification
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return "classification"

    # Explicit regression goals take priority; otherwise low-cardinality integers are classification
    goal_lower = goal.lower()
    if any(k in goal_lower for k in ("regress", "rmse", "mae", "r2")):
        return "regression"
    is_discrete = bool((s % 1 == 0).all()) and s.nunique() <= 20
    if any(k in goal_lower for k in ("price", "amount")) and not is_discrete:
        return "regression"
    return "classification" if is_discrete else "regression"


def _friendly_before_error(df: pd.DataFrame, target: str | None) -> str:
    """Convert raw Pandera validation failure into clear, actionable guidance."""
    if target and target in df.columns:
        null_cnt = int(df[target].isna().sum())
        if null_cnt > 0:
            return (
                f"Target column '{target}' contains {null_cnt} missing (null) value(s). "
                "Remove or fill empty target rows before uploading."
            )
        s = df[target].dropna()
        n_uniq = int(s.nunique())
        if n_uniq < 2:
            raw_sample = s.iloc[0].item() if len(s) and hasattr(s.iloc[0], "item") else (s.iloc[0] if len(s) else "none")
            return (
                f"Target column '{target}' has only {n_uniq} distinct value ({raw_sample!r}). "
                "At least 2 distinct classes or values are required to train a supervised model (or leave Target blank for clustering)."
            )
    if len(df) < MIN_ROWS:
        return (
            f"Dataset has {len(df)} row(s), but at least {MIN_ROWS} rows are required for reliable train/test splitting and cross-validation. "
            "Upload a larger CSV."
        )
    return "Input validation failed. Verify your CSV has at least 50 rows, valid columns, and a non-empty target."


def validate_before(df: pd.DataFrame, target: str | None = None, goal: str = "") -> str:
    """Validate raw DataFrame via Pandera and return the detected problem type with plain-English errors."""
    if df.shape[1] < 2:
        raise ValueError("Dataset needs at least 2 columns.")
    if not df.columns.is_unique or any(str(c).strip() == "" for c in df.columns):
        raise ValueError("Column names must be non-empty and unique.")

    columns = {}
    if target:
        if target not in df.columns:
            available = ", ".join(map(str, df.columns[:8]))
            raise ValueError(f"Target column '{target}' not found. Available columns include: {available}.")
        columns[target] = pa.Column(
            nullable=False,
            checks=pa.Check(lambda s: s.nunique() >= 2, error="target must have at least 2 classes/values"),
        )

    schema = pa.DataFrameSchema(
        columns,
        checks=[pa.Check(lambda d: len(d) >= MIN_ROWS, error=f"need at least {MIN_ROWS} rows")],
    )
    try:
        schema.validate(df)
    except (SchemaError, SchemaErrors) as exc:
        raise ValueError(_friendly_before_error(df, target)) from exc

    ptype = detect_problem_type(df, target, goal)
    if ptype == "classification" and target:
        counts = df[target].dropna().value_counts()
        min_cls = int(counts.min()) if not counts.empty else 0
        if min_cls < 2:
            rare_cls = counts.idxmin()
            raise ValueError(
                f"Target class '{rare_cls}' in '{target}' has only {min_cls} row(s). "
                "Each class needs at least 2 rows for stratified train/test splitting and cross-validation."
            )
    return ptype


def validate_after(
    df: pd.DataFrame,
    target: str | None,
    city_col: str | None = None,
    cities: list[str] | None = None,
    allow_duplicates: bool = False,
) -> None:
    """Raise if cleaned data has null targets or invalid canonical/duplicate states."""
    columns = {}
    if target:
        columns[target] = pa.Column(nullable=False)
    if city_col and cities:
        columns[city_col] = pa.Column(checks=pa.Check.isin(cities), nullable=True)
    checks = [] if allow_duplicates else [pa.Check(lambda d: not d.duplicated().any(), error="duplicates remain")]
    try:
        pa.DataFrameSchema(columns, checks=checks).validate(df)
    except (SchemaError, SchemaErrors) as exc:
        raise ValueError(f"Post-cleaning validation failed: {exc.failure_cases if hasattr(exc, 'failure_cases') else exc}") from exc


def validate_transformed(X_train: pd.DataFrame, X_test: pd.DataFrame) -> dict:
    """Validate final train/test feature matrices with Pandera: non-empty, matching columns, 0 NaNs, finite."""
    if X_train.empty or X_test.empty:
        raise ValueError("Transformed train/test dataset cannot be empty.")
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train and test feature columns do not match.")

    schema = pa.DataFrameSchema(
        {
            col: pa.Column(
                nullable=False,
                checks=pa.Check(lambda s: s.map(pd.api.types.is_number).all() and (s.abs() < float("inf")).all(),
                                error=f"non-finite values in '{col}'"),
            )
            for col in X_train.columns
        },
        checks=pa.Check(lambda d: not d.isna().any().any(), error="NaN values remain after preprocessing"),
    )
    try:
        schema.validate(X_train)
        schema.validate(X_test)
    except (SchemaError, SchemaErrors) as exc:
        raise ValueError("Transformed features still contain NaN or non-finite values.") from exc
    return {
        "passed": True,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_count": int(X_train.shape[1]),
        "feature_names": list(X_train.columns),
        "null_count": 0,
    }


def validate_training_ready(state) -> str:
    """Ensure Phase 1B completed and split-safe datasets/pipeline exist before Phase 2 training."""
    if not state.post_validation.get("passed"):
        raise ValueError("Phase 1B post-validation has not passed yet")
    if state.problem_type not in {"classification", "regression", "clustering"}:
        raise ValueError(f"unsupported problem_type '{state.problem_type}'")

    required = ["train_raw", "test_raw", "X_train_ready", "X_test_ready", "prep_pipeline"]
    for key in required:
        path = state.artifacts.get(key)
        if not path or not Path(path).exists():
            raise ValueError(f"missing Phase 1B artifact: {key}")
    return state.problem_type
