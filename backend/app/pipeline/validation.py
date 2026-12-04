"""Step 2: Pandera input validation (before/after) and problem-type detection."""
import io
import pandas as pd
import pandera.pandas as pa

MIN_ROWS = 50
MAX_FILE_MB = 50


def validate_csv_bytes(raw: bytes, max_mb: int = MAX_FILE_MB) -> pd.DataFrame:
    """Parse raw uploaded CSV bytes and reject empty, unreadable, or malformed files."""
    if not raw or not raw.strip():
        raise ValueError("uploaded CSV file is empty")
    if len(raw) > max_mb * 1024 * 1024:
        raise ValueError(f"file exceeds {max_mb} MB limit")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise ValueError(f"unreadable CSV file: {exc}") from exc
    if df.empty or df.shape[1] < 2:
        raise ValueError("CSV must contain data and at least 2 columns")
    return df


def detect_problem_type(df: pd.DataFrame, target: str | None, goal: str = "") -> str:
    """Detect whether the task is classification, regression, or clustering."""
    if not target:
        return "clustering"

    s = df[target].dropna()
    if s.nunique() < 2:
        raise ValueError("target must have at least 2 distinct values")

    # Non-numeric or boolean targets are always classification
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return "classification"

    # Integer-like numeric targets with low cardinality are classification; continuous targets are regression
    is_discrete = bool((s % 1 == 0).all()) and s.nunique() <= 20
    goal_lower = goal.lower()
    if any(k in goal_lower for k in ("regress", "rmse", "mae", "r2", "price", "amount")) and not is_discrete:
        return "regression"
    return "classification" if is_discrete else "regression"


def validate_before(df: pd.DataFrame, target: str | None = None, goal: str = "") -> str:
    """Validate raw DataFrame via Pandera and return the detected problem type."""
    if df.shape[1] < 2:
        raise ValueError("need at least 2 columns")
    if not df.columns.is_unique or any(str(c).strip() == "" for c in df.columns):
        raise ValueError("column names must be non-empty and unique")

    columns = {}
    if target:
        if target not in df.columns:
            raise ValueError(f"target column '{target}' not found")
        columns[target] = pa.Column(
            nullable=False,
            checks=pa.Check(lambda s: s.nunique() >= 2, error="target must have at least 2 classes/values"),
        )

    schema = pa.DataFrameSchema(
        columns,
        checks=[pa.Check(lambda d: len(d) >= MIN_ROWS, error=f"need at least {MIN_ROWS} rows")],
    )
    schema.validate(df)
    return detect_problem_type(df, target, goal)


def validate_after(df: pd.DataFrame, target: str | None, city_col: str | None, cities: list[str]) -> None:
    """Raise if the cleaned data still has problems."""
    columns = {}
    if target:
        columns[target] = pa.Column(nullable=False)
    if city_col:
        columns[city_col] = pa.Column(checks=pa.Check.isin(cities), nullable=True)
    pa.DataFrameSchema(
        columns,
        checks=pa.Check(lambda d: not d.duplicated().any(), error="duplicates remain"),
    ).validate(df)
