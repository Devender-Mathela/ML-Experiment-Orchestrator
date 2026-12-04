"""Step 1: ydata-profiling (full mode, so duplicates are not missed)."""
import os
from pathlib import Path
import pandas as pd

# Force headless matplotlib backend before importing ydata_profiling on Windows
os.environ.setdefault("MPLBACKEND", "Agg")
from ydata_profiling import ProfileReport  # noqa: E402


def profile(df: pd.DataFrame, out_dir: Path) -> dict:
    """Generate full ydata-profiling HTML report and return key summary counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report = ProfileReport(df, minimal=False, progress_bar=False, title="Data profile")
    html_path = out_dir / "profile.html"
    report.to_file(html_path)
    table = report.get_description().table
    rows = int(table["n"])
    cols = int(table.get("n_var", df.shape[1]))
    missing_cells = int(table.get("n_cells_missing", 0))
    total_cells = max(rows * max(cols, 1), 1)
    return {
        "html": str(html_path),
        "rows": rows,
        "columns": cols,
        "duplicate_rows": int(table.get("n_duplicates", 0)),
        "missing_cells": missing_cells,
        "missing_pct": round(100.0 * missing_cells / total_cells, 2),
    }
