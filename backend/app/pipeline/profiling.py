"""Step 1: ydata-profiling with lazy import & bounded mode for low-memory cloud hosts."""
import os
from pathlib import Path
import pandas as pd


def profile(df: pd.DataFrame, out_dir: Path) -> dict:
    """Generate ydata-profiling HTML report and return exact summary & duplicate counts."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    from ydata_profiling import ProfileReport

    out_dir.mkdir(parents=True, exist_ok=True)
    use_minimal = len(df) > 250 or df.shape[1] > 12
    report = ProfileReport(df, minimal=use_minimal, progress_bar=False, title="Data profile")
    html_path = out_dir / "profile.html"
    report.to_file(html_path)
    table = report.get_description().table
    rows = int(table["n"])
    cols = int(table.get("n_var", df.shape[1]))
    missing_cells = int(table.get("n_cells_missing", 0))
    total_cells = max(rows * max(cols, 1), 1)
    dup_count = int(df.duplicated().sum())
    return {
        "html": str(html_path),
        "rows": rows,
        "columns": cols,
        "duplicate_rows": dup_count,
        "missing_cells": missing_cells,
        "missing_pct": round(100.0 * missing_cells / total_cells, 2),
    }
