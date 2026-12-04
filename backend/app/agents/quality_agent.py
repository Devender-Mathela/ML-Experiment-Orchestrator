"""Profiling & Quality Agent: computes a 0-100 data quality score and diagnostics."""
from pathlib import Path
import pandas as pd
from app.pipeline import profiling


def _iqr_outlier_counts(df: pd.DataFrame, num_cols: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for col in num_cols:
        s = df[col].dropna()
        if len(s) < 4:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            continue
        n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        if n_out > 0:
            counts[col] = n_out
    return counts


def _text_noise_columns(df: pd.DataFrame, target: str | None) -> list[str]:
    noisy: list[str] = []
    for col in df.select_dtypes(exclude="number").columns:
        if col == target:
            continue
        raw = df[col].dropna().astype(str)
        norm = raw.str.strip().str.lower()
        if raw.nunique() > norm.nunique():
            noisy.append(col)
    return noisy


def evaluate_quality(
    df: pd.DataFrame,
    out_dir: Path,
    target: str | None = None,
    problem_type: str | None = None,
    run_profile: bool = True,
) -> dict:
    """Profile the dataset (optional skip for fast unit checks) and return a 0-100 quality report."""
    rows, cols = df.shape
    if run_profile:
        prof = profiling.profile(df, out_dir)
    else:
        missing_cells = int(df.isna().sum().sum())
        prof = {
            "html": None,
            "rows": rows,
            "columns": cols,
            "duplicate_rows": int(df.duplicated().sum()),
            "missing_cells": missing_cells,
            "missing_pct": round(100.0 * missing_cells / max(rows * max(cols, 1), 1), 2),
        }

    num_cols = [c for c in df.select_dtypes("number").columns if c != target]
    outlier_cols = _iqr_outlier_counts(df, num_cols)
    skewed_cols = {
        col: round(float(df[col].dropna().skew()), 2)
        for col in num_cols
        if df[col].dropna().shape[0] >= 8 and abs(float(df[col].dropna().skew())) > 1.0
    }
    noisy_text_cols = _text_noise_columns(df, target)

    # Check class imbalance for classification targets
    imbalance_ratio = None
    if problem_type == "classification" and target and target in df.columns:
        vc = df[target].dropna().value_counts()
        if len(vc) >= 2 and vc.min() > 0:
            imbalance_ratio = round(float(vc.max() / vc.min()), 2)

    # Compute transparent, bounded penalties from 100
    dup_pct = round(100.0 * prof["duplicate_rows"] / max(rows, 1), 2)
    out_pct = round(100.0 * sum(outlier_cols.values()) / max(rows * max(len(num_cols), 1), 1), 2)

    penalties = {
        "missing": min(25.0, round(prof["missing_pct"] * 1.5, 2)),
        "duplicates": min(20.0, round(dup_pct * 2.0, 2)),
        "outliers": min(20.0, round(out_pct * 2.5, 2)),
        "skew": min(10.0, round(len(skewed_cols) * 2.5, 2)),
        "text_noise": min(15.0, round(len(noisy_text_cols) * 5.0, 2)),
        "imbalance": 10.0 if (imbalance_ratio and imbalance_ratio >= 4.0) else (5.0 if (imbalance_ratio and imbalance_ratio >= 2.5) else 0.0),
    }
    score = max(0, min(100, round(100.0 - sum(penalties.values()))))
    grade = "Good" if score >= 80 else ("Fair" if score >= 60 else "Needs Cleaning")

    warnings: list[str] = []
    if prof["missing_cells"] > 0:
        warnings.append(f"{prof['missing_cells']} missing cells ({prof['missing_pct']}%) detected.")
    if prof["duplicate_rows"] > 0:
        warnings.append(f"{prof['duplicate_rows']} duplicate rows ({dup_pct}%) detected.")
    if outlier_cols:
        warnings.append(f"IQR outliers detected in: {', '.join(f'{k} ({v})' for k, v in outlier_cols.items())}.")
    if skewed_cols:
        warnings.append(f"Skewed numeric columns (|skew| > 1): {', '.join(skewed_cols.keys())}.")
    if noisy_text_cols:
        warnings.append(f"Whitespace/case inconsistencies in text columns: {', '.join(noisy_text_cols)}.")
    if imbalance_ratio and imbalance_ratio >= 2.5:
        warnings.append(f"Target class imbalance ratio is {imbalance_ratio}:1.")

    return {
        "score": score,
        "grade": grade,
        "profile": prof,
        "breakdown": {
            "missing_pct": prof["missing_pct"],
            "duplicate_rows": prof["duplicate_rows"],
            "duplicate_pct": dup_pct,
            "outlier_columns": outlier_cols,
            "skewed_columns": skewed_cols,
            "noisy_text_columns": noisy_text_cols,
            "imbalance_ratio": imbalance_ratio,
            "penalties": penalties,
        },
        "warnings": warnings,
    }
