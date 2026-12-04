"""Separate Data Cleaning Agent: plans text, duplicate, outlier, imputation, encoding, and balancing steps."""
import pandas as pd
from app.pipeline import cleaning


def _choose_outlier_method(notes: list[str]) -> str:
    """Pick outlier method from newest revision note first."""
    for text in reversed(notes):
        t = text.lower()
        if "skip outlier" in t or "no outlier" in t:
            return "none"
        if "mad" in t:
            return "mad"
        if "iqr" in t:
            return "iqr"
    return "iqr"


def _choose_balancing_strategy(problem_type: str | None, imbalance_ratio: float | None, goal: str, notes: list[str]) -> str:
    """Pick balancing strategy from newest revision note first, falling back to goal then imbalance ratio."""
    if problem_type != "classification":
        return "none"
    for text in reversed([goal, *notes]):
        t = text.lower()
        if "no balanc" in t or "skip balanc" in t:
            return "none"
        if "class_weight" in t or "class weight" in t:
            return "class_weight"
        if "smote" in t:
            return "smote"
    return "class_weight" if (imbalance_ratio is None or imbalance_ratio >= 1.5) else "none"


def build_cleaning_plan(
    df: pd.DataFrame,
    quality_report: dict,
    target: str | None = None,
    problem_type: str | None = None,
    goal: str = "",
    revision_notes: list[str] | None = None,
    canonical_overrides: dict[str, list[str]] | None = None,
) -> tuple[dict, dict[str, list[str]]]:
    """Build a pre-approval cleaning & prep plan without mutating the raw DataFrame."""
    notes = revision_notes or []
    overrides = canonical_overrides or {}

    breakdown = quality_report.get("breakdown", {})
    outlier_cols = breakdown.get("outlier_columns", {})
    dup_count = int(breakdown.get("duplicate_rows", df.duplicated().sum()))
    imbalance_ratio = breakdown.get("imbalance_ratio")

    # Scan all low-cardinality text columns and preview rapidfuzz fixes
    text_cols = cleaning.find_text_columns(df, target=target)
    canonical_lists: dict[str, list[str]] = {}
    text_previews: dict[str, list[dict]] = {}
    for col in text_cols:
        canon = overrides.get(col) or cleaning.suggest_canonical(df[col])
        canonical_lists[col] = canon
        text_previews[col] = cleaning.preview_canonical_changes(df[col], canon)

    outlier_method = _choose_outlier_method(notes)
    balance_strategy = _choose_balancing_strategy(problem_type, imbalance_ratio, goal, notes)
    rare_label = any(df[c].nunique(dropna=True) > 10 for c in text_cols)

    plan = {
        "text_cleaning": {
            "columns": text_cols,
            "operations": ["strip", "lowercase", "rapidfuzz_canonical_map"],
            "previews": text_previews,
        },
        "duplicates": {
            "duplicate_rows": dup_count,
            "action": "drop_duplicates" if dup_count > 0 else "none_needed",
        },
        "outliers": {
            "method": outlier_method,
            "affected_columns": list(outlier_cols.keys()),
            "tool": "feature-engine Winsorizer",
        },
        "imputation": {
            "numeric": "IterativeImputer",
            "categorical": "CategoricalImputer(fill_value='missing')",
        },
        "feature_engineering": {
            "encoder": "OneHotEncoder",
            "rare_label_encoding": rare_label,
            "scaler": "StandardScaler",
        },
        "balancing": {
            "strategy": balance_strategy,
            "imbalance_ratio": imbalance_ratio,
        },
        "notes_applied": list(notes),
    }
    return plan, canonical_lists
