"""Phase 1B leakage-safe preprocessing: stateless text clean/dedupe -> split -> fit-on-train pipeline."""
from typing import Any, Optional
import pandas as pd
from app.agents import balancing_agent, feature_agent
from app.pipeline import cleaning


def apply_text_clean_and_dedupe(
    df: pd.DataFrame,
    target: Optional[str],
    canonical_lists: dict[str, list[str]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply approved text normalization + canonical mapping and drop exact duplicates."""
    out = df.copy()
    rows_before = len(out)
    text_changes: dict[str, int] = {}

    for col in out.select_dtypes(exclude="number").columns:
        if col == target:
            continue
        raw_vals = out[col].copy()
        if col in canonical_lists:
            cleaned = cleaning.map_to_canonical(out[col], canonical_lists[col]).astype(object)
        else:
            cleaned = cleaning.basic_clean(out[col]).astype(object)
        # Count rows whose non-null string representation changed
        changed_mask = raw_vals.notna() & (raw_vals.astype(str) != cleaned.astype(str))
        if changed_mask.any():
            text_changes[col] = int(changed_mask.sum())
        out[col] = cleaned

    out = cleaning.drop_duplicates(out)
    rows_after = len(out)
    clean_diff = {
        "rows_before": rows_before,
        "rows_after": rows_after,
        "duplicates_dropped": rows_before - rows_after,
        "text_rows_normalized": text_changes,
    }
    return out, clean_diff


def _class_counts(y: Optional[pd.Series]) -> dict[str, int] | None:
    if y is None:
        return None
    return {str(k): int(v) for k, v in y.value_counts().items()}


def run_preprocessing(
    df: pd.DataFrame,
    target: Optional[str],
    problem_type: Optional[str],
    cleaning_plan: dict[str, Any],
    canonical_lists: dict[str, list[str]],
    test_size: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute Steps 1-6 of the Phase 1B preprocessing pipeline with zero data leakage."""
    cleaned_df, clean_diff = apply_text_clean_and_dedupe(df, target, canonical_lists)
    X_train, X_test, y_train, y_test, stratified = balancing_agent.split_data(
        cleaned_df, target, problem_type, test_size=test_size, seed=seed
    )

    requested_balance = cleaning_plan.get("balancing", {}).get("strategy", "none")
    prep = feature_agent.build_preprocessor(X_train, cleaning_plan)
    pipe, applied_balance = balancing_agent.build_pipeline(
        prep, balancing_strategy=requested_balance, y_train=y_train, seed=seed
    )

    counts_before = _class_counts(y_train) if problem_type == "classification" else None
    if "smote" in pipe.named_steps:
        X_train_ready, y_train_ready = pipe.fit_resample(X_train, y_train)
        # Test split is only transformed, never resampled
        X_test_ready = pipe.named_steps["prep"].transform(X_test)
        y_test_ready = y_test
    else:
        X_train_ready = pipe.fit_transform(X_train, y_train)
        X_test_ready = pipe.transform(X_test)
        y_train_ready, y_test_ready = y_train, y_test

    counts_after = _class_counts(y_train_ready) if problem_type == "classification" else None
    split_info = {
        "train_rows_before_balance": len(X_train),
        "train_rows_after_balance": len(X_train_ready),
        "test_rows": len(X_test_ready),
        "stratified": stratified,
        "balance_strategy": applied_balance,
        "train_class_counts_before": counts_before,
        "train_class_counts_after": counts_after,
    }

    return {
        "cleaned_df": cleaned_df,
        "X_train_ready": X_train_ready,
        "X_test_ready": X_test_ready,
        "y_train_ready": y_train_ready,
        "y_test_ready": y_test_ready,
        "pipeline": pipe,
        "clean_diff": clean_diff,
        "split_info": split_info,
    }
