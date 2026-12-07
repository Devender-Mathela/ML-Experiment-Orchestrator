"""Split & Balancing Agent: splits data first, then builds an sklearn or imblearn pipeline."""
from typing import Optional
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def split_data(
    df: pd.DataFrame,
    target: Optional[str],
    problem_type: Optional[str],
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, Optional[pd.Series], Optional[pd.Series], bool]:
    """Split raw DataFrame before any fitting. Returns X_train, X_test, y_train, y_test, stratified."""
    if not target or problem_type == "clustering":
        X_train, X_test = train_test_split(df, test_size=test_size, random_state=seed)
        return X_train, X_test, None, None, False

    X, y = df.drop(columns=[target]), df[target]
    min_count = int(y.value_counts().min()) if not y.empty else 0
    if problem_type == "classification" and min_count < 2:
        raise ValueError(
            f"Smallest class in target '{target}' has only {min_count} row(s); at least 2 rows per class are required to split."
        )
    can_stratify = bool(problem_type == "classification" and min_count >= 2)
    stratify_arg = y if can_stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=stratify_arg, random_state=seed
    )
    return X_train, X_test, y_train, y_test, can_stratify


def build_pipeline(
    prep: ColumnTransformer,
    balancing_strategy: str = "none",
    y_train: Optional[pd.Series] = None,
    seed: int = 42,
) -> tuple[Pipeline | ImbPipeline, str]:
    """Wrap preprocessing in imblearn.Pipeline + SMOTE (train only) when requested, else sklearn Pipeline."""
    if balancing_strategy == "smote" and y_train is not None and y_train.nunique() >= 2:
        min_count = int(y_train.value_counts().min())
        if min_count >= 2:
            pipe = ImbPipeline([
                ("prep", prep),
                ("smote", SMOTE(random_state=seed, k_neighbors=min(5, min_count - 1))),
            ])
            return pipe, "smote"
        return Pipeline([("prep", prep)]), "class_weight"

    return Pipeline([("prep", prep)]), balancing_strategy
