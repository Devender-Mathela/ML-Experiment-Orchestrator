"""Separate Data Cleaning Agent: plans text, duplicate, outlier, imputation, encoding, and balancing steps."""
from typing import Literal, Optional
import pandas as pd
from pydantic import BaseModel
from app.agents import llm_tools
from app.pipeline import cleaning


class CleaningDecision(BaseModel):
    outlier_method: Literal["iqr", "mad", "none"]
    balance_strategy: Literal["smote", "class_weight", "none"]
    reasoning: str


def _explicit_outlier_override(notes: list[str]) -> Optional[str]:
    """Return explicit outlier choice from the newest revision note, or None."""
    for text in reversed(notes):
        t = text.lower()
        if "skip outlier" in t or "no outlier" in t:
            return "none"
        if "mad" in t:
            return "mad"
        if "iqr" in t:
            return "iqr"
    return None


def _explicit_balance_override(problem_type: str | None, goal: str, notes: list[str]) -> Optional[str]:
    """Return explicit balancing choice from newest revision note / goal, or None."""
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
    return None


def _llm_advise_cleaning(
    problem_type: str | None,
    goal: str,
    quality_report: dict,
    notes: list[str],
    default_outlier: str,
    default_balance: str,
) -> tuple[str, str, str, list[dict[str, str]]]:
    """Consult Tavily + Gemini LLM for structured cleaning advice, with safe offline fallback."""
    llm = llm_tools.get_llm()
    if llm is None:
        return default_outlier, default_balance, "", []

    research = llm_tools.search_web_tavily(
        f"{problem_type or 'tabular'} ML preprocessing outlier capping vs class imbalance best practices {goal[:60]}",
        max_results=2,
    )
    research_text = "\n".join(f"- {r['title']}: {r['content']}" for r in research) or "None"
    prompt = (
        "You are the Data Cleaning Agent for an ML pipeline.\n"
        f"Problem type: {problem_type}\nGoal: {goal or 'N/A'}\n"
        f"Quality score: {quality_report.get('score')}/100\n"
        f"Warnings: {quality_report.get('warnings', [])}\n"
        f"Human revision notes (newest last): {notes}\n"
        f"Web guidance:\n{research_text}\n"
        "Choose outlier_method ('iqr', 'mad', or 'none'), balance_strategy ('smote', 'class_weight', or 'none' for non-classification), "
        "and give a concise 1-2 sentence reasoning."
    )
    try:
        decision = llm.with_structured_output(CleaningDecision).invoke(prompt)
        out_m = decision.outlier_method
        bal_s = decision.balance_strategy if problem_type == "classification" else "none"
        return out_m, bal_s, decision.reasoning, research
    except Exception:
        return default_outlier, default_balance, "", research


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

    text_cols = cleaning.find_text_columns(df, target=target)
    canonical_lists: dict[str, list[str]] = {}
    text_previews: dict[str, list[dict]] = {}
    for col in text_cols:
        canon = overrides.get(col) or cleaning.suggest_canonical(df[col])
        canonical_lists[col] = canon
        text_previews[col] = cleaning.preview_canonical_changes(df[col], canon)

    explicit_outlier = _explicit_outlier_override(notes)
    explicit_balance = _explicit_balance_override(problem_type, goal, notes)
    default_outlier = explicit_outlier or "iqr"
    default_balance = explicit_balance or (
        "class_weight" if (problem_type == "classification" and (imbalance_ratio is None or imbalance_ratio >= 1.5)) else "none"
    )

    llm_outlier, llm_balance, reasoning, web_research = _llm_advise_cleaning(
        problem_type, goal, quality_report, notes, default_outlier, default_balance
    )
    # Explicit human instructions always win over LLM suggestions
    outlier_method = explicit_outlier or llm_outlier
    balance_strategy = explicit_balance or llm_balance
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
        "reasoning": reasoning,
        "web_research": web_research,
    }
    return plan, canonical_lists
