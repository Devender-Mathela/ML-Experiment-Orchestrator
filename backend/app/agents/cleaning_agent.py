"""Separate Data Cleaning Agent: plans text, duplicate, outlier, imputation, encoding, and balancing steps."""
from typing import Any, Literal, Optional
import pandas as pd
from pydantic import BaseModel

from app.agents import llm_tools
from app.pipeline import cleaning

_ALLOWED_OUTLIERS = {"iqr", "mad", "none"}
_ALLOWED_BALANCE = {"smote", "class_weight", "none"}
_NO_SMOTE_PHRASES = (
    "no smote",
    "without smote",
    "skip smote",
    "disable smote",
    "remove smote",
    "don't use smote",
    "dont use smote",
    "no balanc",
    "skip balanc",
    "without balanc",
    "disable balanc",
)


def is_no_smote(text: str) -> bool:
    """Return True if text explicitly asks to disable SMOTE or class balancing."""
    return any(p in str(text or "").lower() for p in _NO_SMOTE_PHRASES)


class CleaningDecision(BaseModel):
    outlier_method: Literal["iqr", "mad", "none"]
    balance_strategy: Literal["smote", "class_weight", "none"]
    reasoning: str


def _explicit_outlier_override(notes: list[str]) -> Optional[str]:
    """Return explicit outlier choice from the newest note (checking negations first), or None."""
    for text in reversed(notes):
        t = text.lower()
        if any(p in t for p in ("no outlier", "skip outlier", "without outlier", "remove outlier", "disable outlier", "keep outlier", "don't cap outlier", "dont cap outlier")):
            return "none"
        if "mad" in t:
            return "mad"
        if "iqr" in t:
            return "iqr"
    return None


def _explicit_balance_override(problem_type: str | None, goal: str, notes: list[str]) -> Optional[str]:
    """Return explicit balancing choice from newest note / goal (checking negations first), or None."""
    if problem_type != "classification":
        return "none"
    for text in reversed([goal, *notes]):
        t = text.lower()
        if "class_weight" in t or "class weight" in t:
            return "class_weight"
        if is_no_smote(t):
            return "none"
        if "smote" in t:
            return "smote"
    return None


def _explicit_duplicate_override(notes: list[str]) -> Optional[bool]:
    """Return True to drop duplicates, False to keep them, or None if unmentioned."""
    for text in reversed(notes):
        t = text.lower()
        if any(p in t for p in ("keep duplicate", "no dedup", "skip duplicate", "don't drop duplicate", "dont drop duplicate", "do not drop duplicate", "without dropping duplicate")):
            return False
        if any(p in t for p in ("drop duplicate", "remove duplicate", "dedup")):
            return True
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


def _compute_plan_diff(prev_plan: dict[str, Any] | None, new_plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Return exact changed fields between previous and updated cleaning plans."""
    if not prev_plan:
        return []
    pairs = [
        ("outliers.method", prev_plan.get("outliers", {}).get("method"), new_plan.get("outliers", {}).get("method")),
        ("balancing.strategy", prev_plan.get("balancing", {}).get("strategy"), new_plan.get("balancing", {}).get("strategy")),
        ("duplicates.action", prev_plan.get("duplicates", {}).get("action"), new_plan.get("duplicates", {}).get("action")),
        (
            "feature_engineering.rare_label_encoding",
            prev_plan.get("feature_engineering", {}).get("rare_label_encoding"),
            new_plan.get("feature_engineering", {}).get("rare_label_encoding"),
        ),
    ]
    return [{"field": f, "before": b, "after": a} for f, b, a in pairs if b != a]


def build_cleaning_plan(
    df: pd.DataFrame,
    quality_report: dict,
    target: str | None = None,
    problem_type: str | None = None,
    goal: str = "",
    revision_notes: list[str] | None = None,
    canonical_overrides: dict[str, list[str]] | None = None,
    current_plan: dict[str, Any] | None = None,
    typed_overrides: dict[str, Any] | None = None,
) -> tuple[dict, dict[str, list[str]]]:
    """Build a pre-approval cleaning & prep plan without mutating the raw DataFrame."""
    notes = revision_notes or []
    overrides = canonical_overrides or {}
    typed = typed_overrides or {}
    prior = current_plan or None

    breakdown = quality_report.get("breakdown", {})
    outlier_cols = breakdown.get("outlier_columns", {})
    dup_count = int(breakdown.get("duplicate_rows", df.duplicated().sum()))
    imbalance_ratio = breakdown.get("imbalance_ratio")

    text_cols = cleaning.find_text_columns(df, target=target)
    canonical_lists: dict[str, list[str]] = {
        col: (overrides.get(col) or cleaning.suggest_canonical(df[col])) for col in text_cols
    }

    base_outlier = (prior or {}).get("outliers", {}).get("method") or "iqr"
    base_balance = (prior or {}).get("balancing", {}).get("strategy")
    if base_balance is None:
        base_balance = (
            "class_weight" if (problem_type == "classification" and (imbalance_ratio is None or imbalance_ratio >= 1.5)) else "none"
        )
    elif problem_type != "classification":
        base_balance = "none"
    base_drop_dupes = (prior or {}).get("duplicates", {}).get("action", "drop_duplicates") != "skip_duplicates"
    rare_default = any(df[c].nunique(dropna=True) > 10 for c in text_cols)
    rare_label = bool((prior or {}).get("feature_engineering", {}).get("rare_label_encoding", rare_default))

    active_notes = notes[-1:] if prior else notes
    explicit_outlier = _explicit_outlier_override(active_notes)
    explicit_balance = _explicit_balance_override(problem_type, "" if prior else goal, active_notes)
    explicit_dupes = _explicit_duplicate_override(active_notes)

    reasoning = (prior or {}).get("reasoning", "")
    web_research = list((prior or {}).get("web_research", []))
    drop_dupes = base_drop_dupes

    if prior:
        # Revisions only apply explicit keywords from the newest note over the prior plan
        outlier_method = explicit_outlier or base_outlier
        balance_strategy = explicit_balance or base_balance
        if explicit_dupes is not None:
            drop_dupes = explicit_dupes
    else:
        default_outlier = explicit_outlier or base_outlier
        default_balance = explicit_balance or base_balance
        llm_outlier, llm_balance, llm_reason, llm_research = _llm_advise_cleaning(
            problem_type, goal, quality_report, notes, default_outlier, default_balance
        )
        outlier_method = explicit_outlier or llm_outlier
        balance_strategy = explicit_balance or llm_balance
        if explicit_dupes is not None:
            drop_dupes = explicit_dupes
        reasoning = llm_reason or reasoning
        web_research = llm_research or web_research

    # Typed controls always take highest precedence over text / LLM proposals
    if typed.get("outlier_method") in _ALLOWED_OUTLIERS:
        outlier_method = typed["outlier_method"]
    if typed.get("balance_strategy") in _ALLOWED_BALANCE:
        balance_strategy = typed["balance_strategy"] if problem_type == "classification" else "none"
    if typed.get("drop_duplicates") is not None:
        drop_dupes = bool(typed["drop_duplicates"])

    dup_action = "skip_duplicates" if not drop_dupes else ("drop_duplicates" if dup_count > 0 else "none_needed")
    text_previews = {col: cleaning.preview_canonical_changes(df[col], canonical_lists[col]) for col in text_cols}

    plan = {
        "text_cleaning": {
            "columns": text_cols,
            "operations": ["strip", "lowercase", "rapidfuzz_canonical_map"],
            "previews": text_previews,
        },
        "duplicates": {
            "duplicate_rows": dup_count,
            "action": dup_action,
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
    plan["last_diff"] = _compute_plan_diff(prior, plan)
    return plan, canonical_lists
