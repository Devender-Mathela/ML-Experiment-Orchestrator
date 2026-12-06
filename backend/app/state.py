"""RunState: shared object holding everything about a single experiment run."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
import pandas as pd


@dataclass
class RunState:
    run_id: str
    target: Optional[str] = None
    goal: str = ""
    problem_type: Optional[str] = None          # classification | regression | clustering
    status: str = "created"                     # created -> waiting_approval -> done -> waiting_deploy_approval -> packaged
    df: Optional[pd.DataFrame] = None           # raw uploaded dataset

    # Phase 1A outputs (before human approval)
    plan: dict[str, Any] = field(default_factory=dict)
    quality_report: dict[str, Any] = field(default_factory=dict)
    eda_charts: dict[str, Any] = field(default_factory=dict)
    cleaning_plan: dict[str, Any] = field(default_factory=dict)
    canonical_lists: dict[str, list[str]] = field(default_factory=dict)
    revision_notes: list[str] = field(default_factory=list)

    # Phase 1B outputs (after human approval)
    clean_diff: dict[str, Any] = field(default_factory=dict)
    split_info: dict[str, Any] = field(default_factory=dict)
    post_validation: dict[str, Any] = field(default_factory=dict)

    # Phase 2A outputs (validation / OOF selection ONLY — X_test untouched)
    model_plan: dict[str, Any] = field(default_factory=dict)
    target_metric: Optional[str] = None
    target_threshold: Optional[float] = None
    leaderboard: list[dict[str, Any]] = field(default_factory=list)
    best_model_name: Optional[str] = None
    best_params: dict[str, Any] = field(default_factory=dict)
    val_metrics: dict[str, Any] = field(default_factory=dict)
    retry_count: int = 0
    shap_summary: dict[str, Any] = field(default_factory=dict)
    insights_report: str = ""
    val_charts: dict[str, Any] = field(default_factory=dict)
    eval_charts: dict[str, Any] = field(default_factory=dict)
    mlflow_run_id: Optional[str] = None

    # Phase 2B outputs (final holdout evaluation ONCE after human lock + packaging)
    test_metrics: dict[str, Any] = field(default_factory=dict)
    holdout_evaluated: bool = False
    evaluation_mode: str = "standard"           # standard | exploratory (if rerun after holdout revealed)
    deploy_approved: bool = False
    packaged: bool = False

    # LLM & Tavily research metadata
    reasoning: str = ""
    web_research: list[dict[str, Any]] = field(default_factory=list)

    # Tracking, logs, jobs, and artifacts
    active_job_id: Optional[str] = None
    events: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)
    error: Optional[str] = None
    artifacts: dict[str, Any] = field(default_factory=dict)

    def add_log(self, msg: str) -> None:
        self.log.append(msg)

    def add_event(self, step: str, message: str, status: str = "info") -> None:
        """Record a live timeline event and mirror it to the text log."""
        self.events.append({
            "step": step,
            "message": message,
            "status": status,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        self.add_log(f"[{step}] {message}")

    def to_view(self) -> dict[str, Any]:
        """Return JSON-safe state for the API (excludes the raw DataFrame)."""
        return {
            "run_id": self.run_id,
            "target": self.target,
            "goal": self.goal,
            "problem_type": self.problem_type,
            "status": self.status,
            "plan": self.plan,
            "quality_report": self.quality_report,
            "cleaning_plan": self.cleaning_plan,
            "canonical_lists": self.canonical_lists,
            "revision_notes": self.revision_notes,
            "clean_diff": self.clean_diff,
            "split_info": self.split_info,
            "post_validation": self.post_validation,
            "model_plan": self.model_plan,
            "target_metric": self.target_metric,
            "target_threshold": self.target_threshold,
            "leaderboard": self.leaderboard,
            "best_model_name": self.best_model_name,
            "best_params": self.best_params,
            "val_metrics": self.val_metrics,
            "test_metrics": self.test_metrics,
            "holdout_evaluated": self.holdout_evaluated,
            "evaluation_mode": self.evaluation_mode,
            "retry_count": self.retry_count,
            "shap_summary": self.shap_summary,
            "insights_report": self.insights_report,
            "val_charts": self.val_charts,
            "eval_charts": self.eval_charts,
            "mlflow_run_id": self.mlflow_run_id,
            "deploy_approved": self.deploy_approved,
            "packaged": self.packaged,
            "reasoning": self.reasoning,
            "web_research": self.web_research,
            "active_job_id": self.active_job_id,
            "events": self.events,
            "metrics": self.metrics,
            "log": self.log,
            "error": self.error,
            "artifacts": self.artifacts,
        }
