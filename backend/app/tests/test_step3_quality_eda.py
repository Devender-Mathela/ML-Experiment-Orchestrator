import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents import eda_agent, quality_agent
from sample_data import make_messy


def test_quality_agent_scores_messy_data():
    df = make_messy(120)
    report = quality_agent.evaluate_quality(
        df, Path("runs/test_q"), target="churn", problem_type="classification", run_profile=False
    )
    assert 0 <= report["score"] < 100
    assert report["grade"] in {"Good", "Fair", "Needs Cleaning"}
    assert report["breakdown"]["duplicate_rows"] > 0
    assert "city" in report["breakdown"]["noisy_text_columns"]
    assert "income" in report["breakdown"]["outlier_columns"]
    assert len(report["warnings"]) >= 3


def test_eda_agent_produces_json_safe_plotly_charts():
    df = make_messy(120)
    eda = eda_agent.generate_eda(df, target="churn", problem_type="classification")
    charts = eda["charts"]
    for key in ("missingness", "numeric_distributions", "outliers_boxplot", "correlation_heatmap", "categorical_counts", "target_distribution"):
        assert key in charts
        assert "data" in charts[key] and "layout" in charts[key]

    # Ensure everything serializes cleanly to JSON for FastAPI responses
    dumped = json.dumps(eda)
    assert len(dumped) > 500
    assert len(eda["tables"]["preview_rows"]) == 10
