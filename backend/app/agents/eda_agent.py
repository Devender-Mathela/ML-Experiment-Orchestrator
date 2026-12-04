"""Full EDA Agent: builds Plotly chart specs and summary tables for pre-approval review."""
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _fig_to_dict(fig: go.Figure) -> dict:
    """Convert a Plotly figure into a pure JSON-serializable dict."""
    fig.update_layout(template="plotly_white", margin=dict(l=40, r=20, t=50, b=40))
    return json.loads(fig.to_json())


def _missingness_chart(df: pd.DataFrame) -> dict:
    miss = df.isna().sum()
    miss_df = pd.DataFrame({"column": miss.index, "missing_count": miss.values})
    fig = px.bar(
        miss_df, x="column", y="missing_count",
        title="Missing Values by Column",
        labels={"column": "Column", "missing_count": "Missing Rows"},
    )
    return _fig_to_dict(fig)


def _numeric_distributions_chart(df: pd.DataFrame, num_cols: list[str]) -> dict | None:
    cols = num_cols[:6]
    if not cols:
        return None
    fig = make_subplots(rows=1, cols=len(cols), subplot_titles=cols)
    for idx, col in enumerate(cols, start=1):
        fig.add_trace(go.Histogram(x=df[col].dropna(), name=col, showlegend=False), row=1, col=idx)
    fig.update_layout(title_text="Numeric Distributions", height=320)
    return _fig_to_dict(fig)


def _outlier_boxplots_chart(df: pd.DataFrame, num_cols: list[str]) -> dict | None:
    cols = num_cols[:6]
    if not cols:
        return None
    fig = make_subplots(rows=1, cols=len(cols), subplot_titles=cols)
    for idx, col in enumerate(cols, start=1):
        fig.add_trace(go.Box(y=df[col].dropna(), name=col, boxpoints="outliers", showlegend=False), row=1, col=idx)
    fig.update_layout(title_text="Outlier Boxplots (Numeric Features)", height=340)
    return _fig_to_dict(fig)


def _correlation_heatmap_chart(df: pd.DataFrame, num_cols: list[str]) -> dict | None:
    if len(num_cols) < 2:
        return None
    corr = df[num_cols].corr(numeric_only=True).round(2)
    fig = px.imshow(corr, text_auto=True, aspect="auto", title="Correlation Matrix", zmin=-1, zmax=1, color_continuous_scale="RdBu_r")
    return _fig_to_dict(fig)


def _categorical_counts_chart(df: pd.DataFrame, cat_cols: list[str]) -> dict | None:
    cols = [c for c in cat_cols if df[c].nunique(dropna=True) <= 30][:3]
    if not cols:
        return None
    fig = make_subplots(rows=1, cols=len(cols), subplot_titles=cols)
    for idx, col in enumerate(cols, start=1):
        vc = df[col].fillna("<missing>").astype(str).value_counts().head(10)
        fig.add_trace(go.Bar(x=vc.index.tolist(), y=vc.values.tolist(), name=col, showlegend=False), row=1, col=idx)
    fig.update_layout(title_text="Categorical Top Values (Raw)", height=340)
    return _fig_to_dict(fig)


def _target_chart(df: pd.DataFrame, target: str | None, problem_type: str | None) -> dict | None:
    if not target or target not in df.columns or problem_type == "clustering":
        return None
    if problem_type == "classification":
        vc = df[target].astype(str).value_counts().reset_index()
        vc.columns = [target, "count"]
        fig = px.bar(vc, x=target, y="count", title=f"Target Class Balance: {target}")
    else:
        fig = px.histogram(df, x=target, title=f"Target Distribution: {target}")
    return _fig_to_dict(fig)


def _summary_tables(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str]) -> dict:
    num_stats = []
    for col in num_cols:
        s = df[col].dropna()
        if s.empty:
            continue
        num_stats.append({
            "column": col,
            "missing": int(df[col].isna().sum()),
            "mean": round(float(s.mean()), 2),
            "std": round(float(s.std()), 2) if len(s) > 1 else 0.0,
            "min": round(float(s.min()), 2),
            "median": round(float(s.median()), 2),
            "max": round(float(s.max()), 2),
            "skew": round(float(s.skew()), 2) if len(s) >= 3 else 0.0,
        })

    cat_stats = []
    for col in cat_cols:
        vc = df[col].dropna().astype(str).value_counts()
        cat_stats.append({
            "column": col,
            "missing": int(df[col].isna().sum()),
            "unique": int(df[col].nunique(dropna=True)),
            "top_value": vc.index[0] if not vc.empty else None,
            "top_count": int(vc.iloc[0]) if not vc.empty else 0,
        })

    preview_df = df.head(10).copy()
    preview_rows = json.loads(preview_df.to_json(orient="records"))
    return {"numeric": num_stats, "categorical": cat_stats, "preview_rows": preview_rows}


def generate_eda(df: pd.DataFrame, target: str | None = None, problem_type: str | None = None) -> dict:
    """Build full Plotly EDA figures and summary tables from the raw DataFrame."""
    num_cols = df.select_dtypes("number").columns.tolist()
    feat_num_cols = [c for c in num_cols if c != target]
    cat_cols = [c for c in df.select_dtypes(exclude="number").columns if c != target]

    charts = {
        "missingness": _missingness_chart(df),
        "numeric_distributions": _numeric_distributions_chart(df, feat_num_cols),
        "outliers_boxplot": _outlier_boxplots_chart(df, feat_num_cols),
        "correlation_heatmap": _correlation_heatmap_chart(df, num_cols),
        "categorical_counts": _categorical_counts_chart(df, cat_cols),
        "target_distribution": _target_chart(df, target, problem_type),
    }
    return {
        "charts": {k: v for k, v in charts.items() if v is not None},
        "tables": _summary_tables(df, feat_num_cols, cat_cols),
    }
