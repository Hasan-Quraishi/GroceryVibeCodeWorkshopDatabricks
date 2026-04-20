"""Exploratory data analysis + MLflow artifact logging.

Produces three artifacts logged to the feature-engineering MLflow run:

    - correlation_heatmap.png : Pearson correlation between numeric features
    - turnover_trends.png     : monthly turnover time series per state
    - seasonal_boxplot.png    : turnover distribution by month (seasonality view)

Also logs params (n_features, n_rows, date_range) and metrics (null pct per
feature, rows per state). Teams walk their reviewer through this run during
Show & Tell.

Run: uv run python -m src.eda.analyze
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no $DISPLAY dependency
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from src.config import EXPERIMENT_NAME  # noqa: E402
from src.features.loader import load_features  # noqa: E402
from src.mlflow_setup import init_mlflow, resolve_experiment_name  # noqa: E402


_NUMERIC_FEATURES = [
    "turnover_millions",
    "turnover_lag_1m",
    "turnover_lag_3m",
    "turnover_lag_6m",
    "turnover_lag_12m",
    "turnover_mom_growth",
    "turnover_yoy_growth",
    "cpi_yoy_change",
    "month_of_year",
    "quarter",
]


def plot_correlation_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    """Save a Pearson correlation heatmap of numeric features.

    Absolute values > 0.9 flag likely redundancy (we keep both anyway — tree
    models handle correlated features fine, but it's useful info).
    """
    corr = df[_NUMERIC_FEATURES].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax,
    )
    ax.set_title("Feature Correlation — Grocery Forecasting")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_turnover_trends(df: pd.DataFrame, out_path: Path, top_n: int = 3) -> None:
    """Line chart of monthly turnover for the top N states by mean turnover."""
    ranked = (
        df.groupby("state")["turnover_millions"].mean().sort_values(ascending=False)
    )
    top_states = ranked.head(top_n).index.tolist()
    wide = df[df["state"].isin(top_states)].pivot_table(
        index="month", columns="state", values="turnover_millions", aggfunc="sum"
    )

    fig, ax = plt.subplots(figsize=(11, 5))
    wide.plot(ax=ax, marker="o", linewidth=1.5)
    ax.set_title(f"Monthly Turnover — Top {top_n} States (Food Retailing)")
    ax.set_ylabel("$M per month")
    ax.set_xlabel("Month")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_seasonal_boxplot(df: pd.DataFrame, out_path: Path) -> None:
    """Box plot of turnover grouped by month_of_year — makes seasonality visible."""
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.boxplot(
        data=df,
        x="month_of_year",
        y="turnover_millions",
        hue="month_of_year",
        palette="Blues",
        legend=False,
        ax=ax,
    )
    ax.set_title("Turnover Distribution by Month of Year")
    ax.set_xlabel("Month")
    ax.set_ylabel("Turnover ($M)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-state mean/std of turnover + mean of growth features — logged as CSV."""
    return (
        df.groupby("state")
        .agg(
            rows=("turnover_millions", "size"),
            mean_turnover=("turnover_millions", "mean"),
            std_turnover=("turnover_millions", "std"),
            mean_mom_growth=("turnover_mom_growth", "mean"),
            mean_yoy_growth=("turnover_yoy_growth", "mean"),
            mean_cpi_yoy=("cpi_yoy_change", "mean"),
        )
        .round(2)
        .reset_index()
    )


def log_eda_run(df: pd.DataFrame, experiment_name: str = EXPERIMENT_NAME) -> str:
    """Start a feature-engineering MLflow run, log params/metrics/artifacts, return run ID."""
    init_mlflow()
    mlflow.set_experiment(resolve_experiment_name(experiment_name))

    with mlflow.start_run(run_name="feature-engineering-eda") as run:
        mlflow.log_param("n_features", len(df.columns))
        mlflow.log_param("n_rows", len(df))
        mlflow.log_param("n_states", df["state"].nunique())
        mlflow.log_param("date_min", str(df["month"].min()))
        mlflow.log_param("date_max", str(df["month"].max()))
        mlflow.set_tag("team_name", "hasan-jithin")
        mlflow.set_tag("track", "data_science")
        mlflow.set_tag("phase", "feature_engineering")

        # Null fraction per numeric feature — should be 0 for survivors.
        for col in _NUMERIC_FEATURES:
            mlflow.log_metric(f"null_pct__{col}", float(df[col].isna().mean()))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            heatmap = tmp_path / "correlation_heatmap.png"
            trends = tmp_path / "turnover_trends.png"
            boxplot = tmp_path / "seasonal_boxplot.png"
            summary = tmp_path / "feature_summary.csv"

            plot_correlation_heatmap(df, heatmap)
            plot_turnover_trends(df, trends)
            plot_seasonal_boxplot(df, boxplot)
            _feature_summary(df).to_csv(summary, index=False)

            for path in (heatmap, trends, boxplot, summary):
                mlflow.log_artifact(str(path))

        print(f"Logged EDA run: {run.info.run_id}")
        print(f"Experiment URL suffix: #/experiments/{run.info.experiment_id}/runs/{run.info.run_id}")
        return run.info.run_id


def main() -> None:
    df = load_features(source="synthetic")
    log_eda_run(df)


if __name__ == "__main__":
    main()
