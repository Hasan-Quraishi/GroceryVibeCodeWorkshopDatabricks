"""Source-agnostic feature loader.

EDA and training call `load_features(source=...)` and get a pandas DataFrame
back — no branching in their own code. The loader handles the two backends:

    source="uc":        spark.table(PATHS.retail_features).toPandas()
    source="synthetic": make_retail_summary + make_cpi_yoy → build_features_pandas

Both paths return the same columns in the same order, so downstream code
is identical between local and cluster runs.
"""
from __future__ import annotations

from typing import Literal

import pandas as pd

from src.config import PATHS
from src.features.logic import (
    calc_mom_growth,
    calc_yoy_growth,
    extract_seasonal_features,
)
from src.features.synthetic import make_cpi_yoy, make_retail_summary


FEATURE_COLUMNS: list[str] = [
    "state",
    "industry",
    "month",
    "turnover_millions",
    "turnover_lag_1m",
    "turnover_lag_3m",
    "turnover_lag_6m",
    "turnover_lag_12m",
    "month_of_year",
    "quarter",
    "is_december",
    "is_q4",
    "turnover_mom_growth",
    "turnover_yoy_growth",
    "cpi_yoy_change",
]

_LAGS = (1, 3, 6, 12)


def build_features_pandas(retail_df: pd.DataFrame, cpi_df: pd.DataFrame) -> pd.DataFrame:
    """Pandas equivalent of `pipeline.build_feature_table` — same output schema.

    Useful for local development, EDA, and the app's per-prediction feature lookup.
    """
    df = retail_df.sort_values(["state", "industry", "month"]).reset_index(drop=True)

    for lag in _LAGS:
        df[f"turnover_lag_{lag}m"] = df.groupby(["state", "industry"])[
            "turnover_millions"
        ].shift(lag)

    seasonal_rows = [extract_seasonal_features(d) for d in df["month"]]
    seasonal_df = pd.DataFrame(seasonal_rows)
    df = pd.concat([df, seasonal_df], axis=1)

    df["turnover_mom_growth"] = df.apply(
        lambda r: calc_mom_growth(r["turnover_millions"], r["turnover_lag_1m"]),
        axis=1,
    )
    df["turnover_yoy_growth"] = df.apply(
        lambda r: calc_yoy_growth(r["turnover_millions"], r["turnover_lag_12m"]),
        axis=1,
    )

    # Attach CPI by year + quarter (CPI is quarterly).
    df["year"] = pd.to_datetime(df["month"]).dt.year
    cpi = cpi_df[["state", "year", "quarter", "yoy_change_pct"]].rename(
        columns={"yoy_change_pct": "cpi_yoy_change"}
    )
    df = df.merge(cpi, on=["state", "year", "quarter"], how="left")

    df = df.dropna(subset=["turnover_lag_12m"]).reset_index(drop=True)
    return df[FEATURE_COLUMNS].copy()


def load_features(
    source: Literal["uc", "synthetic"] = "synthetic",
    spark=None,
) -> pd.DataFrame:
    """Return the feature table as pandas. Switch backends via `source`."""
    if source == "uc":
        if spark is None:
            raise ValueError("Reading from Unity Catalog requires an active SparkSession.")
        return spark.table(PATHS.retail_features).toPandas()

    if source == "synthetic":
        retail = make_retail_summary()
        cpi = make_cpi_yoy()
        return build_features_pandas(retail, cpi)

    raise ValueError(f"Unknown source: {source!r}")
