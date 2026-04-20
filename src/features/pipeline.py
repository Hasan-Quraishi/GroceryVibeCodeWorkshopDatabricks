"""PySpark feature engineering pipeline.

Flow:
    retail_summary + food_inflation_yoy
        → add_lag_features      (Window partitioned by state + industry)
        → add_seasonal_features (month_of_year, quarter, is_december, is_q4)
        → add_growth_features   (MoM and YoY growth percentages)
        → join CPI on state + year + quarter
        → drop rows whose lag_12m is null (first year per group)
        → write to `retail_features`

Growth calculations delegate to the pure-Python helpers in `logic.py` via
`F.when` expressions rather than UDFs — UDFs block Catalyst optimization
and kill partition pruning. The math is tiny arithmetic, so keeping it in
native Spark SQL is both correct and fast.
"""
from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src.config import PATHS

_LAGS = (1, 3, 6, 12)


def _month_window() -> Window:
    return Window.partitionBy("state", "industry").orderBy("month")


def add_lag_features(df: DataFrame) -> DataFrame:
    """Add `turnover_lag_{1,3,6,12}m` columns using PySpark Window.

    Lags are computed per (state, industry) so a state's first observation
    doesn't borrow from another state's previous month — that's the classic
    partition-leak bug these Windows prevent.
    """
    window = _month_window()
    out = df
    for lag in _LAGS:
        out = out.withColumn(f"turnover_lag_{lag}m", F.lag("turnover_millions", lag).over(window))
    return out


def add_seasonal_features(df: DataFrame) -> DataFrame:
    """Add `month_of_year`, `quarter`, `is_december`, `is_q4` from the `month` column."""
    return (
        df.withColumn("month_of_year", F.month("month"))
        .withColumn("quarter", F.quarter("month"))
        .withColumn("is_december", F.month("month") == 12)
        .withColumn("is_q4", F.quarter("month") == 4)
    )


def add_growth_features(df: DataFrame) -> DataFrame:
    """Add `turnover_mom_growth` and `turnover_yoy_growth` as percentage changes.

    Requires `add_lag_features` to have run first — both calculations read
    the `_lag_1m` and `_lag_12m` columns it produces.
    """
    safe_div = lambda num, denom: F.when(  # noqa: E731 — local helper
        (denom.isNotNull()) & (denom != 0),
        (num / denom) * 100.0,
    )
    return df.withColumn(
        "turnover_mom_growth",
        safe_div(
            F.col("turnover_millions") - F.col("turnover_lag_1m"),
            F.col("turnover_lag_1m"),
        ),
    ).withColumn(
        "turnover_yoy_growth",
        safe_div(
            F.col("turnover_millions") - F.col("turnover_lag_12m"),
            F.col("turnover_lag_12m"),
        ),
    )


def _with_year_quarter(df: DataFrame) -> DataFrame:
    """Ensure `year` and `quarter` are on the DataFrame so CPI can join on them."""
    out = df
    if "year" not in out.columns:
        out = out.withColumn("year", F.year("month"))
    if "quarter" not in out.columns:
        out = out.withColumn("quarter", F.quarter("month"))
    return out


def join_cpi(features_df: DataFrame, cpi_df: DataFrame) -> DataFrame:
    """Left-join food inflation on state + year + quarter.

    Left-join not inner: we'd rather serve a turnover prediction with a
    null CPI than drop a row because CPI is late.
    """
    features_df = _with_year_quarter(features_df)
    joined = features_df.join(
        cpi_df.select("state", "year", "quarter", "yoy_change_pct"),
        on=["state", "year", "quarter"],
        how="left",
    )
    return joined.withColumnRenamed("yoy_change_pct", "cpi_yoy_change")


def build_feature_table(retail_df: DataFrame, cpi_df: DataFrame) -> DataFrame:
    """Compose the full feature-engineering chain and drop rows missing lag_12m.

    The drop matches Lab 1's spec: the first year of every (state, industry)
    group lacks a full year of history, so models can't use those rows.
    """
    enriched = add_growth_features(
        add_seasonal_features(add_lag_features(retail_df))
    )
    enriched = join_cpi(enriched, cpi_df)
    final = enriched.dropna(subset=["turnover_lag_12m"])
    # Keep a tidy column order — makes downstream sanity checks easier to eyeball.
    ordered = [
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
    return final.select(*ordered)


def run_pipeline(spark: SparkSession) -> DataFrame:
    """Read gold tables from Unity Catalog, build features, write the feature table.

    Only for cluster use — reads from and writes to `workshop_vibe_coding.<schema>`.
    """
    retail = spark.table(PATHS.retail_summary)
    cpi = spark.table(PATHS.food_inflation_yoy)
    features = build_feature_table(retail, cpi)
    features.write.mode("overwrite").saveAsTable(PATHS.retail_features)
    return features


if __name__ == "__main__":
    # Manual invocation for the cluster-side run.
    spark = SparkSession.builder.appName("retail-features").getOrCreate()
    run_pipeline(spark)
