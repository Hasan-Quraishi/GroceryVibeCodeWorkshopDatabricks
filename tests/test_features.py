"""PySpark tests for the feature engineering pipeline.

Slower than `test_features_local.py` — starts a SparkSession — but
verifies the Window partitioning, joins with CPI, and output schema.

Run: uv run pytest tests/test_features.py -q
"""
from __future__ import annotations

from datetime import date

import pytest
from pyspark.sql import functions as F

from src.features.pipeline import (
    add_growth_features,
    add_lag_features,
    add_seasonal_features,
    build_feature_table,
)


# ── Lag features ───────────────────────────────────────────────────


def test_lag_features_partition_by_state_industry(retail_multi_state):
    """Lag values for VIC must not be pulled from NSW rows (wrong partition leak)."""
    lagged = add_lag_features(retail_multi_state)
    # First VIC row should have null lag_1m, not an NSW value.
    first_vic = (
        lagged.filter("state = 'Victoria'").orderBy("month").limit(1).collect()[0]
    )
    assert first_vic["turnover_lag_1m"] is None


def test_lag_1m_equals_previous_month(retail_24_months):
    rows = add_lag_features(retail_24_months).orderBy("month").collect()
    assert rows[1]["turnover_lag_1m"] == rows[0]["turnover_millions"]
    assert rows[5]["turnover_lag_1m"] == rows[4]["turnover_millions"]


def test_lag_12m_null_for_first_year(retail_24_months):
    rows = add_lag_features(retail_24_months).orderBy("month").collect()
    for i in range(12):
        assert rows[i]["turnover_lag_12m"] is None, f"row {i} should have null lag_12m"
    # 12 months in, lag_12m should equal month 0's turnover.
    assert rows[12]["turnover_lag_12m"] == rows[0]["turnover_millions"]


def test_lag_columns_present(retail_24_months):
    cols = set(add_lag_features(retail_24_months).columns)
    for expected in ("turnover_lag_1m", "turnover_lag_3m", "turnover_lag_6m", "turnover_lag_12m"):
        assert expected in cols


# ── Seasonal features ──────────────────────────────────────────────


def test_seasonal_extracted_correctly(retail_24_months):
    df = add_seasonal_features(retail_24_months)
    rows = df.orderBy("month").collect()
    # Row 0 is January 2023.
    assert rows[0]["month_of_year"] == 1
    assert rows[0]["quarter"] == 1
    assert rows[0]["is_december"] is False
    # Row 11 is December 2023.
    assert rows[11]["month_of_year"] == 12
    assert rows[11]["quarter"] == 4
    assert rows[11]["is_december"] is True
    assert rows[11]["is_q4"] is True


def test_only_one_is_december_per_year(retail_24_months):
    df = add_seasonal_features(retail_24_months)
    december_count = df.filter(F.col("is_december")).count()
    # Two full years of data → exactly two December rows.
    assert december_count == 2


# ── Growth features ────────────────────────────────────────────────


def test_growth_features_computed(retail_24_months):
    """MoM and YoY growth match the hand-calculated values."""
    df = add_growth_features(add_lag_features(retail_24_months))
    rows = df.orderBy("month").collect()
    # Row 1: turnover 4050, previous 4000 → 1.25% MoM growth.
    assert rows[1]["turnover_mom_growth"] == pytest.approx(1.25, rel=1e-3)
    # Row 12 (Jan 2024, value 4600): vs Jan 2023 (4000) → 15.0% YoY growth.
    assert rows[12]["turnover_yoy_growth"] == pytest.approx(15.0, rel=1e-3)


# ── Full feature table ─────────────────────────────────────────────


def test_build_feature_table_schema(retail_24_months, cpi_yoy):
    features = build_feature_table(retail_24_months, cpi_yoy)
    expected_cols = {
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
    }
    assert expected_cols.issubset(set(features.columns))


def test_feature_table_key_columns_not_null(retail_24_months, cpi_yoy):
    features = build_feature_table(retail_24_months, cpi_yoy)
    # Rows with null lag_12m are dropped — but key columns are never null on survivors.
    for key in ("state", "industry", "month", "turnover_millions"):
        null_count = features.filter(F.col(key).isNull()).count()
        assert null_count == 0, f"{key} has {null_count} nulls"


def test_feature_table_cpi_joined(retail_24_months, cpi_yoy):
    """cpi_yoy_change joined on state + year + quarter — Jan 2024 should match 2024-Q1 value."""
    features = build_feature_table(retail_24_months, cpi_yoy).orderBy("month").collect()
    jan_2024 = [r for r in features if r["month"] == date(2024, 1, 1)][0]
    assert jan_2024["cpi_yoy_change"] == 3.5  # NSW 2024 Q1 per fixture


def test_feature_table_drops_rows_missing_lag_12m(retail_24_months, cpi_yoy):
    """Rows in the first year (no lag_12m available) are filtered out of the final table."""
    features = build_feature_table(retail_24_months, cpi_yoy)
    assert features.filter(F.col("turnover_lag_12m").isNull()).count() == 0
