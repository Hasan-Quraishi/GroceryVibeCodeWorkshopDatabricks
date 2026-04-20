"""Fast pure-Python tests for feature engineering math.

Runs in <1s — no Spark, no Databricks. Every function under test lives in
`src.features.logic`. PySpark Window functions in `src.features.pipeline`
delegate to these same primitives, so getting these green means the
cluster-side pipeline is already correct in isolation.

Run: uv run pytest tests/test_features_local.py -q
"""
from __future__ import annotations

from datetime import date

import pytest

from src.features.logic import (
    build_feature_row,
    calc_mom_growth,
    calc_yoy_growth,
    create_lag_series,
    extract_seasonal_features,
)


class TestLagSeries:
    def test_lag_1_month(self):
        assert create_lag_series([100, 110, 120, 130, 140], lag=1) == [
            None,
            100,
            110,
            120,
            130,
        ]

    def test_lag_3_month(self):
        assert create_lag_series([100, 110, 120, 130, 140], lag=3) == [
            None,
            None,
            None,
            100,
            110,
        ]

    def test_lag_12_month_first_year_is_null(self):
        values = [1000 + i * 50 for i in range(24)]
        lags = create_lag_series(values, lag=12)
        assert all(v is None for v in lags[:12])
        assert lags[12] == values[0]
        assert lags[23] == values[11]

    def test_preserves_length(self):
        for lag in (1, 3, 6, 12):
            assert len(create_lag_series(list(range(100)), lag=lag)) == 100

    def test_empty_input(self):
        assert create_lag_series([], lag=1) == []


class TestSeasonalFeatures:
    def test_january(self):
        row = extract_seasonal_features(date(2024, 1, 1))
        assert row == {
            "month_of_year": 1,
            "quarter": 1,
            "is_december": False,
            "is_q4": False,
        }

    def test_december(self):
        row = extract_seasonal_features(date(2024, 12, 1))
        assert row["month_of_year"] == 12
        assert row["quarter"] == 4
        assert row["is_december"] is True
        assert row["is_q4"] is True

    def test_q4_months(self):
        for month in (10, 11, 12):
            row = extract_seasonal_features(date(2024, month, 1))
            assert row["is_q4"] is True
            assert row["quarter"] == 4

    def test_quarter_mapping(self):
        expected = {
            1: 1, 2: 1, 3: 1,
            4: 2, 5: 2, 6: 2,
            7: 3, 8: 3, 9: 3,
            10: 4, 11: 4, 12: 4,
        }
        for month, quarter in expected.items():
            assert extract_seasonal_features(date(2024, month, 1))["quarter"] == quarter

    def test_only_december_is_december(self):
        for month in range(1, 13):
            row = extract_seasonal_features(date(2024, month, 1))
            assert row["is_december"] == (month == 12)


class TestGrowthRates:
    def test_mom_positive(self):
        assert calc_mom_growth(4600, 4500) == pytest.approx(2.2222, rel=1e-3)

    def test_mom_negative(self):
        assert calc_mom_growth(4400, 4500) == pytest.approx(-2.2222, rel=1e-3)

    def test_mom_none_previous(self):
        assert calc_mom_growth(4500, None) is None

    def test_mom_zero_previous(self):
        assert calc_mom_growth(4500, 0) is None

    def test_yoy_positive(self):
        assert calc_yoy_growth(4500, 4200) == pytest.approx(7.1429, rel=1e-3)

    def test_yoy_none_year_ago(self):
        assert calc_yoy_growth(4500, None) is None

    def test_realistic_nsw_food_retail(self):
        # Jan 2024 vs Jan 2023, then Jan 2024 vs Dec 2023 (post-peak drop).
        assert calc_yoy_growth(4520.0, 4200.0) == pytest.approx(7.619, rel=1e-2)
        assert calc_mom_growth(4520.0, 4850.0) == pytest.approx(-6.804, rel=1e-2)


class TestFeatureRowAssembly:
    def test_complete_schema(self):
        row = build_feature_row(
            state="New South Wales",
            industry="Food retailing",
            month=date(2024, 6, 1),
            turnover=4600.0,
            lag_values={"lag_1m": 4500, "lag_3m": 4400, "lag_6m": 4300, "lag_12m": 4200},
            cpi_yoy_change=3.5,
        )
        expected = {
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
        assert set(row) == expected

    def test_key_columns_not_null(self):
        row = build_feature_row(
            state="Victoria",
            industry="Food retailing",
            month=date(2024, 3, 1),
            turnover=3900.0,
            lag_values={"lag_1m": 3800},
        )
        for key in ("state", "industry", "month", "turnover_millions"):
            assert row[key] is not None

    def test_missing_lags_propagate_to_nulls(self):
        row = build_feature_row(
            state="Queensland",
            industry="Food retailing",
            month=date(2023, 1, 1),
            turnover=2900.0,
            lag_values={},
        )
        assert row["turnover_lag_1m"] is None
        assert row["turnover_lag_12m"] is None
        assert row["turnover_mom_growth"] is None
        assert row["turnover_yoy_growth"] is None

    def test_seasonal_carried_through(self):
        row = build_feature_row(
            state="New South Wales",
            industry="Food retailing",
            month=date(2024, 12, 1),
            turnover=5200.0,
            lag_values={"lag_1m": 4800, "lag_12m": 4900},
        )
        assert row["month_of_year"] == 12
        assert row["is_december"] is True
        assert row["is_q4"] is True

    def test_growth_calculations_in_row(self):
        row = build_feature_row(
            state="New South Wales",
            industry="Food retailing",
            month=date(2024, 2, 1),
            turnover=4600.0,
            lag_values={"lag_1m": 4500, "lag_12m": 4200},
        )
        assert row["turnover_mom_growth"] == pytest.approx(2.2222, rel=1e-3)
        assert row["turnover_yoy_growth"] == pytest.approx(9.5238, rel=1e-3)
