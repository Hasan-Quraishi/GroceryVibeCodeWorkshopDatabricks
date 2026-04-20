"""Pure-Python feature engineering primitives.

These functions are framework-free: they take plain lists / dates / dicts and
return plain Python types. The PySpark pipeline in `pipeline.py` wraps
`extract_seasonal_features`, `calc_mom_growth`, and `calc_yoy_growth` as
UDF-adjacent helpers; `create_lag_series` is the reference implementation
that `F.lag(..., N)` over a Window must match.

Keeping the math here means (a) we can unit-test in sub-second without
Spark, and (b) the cluster pipeline and the app's feature-lookup code
share one source of truth.
"""
from __future__ import annotations

from datetime import date
from typing import Any


def create_lag_series(values: list[float], lag: int) -> list[float | None]:
    """Shift a list by `lag` positions; the first `lag` entries become None.

    Matches PySpark's `F.lag(col, lag).over(Window.partitionBy(...).orderBy(...))`.
    """
    if lag < 0:
        raise ValueError("lag must be non-negative")
    return [None if i < lag else values[i - lag] for i in range(len(values))]


def extract_seasonal_features(d: date) -> dict[str, Any]:
    """Decompose a date into month, quarter, and the two boolean flags we use."""
    month = d.month
    quarter = (month - 1) // 3 + 1
    return {
        "month_of_year": month,
        "quarter": quarter,
        "is_december": month == 12,
        "is_q4": quarter == 4,
    }


def calc_mom_growth(current: float, previous: float | None) -> float | None:
    """Month-over-month growth as a percentage. None propagates through."""
    if previous is None or previous == 0:
        return None
    return ((current - previous) / previous) * 100.0


def calc_yoy_growth(current: float, year_ago: float | None) -> float | None:
    """Year-over-year growth as a percentage. None propagates through."""
    if year_ago is None or year_ago == 0:
        return None
    return ((current - year_ago) / year_ago) * 100.0


def build_feature_row(
    state: str,
    industry: str,
    month: date,
    turnover: float,
    lag_values: dict[str, float | None],
    cpi_yoy_change: float | None = None,
) -> dict[str, Any]:
    """Assemble a single feature row — the unit the PySpark pipeline produces per row.

    `lag_values` is a sparse dict keyed by `lag_1m`, `lag_3m`, `lag_6m`, `lag_12m`.
    Missing keys become None features (acceptable for early rows before 12 months
    of history are available).
    """
    seasonal = extract_seasonal_features(month)
    return {
        "state": state,
        "industry": industry,
        "month": month,
        "turnover_millions": turnover,
        "turnover_lag_1m": lag_values.get("lag_1m"),
        "turnover_lag_3m": lag_values.get("lag_3m"),
        "turnover_lag_6m": lag_values.get("lag_6m"),
        "turnover_lag_12m": lag_values.get("lag_12m"),
        **seasonal,
        "turnover_mom_growth": calc_mom_growth(turnover, lag_values.get("lag_1m")),
        "turnover_yoy_growth": calc_yoy_growth(turnover, lag_values.get("lag_12m")),
        "cpi_yoy_change": cpi_yoy_change,
    }
