"""Synthetic retail + CPI data for local development.

When the workshop Unity Catalog isn't reachable (sandboxed laptop, pre-workshop
setup, CI), these generators stand in for the real gold tables. They embed
realistic seasonality + a mild trend, so trained models show R² comparable
to what teams see on live data.

Load paths:
    from src.features.synthetic import make_retail_summary, make_cpi_yoy
    retail_pdf = make_retail_summary(n_years=3)
    cpi_pdf = make_cpi_yoy(n_years=3)

Outputs are pandas DataFrames matching the schema the PySpark pipeline expects
from `retail_summary` and `food_inflation_yoy`. Convert with
`spark.createDataFrame(pdf)` when testing pipeline.py end-to-end.
"""
from __future__ import annotations

from datetime import date
from typing import Iterable

import numpy as np
import pandas as pd


STATES: tuple[str, ...] = (
    "New South Wales",
    "Victoria",
    "Queensland",
    "South Australia",
    "Western Australia",
)

INDUSTRIES: tuple[str, ...] = ("Food retailing",)

# Rough base turnover ($M/month) per state — approximate ABS Retail Trade
# scale so predictions land in a realistic range.
_STATE_BASE: dict[str, float] = {
    "New South Wales": 4500.0,
    "Victoria": 3800.0,
    "Queensland": 2900.0,
    "South Australia": 950.0,
    "Western Australia": 1600.0,
}


def _monthly_turnover(base: float, i: int, rng: np.random.Generator) -> float:
    """Base + linear trend + Australian seasonal pattern + small noise."""
    month_num = (i % 12) + 1
    year_offset = i // 12
    value = base * (1.0 + 0.02 * year_offset)  # 2% annual growth
    if month_num == 12:
        value *= 1.15  # December spike
    elif month_num == 1:
        value *= 0.92  # January dip
    elif month_num in (6, 7):
        value *= 0.96  # Winter dip (southern hemisphere)
    value += rng.normal(0, base * 0.01)  # 1% noise
    return float(value)


def make_retail_summary(
    n_years: int = 3,
    start_year: int = 2022,
    states: Iterable[str] = STATES,
    industries: Iterable[str] = INDUSTRIES,
    seed: int = 42,
) -> pd.DataFrame:
    """Return `retail_summary`-shaped pandas DataFrame: state × industry × month × turnover."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    n_months = n_years * 12
    for state in states:
        base = _STATE_BASE.get(state, 2500.0)
        for industry in industries:
            for i in range(n_months):
                year = start_year + (i // 12)
                month = (i % 12) + 1
                rows.append(
                    {
                        "state": state,
                        "industry": industry,
                        "month": date(year, month, 1),
                        "turnover_millions": round(_monthly_turnover(base, i, rng), 2),
                    }
                )
    return pd.DataFrame(rows)


def make_cpi_yoy(
    n_years: int = 3,
    start_year: int = 2022,
    states: Iterable[str] = STATES,
    seed: int = 123,
) -> pd.DataFrame:
    """Return `food_inflation_yoy`-shaped pandas DataFrame: state × year × quarter × yoy_pct.

    Values hover around 3-6% with gentle damping over time — reflects the post-2022
    food-inflation tail-off seen in real ABS CPI data.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for state in states:
        state_offset = rng.uniform(-0.5, 0.5)
        for year_offset in range(n_years):
            year = start_year + year_offset
            for quarter in range(1, 5):
                quarter_index = year_offset * 4 + (quarter - 1)
                base = 5.5 - 0.25 * quarter_index
                rows.append(
                    {
                        "state": state,
                        "year": year,
                        "quarter": quarter,
                        "yoy_change_pct": round(base + state_offset + rng.normal(0, 0.2), 2),
                    }
                )
    return pd.DataFrame(rows)
