"""Central configuration for the grocery forecasting project.

Every UC path, experiment name, and endpoint name resolves from here.
Override via environment variables when running on a cluster — nothing else
in the codebase should hard-code these strings.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


TEAM_DISPLAY = "hasan-jithin"
TEAM_SCHEMA = "hasan_jithin"
CATALOG = "workshop_vibe_coding"


@dataclass(frozen=True)
class Paths:
    catalog: str = CATALOG
    schema: str = TEAM_SCHEMA

    @property
    def retail_summary(self) -> str:
        return f"{self.catalog}.{self.schema}.retail_summary"

    @property
    def food_inflation_yoy(self) -> str:
        return f"{self.catalog}.{self.schema}.food_inflation_yoy"

    @property
    def retail_features(self) -> str:
        return f"{self.catalog}.{self.schema}.retail_features"

    @property
    def model_name(self) -> str:
        return f"{self.catalog}.{self.schema}.retail_forecast_model"


PATHS = Paths(
    catalog=os.getenv("GROCERY_CATALOG", CATALOG),
    schema=os.getenv("GROCERY_SCHEMA", TEAM_SCHEMA),
)

EXPERIMENT_NAME = os.getenv(
    "GROCERY_EXPERIMENT",
    f"grocery-features-{TEAM_DISPLAY}",
)

SERVING_ENDPOINT = os.getenv(
    "GROCERY_ENDPOINT",
    f"grocery-forecast-{TEAM_DISPLAY}",
)

# Order matters — used when packing numpy/pandas rows for the model.
# Never reorder without retraining the model.
FEATURE_NAMES: tuple[str, ...] = (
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
)

TARGET = "turnover_millions"
