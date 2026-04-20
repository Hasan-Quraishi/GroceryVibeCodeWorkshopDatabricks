"""Invoke a Databricks Model Serving endpoint.

Two entry points:

    invoke(features_dict)                  — programmatic use from the app
    python -m src.serve.invoke_endpoint     — CLI smoke test

Uses the Databricks SDK's `serving_endpoints.query` so authentication is
handled via the same credential chain as everything else (no raw
`DATABRICKS_TOKEN` plumbing).
"""
from __future__ import annotations

from typing import Any

from databricks.sdk import WorkspaceClient

from src.config import FEATURE_NAMES, SERVING_ENDPOINT


def _sample_row() -> dict[str, Any]:
    """A realistic feature row — Jan 2024 NSW Food retailing post-December peak."""
    return {
        "turnover_lag_1m": 5175.0,
        "turnover_lag_3m": 4430.0,
        "turnover_lag_6m": 4330.0,
        "turnover_lag_12m": 4150.0,
        "month_of_year": 1,
        "quarter": 1,
        "is_december": False,
        "is_q4": False,
        "turnover_mom_growth": -13.0,
        "turnover_yoy_growth": 8.0,
    }


def invoke(
    features: dict[str, Any],
    endpoint_name: str = SERVING_ENDPOINT,
) -> float:
    """Call the serving endpoint with a single feature row; return the prediction."""
    missing = [f for f in FEATURE_NAMES if f not in features]
    if missing:
        raise ValueError(f"Missing feature(s): {missing}")

    w = WorkspaceClient()
    resp = w.serving_endpoints.query(
        name=endpoint_name,
        dataframe_records=[{k: features[k] for k in FEATURE_NAMES}],
    )
    return float(resp.predictions[0])


def main() -> None:
    row = _sample_row()
    prediction = invoke(row)
    print(f"Sample input : {row}")
    print(f"Prediction   : {prediction:.2f} ($M turnover)")


if __name__ == "__main__":
    main()
