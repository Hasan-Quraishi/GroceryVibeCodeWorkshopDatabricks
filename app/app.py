"""FastAPI prediction app for the Grocery Forecast model.

Endpoints:
    GET  /           → static form (Tailwind + htmx)
    GET  /health     → liveness probe
    POST /predict    → {state, industry, month} → predicted turnover

The feature table is loaded once at startup. For a prediction, we look up
the most recent row for (state, industry) *at or before* the requested
month and pass the pre-computed features to either:
    - the Databricks Model Serving endpoint (default in prod), or
    - a local MLflow-loaded model (for local demo / CI).

Toggle via `GROCERY_INFERENCE=serving|local`. Default is `local` so the
app runs out of the box; switch to `serving` on the cluster.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import FEATURE_NAMES, SERVING_ENDPOINT
from src.features.loader import load_features


INFERENCE_MODE = os.getenv("GROCERY_INFERENCE", "local")  # "serving" or "local"
FEATURE_SOURCE = os.getenv("GROCERY_SOURCE", "synthetic")  # "uc" on cluster
STATIC_DIR = Path(__file__).parent / "static"


class PredictRequest(BaseModel):
    state: str = Field(examples=["New South Wales"])
    industry: str = Field(default="Food retailing", examples=["Food retailing"])
    month: str = Field(examples=["2024-06"], description="YYYY-MM")


class PredictResponse(BaseModel):
    predicted_turnover: float
    state: str
    industry: str
    month: str
    features_used: dict[str, Any]
    inference_mode: str


class AppState:
    """Lazily loaded feature table + local model holder.

    We keep references here rather than in FastAPI state so the module-level
    caches are straightforward to reset in tests.
    """

    features_df: pd.DataFrame | None = None
    local_model: Any | None = None


def _get_features() -> pd.DataFrame:
    if AppState.features_df is None:
        AppState.features_df = load_features(source=FEATURE_SOURCE)
    return AppState.features_df


def _lookup_features(state: str, industry: str, month: str) -> dict[str, Any]:
    """Pull the feature row for (state, industry) at-or-before `month`.

    Using at-or-before lets the form accept future months gracefully — the
    last observed row is a reasonable proxy when the requested month hasn't
    been ingested yet.
    """
    df = _get_features()
    target = pd.to_datetime(f"{month}-01").date()
    scoped = df[
        (df["state"] == state)
        & (df["industry"] == industry)
        & (df["month"] <= target)
    ].sort_values("month")
    if scoped.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No feature rows found for state={state!r}, industry={industry!r}, at-or-before {month}",
        )
    row = scoped.iloc[-1]
    return {name: row[name] for name in FEATURE_NAMES}


def _predict_locally(features: dict[str, Any]) -> float:
    """Load the best MLflow run's model and predict — used when serving endpoint isn't available."""
    import mlflow

    from src.config import EXPERIMENT_NAME
    from src.mlflow_setup import init_mlflow, resolve_experiment_name

    if AppState.local_model is None:
        init_mlflow()
        client = mlflow.tracking.MlflowClient()
        exp = client.get_experiment_by_name(resolve_experiment_name(EXPERIMENT_NAME))
        if exp is None:
            raise HTTPException(
                status_code=503,
                detail="No MLflow experiment found — train a model first: `uv run python -m src.train.train_model`",
            )
        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=["metrics.test_r2 DESC"],
            max_results=1,
            filter_string="metrics.test_r2 > 0",
        )
        if not runs:
            raise HTTPException(
                status_code=503,
                detail="No trained models found in the experiment — run training first.",
            )
        AppState.local_model = mlflow.pyfunc.load_model(f"runs:/{runs[0].info.run_id}/model")

    row = pd.DataFrame([[features[name] for name in FEATURE_NAMES]], columns=list(FEATURE_NAMES))
    row = row.astype({"is_december": "float", "is_q4": "float"})
    return float(AppState.local_model.predict(row)[0])


def _predict_via_serving(features: dict[str, Any]) -> float:
    """Call the Databricks Model Serving endpoint."""
    from src.serve.invoke_endpoint import invoke

    return invoke(features, endpoint_name=SERVING_ENDPOINT)


app = FastAPI(title="Grocery Forecast — hasan-jithin", version="0.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "inference_mode": INFERENCE_MODE}


@app.get("/options")
def options() -> dict[str, list[str]]:
    """States and industries available in the feature table — powers the dropdowns."""
    df = _get_features()
    return {
        "states": sorted(df["state"].unique().tolist()),
        "industries": sorted(df["industry"].unique().tolist()),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    features = _lookup_features(req.state, req.industry, req.month)
    if INFERENCE_MODE == "serving":
        prediction = _predict_via_serving(features)
    else:
        prediction = _predict_locally(features)
    return PredictResponse(
        predicted_turnover=round(prediction, 2),
        state=req.state,
        industry=req.industry,
        month=req.month,
        features_used={
            k: (float(v) if hasattr(v, "item") else v) for k, v in features.items()
        },
        inference_mode=INFERENCE_MODE,
    )
