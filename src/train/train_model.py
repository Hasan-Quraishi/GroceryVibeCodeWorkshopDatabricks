"""Train retail turnover forecasting models and log to MLflow.

Pipeline:
    1. Load features (synthetic by default; set GROCERY_SOURCE=uc on cluster).
    2. Chronological 80/20 split — NEVER random for time series (leaks the future).
    3. Train RandomForestRegressor and XGBRegressor with autolog.
    4. Compute R², MAE, RMSE on held-out test set.
    5. Print a one-line comparison and return the winner's run ID.

Run:
    uv run python -m src.train.train_model
    uv run python -m src.train.train_model --model xgboost
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Literal

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from src.config import EXPERIMENT_NAME, FEATURE_NAMES, TARGET
from src.features.loader import load_features
from src.mlflow_setup import init_mlflow, resolve_experiment_name


ModelType = Literal["random_forest", "xgboost"]


@dataclass(frozen=True)
class ModelResult:
    name: ModelType
    run_id: str
    r2: float
    mae: float
    rmse: float


def chronological_split(
    df: pd.DataFrame, test_fraction: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort by month, keep the last `test_fraction` as the test set."""
    df = df.sort_values("month").reset_index(drop=True)
    split = int(len(df) * (1 - test_fraction))
    return df.iloc[:split], df.iloc[split:]


def _to_xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Pack features in the canonical order defined by `FEATURE_NAMES`."""
    feature_df = df[list(FEATURE_NAMES)].astype(
        {"is_december": "float", "is_q4": "float"}
    )
    return feature_df.to_numpy(), df[TARGET].to_numpy()


def _evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    run_name: str = "random-forest",
) -> ModelResult:
    """Train a RandomForestRegressor with sklearn autolog, return metrics + run ID."""
    mlflow.sklearn.autolog(log_models=True, silent=True)
    with mlflow.start_run(run_name=run_name) as run:
        model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = _evaluate(y_test, preds)
        for key, val in metrics.items():
            mlflow.log_metric(f"test_{key}", val)
        mlflow.set_tag("model_family", "random_forest")
        mlflow.sklearn.autolog(disable=True)
        return ModelResult(name="random_forest", run_id=run.info.run_id, **metrics)


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    run_name: str = "xgboost",
) -> ModelResult:
    """Train an XGBRegressor with xgboost autolog, return metrics + run ID."""
    mlflow.xgboost.autolog(log_models=True, silent=True)
    with mlflow.start_run(run_name=run_name) as run:
        model = XGBRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.08, random_state=42
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = _evaluate(y_test, preds)
        for key, val in metrics.items():
            mlflow.log_metric(f"test_{key}", val)
        mlflow.set_tag("model_family", "xgboost")
        mlflow.xgboost.autolog(disable=True)
        return ModelResult(name="xgboost", run_id=run.info.run_id, **metrics)


def run_training(
    source: Literal["uc", "synthetic"] = "synthetic",
    experiment_name: str = EXPERIMENT_NAME,
) -> tuple[ModelResult, ModelResult]:
    """Train both models, log to the shared experiment, print a comparison."""
    init_mlflow()
    mlflow.set_experiment(resolve_experiment_name(experiment_name))
    df = load_features(source=source)
    train, test = chronological_split(df)
    X_train, y_train = _to_xy(train)
    X_test, y_test = _to_xy(test)

    print(f"Training on {len(X_train)} rows, testing on {len(X_test)} rows")

    rf = train_random_forest(X_train, y_train, X_test, y_test)
    xgb = train_xgboost(X_train, y_train, X_test, y_test)

    winner = rf if rf.r2 >= xgb.r2 else xgb
    print("\n— Model comparison —")
    for r in (rf, xgb):
        marker = "★" if r.run_id == winner.run_id else " "
        print(
            f"{marker} {r.name:14}  R²={r.r2:.4f}  MAE={r.mae:7.2f}  RMSE={r.rmse:7.2f}"
        )
    print(f"\nWinner: {winner.name} (run {winner.run_id})")
    return rf, xgb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default=os.getenv("GROCERY_SOURCE", "synthetic"),
        choices=["synthetic", "uc"],
        help="Feature source: 'synthetic' (local) or 'uc' (Unity Catalog on cluster).",
    )
    args = parser.parse_args()
    run_training(source=args.source)


if __name__ == "__main__":
    main()
