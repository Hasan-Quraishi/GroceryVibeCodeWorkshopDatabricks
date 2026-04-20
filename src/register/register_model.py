"""Register the winning training run in the Unity Catalog Model Registry.

Flow:
    1. Find the best run in our MLflow experiment (highest test_r2).
    2. Register its model at `workshop_vibe_coding.<schema>.retail_forecast_model`.
    3. Set alias "production" on the newly registered version.

Prerequisites (when running on a real cluster):
    - MLFLOW_REGISTRY_URI=databricks-uc so MLflow routes registration to UC.
    - CREATE MODEL + USE SCHEMA permissions on the target schema.

Run:
    uv run python -m src.register.register_model
    uv run python -m src.register.register_model --run-id abc123...   # explicit
"""
from __future__ import annotations

import argparse
import os

import mlflow
from mlflow.tracking import MlflowClient

from src.config import EXPERIMENT_NAME, PATHS
from src.mlflow_setup import init_mlflow, resolve_experiment_name


def _best_run_id(experiment_name: str, metric: str = "test_r2") -> str:
    """Return the run ID with the highest `metric` in `experiment_name`."""
    client = MlflowClient()
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise RuntimeError(f"Experiment not found: {experiment_name}")
    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=[f"metrics.{metric} DESC"],
        max_results=1,
        filter_string=f"metrics.{metric} > 0",
    )
    if not runs:
        raise RuntimeError(f"No runs with metric {metric} in {experiment_name}")
    return runs[0].info.run_id


def register_best_model(
    experiment_name: str = EXPERIMENT_NAME,
    model_name: str = PATHS.model_name,
    alias: str = "production",
    run_id: str | None = None,
) -> tuple[str, int]:
    """Register the winning model and promote via alias. Returns (model_name, version)."""
    init_mlflow()
    # UC Model Registry requires this registry URI — harmless when running locally.
    mlflow.set_registry_uri(os.getenv("MLFLOW_REGISTRY_URI", "databricks-uc"))

    resolved_exp = resolve_experiment_name(experiment_name)
    if run_id is None:
        run_id = _best_run_id(resolved_exp)

    print(f"Registering model from run {run_id} → {model_name}")

    # Autolog writes the model artifact under the "model" path.
    model_uri = f"runs:/{run_id}/model"
    model_version = mlflow.register_model(
        model_uri=model_uri,
        name=model_name,
        tags={"registered_by": "train_model.run_training"},
    )

    client = MlflowClient()
    client.update_model_version(
        name=model_name,
        version=model_version.version,
        description="Retail turnover forecasting model for Australian states",
    )
    client.set_registered_model_alias(
        name=model_name,
        alias=alias,
        version=model_version.version,
    )
    print(f"Registered {model_name} v{model_version.version} with alias '{alias}'")
    return model_name, int(model_version.version)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-id",
        default=None,
        help="Explicit run ID (otherwise, best run in the experiment by test_r2).",
    )
    parser.add_argument(
        "--alias",
        default="production",
        help="Alias to set on the new registered version (default: production).",
    )
    args = parser.parse_args()
    register_best_model(run_id=args.run_id, alias=args.alias)


if __name__ == "__main__":
    main()
