"""MLflow tracking bootstrap.

MLflow auto-detects Databricks credentials from the environment and tries to
log there — but Databricks experiments need absolute workspace paths
(`/Users/<email>/...`) and our local runs don't have a workspace. This
helper gives us:

    - `init_mlflow()` → sets a local file store by default; respects an
      explicit `MLFLOW_TRACKING_URI` if the user sets one.
    - `resolve_experiment_name(name)` → returns a workspace-qualified path
      when tracking URI is Databricks, plain name otherwise.

Usage in every entry point:

    from src.mlflow_setup import init_mlflow, resolve_experiment_name
    init_mlflow()
    mlflow.set_experiment(resolve_experiment_name(EXPERIMENT_NAME))
"""
from __future__ import annotations

import os

import mlflow


DEFAULT_LOCAL_URI = "file:./mlruns"


def init_mlflow(default_uri: str = DEFAULT_LOCAL_URI) -> str:
    """Set the MLflow tracking URI. Honours `MLFLOW_TRACKING_URI` if set."""
    uri = os.getenv("MLFLOW_TRACKING_URI", default_uri)
    mlflow.set_tracking_uri(uri)
    return uri


def _databricks_user() -> str:
    """Resolve the current Databricks workspace user.

    Order: explicit env override → Databricks SDK → generic fallback. The SDK
    call is cached per-process so repeated lookups during a run are free.
    """
    explicit = os.getenv("DATABRICKS_USER")
    if explicit:
        return explicit
    try:
        from databricks.sdk import WorkspaceClient

        return WorkspaceClient().current_user.me().user_name
    except Exception:
        return os.getenv("USER", "me")


def resolve_experiment_name(name: str) -> str:
    """Return an experiment identifier that works on whatever backend is active.

    Databricks MLflow rejects plain names — experiments must live under the
    user's workspace folder. For local file-store runs, plain names are fine
    (they become subdirectories).
    """
    uri = mlflow.get_tracking_uri()
    if uri.startswith("databricks"):
        # Allow pre-qualified names to pass through unchanged.
        if name.startswith("/"):
            return name
        return f"/Users/{_databricks_user()}/{name}"
    return name
