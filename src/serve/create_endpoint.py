"""Create or update a serverless Model Serving endpoint.

Uses the Databricks SDK (already a hard dep) rather than raw `curl` — this
way we get typed request/response objects and the right retry/error handling
out of the box.

Run:
    uv run python -m src.serve.create_endpoint
    uv run python -m src.serve.create_endpoint --version 3   # pin to a version

Note: endpoint provisioning takes 5-10 minutes. The script waits for READY
before returning unless --no-wait is passed.
"""
from __future__ import annotations

import argparse

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput,
    ServedEntityInput,
)

from src.config import PATHS, SERVING_ENDPOINT


def _latest_version(w: WorkspaceClient, model_name: str, alias: str = "production") -> str:
    """Resolve an alias (e.g. 'production') to a concrete version number."""
    alias_info = w.registered_models.get_alias(full_name=model_name, alias=alias)
    return str(alias_info.version_num)


def create_or_update_endpoint(
    endpoint_name: str = SERVING_ENDPOINT,
    model_name: str = PATHS.model_name,
    version: str | None = None,
    wait: bool = True,
) -> None:
    """Create the endpoint if missing, else update its config to the new version."""
    w = WorkspaceClient()
    if version is None:
        version = _latest_version(w, model_name)

    served = ServedEntityInput(
        entity_name=model_name,
        entity_version=version,
        workload_size="Small",
        scale_to_zero_enabled=True,
    )
    config = EndpointCoreConfigInput(name=endpoint_name, served_entities=[served])

    existing = next(
        (e for e in w.serving_endpoints.list() if e.name == endpoint_name),
        None,
    )
    if existing is None:
        print(f"Creating endpoint {endpoint_name} → {model_name} v{version}")
        op = w.serving_endpoints.create(name=endpoint_name, config=config)
    else:
        print(f"Updating endpoint {endpoint_name} → {model_name} v{version}")
        op = w.serving_endpoints.update_config(
            name=endpoint_name, served_entities=[served]
        )

    if wait:
        print("Waiting for endpoint to become READY (this can take 5–10 min)...")
        op.result()
        print("Endpoint is ready.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default=SERVING_ENDPOINT)
    parser.add_argument("--model", default=PATHS.model_name)
    parser.add_argument(
        "--version",
        default=None,
        help="Pin a specific model version; otherwise uses the 'production' alias.",
    )
    parser.add_argument("--no-wait", action="store_true")
    args = parser.parse_args()
    create_or_update_endpoint(
        endpoint_name=args.endpoint,
        model_name=args.model,
        version=args.version,
        wait=not args.no_wait,
    )


if __name__ == "__main__":
    main()
