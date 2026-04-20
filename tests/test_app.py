"""FastAPI prediction app tests.

Uses FastAPI's TestClient — no network, no uvicorn. The app's MLflow model
loader is stubbed via monkeypatch so tests don't hit Databricks MLflow.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import app as app_module


@pytest.fixture(autouse=True)
def reset_state():
    """Clear cached features + model between tests for isolation."""
    app_module.AppState.features_df = None
    app_module.AppState.local_model = None
    yield
    app_module.AppState.features_df = None
    app_module.AppState.local_model = None


@pytest.fixture
def client(monkeypatch):
    """TestClient with the MLflow model loader stubbed to a simple callable."""

    class FakeModel:
        def predict(self, row):
            # Deterministic, plausible output — features_used in the response
            # still reflects the real lookup, only the model call is stubbed.
            return [4321.5]

    def fake_predict(features):
        if app_module.AppState.local_model is None:
            app_module.AppState.local_model = FakeModel()
        return 4321.5

    monkeypatch.setattr(app_module, "_predict_locally", fake_predict)
    return TestClient(app_module.app)


class TestHealth:
    def test_ok(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


class TestOptions:
    def test_returns_states_and_industries(self, client):
        r = client.get("/options")
        assert r.status_code == 200
        data = r.json()
        assert "New South Wales" in data["states"]
        assert "Food retailing" in data["industries"]


class TestPredict:
    def test_valid_request(self, client):
        r = client.post(
            "/predict",
            json={"state": "New South Wales", "industry": "Food retailing", "month": "2024-06"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["predicted_turnover"] == 4321.5
        assert body["state"] == "New South Wales"
        assert body["month"] == "2024-06"
        assert "turnover_lag_1m" in body["features_used"]

    def test_missing_state_404s(self, client):
        r = client.post(
            "/predict",
            json={"state": "Mars", "industry": "Food retailing", "month": "2024-06"},
        )
        assert r.status_code == 404

    def test_before_any_data_404s(self, client):
        """A month predating our synthetic series should 404 with a helpful message."""
        r = client.post(
            "/predict",
            json={"state": "Victoria", "industry": "Food retailing", "month": "1999-01"},
        )
        assert r.status_code == 404

    def test_future_month_uses_latest_row(self, client):
        """Requesting 2099 falls back to the latest observed month — prediction still works."""
        r = client.post(
            "/predict",
            json={"state": "Victoria", "industry": "Food retailing", "month": "2099-12"},
        )
        assert r.status_code == 200
        assert r.json()["predicted_turnover"] == 4321.5


class TestPredictResponseShape:
    def test_features_used_has_all_canonical_features(self, client):
        from src.config import FEATURE_NAMES

        r = client.post(
            "/predict",
            json={"state": "New South Wales", "industry": "Food retailing", "month": "2024-03"},
        )
        assert r.status_code == 200
        features = r.json()["features_used"]
        assert set(features) == set(FEATURE_NAMES)
