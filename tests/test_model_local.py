"""Fast model-training tests on the synthetic feature table.

These tests exercise the training module end-to-end on ~100 synthetic rows:
they train real sklearn + xgboost models, log a real MLflow run (to a
tempdir tracking URI), and verify R², positivity, and MLflow logging.

Run: uv run pytest tests/test_model_local.py -q
"""
from __future__ import annotations

import os
from pathlib import Path

import mlflow
import numpy as np
import pytest

from src.config import FEATURE_NAMES, TARGET
from src.features.loader import load_features
from src.train.train_model import (
    chronological_split,
    run_training,
    train_random_forest,
    train_xgboost,
)


@pytest.fixture(scope="module")
def isolated_tracking(tmp_path_factory):
    """Point MLflow at a fresh tempdir — don't pollute ./mlruns during tests."""
    tmp = tmp_path_factory.mktemp("mlruns")
    uri = f"file://{tmp}"
    prev = os.environ.get("MLFLOW_TRACKING_URI")
    mlflow.set_tracking_uri(uri)
    yield uri
    # Restore any pre-existing tracking URI so a bigger test run isn't disturbed.
    if prev is not None:
        mlflow.set_tracking_uri(prev)


@pytest.fixture(scope="module")
def features_df():
    return load_features(source="synthetic")


@pytest.fixture(scope="module")
def split(features_df):
    train, test = chronological_split(features_df, test_fraction=0.2)
    return train, test


@pytest.fixture(scope="module")
def xy(split):
    train, test = split
    cols = list(FEATURE_NAMES)
    X_train = train[cols].astype({"is_december": "float", "is_q4": "float"}).to_numpy()
    y_train = train[TARGET].to_numpy()
    X_test = test[cols].astype({"is_december": "float", "is_q4": "float"}).to_numpy()
    y_test = test[TARGET].to_numpy()
    return X_train, y_train, X_test, y_test


class TestChronologicalSplit:
    def test_train_precedes_test(self, split):
        train, test = split
        assert train["month"].max() <= test["month"].min()

    def test_split_proportions(self, split, features_df):
        train, test = split
        total = len(features_df)
        assert abs(len(train) / total - 0.8) < 0.05
        assert len(train) + len(test) == total


class TestRandomForest:
    @pytest.fixture(scope="class")
    def result(self, isolated_tracking, xy):
        mlflow.set_experiment("test-random-forest")
        X_train, y_train, X_test, y_test = xy
        return train_random_forest(X_train, y_train, X_test, y_test)

    def test_r2_above_threshold(self, result):
        assert result.r2 > 0.5, f"R²={result.r2:.3f} — expected > 0.5"

    def test_mae_rmse_consistency(self, result):
        assert result.rmse >= result.mae, "RMSE should never drop below MAE"

    def test_run_logged_with_metrics(self, result):
        run = mlflow.get_run(result.run_id)
        assert "test_r2" in run.data.metrics
        assert "test_mae" in run.data.metrics
        assert "test_rmse" in run.data.metrics


class TestXGBoost:
    @pytest.fixture(scope="class")
    def result(self, isolated_tracking, xy):
        mlflow.set_experiment("test-xgboost")
        X_train, y_train, X_test, y_test = xy
        return train_xgboost(X_train, y_train, X_test, y_test)

    def test_r2_above_threshold(self, result):
        assert result.r2 > 0.5, f"R²={result.r2:.3f} — expected > 0.5"

    def test_predictions_positive(self, result, xy):
        # Re-train a quick model to get fresh predictions since ModelResult only
        # carries metrics. Keeps the test self-contained.
        from xgboost import XGBRegressor

        X_train, y_train, X_test, _ = xy
        model = XGBRegressor(n_estimators=50, max_depth=4, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        assert np.all(preds > 0), "Turnover predictions must be positive"


class TestEndToEnd:
    def test_run_training_returns_both(self, isolated_tracking):
        rf, xgb = run_training(source="synthetic", experiment_name="test-end-to-end")
        assert rf.name == "random_forest"
        assert xgb.name == "xgboost"
        assert rf.r2 > 0 and xgb.r2 > 0
