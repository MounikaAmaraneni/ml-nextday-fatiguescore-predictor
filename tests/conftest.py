"""Shared fixtures. Nothing here touches the network or MongoDB."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.constants.training_pipeline import TARGET_COLUMN
from src.entity.artifact_entity import RegressionMetricArtifact
from src.utils.main_utils.utils import read_yaml_file, save_object
from src.utils.ml_utils.model_report import build_model_report

SCHEMA_PATH = Path("data_schema/schema.yaml")


@pytest.fixture(scope="session")
def schema() -> dict:
    return read_yaml_file(SCHEMA_PATH)


@pytest.fixture(scope="session")
def feature_columns(schema) -> list[str]:
    """The 10 model feature names, read from the real schema.yaml."""
    return [name for item in schema["columns"] for name in item if name != TARGET_COLUMN]


@pytest.fixture(scope="session")
def ui_columns(schema) -> list[str]:
    """The 7 features a user supplies."""
    return schema["ui_columns"]


def _random_frame(columns: list[str], ranges: dict, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {}
    for col in columns:
        low, high = ranges[col]
        high = 500 if high is None else high
        if col == "blue_light_filter_active":
            data[col] = rng.integers(0, 2, n).astype(float)
        elif col in ("deep_sleep_pct", "rem_sleep_pct"):
            data[col] = rng.uniform(10, 30, n).round(1)  # keeps deep + rem <= 100
        else:
            data[col] = rng.uniform(low, high, n).round(1)
    return pd.DataFrame(data)


@pytest.fixture
def make_rows(schema, ui_columns):
    """Factory: make_rows(n) -> list of n UI-feature dicts with values inside schema ranges."""

    def _make(n: int = 3, seed: int = 0) -> list[dict]:
        return _random_frame(ui_columns, schema["value_ranges"], n, seed).to_dict("records")

    return _make


@pytest.fixture
def tiny_model_dir(tmp_path, schema, ui_columns) -> Path:
    """Train a tiny REAL imputer + decision tree and save them like the pipeline does."""
    X = _random_frame(ui_columns, schema["value_ranges"], 200, seed=42)
    y = (1 + 9 * (X["total_sleep_hours"] < 6)).astype(float)  # tired when sleep < 6 h

    preprocessor = Pipeline([("imputer", KNNImputer(n_neighbors=3))]).fit(X)
    model = DecisionTreeRegressor(random_state=0).fit(preprocessor.transform(X), y)

    model_dir = tmp_path / "final_models"
    save_object(model_dir / "preprocessor.pkl", preprocessor)
    save_object(model_dir / "model.pkl", model)
    report = build_model_report(
        "Decision Tree",
        {"Decision Tree": 0.9, "Linear Regression": 0.8},
        RegressionMetricArtifact(mae=0.3, rmse=0.4, r2_score=0.95),
        RegressionMetricArtifact(mae=0.5, rmse=0.6, r2_score=0.9),
        model,
        X.to_numpy(),
        ui_columns,
        n_test=50,
        cv_residuals=np.random.default_rng(0).normal(0, 0.7, 200),  # gives a likely range
    )
    (model_dir / "metrics.json").write_text(json.dumps(report))
    return model_dir
