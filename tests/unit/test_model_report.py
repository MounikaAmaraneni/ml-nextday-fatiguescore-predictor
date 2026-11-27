import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor

from src.entity.artifact_entity import RegressionMetricArtifact
from src.utils.ml_utils.model_report import build_model_report
from src.utils.ml_utils.scratch_models import LinearRegressionScratch

COLUMNS = ["a", "b"]
TRAIN = RegressionMetricArtifact(mae=0.3, rmse=0.4, r2_score=0.95)
TEST = RegressionMetricArtifact(mae=0.5, rmse=0.6, r2_score=0.9)


@pytest.fixture
def X():
    return np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 90.0], [4.0, 40.0]])


def make(model, X):
    return build_model_report(
        "Best", {"Best": 0.9, "Other": 0.8}, TRAIN, TEST, model, X, COLUMNS, 7
    )


def test_report_contents(X):
    model = DecisionTreeRegressor(random_state=0).fit(X, [1, 2, 3, 4])
    report = make(model, X)
    assert report["model_name"] == "Best"
    assert (report["n_train"], report["n_test"]) == (4, 7)
    assert report["test_r2_by_model"] == {"Best": 0.9, "Other": 0.8}
    assert report["test_metrics"] == {
        "mae": 0.5,
        "rmse": 0.6,
        "mse": pytest.approx(0.36),
        "r2": 0.9,
    }
    assert report["train_metrics"]["mse"] == pytest.approx(0.16)
    assert set(report["feature_importances"]) == set(COLUMNS)


def test_training_stats_are_per_column(X):
    stats = make(LinearRegressionScratch().fit(X, [1, 2, 3, 4]), X)["training_stats"]
    assert stats["a"] == {"median": 2.5, "min": 1.0, "max": 4.0}
    assert stats["b"] == {"median": 30.0, "min": 10.0, "max": 90.0}


def test_models_without_importances_report_none(X):
    assert make(LinearRegressionScratch().fit(X, [1, 2, 3, 4]), X)["feature_importances"] is None


def test_report_is_json_serialisable(X):
    import json

    json.dumps(make(DecisionTreeRegressor().fit(X, [1, 2, 3, 4]), X))
