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


def test_cv_rmse_by_model_is_optional(X):
    model = LinearRegressionScratch().fit(X, [1, 2, 3, 4])
    assert make(model, X)["cv_rmse_by_model"] is None
    report = build_model_report(
        "Best", {"Best": 0.9}, TRAIN, TEST, model, X, COLUMNS, 7, cv_rmse_by_model={"Best": 0.65}
    )
    assert report["cv_rmse_by_model"] == {"Best": 0.65}


def test_cv_residuals_give_error_spread_and_interval(X):
    model = LinearRegressionScratch().fit(X, [1, 2, 3, 4])
    assert make(model, X)["interval_95"] is None and make(model, X)["residual_sd"] is None
    residuals = np.random.default_rng(0).normal(0, 0.75, 20_000)
    report = build_model_report(
        "Best", {"Best": 0.9}, TRAIN, TEST, model, X, COLUMNS, 7, cv_residuals=residuals
    )
    assert report["residual_sd"] == pytest.approx(0.75, abs=0.02)
    low, high = report["interval_95"]
    assert low == pytest.approx(-1.47, abs=0.05) and high == pytest.approx(1.47, abs=0.05)


def test_input_stats_replace_model_column_stats(X):
    model = LinearRegressionScratch().fit(X, [1, 2, 3, 4])
    stats = {"raw_input": {"median": 5.0, "min": 1.0, "max": 9.0}}
    report = build_model_report(
        "Best", {"Best": 0.9}, TRAIN, TEST, model, X, COLUMNS, 7, input_stats=stats
    )
    assert report["training_stats"] == stats  # the UI's inputs, not the model's columns


def test_metrics_by_sleep_bands_and_headline_groups():
    from src.utils.ml_utils.model_report import metrics_by_sleep

    sleep = [4.0, 4.5, 7.5, 7.9, 9.0, 9.5]
    y_true = [8.0, 6.0, 1.0, 1.0, 1.0, 2.0]
    y_pred = [7.0, 6.0, 1.0, 1.0, 1.0, 1.0]
    rows = {r["segment"]: r for r in metrics_by_sleep(y_true, y_pred, sleep)}
    assert set(rows) == {"< 5 h", "7–8 h", "≥ 8 h", "< 7 h", "≥ 7 h"}  # empty bands left out
    assert rows["< 5 h"]["n"] == 2 and rows["< 5 h"]["rmse"] == pytest.approx(np.sqrt(0.5))
    assert rows["7–8 h"]["rmse"] == 0 and rows["7–8 h"]["r2"] is None  # constant target
    assert rows["≥ 7 h"]["n"] == 4 and rows["< 7 h"]["n"] == 2


def test_report_carries_segment_metrics(X):
    model = LinearRegressionScratch().fit(X, [1, 2, 3, 4])
    assert make(model, X)["test_by_sleep"] is None
    seg = [{"segment": "≥ 7 h", "n": 3, "rmse": 0.35, "r2": 0.77}]
    report = build_model_report(
        "Best", {"Best": 0.9}, TRAIN, TEST, model, X, COLUMNS, 7, segment_metrics=seg
    )
    assert report["test_by_sleep"] == seg


def test_usefulness_counts_within_one_point_and_band_hits():
    from src.utils.ml_utils.model_report import usefulness

    y_true = [1.0, 3.5, 6.0, 8.0]
    y_pred = [1.5, 4.2, 6.5, 6.0]  # bands: Low/Low, Low/Moderate (miss), Mod/Mod, High/Mod (miss)
    assert usefulness(y_true, y_pred) == {"within_1pt": 0.75, "band_accuracy": 0.5}


def test_report_records_inputs_and_usefulness(X):
    model = LinearRegressionScratch().fit(X, [1, 2, 3, 4])
    assert make(model, X)["input_columns"] is None and make(model, X)["test_usefulness"] is None
    report = build_model_report(
        "Best",
        {"Best": 0.9},
        TRAIN,
        TEST,
        model,
        X,
        COLUMNS,
        7,
        test_usefulness={"within_1pt": 0.9, "band_accuracy": 0.92},
        input_columns=["a", "b"],
    )
    assert report["input_columns"] == ["a", "b"]
    assert report["test_usefulness"]["band_accuracy"] == 0.92
