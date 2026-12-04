import sys

import numpy as np
import pytest

from src.constants.training_pipeline import TARGET_COLUMN
from src.exception.exceptions import FatiguePredictionException
from src.utils.main_utils.utils import (
    load_numpy_array_data,
    load_object,
    read_yaml_file,
    save_numpy_array_data,
    save_object,
    write_yaml_file,
)
from src.utils.ml_utils.regression_metric import get_regression_score


def test_object_roundtrip(tmp_path):
    path = tmp_path / "nested" / "obj.pkl"  # parent folder is created for us
    save_object(path, {"a": 1})
    assert load_object(path) == {"a": 1}


def test_load_missing_object_raises_project_exception(tmp_path):
    with pytest.raises(FatiguePredictionException):
        load_object(tmp_path / "missing.pkl")


def test_numpy_roundtrip(tmp_path):
    array = np.arange(12).reshape(3, 4)
    save_numpy_array_data(tmp_path / "x" / "a.npy", array)
    np.testing.assert_array_equal(load_numpy_array_data(tmp_path / "x" / "a.npy"), array)


def test_yaml_roundtrip_and_no_replace(tmp_path):
    path = tmp_path / "c.yaml"
    write_yaml_file(path, {"k": 1})
    write_yaml_file(path, {"k": 2}, replace=False)  # must keep the first value
    assert read_yaml_file(path) == {"k": 1}


def test_real_schema_has_12_columns_including_target():
    schema = read_yaml_file("data_schema/schema.yaml")
    names = [name for item in schema["columns"] for name in item]
    assert len(names) == 12
    assert TARGET_COLUMN in names


def test_schema_ui_columns_and_ranges_are_consistent():
    schema = read_yaml_file("data_schema/schema.yaml")
    names = [name for item in schema["columns"] for name in item]
    assert set(schema["ui_columns"]) < set(names)
    assert set(schema["value_ranges"]) == set(names)


def test_perfect_predictions_score():
    metric = get_regression_score([1.0, 5.0, 9.0], [1.0, 5.0, 9.0])
    assert metric.mae == metric.rmse == 0.0
    assert metric.r2_score == 1.0


def test_exception_keeps_original_error_and_location():
    try:
        try:
            1 / 0
        except ZeroDivisionError as e:
            raise FatiguePredictionException(e, sys) from e
    except FatiguePredictionException as wrapped:
        assert isinstance(wrapped.error_message, ZeroDivisionError)
        assert "test_utils.py" in str(wrapped)
        assert wrapped.lineno > 0


def test_evaluate_models_reports_cv_rmse_and_test_r2():
    from scipy.stats import randint

    from src.utils.main_utils.utils import evaluate_models
    from src.utils.ml_utils.scratch_models import (
        DecisionTreeRegressorScratch,
        LinearRegressionScratch,
    )

    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (120, 3))
    y = 3 * X[:, 0] - 2 * X[:, 1] + rng.normal(0, 0.1, 120)
    report = evaluate_models(
        X_train=X[:90],
        y_train=y[:90],
        X_test=X[90:],
        y_test=y[90:],
        models={"lin": LinearRegressionScratch(), "tree": DecisionTreeRegressorScratch()},
        params={"lin": {}, "tree": {"max_depth": randint(1, 4)}},
        n_iter=2,
        cv=3,
    )
    assert set(report) == {"lin", "tree"}
    for scores in report.values():
        assert set(scores) == {"cv_rmse", "test_r2"} and scores["cv_rmse"] > 0
    # linear data: the linear model wins on CV RMSE, which is what the trainer selects on
    assert min(report, key=lambda k: report[k]["cv_rmse"]) == "lin"


def test_xgboost_model_roundtrips_through_save_and_load(tmp_path):
    from xgboost import XGBRegressor

    from src.utils.ml_utils.estimator import FatigueModel

    rng = np.random.default_rng(0)
    X = rng.uniform(size=(80, 3))
    model = XGBRegressor(n_estimators=10, n_jobs=1, random_state=0).fit(X, X[:, 0] * 5)
    save_object(tmp_path / "m" / "model.pkl", model)  # joblib, as the trainer saves it
    loaded = load_object(tmp_path / "m" / "model.pkl")
    np.testing.assert_allclose(loaded.predict(X), model.predict(X))
    assert loaded.feature_importances_.shape == (3,)  # the report reads this
    assert FatigueModel(preprocessor=lambda: None, model=loaded).model is loaded
