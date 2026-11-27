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


def test_real_schema_has_11_columns_including_target():
    schema = read_yaml_file("data_schema/schema.yaml")
    names = [name for item in schema["columns"] for name in item]
    assert len(names) == 11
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
