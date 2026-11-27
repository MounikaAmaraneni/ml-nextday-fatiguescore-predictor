import numpy as np
import pandas as pd
import pytest

from src.pipeline.batch_pipeline import predict_frame, to_model_frame


class StubModel:
    """Predicts total_sleep_hours (column 7). Counts how often it is called."""

    def __init__(self):
        self.calls = 0
        self.seen = []

    def predict(self, X):
        self.calls += 1
        self.seen.append(X)
        return X["total_sleep_hours"].to_numpy()


@pytest.fixture
def frame(make_rows):
    return pd.DataFrame(make_rows(10))


def test_adds_prediction_column(frame, feature_columns, ui_columns):
    out = predict_frame(StubModel(), frame, feature_columns, ui_columns)
    assert out.columns[-1] == "prediction"
    assert len(out) == len(frame)


def test_predictions_are_clipped_to_1_10(frame, feature_columns, ui_columns):
    out = predict_frame(StubModel(), frame, feature_columns, ui_columns)
    assert out["prediction"].between(1, 10).all()


def test_model_gets_all_features_with_nan_for_unsupplied(frame, feature_columns, ui_columns):
    model = StubModel()
    predict_frame(model, frame, feature_columns, ui_columns)
    seen = model.seen[0]
    assert list(seen.columns) == feature_columns
    imputed = [c for c in feature_columns if c not in ui_columns]
    assert seen[imputed].isna().all().all()
    assert not seen[ui_columns].isna().any().any()


def test_chunking_keeps_row_order(frame, feature_columns, ui_columns):
    model = StubModel()
    chunked = predict_frame(model, frame, feature_columns, ui_columns, chunk_size=3)
    whole = predict_frame(StubModel(), frame, feature_columns, ui_columns, chunk_size=1000)
    assert model.calls == 4  # 10 rows in chunks of 3 -> 3 + 3 + 3 + 1
    pd.testing.assert_frame_equal(chunked, whole)


def test_target_column_is_ignored(frame, feature_columns, ui_columns):
    with_target = frame.assign(next_day_fatigue_score=5.0)
    out = predict_frame(StubModel(), with_target, feature_columns, ui_columns)
    assert "next_day_fatigue_score" not in out.columns


def test_missing_feature_raises(frame, feature_columns, ui_columns):
    with pytest.raises(ValueError, match="feature mismatch"):
        predict_frame(StubModel(), frame.drop(columns=[ui_columns[0]]), feature_columns, ui_columns)


def test_extra_feature_raises(frame, feature_columns, ui_columns):
    with pytest.raises(ValueError, match="feature mismatch"):
        predict_frame(StubModel(), frame.assign(unexpected=1), feature_columns, ui_columns)


def test_missing_values_raise(frame, feature_columns, ui_columns):
    frame.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        predict_frame(StubModel(), frame, feature_columns, ui_columns)


def test_empty_frame_returns_empty_result(feature_columns, ui_columns):
    empty = pd.DataFrame(columns=ui_columns)
    out = predict_frame(StubModel(), empty, feature_columns, ui_columns)
    assert len(out) == 0


def test_to_model_frame_orders_columns(feature_columns, make_rows):
    out = to_model_frame(pd.DataFrame(make_rows(2)), feature_columns)
    assert list(out.columns) == feature_columns
