import numpy as np
import pandas as pd

from src.components.data_transformation import DataTransformation, input_stats
from src.utils.ml_utils.features import add_engineered_features, model_feature_names


def test_adds_snooze_ratio_and_drops_raw_snoozes():
    X = pd.DataFrame({"total_sleep_hours": [8.0, 0.0], "morning_alarm_snoozes": [4.0, 2.0]})
    out = add_engineered_features(X)
    assert list(out.columns) == ["total_sleep_hours", "snoozes_per_sleep_hour"]
    assert out.snoozes_per_sleep_hour.iloc[0] == 0.5
    assert np.isnan(out.snoozes_per_sleep_hour.iloc[1])  # no sleep: left for the imputer
    assert list(X.columns) == ["total_sleep_hours", "morning_alarm_snoozes"]  # input untouched


def test_preprocessor_output_matches_model_feature_names(make_rows, ui_columns):
    frame = pd.DataFrame(make_rows(30))[ui_columns]
    out = DataTransformation.get_data_transformer_object(None).fit(frame).transform(frame)
    names = model_feature_names(ui_columns)
    assert "morning_alarm_snoozes" not in names and names[-1] == "snoozes_per_sleep_hour"
    assert out.shape == (30, len(names))
    kept = [c for c in ui_columns if c in names]
    np.testing.assert_allclose(out[:, : len(kept)], frame[kept].to_numpy())
    expected = frame.morning_alarm_snoozes / frame.total_sleep_hours
    np.testing.assert_allclose(out[:, -1], expected.to_numpy())


def test_input_stats_cover_raw_inputs():
    stats = input_stats(pd.DataFrame({"morning_alarm_snoozes": [0.0, 2.0, 6.0]}))
    assert stats == {"morning_alarm_snoozes": {"median": 2.0, "min": 0.0, "max": 6.0}}
