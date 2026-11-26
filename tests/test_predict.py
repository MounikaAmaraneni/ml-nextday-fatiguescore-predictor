import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Src"))

from config import FATIGUE_BANDS, fatigue_band  # noqa: E402
from predict_fatigue import explain_prediction, predict_fatigue  # noqa: E402

TYPICAL = {
    "age": 25,
    "total_sleep_hours": 6.5,
    "bedtime_phone_minutes": 90,
    "sleep_latency_min": 25,
    "caffeine_post_5pm_mg": 100,
    "physical_activity_min": 30,
    "screen_brightness_pct": 70,
}


def test_prediction_in_range():
    score = predict_fatigue(TYPICAL)
    assert 1.0 <= score <= 10.0


def test_less_sleep_means_more_fatigue():
    rested = predict_fatigue({**TYPICAL, "total_sleep_hours": 8.5, "sleep_latency_min": 10})
    tired = predict_fatigue({**TYPICAL, "total_sleep_hours": 4.0, "sleep_latency_min": 60})
    assert tired > rested + 2


def test_contributions_sum_to_prediction():
    result = explain_prediction(TYPICAL)
    total = result["baseline"] + sum(result["contributions"].values())
    assert math.isclose(total, predict_fatigue(TYPICAL), abs_tol=1e-3)
    assert result["band"] == fatigue_band(result["score"])


@pytest.mark.parametrize("bad", [
    {k: v for k, v in TYPICAL.items() if k != "age"},          # missing
    {**TYPICAL, "deep_sleep_pct": 20},                          # unexpected
    {**TYPICAL, "age": "abc"},                                  # not a number
    {**TYPICAL, "total_sleep_hours": float("nan")},             # not finite
    {**TYPICAL, "caffeine_post_5pm_mg": -5},                    # negative
    {**TYPICAL, "total_sleep_hours": 30},                       # > 24 h
    {**TYPICAL, "screen_brightness_pct": 150},                  # > 100 %
])
def test_invalid_inputs_rejected(bad):
    with pytest.raises(ValueError):
        predict_fatigue(bad)


def test_bands():
    assert fatigue_band(1.0) == "Low"
    assert fatigue_band(5.0) == "Moderate"
    assert fatigue_band(9.0) == "High"
    assert len(FATIGUE_BANDS) == 3
