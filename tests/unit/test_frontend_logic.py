import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "frontend"))

from logic import (  # noqa: E402
    band,
    build_records,
    out_of_range,
    read_scores,
    tips,
    what_if_scenarios,
)

HEALTHY = {
    "age": 30,
    "total_sleep_hours": 8.0,
    "bedtime_phone_minutes": 10,
    "sleep_latency_min": 10,
    "caffeine_post_5pm_mg": 0,
    "physical_activity_min": 45,
    "screen_brightness_pct": 40,
}
TIRED = {
    **HEALTHY,
    "total_sleep_hours": 5.0,
    "bedtime_phone_minutes": 120,
    "sleep_latency_min": 60,
    "caffeine_post_5pm_mg": 200,
    "screen_brightness_pct": 90,
    "physical_activity_min": 5,
}


@pytest.mark.parametrize(
    "score, expected",
    [
        (1.0, "Low"),
        (3.9, "Low"),
        (4.0, "Moderate"),
        (6.9, "Moderate"),
        (7.0, "High"),
        (10.0, "High"),
    ],
)
def test_band_edges(score, expected):
    assert band(score) == expected


def test_tips_for_tired_habits_cover_each_cause():
    text = " ".join(tips(TIRED))
    for word in (
        "slept 5 h",
        "fall asleep",
        "phone use",
        "brightness",
        "caffeine",
        "physical activity",
    ):
        assert word in text


def test_tips_for_healthy_habits_is_one_positive_line():
    assert tips(HEALTHY) == ["Your habits look healthy. Keep your sleep schedule consistent."]


def test_what_if_only_for_habits_that_can_improve():
    assert what_if_scenarios(HEALTHY) == {}
    one = what_if_scenarios({**HEALTHY, "total_sleep_hours": 6.0})
    assert one == {
        "Sleep 8 hours": {"total_sleep_hours": 8.0}
    }  # no "all of the above" for one change


def test_what_if_combines_every_change():
    scenarios = what_if_scenarios(TIRED)
    assert len(scenarios) == 5
    assert scenarios["All of the above"] == {
        "total_sleep_hours": 8.0,
        "bedtime_phone_minutes": 30.0,
        "caffeine_post_5pm_mg": 0.0,
        "sleep_latency_min": 15.0,
    }


def test_build_records_order_and_content():
    medians = {"age": 32.0, "total_sleep_hours": 6.3}
    records, names, drivers = build_records(TIRED, medians)
    assert len(records) == len(names) + len(drivers)
    assert records[len(names)] == {**TIRED, "age": 32.0}  # first driver record
    assert records[-1] == {**TIRED, "total_sleep_hours": 6.3}  # last driver record
    assert records[0]["total_sleep_hours"] == 8.0  # first scenario record


def test_read_scores_splits_and_signs_effects():
    medians = {"age": 32.0, "total_sleep_hours": 6.3}
    _, names, drivers = build_records({**HEALTHY, "total_sleep_hours": 6.0}, medians)
    # base 5.0; one scenario scores 2.0; swapping age leaves 5.0; swapping sleep gives 4.0
    what_if, effects = read_scores(5.0, [2.0, 5.0, 4.0], names, drivers)
    assert what_if == {"Sleep 8 hours": 2.0}
    assert effects == {"age": 0.0, "total_sleep_hours": 1.0}  # sleep raised fatigue by 1 point


def test_out_of_range_uses_training_min_max():
    stats = {"age": {"min": 18, "max": 65}, "total_sleep_hours": {"min": 3.2, "max": 9.8}}
    assert out_of_range({"age": 70, "total_sleep_hours": 6.0}, stats) == ["age"]
    assert out_of_range({"age": 18, "total_sleep_hours": 9.8}, stats) == []  # inclusive
    assert out_of_range({"age": 70}, {}) == []  # no stats, no claim


# ---------- the form matches the schema ----------

from content import FIELDS  # noqa: E402


def test_form_fields_are_exactly_the_model_inputs(ui_columns):
    assert set(FIELDS) == set(ui_columns)


def test_form_bounds_stay_inside_the_schema_ranges(schema):
    for name, f in FIELDS.items():
        low, high = schema["value_ranges"][name]
        assert low <= f.low <= f.default <= f.high, name
        assert high is None or f.high <= high, name
