"""Labels, widget settings and copy for the UI. Edit text here, not in the pages."""

from typing import NamedTuple


class Field(NamedTuple):
    """How one model input appears in the form."""

    label: str
    unit: str
    meaning: str
    low: float
    high: float  # widget bounds: inside the valid range in data_schema/schema.yaml
    default: float
    step: float
    slider: bool  # sliders for continuous habits, number boxes for the rest
    help: str


FIELDS: dict[str, Field] = {
    "total_sleep_hours": Field(
        "Sleep duration",
        "h",
        "Total hours slept last night.",
        3.0,
        10.0,
        6.5,
        0.25,
        True,
        "Total hours of sleep last night.",
    ),
    "sleep_latency_min": Field(
        "Time to fall asleep",
        "min",
        "Minutes between lying down and falling asleep.",
        0,
        120,
        25,
        5,
        True,
        "Minutes between lying down and falling asleep.",
    ),
    "bedtime_phone_minutes": Field(
        "Phone use in bed",
        "min",
        "Minutes on the phone in bed before sleeping.",
        0,
        240,
        90,
        5,
        True,
        "Minutes spent on your phone in bed before sleeping.",
    ),
    "screen_brightness_pct": Field(
        "Screen brightness",
        "%",
        "Typical screen brightness during night-time phone use.",
        0,
        100,
        70,
        5,
        True,
        "Typical screen brightness while using the phone at night.",
    ),
    "caffeine_post_5pm_mg": Field(
        "Caffeine after 5 pm",
        "mg",
        "Caffeine consumed after 5 pm.",
        0,
        1000,
        100,
        10,
        False,
        "About 95 mg per cup of brewed coffee, 47 mg per cup of black tea.",
    ),
    "physical_activity_min": Field(
        "Physical activity",
        "min",
        "Minutes of exercise or active movement during the day.",
        0,
        600,
        30,
        5,
        False,
        "Minutes of exercise or active movement yesterday.",
    ),
    "age": Field(
        "Age",
        "years",
        "Age of the participant.",
        10,
        100,
        25,
        1,
        False,
        "Your age in years.",
    ),
}

BAND_STYLE = {
    "Low": {
        "color": "#1E7A52",
        "bg": "#E6F5EE",
        "text": "You are likely to feel fresh and alert tomorrow. "
        "Your sleep and evening habits support good next-day energy.",
    },
    "Moderate": {
        "color": "#9A5B00",
        "bg": "#FFF4E0",
        "text": "You may feel somewhat tired tomorrow. "
        "A few of your habits are pushing your predicted fatigue up.",
    },
    "High": {
        "color": "#B3261E",
        "bg": "#FDECEA",
        "text": "You are likely to feel very tired tomorrow. "
        "Your habits point to a higher risk of low focus and low energy.",
    },
}

# Columns the data has but the model does not use, and why.
UNUSED_COLUMNS = {
    "blue_light_filter_active": "Users rarely know it, and the 7 inputs predict almost as well.",
    "deep_sleep_pct": "Needs a sleep tracker, so it cannot be asked in a form.",
    "rem_sleep_pct": "Needs a sleep tracker, so it cannot be asked in a form.",
    "user_id": "An identifier, not a predictor.",
    "gender, occupation_type, chronotype, primary_bedtime_app": (
        "Tested in notebook 04: no gain once sleep hours are known."
    ),
    "sleep_debt_category": "A label derived from sleep and the outcome (leakage).",
    "morning_alarm_snoozes": "Recorded the morning after, so unknown the night before (leakage).",
}

# Test RMSE / MSE of XGBoost under different ways of handling the 7 inputs (notebook 04, 6.3-6.4).
INPUT_COST = [
    ("All 10 features known (upper bound)", 0.6472),
    ("Trained on 10, three guessed at prediction time", 0.6872),
    ("Trained on the 7 inputs, default settings", 0.6756),
    ("Trained on the 7 inputs, tuned (this app)", 0.6626),
]

LIMITATIONS = (
    "- Associations, not causes: the model learns patterns in this one dataset.",
    "- About 0.45 of the squared error looks like noise in the scores themselves, so more "
    "modelling is unlikely to help; better data would.",
    "- Habits are self-reported, and the dataset may be synthetic. Results show feasibility, "
    "not clinical validity.",
    "- Not medical advice. Talk to a doctor about persistent fatigue.",
)
