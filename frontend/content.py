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
    "blue_light_filter_active": Field(
        "Blue-light filter",
        "0 = off, 1 = on",
        "Whether a blue-light / night-mode filter was on during night-time phone use.",
        0,
        1,
        0,
        1,
        False,
        "Enter 1 if night mode or a blue-light filter was on, otherwise 0.",
    ),
    "deep_sleep_pct": Field(
        "Deep sleep",
        "%",
        "Share of the night in deep sleep (from a sleep tracker or smartwatch).",
        5.0,
        35.0,
        21.0,
        0.5,
        True,
        "From your sleep tracker. If you have none, leave the typical value (about 21%).",
    ),
    "morning_alarm_snoozes": Field(
        "Alarm snoozes",
        "times",
        "How many times the alarm was snoozed this morning.",
        0,
        20,
        2,
        1,
        False,
        "How many times you hit snooze this morning.",
    ),
}

# Readable names for features the preprocessor computes from the inputs (feature importances).
ENGINEERED_LABELS = {"snoozes_per_sleep_hour": "Alarm snoozes per hour slept"}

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
    "age, physical_activity_min, rem_sleep_pct": (
        "No effect on the prediction: dropping them leaves test error unchanged."
    ),
    "user_id": "An identifier, not a predictor.",
    "gender, occupation_type, chronotype, primary_bedtime_app": (
        "Tested in notebook 03: no gain for the model once the 8 inputs are known."
    ),
    "sleep_debt_category": "Removed from the data: a label built using the fatigue score itself.",
}

# Cross-validated RMSE on the training set as inputs are added (notebook 03, same probe model).
INPUT_COST = [
    ("7 evening/sleep inputs", 0.6926),
    ("+ deep sleep %", 0.6680),
    ("+ alarm snoozes", 0.6185),
    ("All 11 inputs (adds blue-light filter, REM %)", 0.5897),
    ("Snoozes as snoozes per hour slept", 0.5822),
    ("Without age, activity, REM % (8 inputs, this app)", 0.5788),
]

LIMITATIONS = (
    "- Associations, not causes: the model learns patterns in this one dataset.",
    "- The remaining error (about 0.57 RMSE) is noise in the scores that no column explains, "
    "so more modelling is unlikely to help; better data would.",
    "- Habits are self-reported, and the dataset may be synthetic. Results show feasibility, "
    "not clinical validity.",
    "- Not medical advice. Talk to a doctor about persistent fatigue.",
)
