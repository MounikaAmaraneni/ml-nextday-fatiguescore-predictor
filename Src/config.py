"""Shared paths and feature definitions for the whole project.

Every script (cleaning, training, prediction, UI) imports from here so the
feature order and folder layout are defined in exactly one place.
"""

from pathlib import Path

import numpy as np

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "bedtime_screentime_sleep_debt.csv"
CLEANED_DIR = DATA_DIR / "cleaned"
CLEANED_DATA_PATH = CLEANED_DIR / "sleep_data_cleaned.csv"

RESULTS_DIR = ROOT_DIR / "results"
EDA_DIR = RESULTS_DIR / "feature_engineering"
MODEL_DIR = RESULTS_DIR / "model"

MODEL_PATH = MODEL_DIR / "xgb_fatigue_model.json"
MODEL_CONFIG_PATH = MODEL_DIR / "model_config.json"

RANDOM_STATE = 42

# ------------------------------------------------------------------
# Target and features (order matters: it is the model's input order)
# ------------------------------------------------------------------
TARGET = "next_day_fatigue_score"

FEATURES = [
    "age",
    "bedtime_phone_minutes",
    "screen_brightness_pct",
    "blue_light_filter_active",
    "caffeine_post_5pm_mg",
    "physical_activity_min",
    "sleep_latency_min",
    "total_sleep_hours",
    "deep_sleep_pct",
    "rem_sleep_pct",
]

# Features the user enters in the UI. The rest are filled with
# training-set defaults (median for numeric, mode for binary).
UI_FEATURES = [
    "age",
    "total_sleep_hours",
    "bedtime_phone_minutes",
    "sleep_latency_min",
    "caffeine_post_5pm_mg",
    "physical_activity_min",
    "screen_brightness_pct",
]

BINARY_FEATURES = {"blue_light_filter_active"}

IMPUTED_FEATURES = [f for f in FEATURES if f not in UI_FEATURES]

# Valid ranges used by data cleaning (inclusive)
VALID_RANGES = {
    "age": (0, 120),
    "bedtime_phone_minutes": (0, 1440),
    "screen_brightness_pct": (0, 100),
    "blue_light_filter_active": (0, 1),
    "caffeine_post_5pm_mg": (0, np.inf),
    "physical_activity_min": (0, 1440),
    "sleep_latency_min": (0, 1440),
    "total_sleep_hours": (0, 24),
    "deep_sleep_pct": (0, 100),
    "rem_sleep_pct": (0, 100),
    TARGET: (1, 10),
}

# Human-readable labels and units
FEATURE_LABELS = {
    "age": "Age",
    "bedtime_phone_minutes": "Bedtime phone use",
    "screen_brightness_pct": "Screen brightness",
    "blue_light_filter_active": "Blue-light filter",
    "caffeine_post_5pm_mg": "Caffeine after 5 pm",
    "physical_activity_min": "Physical activity",
    "sleep_latency_min": "Time to fall asleep",
    "total_sleep_hours": "Sleep duration",
    "deep_sleep_pct": "Deep sleep",
    "rem_sleep_pct": "REM sleep",
}

FEATURE_UNITS = {
    "age": "years",
    "bedtime_phone_minutes": "min",
    "screen_brightness_pct": "%",
    "blue_light_filter_active": "",
    "caffeine_post_5pm_mg": "mg",
    "physical_activity_min": "min",
    "sleep_latency_min": "min",
    "total_sleep_hours": "h",
    "deep_sleep_pct": "%",
    "rem_sleep_pct": "%",
}

# Approximate range the model saw during training (taken from the split
# thresholds inside the saved XGBoost trees). Values outside are allowed,
# but tree models simply repeat their edge prediction there.
TRAINING_RANGES = {
    "age": (18, 65),
    "bedtime_phone_minutes": (0, 180),
    "screen_brightness_pct": (10, 100),
    "caffeine_post_5pm_mg": (0, 250),
    "physical_activity_min": (0, 105),
    "sleep_latency_min": (5, 100),
    "total_sleep_hours": (3.2, 8.5),
}

# Fatigue bands for presenting the 1-10 score
FATIGUE_BANDS = [
    # (upper bound exclusive, name)
    (4.0, "Low"),
    (7.0, "Moderate"),
    (float("inf"), "High"),
]


def fatigue_band(score: float) -> str:
    for upper, name in FATIGUE_BANDS:
        if score < upper:
            return name
    return FATIGUE_BANDS[-1][1]
