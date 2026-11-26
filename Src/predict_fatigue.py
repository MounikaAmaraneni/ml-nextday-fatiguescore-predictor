"""Load the exported XGBoost model and predict next-day fatigue.

Usage from Python:

    from predict_fatigue import predict_fatigue, explain_prediction
    score = predict_fatigue({
        "age": 25, "total_sleep_hours": 6.5, "bedtime_phone_minutes": 90,
        "sleep_latency_min": 25, "caffeine_post_5pm_mg": 100,
        "physical_activity_min": 30, "screen_brightness_pct": 70,
    })

Usage from the command line:

    python Src/predict_fatigue.py --age 25 --sleep 6.5 --phone 90 \
        --latency 25 --caffeine 100 --activity 30 --brightness 70
"""

import argparse
import json
import math
from functools import lru_cache

import numpy as np
import xgboost as xgb

from config import MODEL_CONFIG_PATH, MODEL_PATH, fatigue_band

SCORE_MIN, SCORE_MAX = 1.0, 10.0


@lru_cache(maxsize=1)
def load_model():
    """Load the model and its config once and reuse them."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Run Src/nextday_fatigue_score_prediction_Model.py first."
        )
    model = xgb.XGBRegressor()
    model.load_model(str(MODEL_PATH))
    with open(MODEL_CONFIG_PATH, "r") as f:
        config = json.load(f)
    return model, config


def _build_input(user_inputs):
    _, config = load_model()
    ui_features = config["ui_features"]

    missing = set(ui_features) - set(user_inputs)
    extra = set(user_inputs) - set(ui_features)
    if missing or extra:
        raise ValueError(
            f"Incorrect input features. Missing: {sorted(missing)}; "
            f"unexpected: {sorted(extra)}"
        )

    values = {}
    for name in ui_features:
        try:
            value = float(user_inputs[name])
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number") from None
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        if value < 0:
            raise ValueError(f"{name} cannot be negative")
        values[name] = value

    if values["total_sleep_hours"] > 24:
        raise ValueError("total_sleep_hours cannot exceed 24")
    if values["screen_brightness_pct"] > 100:
        raise ValueError("screen_brightness_pct cannot exceed 100")

    # Combine user values with training-set defaults, keep training order
    combined = {**config["imputation_values"], **values}
    return np.array([[combined[f] for f in config["features"]]], dtype=float)


def predict_fatigue(user_inputs):
    """Return the predicted fatigue score (1-10) for the seven UI inputs."""
    model, _ = load_model()
    prediction = float(model.predict(_build_input(user_inputs))[0])
    return float(np.clip(prediction, SCORE_MIN, SCORE_MAX))


def explain_prediction(user_inputs):
    """Predict and break the score into per-feature contributions.

    Uses XGBoost's built-in TreeSHAP (pred_contribs=True). The baseline is
    the model's average prediction; each contribution is how much that
    input pushed this particular prediction up (+) or down (-).
    """
    model, config = load_model()
    X = _build_input(user_inputs)
    contribs = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0]
    raw = float(contribs.sum())
    score = float(np.clip(raw, SCORE_MIN, SCORE_MAX))
    return {
        "score": score,
        "band": fatigue_band(score),
        "baseline": float(contribs[-1]),
        "contributions": {
            f: float(c) for f, c in zip(config["features"], contribs[:-1])
        },
        "imputed_features": list(config["imputed_features"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Predict next-day fatigue (1-10).")
    parser.add_argument("--age", type=float, required=True)
    parser.add_argument("--sleep", type=float, required=True, help="total sleep hours")
    parser.add_argument("--phone", type=float, required=True, help="bedtime phone minutes")
    parser.add_argument("--latency", type=float, required=True, help="minutes to fall asleep")
    parser.add_argument("--caffeine", type=float, required=True, help="caffeine after 5 pm (mg)")
    parser.add_argument("--activity", type=float, required=True, help="physical activity minutes")
    parser.add_argument("--brightness", type=float, required=True, help="screen brightness %%")
    args = parser.parse_args()

    result = explain_prediction({
        "age": args.age,
        "total_sleep_hours": args.sleep,
        "bedtime_phone_minutes": args.phone,
        "sleep_latency_min": args.latency,
        "caffeine_post_5pm_mg": args.caffeine,
        "physical_activity_min": args.activity,
        "screen_brightness_pct": args.brightness,
    })
    print(f"Predicted fatigue: {result['score']:.2f} / 10 ({result['band']})")
    print(f"Baseline (average prediction): {result['baseline']:.2f}")
    for name, value in sorted(result["contributions"].items(), key=lambda kv: -abs(kv[1])):
        print(f"  {name:<26}{value:+.2f}")


if __name__ == "__main__":
    main()
