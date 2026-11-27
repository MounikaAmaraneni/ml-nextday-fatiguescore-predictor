import json
import numpy as np

from pathlib import Path
from xgboost import XGBRegressor

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# Load the trained XGBoost model
model = XGBRegressor()

model.load_model(
    str(RESULTS_DIR / "xgb_fatigue_model.json")
)

# Load feature configuration
with open(RESULTS_DIR / "model_config.json", "r") as f:
    config = json.load(f)

FEATURES = config["features"]
UI_FEATURES = config["ui_features"]
IMPUTATION_VALUES = config["imputation_values"]


def predict_fatigue(user_inputs):

    # Check required features
    if set(user_inputs) != set(UI_FEATURES):
        raise ValueError("Incorrect input features")

    # Combine actual and imputed values
    input_values = {
        **IMPUTATION_VALUES,
        **user_inputs
    }

    # Maintain original training feature order
    X_input = np.array([
        [float(input_values[f]) for f in FEATURES]
    ])

    if not np.isfinite(X_input).all():
        raise ValueError("Inputs must be finite numbers")

    # Predict fatigue score
    prediction = model.predict(X_input)

    return float(prediction[0])