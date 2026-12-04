"""Feature step inside the saved preprocessor: from the user's inputs to the model's columns.

Chosen in notebooks/03_feature_engineering.ipynb:
- `snoozes_per_sleep_hour` (alarm snoozes / sleep hours) is the only engineered feature kept by
  forward selection on repeated CV (gain >= 0.005 RMSE).
- `morning_alarm_snoozes` is then dropped: it is collinear with the ratio (r = 0.94, VIF > 10)
  and the model without it scores no worse. Users still enter it; the ratio is computed from it.
"""

import numpy as np
import pandas as pd

ENGINEERED_FEATURES: list[str] = ["snoozes_per_sleep_hour"]
DROPPED_INPUTS: list[str] = ["morning_alarm_snoozes"]


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Return the model's columns: inputs minus DROPPED_INPUTS, then ENGINEERED_FEATURES."""
    out = X.copy()
    # snoozing relative to how long one slept; NaN (later imputed) if sleep is 0
    out["snoozes_per_sleep_hour"] = out["morning_alarm_snoozes"] / out["total_sleep_hours"].replace(
        0, np.nan
    )
    return out.drop(columns=DROPPED_INPUTS)


def model_feature_names(ui_columns: list[str]) -> list[str]:
    """Names of the columns the model sees, in order, for a given list of user inputs."""
    return [c for c in ui_columns if c not in DROPPED_INPUTS] + ENGINEERED_FEATURES
