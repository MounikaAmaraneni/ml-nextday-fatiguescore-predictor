import sys

import numpy as np

from src.constants.training_pipeline import TARGET_MAX, TARGET_MIN
from src.exception.exceptions import FatiguePredictionException


def prediction_bounds(
    preds: np.ndarray, interval_95: list[float] | None
) -> tuple[np.ndarray, np.ndarray] | None:
    """Likely range for each prediction: pred + the 2.5% / 97.5% quantiles of the model's
    cross-validated residuals (actual - predicted), clipped to the score range.
    None when the model has no interval (trained before intervals existed)."""
    if interval_95 is None:
        return None
    preds = np.asarray(preds, dtype=float)
    low = np.clip(preds + interval_95[0], TARGET_MIN, TARGET_MAX)
    high = np.clip(preds + interval_95[1], TARGET_MIN, TARGET_MAX)
    return low, high


class FatigueModel:
    def __init__(self, preprocessor, model, interval_95: list[float] | None = None):
        try:
            self.preprocessor = preprocessor
            self.model = model
            self.interval_95 = interval_95  # [low, high] residual offsets; see prediction_bounds
        except Exception as e:
            raise FatiguePredictionException(e, sys)

    def predict(self, X):
        """X has every feature column; missing (NaN) ones are filled by the KNN imputer."""
        try:
            X_transform = self.preprocessor.transform(X)
            y_hat = self.model.predict(X_transform)
            return y_hat
        except Exception as e:
            raise FatiguePredictionException(e, sys)
