import sys

from src.exception.exceptions import FatiguePredictionException


class FatigueModel:
    def __init__(self, preprocessor, model):
        try:
            self.preprocessor = preprocessor
            self.model = model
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
