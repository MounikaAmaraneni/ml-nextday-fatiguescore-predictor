import sys

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.entity.artifact_entity import RegressionMetricArtifact
from src.exception.exceptions import FatiguePredictionException


def get_regression_score(y_true, y_pred) -> RegressionMetricArtifact:
    try:
        model_mae = mean_absolute_error(y_true, y_pred)
        model_rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        model_r2_score = r2_score(y_true, y_pred)

        reg_metric = RegressionMetricArtifact(
            mae=float(model_mae), rmse=float(model_rmse), r2_score=float(model_r2_score)
        )

        return reg_metric

    except Exception as e:
        raise FatiguePredictionException(e, sys)
