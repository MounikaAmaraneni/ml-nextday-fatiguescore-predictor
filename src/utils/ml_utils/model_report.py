"""Facts about the trained model that the API serves to the UI (`GET /model/info`)."""

import numpy as np

from src.entity.artifact_entity import RegressionMetricArtifact


def _metrics(metric: RegressionMetricArtifact) -> dict[str, float]:
    return {
        "mae": metric.mae,
        "rmse": metric.rmse,
        "mse": metric.rmse**2,
        "r2": metric.r2_score,
    }


def build_model_report(
    model_name: str,
    test_r2_by_model: dict[str, float],
    train_metric: RegressionMetricArtifact,
    test_metric: RegressionMetricArtifact,
    best_model,
    X_train: np.ndarray,
    columns: list[str],
    n_test: int,
) -> dict:
    """Build the JSON-serialisable report saved next to the model as `metrics.json`.

    `columns` names the columns of `X_train`. `feature_importances` is None for models that
    have none (for example linear regression). `training_stats` holds each feature's median
    (the "typical person" the UI compares against) and its min/max (to flag unusual input).
    """
    importances = getattr(best_model, "feature_importances_", None)
    return {
        "model_name": model_name,
        "n_train": int(len(X_train)),
        "n_test": int(n_test),
        "test_r2_by_model": {name: float(score) for name, score in test_r2_by_model.items()},
        "train_metrics": _metrics(train_metric),
        "test_metrics": _metrics(test_metric),
        "feature_importances": (
            None
            if importances is None
            else {col: float(v) for col, v in zip(columns, importances, strict=True)}
        ),
        "training_stats": {
            col: {
                "median": float(np.median(X_train[:, i])),
                "min": float(X_train[:, i].min()),
                "max": float(X_train[:, i].max()),
            }
            for i, col in enumerate(columns)
        },
    }
