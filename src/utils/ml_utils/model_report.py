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


def usefulness(y_true, y_pred) -> dict[str, float]:
    """Share of predictions within 1 point, and share in the right fatigue band.

    Bands match the UI (`frontend/logic.py`): Low < 4 <= Moderate < 7 <= High.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    band = lambda s: np.digitize(s, [4.0, 7.0])  # noqa: E731
    return {
        "within_1pt": float(np.mean(np.abs(y_pred - y_true) <= 1)),
        "band_accuracy": float(np.mean(band(y_pred) == band(y_true))),
    }


# Sleep bands for the per-segment test accuracy, plus the two headline groups.
SLEEP_SEGMENTS: list[tuple[str, float, float]] = [
    ("< 5 h", 0, 5),
    ("5–6 h", 5, 6),
    ("6–7 h", 6, 7),
    ("7–8 h", 7, 8),
    ("≥ 8 h", 8, np.inf),
    ("< 7 h", 0, 7),
    ("≥ 7 h", 7, np.inf),
]


def metrics_by_sleep(y_true, y_pred, sleep_hours) -> list[dict]:
    """RMSE and R² of the predictions within each sleep band (lower bound inclusive).

    One model serves everyone; this shows where its error is low (rested users, whose fatigue
    barely varies) and where it is high. R² is None when a band's target has no variance.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    sleep_hours = np.asarray(sleep_hours, float)
    rows = []
    for name, low, high in SLEEP_SEGMENTS:
        inside = (sleep_hours >= low) & (sleep_hours < high)
        if not inside.any():
            continue
        err = y_pred[inside] - y_true[inside]
        var = y_true[inside].var()
        rows.append(
            {
                "segment": name,
                "n": int(inside.sum()),
                "rmse": float(np.sqrt((err**2).mean())),
                "r2": None if var == 0 else float(1 - (err**2).mean() / var),
            }
        )
    return rows


def build_model_report(
    model_name: str,
    test_r2_by_model: dict[str, float],
    train_metric: RegressionMetricArtifact,
    test_metric: RegressionMetricArtifact,
    best_model,
    X_train: np.ndarray,
    columns: list[str],
    n_test: int,
    cv_rmse_by_model: dict[str, float] | None = None,
    cv_residuals: np.ndarray | None = None,
    input_stats: dict[str, dict[str, float]] | None = None,
    segment_metrics: list[dict] | None = None,
    test_usefulness: dict[str, float] | None = None,
    input_columns: list[str] | None = None,
) -> dict:
    """Build the JSON-serialisable report saved next to the model as `metrics.json`.

    `columns` names the columns of `X_train`. `feature_importances` is None for models that
    have none (for example linear regression). `training_stats` holds each feature's median
    (the "typical person" the UI compares against) and its min/max (to flag unusual input).
    `cv_residuals` (actual - predicted, from cross-validation on train) give the honest error
    spread: `residual_sd` and `interval_95`, the 2.5% / 97.5% residual quantiles that turn a
    prediction into a likely range. `input_stats` (per user input, before the feature step)
    replaces the per-model-column stats when given, since the UI works with the inputs.
    `input_columns` records which user inputs the model was trained on, so the API can refuse
    a model that does not match the current schema.
    """
    importances = getattr(best_model, "feature_importances_", None)
    residuals = None if cv_residuals is None else np.asarray(cv_residuals, dtype=float)
    return {
        "model_name": model_name,
        "input_columns": input_columns,
        "n_train": int(len(X_train)),
        "n_test": int(n_test),
        "test_r2_by_model": {name: float(score) for name, score in test_r2_by_model.items()},
        "cv_rmse_by_model": (
            None
            if cv_rmse_by_model is None
            else {name: float(v) for name, v in cv_rmse_by_model.items()}
        ),
        "residual_sd": None if residuals is None else float(residuals.std()),
        "interval_95": (
            None
            if residuals is None
            else [float(np.quantile(residuals, 0.025)), float(np.quantile(residuals, 0.975))]
        ),
        "test_by_sleep": segment_metrics,
        "train_metrics": _metrics(train_metric),
        "test_metrics": _metrics(test_metric),
        "test_usefulness": test_usefulness,
        "feature_importances": (
            None
            if importances is None
            else {col: float(v) for col, v in zip(columns, importances, strict=True)}
        ),
        "training_stats": input_stats
        or {
            col: {
                "median": float(np.median(X_train[:, i])),
                "min": float(X_train[:, i].min()),
                "max": float(X_train[:, i].max()),
            }
            for i, col in enumerate(columns)
        },
    }
