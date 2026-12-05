from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

_TIRED_EXAMPLE = {
    "total_sleep_hours": 3.2,
    "bedtime_phone_minutes": 179,
    "sleep_latency_min": 84.4,
    "caffeine_post_5pm_mg": 0,
    "screen_brightness_pct": 54,
    "blue_light_filter_active": 0,
    "deep_sleep_pct": 15.0,
    "morning_alarm_snoozes": 6,
}
_RESTED_EXAMPLE = {
    "total_sleep_hours": 8.0,
    "bedtime_phone_minutes": 10,
    "sleep_latency_min": 10,
    "caffeine_post_5pm_mg": 0,
    "screen_brightness_pct": 20,
    "blue_light_filter_active": 1,
    "deep_sleep_pct": 24.0,
    "morning_alarm_snoozes": 0,
}


class PredictRequest(BaseModel):
    # Swagger "Try it out" prefills this: one short-sleep row, one well-rested row.
    model_config = ConfigDict(
        json_schema_extra={"example": {"records": [_TIRED_EXAMPLE, _RESTED_EXAMPLE]}}
    )

    records: list[dict[str, float]] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    prediction_id: str | None = None
    feedback_token: str | None = None
    next_day_fatigue_score: float = Field(ge=1, le=10)
    # Likely range (95%) from the model's cross-validated errors; None for older models.
    low: float | None = Field(default=None, ge=1, le=10)
    high: float | None = Field(default=None, ge=1, le=10)


class PredictResponse(BaseModel):
    predictions: list[Prediction]


class PredictionPage(BaseModel):
    total: int
    items: list[dict]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    mongodb: bool
    mlflow: bool


class TrainingStatus(BaseModel):
    status: Literal["idle", "running", "succeeded", "failed"] = "idle"
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None
    test_r2_score: float | None = None


class ModelMetrics(BaseModel):
    mae: float
    rmse: float
    mse: float
    r2: float


class FeatureStats(BaseModel):
    median: float
    min: float
    max: float


class ModelInfo(BaseModel):
    run_id: str | None = None
    """What the UI shows about the trained model (written by the trainer as metrics.json)."""

    model_name: str
    n_train: int
    n_test: int
    test_r2_by_model: dict[str, float]
    cv_rmse_by_model: dict[str, float] | None = None  # selection score (lower is better)
    residual_sd: float | None = None  # spread of cross-validated errors
    interval_95: list[float] | None = None  # [low, high] offsets added to a prediction
    test_by_sleep: list[dict] | None = None  # test RMSE / R² per sleep band
    test_usefulness: dict[str, float] | None = None  # within_1pt, band_accuracy (test set)
    input_columns: list[str] | None = None  # user inputs the model was trained on
    train_metrics: ModelMetrics
    test_metrics: ModelMetrics
    feature_importances: dict[str, float] | None
    training_stats: dict[str, FeatureStats]
    ui_columns: list[str]
    value_ranges: dict[str, list[float | None]]
