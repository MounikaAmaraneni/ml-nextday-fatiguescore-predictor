from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

_TIRED_EXAMPLE = {
    "age": 29,
    "total_sleep_hours": 3.2,
    "bedtime_phone_minutes": 179,
    "sleep_latency_min": 84.4,
    "caffeine_post_5pm_mg": 0,
    "physical_activity_min": 21,
    "screen_brightness_pct": 54,
}
_RESTED_EXAMPLE = {
    "age": 35,
    "total_sleep_hours": 8.0,
    "bedtime_phone_minutes": 10,
    "sleep_latency_min": 10,
    "caffeine_post_5pm_mg": 0,
    "physical_activity_min": 60,
    "screen_brightness_pct": 20,
}


class PredictRequest(BaseModel):
    # Swagger "Try it out" prefills this: one short-sleep row, one well-rested row.
    model_config = ConfigDict(
        json_schema_extra={"example": {"records": [_TIRED_EXAMPLE, _RESTED_EXAMPLE]}}
    )

    records: list[dict[str, float]] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    next_day_fatigue_score: float = Field(ge=1, le=10)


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
    """What the UI shows about the trained model (written by the trainer as metrics.json)."""

    model_name: str
    n_train: int
    n_test: int
    test_r2_by_model: dict[str, float]
    train_metrics: ModelMetrics
    test_metrics: ModelMetrics
    feature_importances: dict[str, float] | None
    training_stats: dict[str, FeatureStats]
    ui_columns: list[str]
    value_ranges: dict[str, list[float | None]]
