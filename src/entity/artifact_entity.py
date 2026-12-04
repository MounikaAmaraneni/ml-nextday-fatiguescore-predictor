from pathlib import Path
from typing import Optional

from pydantic import BaseModel


class DataIngestionArtifact(BaseModel):
    trained_file_path: Path
    test_file_path: Path


class DataValidationArtifact(BaseModel):
    validation_status: bool
    valid_train_file_path: Optional[Path] = None
    valid_test_file_path: Optional[Path] = None
    invalid_train_file_path: Optional[Path] = None
    invalid_test_file_path: Optional[Path] = None
    drift_report_file_path: Path
    drift_html_report_file_path: Path
    drifted_columns: list[str] = []


class DataTransformationArtifact(BaseModel):
    transformed_object_file_path: Path
    transformed_train_file_path: Path
    transformed_test_file_path: Path
    # median/min/max of each user input on train, before the feature step (for the UI)
    input_stats: dict[str, dict[str, float]] | None = None


class RegressionMetricArtifact(BaseModel):
    mae: float
    rmse: float
    r2_score: float


class ModelTrainerArtifact(BaseModel):
    trained_model_file_path: Path
    trained_metric_artifact: RegressionMetricArtifact
    test_metric_artifact: RegressionMetricArtifact
