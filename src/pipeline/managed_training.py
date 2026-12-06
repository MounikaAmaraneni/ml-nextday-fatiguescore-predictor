"""SageMaker File channels: baseline/data.csv and optional feedback/labels.csv."""

import os
import shutil
from pathlib import Path

import pandas as pd

from src.components.data_ingestion import DataIngestion
from src.entity.artifact_entity import DataIngestionArtifact
from src.entity.config_entity import DataIngestionConfig
from src.pipeline.training_pipeline import TrainingPipeline


def main():
    pipeline = TrainingPipeline(enable_mlflow=False)
    config = DataIngestionConfig(training_pipeline_config=pipeline.training_pipeline_config)
    ingestion = DataIngestion(config)
    columns = [next(iter(item)) for item in ingestion._schema_config["columns"]]
    baseline = pd.read_csv("/opt/ml/input/data/baseline/data.csv", usecols=columns)
    ingestion.split_data_as_train_test(baseline[columns])
    validated = pipeline.start_data_validation(
        DataIngestionArtifact(
            trained_file_path=config.training_file_path, test_file_path=config.testing_file_path
        )
    )
    labels = Path("/opt/ml/input/data/feedback/labels.csv")
    if labels.exists():
        rows = pd.read_csv(labels)
        schema = ingestion._schema_config
        for col in [*schema["ui_columns"], "next_day_fatigue_score"]:
            low, high = schema["value_ranges"][col]
            if not rows[col].between(low, high if high is not None else float("inf")).all():
                raise ValueError(f"Invalid feedback values for {col}")
        path = validated.valid_train_file_path
        combined = pd.concat([pd.read_csv(path), rows], ignore_index=True)
        combined.to_csv(path, index=False)
    transformed = pipeline.start_data_transformation(validated)
    pipeline.start_model_trainer(transformed)
    out = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    out.mkdir(parents=True, exist_ok=True)
    for name in ("model.pkl", "preprocessor.pkl", "metrics.json"):
        shutil.copyfile(Path("final_models") / name, out / name)


if __name__ == "__main__":
    main()
