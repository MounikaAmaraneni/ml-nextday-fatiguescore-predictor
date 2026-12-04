import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.constants.training_pipeline import (
    DATA_TRANSFORMATION_IMPUTE_PARAMS,
    SCHEMA_FILE_PATH,
    TARGET_COLUMN,
)
from src.entity.artifact_entity import DataTransformationArtifact, DataValidationArtifact
from src.entity.config_entity import DataTransformationConfig
from src.exception.exceptions import FatiguePredictionException
from src.logging.logger import logger
from src.utils.main_utils.utils import read_yaml_file, save_numpy_array_data, save_object
from src.utils.ml_utils.features import add_engineered_features


def input_stats(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Median (the "typical person") and min/max (to flag unusual input) of each user input."""
    return {
        col: {
            "median": float(frame[col].median()),
            "min": float(frame[col].min()),
            "max": float(frame[col].max()),
        }
        for col in frame.columns
    }


class DataTransformation:
    def __init__(
        self,
        data_validation_artifact: DataValidationArtifact,
        data_transformation_config: DataTransformationConfig,
    ):
        try:
            self.data_validation_artifact = data_validation_artifact
            self.data_transformation_config = data_transformation_config
            # The model is trained on exactly the features users can supply (schema `ui_columns`),
            # so serving needs no imputation and matches what the model saw in training.
            self.model_columns = read_yaml_file(SCHEMA_FILE_PATH)["ui_columns"]
        except Exception as e:
            raise FatiguePredictionException(e, sys) from e

    @staticmethod
    def read_data(file_path: Path) -> pd.DataFrame:
        try:
            return pd.read_csv(file_path)
        except Exception as e:
            raise FatiguePredictionException(e, sys)

    def get_data_transformer_object(cls) -> Pipeline:
        """Pipeline: the feature step (`src/utils/ml_utils/features.py`: adds
        snoozes_per_sleep_hour, drops the collinear raw morning_alarm_snoozes), then a
        KNNImputer with params from training_pipeline.py. The training data is complete, so
        the imputer only matters if a NaN reaches the model later."""
        try:
            imputer: KNNImputer = KNNImputer(**DATA_TRANSFORMATION_IMPUTE_PARAMS)

            logger.info(f"Initiatlize KNN imputer with {DATA_TRANSFORMATION_IMPUTE_PARAMS}")

            processor: Pipeline = Pipeline(
                [("features", FunctionTransformer(add_engineered_features)), ("imputer", imputer)]
            )
            return processor

        except Exception as e:
            raise FatiguePredictionException(e, sys)

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        try:
            if not self.data_validation_artifact.validation_status:
                raise ValueError(
                    "Data validation failed (schema or drift); see "
                    f"{self.data_validation_artifact.drift_report_file_path}"
                )

            logger.info("Performing the data transformation")

            train_df = DataTransformation.read_data(
                self.data_validation_artifact.valid_train_file_path
            )
            test_df = DataTransformation.read_data(
                self.data_validation_artifact.valid_test_file_path
            )

            input_feature_train_df = train_df[self.model_columns]
            target_feature_train_df = train_df[TARGET_COLUMN]

            input_feature_test_df = test_df[self.model_columns]
            target_feature_test_df = test_df[TARGET_COLUMN]

            preprocessor = self.get_data_transformer_object()

            preprocessor_obj = preprocessor.fit(input_feature_train_df)
            transformed_input_train_feature = preprocessor_obj.transform(input_feature_train_df)
            transformed_input_test_feature = preprocessor_obj.transform(input_feature_test_df)

            train_arr = np.c_[transformed_input_train_feature, np.array(target_feature_train_df)]
            test_arr = np.c_[transformed_input_test_feature, np.array(target_feature_test_df)]

            save_numpy_array_data(
                self.data_transformation_config.transformed_train_file_path, array=train_arr
            )
            save_numpy_array_data(
                self.data_transformation_config.transformed_test_file_path, array=test_arr
            )

            save_object(
                self.data_transformation_config.transformed_object_file_path, preprocessor_obj
            )

            final_model_path = Path("final_models")
            final_model_path.mkdir(parents=True, exist_ok=True)
            save_object(final_model_path / "preprocessor.pkl", preprocessor_obj)

            logger.info("Saving the transformed training and test data and Imputer object.")

            data_transformation_artifact = DataTransformationArtifact(
                transformed_object_file_path=self.data_transformation_config.transformed_object_file_path,
                transformed_train_file_path=self.data_transformation_config.transformed_train_file_path,
                transformed_test_file_path=self.data_transformation_config.transformed_test_file_path,
                input_stats=input_stats(input_feature_train_df),
            )

            return data_transformation_artifact

        except Exception as e:
            raise FatiguePredictionException(e, sys)
