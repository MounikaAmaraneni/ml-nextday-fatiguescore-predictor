import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pymongo
from sklearn.model_selection import train_test_split

from src.constants.training_pipeline import SCHEMA_FILE_PATH
from src.core.config import get_settings
from src.entity.artifact_entity import DataIngestionArtifact
from src.entity.config_entity import DataIngestionConfig
from src.exception.exceptions import FatiguePredictionException
from src.logging.logger import logger
from src.utils.main_utils.utils import read_yaml_file

settings = get_settings()


class DataIngestion:
    def __init__(self, data_ingestion_config: DataIngestionConfig):
        try:
            self.data_ingestion_config = data_ingestion_config
            self._schema_config = read_yaml_file(SCHEMA_FILE_PATH)
        except Exception as e:
            raise FatiguePredictionException(e, sys)

    def export_collection_as_frame(self):
        """Export mongodb collection as a dataframe"""
        try:
            database_name = self.data_ingestion_config.database_name
            collection_name = self.data_ingestion_config.collection_name

            self.mongo_client = pymongo.MongoClient(settings.mongodb_uri)
            collection = self.mongo_client[database_name][collection_name]

            df = pd.DataFrame(list(collection.find()))

            if df.empty:
                raise ValueError(
                    f"{database_name}.{collection_name} is empty: run `uv run python push_data.py` "
                    "first, and check MONGODB_URI points at the right cluster"
                )

            if "_id" in df.columns.to_list():
                df = df.drop(columns=["_id"])

            df = df.replace({"na": np.nan})

            # keep only the model columns from schema.yaml (raw data also has ids, text columns)
            schema_columns = [name for item in self._schema_config["columns"] for name in item]
            missing = set(schema_columns) - set(df.columns)
            if missing:
                raise ValueError(f"Collection is missing required columns: {sorted(missing)}")
            df = df[schema_columns]

            logger.info(f"Exported collection {database_name}.{collection_name}: {df.shape}")
            return df

        except Exception as e:
            raise FatiguePredictionException(e, sys)

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        """Reads the data from MongoDB and returns DataIngestionArtifact"""
        try:
            dataframe = self.export_collection_as_frame()
            dataframe = self.export_data_into_feature_store(dataframe)
            self.split_data_as_train_test(dataframe=dataframe)

            data_ingestion_artifact = DataIngestionArtifact(
                trained_file_path=self.data_ingestion_config.training_file_path,
                test_file_path=self.data_ingestion_config.testing_file_path,
            )

            return data_ingestion_artifact

        except Exception as e:
            raise FatiguePredictionException(e, sys)

    def export_data_into_feature_store(self, dataframe: pd.DataFrame):
        """Converting the feature store into csv file"""
        try:
            feature_store_file_path = self.data_ingestion_config.feature_store_file_path

            dir_path = Path(feature_store_file_path).parent
            os.makedirs(dir_path, exist_ok=True)

            dataframe.to_csv(feature_store_file_path, index=False, header=True)

            return dataframe

        except Exception as e:
            raise FatiguePredictionException(e, sys)

    def split_data_as_train_test(self, dataframe: pd.DataFrame):
        try:
            train_set, test_set = train_test_split(
                dataframe,
                test_size=self.data_ingestion_config.train_test_split_ratio,
                random_state=42,
            )

            logger.info("Performed train test split on the dataframe")
            logger.info("Exited split_data_as_train_test_split()")

            dir_path = Path(self.data_ingestion_config.training_file_path).parent
            os.makedirs(dir_path, exist_ok=True)

            logger.info("Exporting the train and test file path.")

            train_set.to_csv(
                self.data_ingestion_config.training_file_path, index=False, header=True
            )

            test_set.to_csv(self.data_ingestion_config.testing_file_path, index=False, header=True)

        except Exception as e:
            raise FatiguePredictionException(e, sys)
