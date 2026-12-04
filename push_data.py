import sys

import certifi

# certifi is a python library that provides Mozilla's collection of root certificates
# for SSL/TSL certificate validation and host identity validation during HTTPS connections
import pandas as pd
import pymongo

from src.constants.training_pipeline import (
    DATA_INGESTION_COLLECTION_NAME,
    DATA_INGESTION_DATABASE_NAME,
)
from src.core.config import get_settings
from src.exception.exceptions import FatiguePredictionException
from src.logging.logger import logger

settings = get_settings()

DROPPED_COLUMNS = ["sleep_debt_category"]

ca = certifi.where()
# returns the local file path cacert.pem root certificate bundle


class FatigueDataExtract:
    def __init__(self):
        try:
            pass
        except Exception as e:
            raise FatiguePredictionException(e, sys)

    def csv_to_json_converter(self, file_path):
        """Convert the dataset from csv to json"""
        try:
            data = pd.read_csv(file_path)
            logger.info(f"Reading {file_path}")
            # Derived from the outcome (see notebooks/01_eda.ipynb): never stored or used.
            data = data.drop(columns=DROPPED_COLUMNS, errors="ignore")
            data = data.reset_index(drop=True)
            records = data.to_dict(orient="records")
            # converts df into list of dicts
            logger.info(f"First record: {records[0]}")
            return records

        except Exception as e:
            raise FatiguePredictionException(e, sys)

    def insert_data_mongodb(self, records, database, collection):
        """Push the data to mongodb"""
        try:
            self.database = database
            self.collection = collection
            self.records = records

            self.mongo_client = pymongo.MongoClient(settings.mongodb_uri, tlsCAFile=ca)
            self.database = self.mongo_client[self.database]

            self.collection = self.database[self.collection]
            # collection is container for grouping related data records, (equivalent of table)
            self.collection.insert_many(self.records)  # insert a batch of docs into collection

            return len(self.records)

        except Exception as e:
            raise FatiguePredictionException(e, sys)


if __name__ == "__main__":
    file_path = "data/raw/bedtime_screentime_sleep_debt.csv"
    database = DATA_INGESTION_DATABASE_NAME
    collection = DATA_INGESTION_COLLECTION_NAME

    fatigue_obj = FatigueDataExtract()
    records = fatigue_obj.csv_to_json_converter(file_path=file_path)

    num_records = fatigue_obj.insert_data_mongodb(
        records=records, database=database, collection=collection
    )

    logger.info(f"Inserted {num_records} records into {database}.{collection}")
