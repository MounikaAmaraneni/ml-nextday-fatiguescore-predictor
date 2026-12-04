import pytest

import src.components.data_ingestion as ingestion_module
from src.components.data_ingestion import DataIngestion
from src.entity.config_entity import DataIngestionConfig
from src.exception.exceptions import FatiguePredictionException


class FakeMongoClient:
    """Stands in for pymongo.MongoClient: the collection holds `docs`."""

    docs: list[dict] = []

    def __init__(self, *_args, **_kwargs):
        pass

    def __getitem__(self, _db):
        return {"SleepData": self}

    def find(self):
        return list(self.docs)


@pytest.fixture
def ingestion(monkeypatch):
    monkeypatch.setattr(ingestion_module.pymongo, "MongoClient", FakeMongoClient)
    monkeypatch.setattr(
        ingestion_module, "settings", type("S", (), {"mongodb_uri": "mongodb://fake"})()
    )
    return DataIngestion(DataIngestionConfig())


def test_empty_collection_says_to_run_push_data(ingestion):
    FakeMongoClient.docs = []
    with pytest.raises(FatiguePredictionException, match="is empty.*push_data.py"):
        ingestion.export_collection_as_frame()


def test_missing_columns_still_reported_for_a_non_empty_collection(ingestion):
    FakeMongoClient.docs = [{"age": 30}]
    with pytest.raises(FatiguePredictionException, match="missing required columns"):
        ingestion.export_collection_as_frame()


def test_push_data_drops_sleep_debt_category(tmp_path):
    import push_data

    csv = tmp_path / "rows.csv"
    csv.write_text("age,sleep_debt_category,next_day_fatigue_score\n30,Mild Deficit,2.5\n")
    records = push_data.FatigueDataExtract().csv_to_json_converter(csv)
    assert records == [{"age": 30, "next_day_fatigue_score": 2.5}]
