# MongoDB: loading data and how ingestion reads it

## 1. Create a cluster

1. MongoDB Atlas: create a free cluster and a database user.
2. **Network Access**: add your IP (and later the EC2 Elastic IP).
3. **Connect, Drivers**: copy the URI into `.env` as `MONGODB_URI` (see [.env.example](../.env.example)).

A local MongoDB (`mongodb://localhost:27017`) also works.

## 2. Push the CSV

```bash
uv run python push_data.py
```

[push_data.py](../push_data.py) reads `data/bedtime_screentime_sleep_debt.csv` (8,500 rows) and inserts every row into database `RestPred`, collection `SleepData` (names in [constants](../src/constants/training_pipeline/__init__.py)). Run it **once**: running it again inserts duplicates. To reload, drop the collection in Atlas first.

## 3. How ingestion reads it

[data_ingestion.py](../src/components/data_ingestion.py):

1. `export_collection_as_frame`: reads the whole collection, drops `_id`, turns `"na"` into NaN, and keeps only the 11 schema columns (the raw data also has ids and text columns like `occupation_type`; the model later uses just the 7 `ui_columns` of those). Missing schema columns raise an error.
2. `export_data_into_feature_store`: saves the frame to `Artifacts/<ts>/data_ingestion/feature_store/SleepData.csv`.
3. `split_data_as_train_test`: 80/20 split (seed 42) into `ingested/train.csv` and `ingested/test.csv`.

## 4. Prediction log

The API writes every `/predict` call to collection `predictions` in the same database. `GET /predictions` reads it back.
