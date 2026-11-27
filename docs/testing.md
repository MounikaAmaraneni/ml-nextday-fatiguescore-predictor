# Testing guide: unit, integration and lint

```bash
uv run pytest -q          # everything (about 3 s, no network)
uv run pytest tests/unit  # one folder
uv run pytest -k batch    # tests whose name contains "batch"
uv run pytest -m integration
```

## Folder map

| Path | What it checks |
|---|---|
| `tests/conftest.py` | Shared fixtures: schema columns, `make_rows(n)` (random UI records inside schema ranges), `tiny_model_dir` (a real KNNImputer + DecisionTreeRegressor trained on the 7 UI columns and saved like the pipeline does) |
| `tests/unit/test_utils.py` | Save/load helpers, schema consistency, regression metrics, the custom exception |
| `tests/unit/test_scratch_models.py` | From-scratch Linear Regression and Decision Tree match scikit-learn's predictions, depth, leaves and importances, work in `RandomizedSearchCV`, and pass scikit-learn's `check_estimator` suite |
| `tests/unit/test_entities.py` | Config paths, immutability, split-ratio validation |
| `tests/unit/test_schemas.py` | Request/response models; the Swagger example stays valid |
| `tests/unit/test_batch_pipeline.py` | Chunking keeps order, unsupplied features become NaN, clipping, column errors |
| `tests/test_s3_syncer.py` | Upload/download/skip/unsafe keys against a fake S3 (`moto`) |
| `tests/integration/test_api.py` | The real FastAPI app with a fake MongoDB and the tiny real model |
| `tests/test_lint.py` | `ruff check` on `src`, `frontend`, `tests`, `main.py`, `push_data.py` |

## Safety net

`tests/integration/conftest.py` replaces the real training function with one that fails the test. The real pipeline reads MongoDB, logs to DagsHub, overwrites `final_models/` and uploads to S3, so no test may trigger it by accident. Tests for `/train` stub it explicitly.

## Adding a test

Use `make_rows` for API input and `tiny_model_dir` when you need a model. Keep tests offline: fake external clients with `monkeypatch`, as the integration fixtures do for Mongo.

## In CI

The `integration` job in [cicd.yaml](../.github/workflows/cicd.yaml) runs `uv sync --frozen`, ruff, then `pytest -q` on every pull request and push to `main`.

## Not tested

The training pipeline end to end (needs Mongo, DagsHub and S3) and the Streamlit UI.
