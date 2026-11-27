# rest-pred
End-to-end MLOps project that predicts tomorrow's **fatigue score (1–10)** from last night's sleep and bedtime habits (screen time, caffeine, sleep latency and more).

> **Branch `jsm`: local development version.** MongoDB for the data, MLflow tracking on your machine, and optional Docker for running the API and UI. It has no cloud deployment code (no AWS, S3, DagsHub or CI/CD). The version with those parts is on branch `js`.

## How it works

```
MongoDB ─> Data ingestion ─> Data validation ─> Data transformation ─> Model training ─> FastAPI ─> Streamlit UI
           train/test CSV    schema, ranges,     KNN imputer, .npy     random search, MLflow   /predict, /batch, /train
                             drift
```

| Stage | Code |
|---|---|
| Push data to MongoDB | [push_data.py](push_data.py) |
| 1. Data ingestion | [data_ingestion.py](src/components/data_ingestion.py) |
| 2. Data validation (schema, value ranges, drift) | [data_validation.py](src/components/data_validation.py) |
| 3. Data transformation | [data_transformation.py](src/components/data_transformation.py) |
| 4. Model training (random search + MLflow) | [model_trainer.py](src/components/model_trainer.py) |
| API (predict, batch, history, train) | [src/api/](src/api/) |
| Streamlit UI | [frontend/app.py](frontend/app.py) |
| Notebooks | [notebooks/](notebooks/) |

Latest run: **XGBoost**, trained on the 7 user inputs, test R² **0.941**, MAE **0.49**, RMSE **0.66**, MSE **0.44** (fatigue points on a 1–10 scale).

### Status

| Verified on this branch | Not verified |
|---|---|
| About 190 offline tests (unit, integration with a fake MongoDB, lint) | Running the Docker containers end to end (the images build) |
| The full pipeline against MongoDB: 8,500 rows read, validated, 6 models trained, model saved (35 s to about 2.5 min) | Prediction logging into the `predictions` collection from the UI (it writes to your database) |
| API, batch endpoint and model report with the trained model | |
| All 7 UI pages render without errors | |

## Quick start

Needs Python >= 3.13, [uv](https://docs.astral.sh/uv/) and a MongoDB database (Atlas or local).

```bash
uv sync                              # 1. install dependencies
cp .env.example .env                 # 2. fill in your values (see below)
uv run python push_data.py           # 3. load the CSV into MongoDB (once)
uv run python main.py                # 4. run the whole pipeline
```

All commands run from the project root. Put the dataset at `data/bedtime_screentime_sleep_debt.csv`.

### Run the API and UI (after training once)

```bash
uv run uvicorn src.api.main:app --reload   # API   http://localhost:8000  (Swagger: /docs)
uv run streamlit run frontend/app.py       # UI    http://localhost:8501
```

The API loads `final_models/model.pkl` and `final_models/preprocessor.pkl`, which the pipeline writes. Without them `/predict` returns 503. Train via the UI's **Train** tab or `POST /train`.

## Setup details

### `.env`

Copy [.env.example](.env.example) to `.env` and fill it in. Never commit `.env`.

| Variable | Needed for | If empty |
|---|---|---|
| `MONGODB_URI` (+ `MONGODB_USERNAME`, `MONGODB_PASSWORD`) | push_data, ingestion, prediction log | API starts, but `/health` shows `mongodb: false` and the pipeline cannot ingest |
| `MLFLOW_URI` (optional) | `/health` MLflow check only | `/health` shows `mlflow: false`; training still logs locally |

### MongoDB

1. **Atlas:** create a free cluster, add a database user, add your IP under **Network Access**, copy the URI from **Connect, Drivers** (URL-encode special characters in the password: `@` becomes `%40`).
2. **Or local:** `docker run -d --name mongo -p 27017:27017 mongo:7`, URI `mongodb://localhost:27017`.
3. `uv run python push_data.py` loads the CSV into database `RestPred`, collection `SleepData`. Run it once (re-running inserts duplicates).

More: [docs/mongodb_setup.md](docs/mongodb_setup.md).

### MLflow (local tracking)

Each training run logs the best model's MAE, RMSE and R² and registers the model as `production_model`. With no tracking server configured, MLflow stores this in a local SQLite file, `mlflow.db`, in the project root, with model files under `mlruns/` (both gitignored). Browse the runs with:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db    # then open http://localhost:5000
```

`MLFLOW_URI` is optional and only used by the `/health` check; it does not change where training logs.

## Run the pipeline

```bash
uv run python main.py
```

It reads the data from MongoDB (not from the CSV), so run `push_data.py` once first (re-running it inserts duplicates). A run takes about 35 seconds to 2.5 minutes; most of the difference is the XGBoost search.

### What each stage does

1. **Ingestion:** reads the `SleepData` collection, keeps the 11 schema columns, saves a feature store CSV and an 80/20 train/test split.
2. **Validation:** checks the column count, drops invalid rows (out of range, duplicates, deep + REM sleep > 100%), and runs an Evidently drift check (train vs test, Wasserstein distance). Fails if a critical column (`total_sleep_hours`, `sleep_latency_min`) drifts or >= 30% of columns drift. See [docs/data_drift_evidently.md](docs/data_drift_evidently.md).
3. **Transformation:** keeps the 7 user-supplied features (`ui_columns`), fits a `KNNImputer` on train (a safety net; the data has no gaps), saves `.npy` arrays and `final_models/preprocessor.pkl`.
4. **Model training:** randomized search (20 samples per model, 3-fold CV) over Random Forest, XGBoost, Gradient Boosting, AdaBoost and two models written from scratch with NumPy (Linear Regression, Decision Tree; see [scratch_models.py](src/utils/ml_utils/scratch_models.py), they follow the scikit-learn API); picks the best test R². Refuses a model below R² 0.6 and warns on a train/test gap above 0.05. Logs to MLflow and saves `final_models/model.pkl` and `final_models/metrics.json`.

Outputs land in `Artifacts/<timestamp>/` (gitignored).

### Seven inputs

The model is trained on exactly the 7 features a user can give: age, total sleep hours, bedtime phone minutes, sleep latency, caffeine after 5 pm, physical activity and screen brightness. `blue_light_filter_active`, `deep_sleep_pct` and `rem_sleep_pct` are still validated and drift-checked, but the model does not use them, because users cannot supply them. Training on the 7 directly is more accurate than training on 10 and guessing 3 at prediction time ([notebook 04](notebooks/04_eda_feature_engineering.ipynb), section 6.3).

## Model performance

Held-out test set (1,700 rows), latest run:

| Model (trained on the 7 inputs) | Test R² |
|---|---|
| XGBoost Regressor | **0.941** |
| Gradient Boosting | 0.940 |
| Random Forest | 0.936 |
| Decision Tree (from scratch) | 0.921 |
| AdaBoost | 0.905 |
| Linear Regression (from scratch) | 0.894 |

Best model: test MAE 0.49, RMSE 0.66, MSE 0.44, train R² 0.947.

### What the experiments found

All in [notebook 04](notebooks/04_eda_feature_engineering.ipynb):

| Question | Answer |
|---|---|
| Train on 7 inputs or on 10 and guess 3? | 7. Test MSE for users went from 0.47 (guessed) to 0.44 |
| Do engineered features or categorical columns (chronotype, occupation, app) help boosted trees? | No. They help the linear model only |
| Do `morning_alarm_snoozes` and `sleep_debt_category` help? | They look like big gains but would not be known at prediction time (leakage), so they are excluded |
| Does stacking or averaging models help? | About 0.001 in MSE, not worth the complexity |
| Does synthetic data help? | No. Generated rows only recombine the real ones and did not beat the real-only score |
| Can MSE reach 0.3? | Not with this data. About 0.45 of the MSE looks like noise in the scores |

**Limitations.** About 0.45 of the MSE looks like noise in the scores themselves (see notebook 04), so large further gains are unlikely without better data. Synthetic data did not help (notebook 04, section 6.8). The dataset is a single snapshot; the drift check compares train against test, not against live traffic.

## Run with Docker

```bash
docker compose -f docker-compose.local.yml up --build    # API :8000 + UI :8501, live code reload
```

The first build takes about a minute. Things to know:

- Ports **8000** and **8501** must be free. Stop any local `uvicorn` or `streamlit` first, or change the left-hand port in `docker-compose.local.yml`.
- The backend container reads your `.env`, so the Predict page writes to the `predictions` collection in MongoDB.
- The CSV is not inside the image, so training from the container (`POST /train`) needs the data to be in MongoDB.

Explained in [docs/docker_compose.md](docs/docker_compose.md) and [docs/docker_images.md](docs/docker_images.md).

## API and UI

| Endpoint | What it does |
|---|---|
| `GET /health` | MongoDB, MLflow and model status (checked in parallel) |
| `POST /predict` | JSON `{"records":[{7 inputs}]}` returns `next_day_fatigue_score` per record and logs to MongoDB (add `?log=false` to skip the log) |
| `GET /predictions?limit=&skip=` | Logged prediction history, newest first |
| `POST /batch/predict` | Upload a CSV, get back the same rows plus `prediction` |
| `GET /model/info` | Report on the trained model: test metrics, comparison of all models, typical input values (used by the UI's Insights and About pages) |
| `POST /train`, `GET /train/status` | Run the full pipeline in the background, then hot-reload the model |

Use **one** uvicorn worker (training status is kept in memory). Set `API_URL` if the UI should call a different API address. Details: [docs/fastapi_backend.md](docs/fastapi_backend.md).

## Tests

```bash
uv run pytest -q                                  # about 190 tests: unit + integration + lint, no MongoDB needed
uv run ruff check src frontend tests main.py push_data.py
```

Guide: [docs/testing.md](docs/testing.md).

## Notebooks

| Notebook | Content |
|---|---|
| `01_feature_engineering` | EDA and cleaning (original scripts) |
| `02_fatigue_model` | Model comparison and imputation cost (original scripts) |
| `03_predict_fatigue` | Inference from 7 inputs (original scripts) |
| `04_eda_feature_engineering` | Data audit, cleaning decisions, EDA, leakage check, feature engineering, RMSE experiments (tuning, Gradient Boosting, stacking, synthetic data, learning curve), residuals |
| `06_data_validation` | Range checks and Evidently drift, step by step |
| `07_data_transformation` | The 7 model columns, and why guessing the other 3 does not work |
| `08_model_trainer` | Randomized search over 6 regressors (two from scratch), metrics, residuals |

Notebooks run from the repo root or from `notebooks/` and read the local CSV, so they need no MongoDB.

## Project layout

```
rest-pred/
├── src/
│   ├── api/                 # FastAPI app and routes
│   ├── components/          # ingestion, validation, transformation, trainer
│   ├── constants/           # pipeline constants
│   ├── core/                # settings from .env
│   ├── entity/              # config and artifact models
│   ├── exception/           # FatiguePredictionException
│   ├── logging/             # loguru setup
│   ├── pipeline/            # training and batch pipelines
│   └── utils/               # IO, model search, metrics, FatigueModel, scratch models
├── frontend/                # Streamlit UI + Dockerfile
├── tests/                   # unit, integration, lint
├── data_schema/schema.yaml  # columns, UI inputs, value ranges
├── notebooks/
├── docs/
├── scripts/                 # original standalone scripts
├── Dockerfile, docker-compose.local.yml
├── main.py, push_data.py
└── .env.example
```

`scripts/*.py` are the original pre-MLOps scripts, kept for reference. They are not used by `src/`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `/predict` returns 503 | Train first (`main.py` or the UI Train tab) |
| Ingestion fails with `missing required columns` | Run `push_data.py` with the right CSV |
| Validation fails | Open `Artifacts/<ts>/data_validation/drift_report/report.html` |
| Batch upload returns 422 `unknown=[...]` | The CSV may only contain the 7 input columns (plus an optional `next_day_fatigue_score`, which is ignored). Drop `user_id`, `deep_sleep_pct` and the other columns |
| Mongo timeouts | Check `MONGODB_URI` and Atlas Network Access |
| Docker: `ports are not available ... 8000` | Another process holds the port, usually a local `uvicorn --reload`. Stop it, or change the left number in the port mapping, for example `"127.0.0.1:8001:8000"` |
| `/health` shows `mlflow: false` | Expected unless `MLFLOW_URI` points at an MLflow server. Training logs locally either way |
| Pandas install conflict | Keep `pandas<3`; Evidently needs it |

## Docs

[mongodb_setup](docs/mongodb_setup.md) · [data_drift_evidently](docs/data_drift_evidently.md) · [fastapi_backend](docs/fastapi_backend.md) · [testing](docs/testing.md) · [logger](docs/logger.md) · [docker_compose](docs/docker_compose.md) · [docker_images](docs/docker_images.md) · [Project_Review](docs/Project_Review.md)
