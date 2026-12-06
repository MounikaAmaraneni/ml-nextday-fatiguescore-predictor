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

Latest run: **XGBoost** on 8 inputs known by the time the user wakes up. Test RMSE **0.35 for people who slept 7 h or more** (a third of users) and **0.56 overall**, R² **0.958** overall (fatigue points on a 1–10 scale). The headline estimate is the cross-validated RMSE, **0.569**; the test score confirms it once. One model serves everyone; the overall figure is at the noise floor of this dataset. See [notebook 05](notebooks/05_evaluation.ipynb).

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

It reads the data from MongoDB (not from the CSV), so run `push_data.py` once first (re-running it inserts duplicates). A run takes about 35 seconds to 2.5 minutes; most of the difference is the boosting searches.

### What each stage does

1. **Ingestion:** reads the `SleepData` collection, keeps the 12 schema columns, saves a feature store CSV and an 80/20 train/test split.
2. **Validation:** checks the column count, drops invalid rows (out of range, duplicates, deep + REM sleep > 100%), and runs an Evidently drift check (train vs test, Wasserstein distance). Fails if a critical column (`total_sleep_hours`, `sleep_latency_min`) drifts or >= 30% of columns drift. See [docs/data_drift_evidently.md](docs/data_drift_evidently.md).
3. **Transformation:** keeps the 8 user-supplied features (`ui_columns`), replaces alarm snoozes with `snoozes_per_sleep_hour` ([features.py](src/utils/ml_utils/features.py)), fits a `KNNImputer` on train (a safety net; the data has no gaps), saves `.npy` arrays and `final_models/preprocessor.pkl`.
4. **Model training:** randomized search (30 samples per model, 5-fold CV) over Random Forest, Extra Trees, Gradient Boosting, Hist Gradient Boosting, XGBoost, AdaBoost and a Stacking model of three of them and two models written from scratch with NumPy (Linear Regression, Decision Tree; see [scratch_models.py](src/utils/ml_utils/scratch_models.py), they follow the scikit-learn API). Picks the lowest **cross-validated RMSE on the training set**; the test set is only used to report the final score. Refuses a model below R² 0.6 and warns on a train/test gap above 0.05. Logs to MLflow and saves `final_models/model.pkl` and `final_models/metrics.json`.

Outputs land in `Artifacts/<timestamp>/` (gitignored).

### Eight inputs

The prediction is made in the morning: the inputs already include total sleep hours and sleep latency, which only exist after the night. So the model uses the columns known by then that carry signal: total sleep hours, bedtime phone minutes, sleep latency, caffeine after 5 pm, screen brightness, blue-light filter, deep sleep % (from a sleep tracker) and morning alarm snoozes. **Age, physical activity and REM % are not inputs:** removing all three together leaves cross-validated RMSE unchanged (0.573 → 0.571), so asking for them would only add questions (they are still validated). The preprocessor turns snoozes into `snoozes_per_sleep_hour` and drops the raw count, which is collinear with the ratio (r = 0.94, VIF 12). Removed from the data: `sleep_debt_category`, a label rebuilt 100% from sleep hours plus the fatigue score itself (`push_data.py` no longer stores it). Not used: `user_id` and the categoricals (no gain). Chosen in [notebook 03](notebooks/03_feature_engineering.ipynb).

## Model performance

Selection by 5-fold CV RMSE on the training set ([notebook 04](notebooks/04_model_training.ipynb)):

| Model (8 inputs, snoozes per sleep hour) | CV RMSE |
|---|---|
| XGBoost | **0.569** |
| Gradient Boosting | 0.571 |
| Hist Gradient Boosting | 0.571 |
| Stacking (HGB + RF + Extra Trees, from-scratch linear blender) | 0.573 |
| Extra Trees | 0.578 |
| Random Forest | 0.594 |
| Decision Tree (from scratch) | 0.704 |
| Linear Regression (from scratch) | 0.749 |
| AdaBoost | 0.762 |
| Predicting the mean (baseline) | 2.673 |

Held-out test set, scored once (1,700 rows, [notebook 05](notebooks/05_evaluation.ipynb)):

| Metric | Test |
|---|---|
| RMSE | **0.559** (previous model on 7 inputs: 0.670) |
| R² | **0.958** |
| MAE | 0.396 |
| RMSE reduction vs predicting the mean | 79% |
| Predictions within ±1 point | 91.7% |
| Fatigue band correct (Low / Moderate / High) | 91.6% |
| 95% likely range: test coverage | 95.4% (offsets −1.16 / +1.21) |

Accuracy by sleep duration, same model and test set (also in `final_models/metrics.json` as `test_by_sleep`, and on the Insights page):

| Slept | Test users | RMSE | R² |
|---|---|---|---|
| < 5 h | 21% | 0.601 | 0.876 |
| 5–6 h | 22% | 0.670 | 0.836 |
| 6–7 h | 24% | 0.642 | 0.763 |
| 7–8 h | 21% | 0.416 | 0.763 |
| ≥ 8 h | 12% | 0.145 | 0.374 |
| **< 7 h** | **67%** | **0.639** | 0.934 |
| **≥ 7 h** | **33%** | **0.345** | 0.778 |

The error is lowest for rested people because their fatigue barely varies (most score close to 1, which also lowers R² within that group). It is not a separate model: training only on ≥ 7 h sleepers gives the same 0.35 while turning away two-thirds of users, including every high-fatigue case, so the app keeps one model for everyone.

Linear Regression and the Decision Tree are written from scratch; the other models come from scikit-learn and XGBoost. `/predict` returns the likely range as `low` / `high`, the batch CSV as `prediction_low` / `prediction_high`, and the UI shows it under the score.

### What the notebooks found

| Question | Answer |
|---|---|
| Does cleaning help? | The data passes every range and consistency rule. Dropping IQR outliers (CV 0.590 → 0.598) or capping them (0.592) makes it worse, and removing them from training raises test RMSE from 0.564 to 0.582: the extreme rows are the high-fatigue users, and the model cannot extrapolate to them without having seen them. **All rows are kept.** Log transforms are neutral for trees and hurt the linear model |
| Is `sleep_debt_category` usable? | No: a shallow tree rebuilds it 100% from sleep hours + the fatigue score. Removed |
| Which inputs matter? | Morning columns: CV RMSE 0.693 (7 inputs) → 0.590 (11); alarm snoozes carry most of it |
| Do categoricals or engineered features help? | Categoricals no: they proxy the habits (chronotype and occupation effects vanish once sleep and snoozes are known). Of nine engineered features, forward selection on repeated CV keeps only `snoozes_per_sleep_hour` (0.590 → 0.582) |
| Multicollinearity? | `snoozes_per_sleep_hour` vs raw snoozes: VIF 12, r = 0.94; dropping the raw count costs nothing. Remaining VIFs ≤ 5.5, and each of those columns carries unique signal |
| Would more data help? | The learning curve flattens (validation RMSE 0.624 at 544 rows → 0.568 at 5,440) |
| Can RMSE reach 0.2–0.35? | No. Residuals are normal-shaped (skew +0.03) with constant spread, a model trained on them from every column cannot predict them (0.568 → 0.591), and a model on every remaining column reaches only 0.589 |

**Limitations.**
- **Noise floor.** The remaining error (SD ≈ 0.65 where the score is not clipped) is noise in the simulated scores that no column explains. Lower RMSE needs different data (for example several nights per person, heart rate, stress), not more modelling.
- **Simulated data.** R² ≈ 0.96 comes from a simulator where fatigue follows sleep closely; real human data typically gives R² of 0.2 to 0.4. Expect much larger errors on real users.
- **Alarm snoozes are a symptom.** People snooze because they are tired, on the same morning as the fatigue being predicted. They improve accuracy (RMSE 0.636 → 0.567 in testing) but are not advice: use predictions after waking, not as habit guidance.
- **Deep sleep % needs a tracker.** Users without one should leave the typical value; guessing it moves the prediction by up to about 0.7 points.
- **Test set reuse.** The test set was scored many times during development, so 0.559 is slightly optimistic; the cross-validated 0.569 is the fairer estimate.
- **Drift check.** It compares the training split against the test split of the same file, so it cannot detect drift in live traffic. Comparing training data with the logged `predictions` inputs would.
- **Model delivery.** `final_models/` is not in git or the Docker image. The API now refuses a saved model whose inputs differ from `schema.yaml` and returns 503 with a "retrain" message.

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
| `POST /predict` | JSON `{"records":[{8 inputs}]}` returns `next_day_fatigue_score` per record and logs to MongoDB (add `?log=false` to skip the log) |
| `GET /predictions?limit=&skip=` | Logged prediction history, newest first |
| `POST /batch/predict` | Upload a CSV, get back the same rows plus `prediction` |
| `GET /model/info` | Report on the trained model: test metrics, comparison of all models, typical input values (used by the UI's Insights and About pages) |
| `POST /train`, `GET /train/status` | Run the full pipeline in the background, then hot-reload the model |

Use **one** uvicorn worker (training status is kept in memory). Set `API_URL` if the UI should call a different API address. Details: [docs/fastapi_backend.md](docs/fastapi_backend.md).

The UI was made such that there is a clear navigation of how the project works

## Tests

```bash
uv run pytest -q                                  # about 190 tests: unit + integration + lint, no MongoDB needed
uv run ruff check src frontend tests main.py push_data.py
```

Guide: [docs/testing.md](docs/testing.md).

## Notebooks

Rebuilt from scratch (2026-12-04). One fixed 80/20 split; decisions use 5-fold CV on train; the test set is scored only in 05.

| Notebook | Content |
|---|---|
| [01_eda](notebooks/01_eda.ipynb) | Structure, target (25% clipped at 1), correlations, column timing audit, leakage check (`sleep_debt_category`) |
| [02_cleaning_validation](notebooks/02_cleaning_validation.ipynb) | Pipeline validation rules, outlier review, does dropping outliers help (no) |
| [03_feature_engineering](notebooks/03_feature_engineering.ipynb) | Morning columns, categoricals, engineered features; forward selection on repeated CV |
| [04_model_training](notebooks/04_model_training.ipynb) | Baseline, from-scratch models, sklearn ensembles, tuned with the trainer's own search; learning curve |
| [05_evaluation](notebooks/05_evaluation.ipynb) | One test-set score, error analysis, likely-range coverage, noise-floor evidence |

The previous notebooks are in [notebooks/archive/](notebooks/archive/). Notebooks run from the repo root or from `notebooks/` and read the local CSV, so they need no MongoDB.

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
