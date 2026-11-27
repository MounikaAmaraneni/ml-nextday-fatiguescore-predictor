# How the FastAPI backend works

## 1. The big picture

```
Streamlit UI (frontend/app.py) ──HTTP──> FastAPI (src/api) ──> FatigueModel (final_models/)
                                              │
                                              └──> MongoDB "predictions" collection (log)
```

## 2. File map

| File | Role |
|---|---|
| [main.py](../src/api/main.py) | Creates the app; `lifespan` opens Mongo, reads schema.yaml, loads the model |
| [deps.py](../src/api/deps.py) | `reload_model` (loads `model.pkl` + `preprocessor.pkl` off the event loop), `now()` |
| [schemas.py](../src/api/schemas.py) | Pydantic request/response models |
| [routes/](../src/api/routes/) | `health`, `predict`, `predictions`, `batch`, `train` |
| [batch_pipeline.py](../src/pipeline/batch_pipeline.py) | `to_model_frame`, `predict_frame` (chunked, parallel) |

## 3. Startup: the lifespan

On start the app stores on `app.state`: settings, an `AsyncMongoClient`, the `predictions` collection, `ui_columns` and `feature_columns` (both the 7 model inputs) from schema.yaml, the model (or `None`), a lock, and a `TrainingStatus`.

## 4. Seven inputs

The model is trained on the 7 features in `ui_columns` (schema.yaml), the same ones the API receives, so nothing is imputed at serving time. `to_model_frame` only reorders each record into the training column order. `app.state.feature_columns` and `app.state.ui_columns` are the same list.

## 5. `POST /predict`

```json
{"records": [{"age": 29, "total_sleep_hours": 3.2, "bedtime_phone_minutes": 179,
              "sleep_latency_min": 84.4, "caffeine_post_5pm_mg": 0,
              "physical_activity_min": 21, "screen_brightness_pct": 54}]}
```

1. 503 if no model is loaded.
2. Every record must have exactly the 7 UI keys, otherwise 422 naming the mismatch.
3. Predict in a worker thread (`asyncio.to_thread`) so the event loop stays free.
4. Clip to [1, 10], round to 2 decimals.
5. Log `{features, prediction, created_at}` to Mongo as a background task (does not delay the response; failures are logged, not raised).

Response: `{"predictions": [{"next_day_fatigue_score": 9.9}]}`

## 6. `POST /batch/predict`

Upload a CSV (max 20 MB) with the 7 UI columns. A `next_day_fatigue_score` column is ignored; any other column (for example `deep_sleep_pct` or `user_id`) is rejected with 422. Returns `predictions.csv` (input + `prediction`).

## 7. `POST /train` and `GET /train/status`

`/train` returns 202 and runs the whole training pipeline in a background thread; 409 if one is already running. When it finishes the new model is hot-reloaded. Status: `idle` / `running` / `succeeded` / `failed`, with `test_r2_score` or `error`. Status lives in memory, so run **one** uvicorn worker.

## 8. `GET /health` and `GET /predictions`

`/health` pings Mongo and MLflow and reports `model_loaded`; `status` is `ok` only when all three are up. `/predictions?limit=20&skip=0` pages through the logged predictions, newest first.

## 9. Error codes

| Code | When |
|---|---|
| 409 | Training already running |
| 413 | Batch file too large |
| 415 | Batch file is not `.csv` |
| 422 | Wrong / missing / extra features, empty or bad CSV |
| 503 | No model trained yet, or Mongo down for `/predictions` |

## 10. Try it

```bash
uv run uvicorn src.api.main:app --port 8000
# open http://localhost:8000/docs  ("Try it out" is prefilled with two example records)
```
