# rest-pred

Predicts next-day fatigue score (1-10) from sleep and bedtime habits. MLOps pipeline: MongoDB -> ingestion -> validation -> transformation -> training (MLflow) -> FastAPI -> Streamlit.

## Commands

```bash
uv sync                                   # install deps (Python 3.13, uv only; never pip)
uv run pytest -q                          # all tests, offline, ~3 s (includes ruff lint)
uv run ruff check src frontend tests main.py push_data.py
uv run python main.py                     # full training pipeline (needs MongoDB, overwrites final_models/)
uv run python push_data.py                # load CSV into MongoDB (once; re-run duplicates rows)
uv run uvicorn src.api.main:app --reload  # API :8000, Swagger at /docs
uv run streamlit run frontend/app.py      # UI :8501
```

## Layout

- `src/components/` pipeline stages; `src/pipeline/` orchestration; `src/entity/` configs + artifacts
- `src/constants/training_pipeline/__init__.py` all pipeline constants (paths, DB/collection names, target)
- `src/api/` FastAPI (`routes/`, `schemas.py`, `deps.py` loads `final_models/`)
- `frontend/` Streamlit UI (`views/` = one page each)
- `data_schema/schema.yaml` single source of truth: columns, `ui_columns`, `value_ranges`
- `tests/unit`, `tests/integration` (fake Mongo + tiny real model), `tests/test_lint.py`
- `docs/` topic guides; read the relevant one before changing that area

## Rules

- Users supply exactly the 8 `ui_columns` in `schema.yaml`; the preprocessor derives the model's columns from them (`src/utils/ml_utils/features.py`). Change features there first, then API schemas, frontend, tests.
- No outlier removal: tested in notebook 02, it makes test RMSE worse (0.564 -> 0.582) because extreme-habit users are the high-fatigue ones.
- Predictions clip to `TARGET_MIN`/`TARGET_MAX` (1-10).
- Raise `FatiguePredictionException` (`src/exception/`), log via `src.logging.logger`; no bare `print`.
- Style: ruff, line length 100, rules E/F/W/I. Lint is a test; `pytest` fails on lint errors.
- Tests stay offline. Fake external clients with `monkeypatch`. No test may call the real training pipeline (integration conftest enforces this).
- Never commit `.env`, `final_models/`, `Artifacts/`, `mlruns/`, `mlflow.db`, `data/`.
- No cloud deployment code on this line of work (no AWS, S3, DagsHub). Local dev + Docker only.

## Gotchas

- Without `final_models/model.pkl` + `preprocessor.pkl`, `/predict` returns 503. Train first.
- `final_models/` is not in git or the image. After changing `ui_columns` you must retrain: the API refuses a model trained on other inputs (`ModelMismatchError` in `src/api/deps.py`, 503 "retrain").
- `main.py` and `POST /train` overwrite `final_models/`. Confirm before running.
- Real MongoDB writes happen via `push_data.py` and prediction logging. Confirm before running against Atlas.
- Port 8000 busy: stale uvicorn. Kill it before `docker compose`.
- CI (`.github/workflows/ci.yml`): `uv sync --locked`, pytest, then Docker builds. Keep `uv.lock` committed.
