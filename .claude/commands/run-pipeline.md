---
description: Run the full training pipeline (needs MongoDB, overwrites final_models/)
disable-model-invocation: true
---

Confirm `.env` has `MONGODB_URI` set (do not print it). Then run `uv run python main.py` and report: rows ingested, rows after validation, best model, test R2/MAE/RMSE. Warn that `final_models/` is overwritten.
