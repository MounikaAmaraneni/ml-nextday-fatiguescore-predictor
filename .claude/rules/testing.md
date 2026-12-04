---
paths:
  - "tests/**"
---

- Offline only. Use `make_rows(n)` for API input and `tiny_model_dir` for a model (`tests/conftest.py`).
- Fake Mongo/MLflow with `monkeypatch`. Never trigger the real training pipeline.
- Run `uv run pytest -q` before finishing; it includes ruff.
