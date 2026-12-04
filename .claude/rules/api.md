---
paths:
  - "src/api/**"
  - "frontend/**"
---

- Request/response models live in `src/api/schemas.py`; keep the Swagger example valid (a test checks it).
- Features come from `ui_columns` in `data_schema/schema.yaml`. Do not hardcode a second list.
- Frontend imports siblings by bare name (ruff `src = [".", "frontend"]`).
- See `docs/fastapi_backend.md`.
