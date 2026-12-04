---
description: Run offline tests and lint
allowed-tools: Bash(uv run pytest:*), Bash(uv run ruff:*)
---

Run `uv run pytest -q`. If anything fails, show the shortest decisive error and fix the cause, not the test, unless the test is wrong.
