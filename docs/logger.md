# Logging

`from src.logging.logger import logger` — never `print`. Each process run writes `logs/<YYYY-MM-DD>/<HH-MM-SS>.log` (DEBUG) and mirrors INFO to stderr. Every line is tagged with the entry script name. Logs older than 7 days are deleted on startup. `logs/` is gitignored.

Wrap failures with `raise FatiguePredictionException(e, sys) from e` to record file and line.
