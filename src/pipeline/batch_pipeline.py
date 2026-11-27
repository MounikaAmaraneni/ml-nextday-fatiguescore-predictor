from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.constants.training_pipeline import TARGET_COLUMN, TARGET_MAX, TARGET_MIN
from src.utils.ml_utils.estimator import FatigueModel

CHUNK_SIZE = 10_000
MAX_WORKERS = 4


def to_model_frame(records: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Reorder to the model's feature columns; columns not supplied become NaN
    (the KNN imputer inside the model fills them)."""
    return records.reindex(columns=columns).astype(float)


def predict_frame(
    model: FatigueModel,
    frame: pd.DataFrame,
    columns: list[str],
    ui_columns: list[str],
    chunk_size: int = CHUNK_SIZE,
) -> pd.DataFrame:
    """Score a frame in parallel chunks. Returns input rows + prediction.

    The frame must contain at least `ui_columns`; extra model columns are used when present.
    Raises ValueError on missing/unknown columns or missing values in the UI columns.
    """
    features = frame.drop(columns=[TARGET_COLUMN], errors="ignore")
    missing = set(ui_columns) - set(features.columns)
    unknown = set(features.columns) - set(columns)
    if missing or unknown:
        raise ValueError(f"feature mismatch: missing={sorted(missing)} unknown={sorted(unknown)}")
    if features[ui_columns].isna().any().any():
        raise ValueError("missing values in feature columns")

    model_frame = to_model_frame(features, columns)
    chunks = [model_frame.iloc[i : i + chunk_size] for i in range(0, len(model_frame), chunk_size)]
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        parts = list(pool.map(model.predict, chunks))  # map keeps chunk order

    preds = np.concatenate(parts) if parts else np.array([], dtype=float)
    result = features.copy()
    result["prediction"] = np.clip(preds, TARGET_MIN, TARGET_MAX).round(2)
    return result
