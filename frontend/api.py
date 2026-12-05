"""Calls to the FastAPI backend. The UI never touches the model or MongoDB directly."""

import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")


def call(method: str, path: str, quiet: bool = False, **kwargs) -> httpx.Response | None:
    """Call the API. Returns None on failure, after showing the error unless `quiet`."""
    try:
        r = httpx.request(method, f"{API_URL}{path}", timeout=60, **kwargs)
        r.raise_for_status()
        return r
    except httpx.HTTPStatusError as e:
        if not quiet:
            st.error(f"API {e.response.status_code}: {e.response.text}")
    except httpx.HTTPError as e:
        if not quiet:
            st.error(f"Cannot reach the API at {API_URL}: {e}")
    return None


def predict_detailed(
    records: list[dict], log: bool = True, feedback: bool = False
) -> list[dict] | None:
    """Each record's prediction: `next_day_fatigue_score`, plus the likely range `low` / `high`
    (None for models trained before ranges existed). `log=False` keeps it out of the history."""
    r = call(
        "POST",
        "/predict",
        params={"log": str(log).lower(), "feedback": str(feedback).lower()},
        json={"records": records},
    )
    return r.json()["predictions"] if r else None


def predict(records: list[dict], log: bool = True) -> list[float] | None:
    """Fatigue score for each record. `log=False` keeps what-if records out of the history."""
    preds = predict_detailed(records, log)
    return [p["next_day_fatigue_score"] for p in preds] if preds is not None else None


@st.cache_data(ttl=30, show_spinner=False)
def model_info() -> dict | None:
    """Report on the trained model, or None when there is none yet (or the API is down)."""
    r = call("GET", "/model/info", quiet=True)
    return r.json() if r else None
