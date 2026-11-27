from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from api import model_info
from content import FIELDS, UNUSED_COLUMNS
from theme import hero

SCHEMA = Path(__file__).resolve().parents[2] / "data_schema" / "schema.yaml"


@st.cache_data
def _value_ranges() -> dict:
    return yaml.safe_load(SCHEMA.read_text())["value_ranges"]


def render() -> None:
    value_ranges = _value_ranges()
    hero("Dataset and features", "The 7 inputs behind every prediction, and the columns left out.")
    st.markdown(
        "**Target:** `next_day_fatigue_score`, from 1 to 10 (mean 3.79, median 3.20). "
        "8,500 rows, no missing values or duplicates. A quarter of the scores are exactly 1.0."
    )
    info = model_info()
    rows = []
    for name, f in FIELDS.items():
        low, high = value_ranges[name]
        row = {
            "Input": f.label,
            "Meaning": f.meaning,
            "Valid range": f"{low:g} to {'no limit' if high is None else f'{high:g}'} {f.unit}",
        }
        if info:
            s = info["training_stats"][name]
            row["In training data"] = f"{s['min']:g} to {s['max']:g} (typical {s['median']:g})"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.subheader("Columns the model does not use")
    st.table({"Column": list(UNUSED_COLUMNS), "Why": list(UNUSED_COLUMNS.values())})
