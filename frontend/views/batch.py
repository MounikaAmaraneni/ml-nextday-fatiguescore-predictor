from io import BytesIO

import pandas as pd
import streamlit as st

from api import call
from content import FIELDS
from theme import card_header, hero


def render() -> None:
    hero("Batch predictions", "Score many people at once from a CSV file.")
    with st.container(border=True):
        card_header(
            "Upload a CSV",
            f"Columns: {', '.join(FIELDS)}. A next_day_fatigue_score column is ignored; "
            "any other column is rejected.",
        )
        up = st.file_uploader("CSV file", type="csv", label_visibility="collapsed")
        if up and st.button("Run batch prediction", type="primary"):
            r = call("POST", "/batch/predict", files={"file": (up.name, up.getvalue(), "text/csv")})
            if r:
                out = pd.read_csv(BytesIO(r.content))
                st.write(out["prediction"].describe().round(2))
                st.dataframe(out, width="stretch")
                st.download_button(
                    "Download predictions.csv", r.content, "predictions.csv", "text/csv"
                )
