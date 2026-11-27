import pandas as pd
import streamlit as st

from api import call
from theme import empty_state, hero


def render() -> None:
    hero("History", "The most recent predictions made through this app.")
    limit = st.slider("Rows", 5, 100, 20)
    r = call("GET", "/predictions", params={"limit": limit}, quiet=True)
    if r is None:
        empty_state("History is unavailable. The API or MongoDB is not reachable.")
        return
    data = r.json()
    st.caption(f"{data['total']} predictions logged")
    if not data["items"]:
        empty_state("No predictions yet. Make one on the Predict page.")
        return
    df = pd.json_normalize(data["items"])
    df.columns = [c.removeprefix("features.") for c in df.columns]
    st.dataframe(df, hide_index=True, width="stretch")
