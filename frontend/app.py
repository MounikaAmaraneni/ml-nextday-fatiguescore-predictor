"""Streamlit UI for the fatigue predictor. It only talks to the FastAPI backend.

Run the API first:  uv run uvicorn src.api.main:app
Then:               uv run streamlit run frontend/app.py
"""

import os
from pathlib import Path

import streamlit as st

import theme
from views import about, batch, dataset, history, insights, predict, train

HERE = Path(__file__).resolve().parent

st.set_page_config(page_title="Fatigue predictor", page_icon="🌙", layout="wide")
theme.inject()
st.logo(str(HERE / "assets" / "logo.svg"), size="large")

pages = [
    st.Page(predict.render, title="Predict", icon="🌙", url_path="predict", default=True),
    st.Page(about.render, title="About the model", icon="ℹ️", url_path="about"),
    st.Page(insights.render, title="Insights", icon="📊", url_path="insights"),
    st.Page(dataset.render, title="Dataset and features", icon="🗂️", url_path="dataset"),
    st.Page(batch.render, title="Batch CSV", icon="📄", url_path="batch"),
    st.Page(history.render, title="History", icon="🕘", url_path="history"),
]
if not os.getenv("MANAGED_DEPLOYMENT"):
    pages.append(st.Page(train.render, title="Train", icon="⚙️", url_path="train"))
with st.sidebar:
    st.caption("For learning only. Not a medical or diagnostic tool.")
st.navigation(pages).run()
