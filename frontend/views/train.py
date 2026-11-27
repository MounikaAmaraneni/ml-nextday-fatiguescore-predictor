import streamlit as st

from api import call, model_info
from theme import card_header, hero


def render() -> None:
    hero("Train", "Run the whole pipeline again: ingest, validate, transform, train and save.")
    with st.container(border=True):
        card_header(
            "Retrain the model",
            "Takes a few minutes. The API loads the new model when it finishes.",
        )
        if st.button("Start training", type="primary") and call("POST", "/train"):
            model_info.clear()
        r = call("GET", "/train/status")
        if r:
            status = r.json()
            st.metric("Status", status["status"])
            if status["status"] == "succeeded":
                st.success(f"Finished. Test R² {status['test_r2_score']:.3f}.")
            elif status["status"] == "failed":
                st.error(status["error"])
            st.button("Refresh status")
