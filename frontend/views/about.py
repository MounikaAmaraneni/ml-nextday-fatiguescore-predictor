import streamlit as st

from api import model_info
from content import LIMITATIONS, UNUSED_COLUMNS
from theme import hero


def render() -> None:
    hero("About the model", "What it learned from, how it was chosen, and where it falls short.")
    info = model_info()
    if info:
        cols = st.columns(4)
        cols[0].metric("Algorithm", info["model_name"])
        cols[1].metric("Inputs from you", len(info["ui_columns"]))
        cols[2].metric("Training rows", f"{info['n_train']:,}")
        cols[3].metric("Test R²", f"{info['test_metrics']['r2']:.3f}")
    else:
        st.info("No trained model yet. Open the Train page to build one.")

    st.subheader("How it works")
    st.markdown(
        """
1. **Data**: *Sleep Debt and Screen Time: Late Night Phone Habits*, 8,500 records in MongoDB.
2. **Checks**: every column must exist and stay in its valid range (deep plus REM sleep
   cannot exceed 100%). A drift test compares the training and test splits and stops the
   run if they differ.
3. **Training**: eight regressors (scikit-learn ensembles plus two written from scratch), each
   tuned by random search; the lowest cross-validated RMSE on the training data is kept.
4. **Inputs**: the model uses exactly the 8 values in the form (all known by the time you
   wake up), so what you enter is what it was trained on.
"""
    )
    st.subheader("Fatigue levels")
    st.table(
        {"Score": ["1.0 to 3.9", "4.0 to 6.9", "7.0 to 10"], "Level": ["Low", "Moderate", "High"]}
    )
    st.subheader("Columns the model does not use")
    st.table({"Column": list(UNUSED_COLUMNS), "Why": list(UNUSED_COLUMNS.values())})
    st.subheader("Limitations")
    st.warning("\n".join(LIMITATIONS))
