import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from api import model_info
from content import ENGINEERED_LABELS, FIELDS, INPUT_COST
from theme import PURPLE, hero


def _label(feature: str) -> str:
    """Readable name for a model feature: a form input or an engineered feature."""
    return FIELDS[feature].label if feature in FIELDS else ENGINEERED_LABELS.get(feature, feature)


def _bar(names: list[str], values: list[float], highlight: str | None, fmt: str) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=[PURPLE if n == highlight else "#B9B0EC" for n in names],
            text=[format(v, fmt) for v in values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        height=60 + 36 * len(names),
        margin={"l": 10, "r": 50, "t": 10, "b": 10},
        xaxis={"gridcolor": "#EEE"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render() -> None:
    hero(
        "Insights", "How the models compared on rows they never saw, and what the winner relies on."
    )
    info = model_info()
    if not info:
        st.info("No trained model yet. Open the Train page to build one.")
        return

    best = info["model_name"]
    m = info["test_metrics"]
    st.subheader(f"Held-out test set ({info['n_test']:,} rows)")
    cols = st.columns(4)
    cols[0].metric("Mean error (MAE)", f"{m['mae']:.2f}")
    cols[1].metric("RMSE", f"{m['rmse']:.2f}")
    cols[2].metric("MSE", f"{m['mse']:.2f}")
    cols[3].metric("R²", f"{m['r2']:.3f}")
    st.caption(
        "Errors are in fatigue points on the 1 to 10 scale. Lower is better; R² of 1 is perfect."
    )
    useful = info.get("test_usefulness")
    if useful:
        cols = st.columns(2)
        cols[0].metric("Within 1 point of the real score", f"{useful['within_1pt']:.0%}")
        cols[1].metric(
            "Fatigue level (Low / Moderate / High) right", f"{useful['band_accuracy']:.0%}"
        )

    st.subheader("Model comparison")
    cv = info.get("cv_rmse_by_model")
    if cv:  # the score the model was chosen on: cross-validated on training data only
        ranked = sorted(cv.items(), key=lambda kv: kv[1], reverse=True)
        caption = (
            f"Cross-validated RMSE on the training data (lower is better). "
            f"{best} (dark) had the lowest and was kept; the test set was not used to choose."
        )
    else:  # older reports
        ranked = sorted(info["test_r2_by_model"].items(), key=lambda kv: kv[1])
        caption = f"Test R² per model. {best} (dark) was kept."
    st.plotly_chart(
        _bar([n for n, _ in ranked], [v for _, v in ranked], best, ".3f"),
        width="stretch",
        config={"displayModeBar": False},
    )
    st.caption(caption)

    importances = info["feature_importances"]
    segments = info.get("test_by_sleep")
    if segments:
        st.subheader("Accuracy by sleep duration (test set)")
        table = pd.DataFrame(segments).rename(
            columns={"segment": "Slept", "n": "People", "rmse": "RMSE", "r2": "R²"}
        )
        st.dataframe(table.round(3), hide_index=True, width="stretch")
        st.caption(
            "One model serves everyone. Its error is lowest for people who slept 7 h or more, "
            "because their fatigue barely varies (most score close to 1); it is highest for "
            "short sleepers, whose fatigue varies most."
        )

    st.subheader("What the model relies on")
    if importances:
        rows = sorted(importances.items(), key=lambda kv: kv[1])
        st.plotly_chart(
            _bar([_label(f) for f, _ in rows], [v for _, v in rows], None, ".1%"),
            width="stretch",
            config={"displayModeBar": False},
        )
    else:
        st.write(f"{best} does not report feature importances.")

    st.subheader("What each group of inputs adds")
    st.dataframe(
        pd.DataFrame(INPUT_COST, columns=["Inputs", "CV RMSE"]),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "From notebook 03: cross-validation on the training set, same model "
        "(last row: repeated CV)."
    )
