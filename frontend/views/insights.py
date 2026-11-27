import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from api import model_info
from content import FIELDS, INPUT_COST
from theme import PURPLE, hero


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

    st.subheader("Model comparison")
    ranked = sorted(info["test_r2_by_model"].items(), key=lambda kv: kv[1])
    st.plotly_chart(
        _bar([n for n, _ in ranked], [v for _, v in ranked], best, ".3f"),
        width="stretch",
        config={"displayModeBar": False},
    )
    st.caption(f"Test R² per model. {best} (dark) was kept.")

    importances = info["feature_importances"]
    st.subheader("What the model relies on")
    if importances:
        rows = sorted(importances.items(), key=lambda kv: kv[1])
        st.plotly_chart(
            _bar([FIELDS[f].label for f, _ in rows], [v for _, v in rows], None, ".1%"),
            width="stretch",
            config={"displayModeBar": False},
        )
    else:
        st.write(f"{best} does not report feature importances.")

    st.subheader("Cost of asking only 7 questions")
    st.dataframe(
        pd.DataFrame(INPUT_COST, columns=["Approach", "Test RMSE"]).assign(
            **{"Test MSE": lambda d: d["Test RMSE"] ** 2}
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption("From notebook 04 (sections 6.3 and 6.4), on the same 80/20 split.")
