import plotly.graph_objects as go
import streamlit as st

from api import call, model_info, predict, predict_detailed
from content import BAND_STYLE, FIELDS
from logic import band, build_records, out_of_range, read_scores, tips
from theme import card_header, empty_state, hero


def _form() -> tuple[dict[str, float], bool]:
    """The input form (one field per `ui_columns` entry). Returns (values, submitted)."""
    values = {}
    with st.form("habits", border=False):
        for name, f in FIELDS.items():
            label = f"{f.label} ({f.unit})"
            if f.slider:
                values[name] = st.slider(label, f.low, f.high, f.default, f.step, help=f.help)
            else:
                values[name] = st.number_input(label, f.low, f.high, f.default, f.step, help=f.help)
        submitted = st.form_submit_button("Predict my next-day fatigue", width="stretch")
    return {k: float(v) for k, v in values.items()}, submitted


def _explain(inputs: dict[str, float], info: dict | None) -> dict | None:
    """Score the user's inputs (logged to history) and, separately, the what-if records."""
    detailed = predict_detailed([inputs], feedback=True)
    if detailed is None:
        return None
    scores = [detailed[0]["next_day_fatigue_score"]]
    likely = (detailed[0].get("low"), detailed[0].get("high"))
    stats = info["training_stats"] if info else {}
    medians = {f: s["median"] for f, s in stats.items() if f in FIELDS}  # inputs only
    records, names, drivers = build_records(inputs, medians)
    extra = predict(records, log=False) if records else []
    if extra is None:
        return None
    what_if, effects = read_scores(scores[0], extra, names, drivers)
    return {
        "ticket": detailed[0],
        "inputs": inputs,
        "score": scores[0],
        "likely": likely if None not in likely else None,
        "what_if": what_if,
        "effects": effects,
    }


def _gauge(score: float, level: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 10", "valueformat": ".1f", "font": {"size": 34}},
            gauge={
                "axis": {"range": [1, 10], "tickvals": [1, 4, 7, 10]},
                "bar": {"color": BAND_STYLE[level]["color"], "thickness": 0.28},
                "steps": [
                    {"range": [1, 4], "color": BAND_STYLE["Low"]["bg"]},
                    {"range": [4, 7], "color": BAND_STYLE["Moderate"]["bg"]},
                    {"range": [7, 10], "color": BAND_STYLE["High"]["bg"]},
                ],
            },
        )
    )
    fig.update_layout(
        height=210, margin={"l": 25, "r": 25, "t": 20, "b": 5}, paper_bgcolor="rgba(0,0,0,0)"
    )
    return fig


def _effects_chart(effects: dict[str, float], inputs: dict[str, float]) -> go.Figure:
    rows = sorted(effects.items(), key=lambda kv: abs(kv[1]))
    labels = [f"{FIELDS[f].label} · {inputs[f]:g} {FIELDS[f].unit}" for f, _ in rows]
    values = [v for _, v in rows]
    span = max(abs(v) for v in values) * 1.35 + 0.1
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=["#D9534F" if v > 0 else "#2E9E6B" for v in values],
            text=[f"{v:+.2f}" for v in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:+.2f} points<extra></extra>",
        )
    )
    fig.update_layout(
        height=340,
        margin={"l": 10, "r": 30, "t": 10, "b": 30},
        xaxis={
            "range": [-span, span],
            "zeroline": True,
            "title": "lowers fatigue  ←   →  raises fatigue",
            "gridcolor": "#EEE",
        },
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _result_card(result: dict) -> None:
    score = result["score"]
    level = band(score)
    style = BAND_STYLE[level]
    st.markdown(
        f"""<div class="result" style="background:{style["bg"]}">
  <div><div class="label">Predicted fatigue level</div>
  <div class="band" style="color:{style["color"]}">{level} fatigue</div></div>
  <div class="pill">Score {score:.1f} / 10</div></div>""",
        unsafe_allow_html=True,
    )
    st.plotly_chart(_gauge(score, level), width="stretch", config={"displayModeBar": False})
    if result.get("likely"):
        low, high = result["likely"]
        st.caption(
            f"Likely range: **{low:.1f} – {high:.1f}**. 95% of past cases fell inside a range "
            "this wide: the data's scores vary randomly even for identical habits."
        )
    st.write(style["text"])


def render() -> None:
    if "feedback_id" in st.query_params:
        st.subheader("Your next-day fatigue rating")
        with st.form("return_feedback"):
            token = st.text_input("Private code from your reminder email", type="password")
            score = st.slider(
                "Actual fatigue that morning (1 = fully alert, 10 = exhausted)", 1, 10
            )
            consent = st.checkbox("Allow my inputs and actual rating to be used for retraining")
            if st.form_submit_button("Submit rating") and consent and token:
                path = f"/predictions/{st.query_params['feedback_id']}/feedback"
                if call(
                    "PUT",
                    path,
                    headers={"Authorization": f"Bearer {token}"},
                    json={"rating": score, "consent": True},
                ):
                    st.success("Your rating has been saved.")
        return
    hero(
        "Next-day fatigue predictor",
        "Estimate how tired you may feel tomorrow from last night's sleep and your evening habits.",
    )
    info = model_info()
    left, right = st.columns([1, 1.15], gap="large")

    with left, st.container(border=True):
        card_header("Your habits", "Tell us about last night and yesterday evening.")
        inputs, submitted = _form()
        if submitted:
            st.session_state["result"] = _explain(inputs, info)
        if info:
            unusual = [FIELDS[f].label for f in out_of_range(inputs, info["training_stats"])]
            if unusual:
                st.info(
                    f"Outside the range seen in training: {', '.join(unusual)}. "
                    "The prediction is less reliable for such values."
                )

    result = st.session_state.get("result")
    with right, st.container(border=True):
        card_header("Prediction")
        if result is None:
            empty_state("Fill in your habits and choose <b>Predict</b> to see your result.")
            return
        if result["inputs"] != inputs:
            st.caption("Inputs changed. Choose Predict to update the result.")
        _result_card(result)
        ticket = result.get("ticket", {})
        if ticket.get("prediction_id"):
            with st.expander("Email me a private feedback code"):
                with st.form("email_reminder"):
                    email = st.text_input("Verified demo email address")
                    if st.form_submit_button("Email my instructions") and email:
                        path = f"/predictions/{ticket['prediction_id']}/reminder"
                        if call(
                            "POST",
                            path,
                            json={"email": email},
                            headers={"Authorization": f"Bearer {ticket['feedback_token']}"},
                        ):
                            st.success("Reminder queued. Use it after waking tomorrow.")
            with st.form("actual_rating"):
                rating = st.number_input(
                    "How fatigued did you feel this morning? (1–10)", 1, 10, value=None
                )
                consent = st.checkbox(
                    "Allow my inputs and actual rating to be used for model training"
                )
                if st.form_submit_button("Save feedback") and consent and rating is not None:
                    if call(
                        "PUT",
                        f"/predictions/{ticket['prediction_id']}/feedback",
                        headers={"Authorization": f"Bearer {ticket['feedback_token']}"},
                        json={"rating": rating, "consent": True},
                    ):
                        st.success("Feedback saved.")

    left, right = st.columns([1.3, 1], gap="large")
    with left, st.container(border=True):
        card_header(
            "What moves your score",
            "How your score would change if one input were the typical value in the training data "
            "(its median). Red inputs raise your predicted fatigue, green ones lower it. "
            "This is an estimate, not an exact split: inputs interact.",
        )
        if result["effects"]:
            st.plotly_chart(
                _effects_chart(result["effects"], result["inputs"]),
                width="stretch",
                config={"displayModeBar": False},
            )
        else:
            empty_state("Train a model to see this chart.")
    with right:
        with st.container(border=True):
            card_header("What if you changed one habit?")
            if not result["what_if"]:
                st.write("Your habits are already at the recommended levels.")
            grid = st.columns(2)
            for i, (name, new) in enumerate(result["what_if"].items()):
                grid[i % 2].metric(
                    name, f"{new:.1f}", f"{new - result['score']:+.1f}", delta_color="inverse"
                )
        tip_items = "".join(f"<li>{t}</li>" for t in tips(result["inputs"]))
        st.markdown(
            f'<div class="tips"><h4>Tips to reduce fatigue</h4><ul>{tip_items}</ul></div>',
            unsafe_allow_html=True,
        )
