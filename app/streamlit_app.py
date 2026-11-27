"""Next-Day Fatigue Predictor - Streamlit dashboard.

Run from the project root:

    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "Src"))

from config import (  # noqa: E402
    EDA_DIR,
    FEATURE_LABELS,
    FEATURE_UNITS,
    FEATURES,
    MODEL_DIR,
    TRAINING_RANGES,
    UI_FEATURES,
    VALID_RANGES,
)
from predict_fatigue import explain_prediction, load_model  # noqa: E402

st.set_page_config(
    page_title="Next-Day Fatigue Predictor",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Styling
# ------------------------------------------------------------------
PURPLE = "#5B4BC4"
PURPLE_DARK = "#3B2F86"
PURPLE_SOFT = "#EEEBFB"
BAND_STYLES = {
    "Low": {"color": "#1E8A5A", "bg": "#E6F5EE", "icon": "🔋"},
    "Moderate": {"color": "#B26A00", "bg": "#FFF4E0", "icon": "🪫"},
    "High": {"color": "#B3261E", "bg": "#FDECEA", "icon": "🪫"},
}
BAND_TEXT = {
    "Low": "You are likely to feel fresh and alert tomorrow. Your sleep and evening "
           "habits look supportive of good next-day energy.",
    "Moderate": "You may feel somewhat tired tomorrow. A few of your habits are "
                "pushing your predicted fatigue up.",
    "High": "You are likely to feel highly fatigued tomorrow. Your sleep and evening "
            "habits point to a higher risk of tiredness, reduced focus and lower "
            "daily performance.",
}

st.markdown(
    f"""
<style>
.block-container {{ padding-top: 3.2rem; padding-bottom: 2rem; max-width: 1280px; }}
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, {PURPLE_DARK} 0%, #2A2160 100%);
}}
[data-testid="stSidebar"] * {{ color: #ECEAFB !important; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: .2rem; }}
/* Nav items. Streamlit's radio markup differs between versions, so these
   rules only rely on: a <label> per option that holds the text in a
   stMarkdownContainer, plus a radio <input>. */
[data-testid="stSidebar"] [role="radiogroup"] label {{
    padding: .6rem .85rem; border-radius: 10px; width: 100%; margin: 0;
    transition: background .15s; cursor: pointer;
}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(255,255,255,.08); }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
    background: rgba(255,255,255,.18); font-weight: 600;
}}
/* Hide the radio dot: every element in the option that is not the text
   and does not contain the text. */
[data-testid="stSidebar"] [role="radiogroup"] label div:not([data-testid="stMarkdownContainer"]):not(:has([data-testid="stMarkdownContainer"])):not([data-testid="stMarkdownContainer"] *) {{
    display: none;
}}
.brand {{ display:flex; align-items:center; gap:.6rem; margin: .2rem 0 1.4rem 0; }}
.brand .moon {{ font-size: 2rem; }}
.brand .name {{ font-size: 1.15rem; font-weight: 700; line-height: 1.2; }}
.hero {{
    background: linear-gradient(100deg, {PURPLE_SOFT} 0%, #F7F5FF 60%, #E7E2FB 100%);
    border-radius: 18px; padding: 1.3rem 1.6rem; margin-bottom: 1.2rem;
    display:flex; align-items:center; gap: 1rem; border: 1px solid #E2DDF7;
}}
.hero .icon {{ font-size: 2.2rem; background:#fff; border-radius: 50%; width:64px; height:64px;
    display:flex; align-items:center; justify-content:center; box-shadow: 0 2px 8px rgba(60,40,140,.12); }}
.hero h1 {{ font-size: 1.9rem; margin: 0; padding: 0; color: #1F1A3D; }}
.hero p {{ margin: .2rem 0 0 0; color: #4B4766; }}
.card-title {{ font-size: 1.15rem; font-weight: 700; color: #1F1A3D; margin-bottom: .1rem; }}
.card-sub {{ color: #6B6787; font-size: .9rem; margin-bottom: .6rem; }}
.result {{ border-radius: 14px; padding: 1.1rem 1.3rem; display:flex; gap: 1rem; align-items:center; }}
.result .big-icon {{ font-size: 2.6rem; }}
.result .label {{ font-size: .85rem; color: #4B4766; font-weight: 600; }}
.result .band {{ font-size: 1.9rem; font-weight: 800; line-height: 1.1; }}
.result .pill {{ margin-left: auto; background: rgba(255,255,255,.75); border-radius: 999px;
    padding: .3rem .8rem; font-size: .85rem; font-weight: 600; color: #1F1A3D; white-space: nowrap; }}
.tips {{ background: {PURPLE_SOFT}; border-radius: 14px; padding: 1rem 1.2rem; }}
.tips h4 {{ margin: 0 0 .4rem 0; color: {PURPLE_DARK}; font-size: 1rem; }}
.tips ul {{ margin: 0; padding-left: 1.1rem; }}
.tips li {{ margin-bottom: .25rem; color: #2E2A4A; }}
.muted {{ color: #6B6787; font-size: .85rem; }}
.placeholder {{ text-align:center; padding: 3rem 1rem; color: #6B6787; }}
.placeholder .zz {{ font-size: 3rem; }}
div.stButton > button, [data-testid="stFormSubmitButton"] button {{
    background: {PURPLE}; color: white; border: 0; border-radius: 10px;
    padding: .65rem 1rem; font-weight: 600; width: 100%;
}}
div.stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover {{ background: {PURPLE_DARK}; color: white; }}
[data-testid="stMetricValue"] {{ color: {PURPLE_DARK}; }}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
@st.cache_resource
def get_model():
    return load_model()


def fmt_value(feature, value):
    unit = FEATURE_UNITS.get(feature, "")
    if feature == "blue_light_filter_active":
        return "On" if value >= 0.5 else "Off"
    text = f"{value:g}"
    return f"{text} {unit}".strip() if unit not in ("%",) else f"{text}%"


def build_tips(inputs):
    tips = []
    sleep = inputs["total_sleep_hours"]
    if sleep < 7:
        tips.append(f"You slept {sleep:g} h. Aim for 7–9 hours of sleep tonight — "
                    "sleep duration is the model's strongest predictor.")
    if inputs["sleep_latency_min"] > 30:
        tips.append("It took you a while to fall asleep. A consistent wind-down routine "
                    "and a dark, cool room can help.")
    if inputs["bedtime_phone_minutes"] > 60:
        tips.append("Cut phone use in the last 30–60 minutes before bed.")
    if inputs["screen_brightness_pct"] > 70 and inputs["bedtime_phone_minutes"] > 15:
        tips.append("If you do use your phone at night, lower the brightness or use night mode.")
    if inputs["caffeine_post_5pm_mg"] > 100:
        tips.append("Keep evening caffeine low — try switching to decaf after mid-afternoon.")
    if inputs["physical_activity_min"] < 30:
        tips.append("Add some daytime physical activity (around 30 minutes).")
    if not tips:
        tips.append("Your habits look healthy — keep your sleep schedule consistent.")
    return tips


def what_if_scenarios(inputs):
    scenarios = {}
    if inputs["total_sleep_hours"] < 8:
        scenarios["Sleep 8 hours"] = {"total_sleep_hours": 8.0}
    if inputs["bedtime_phone_minutes"] > 30:
        scenarios["Phone ≤ 30 min before bed"] = {"bedtime_phone_minutes": 30.0}
    if inputs["caffeine_post_5pm_mg"] > 0:
        scenarios["No caffeine after 5 pm"] = {"caffeine_post_5pm_mg": 0.0}
    if inputs["sleep_latency_min"] > 15:
        scenarios["Fall asleep within 15 min"] = {"sleep_latency_min": 15.0}
    if len(scenarios) > 1:
        combined = {}
        for change in scenarios.values():
            combined.update(change)
        scenarios["All of the above"] = combined
    return scenarios


def gauge(score, band):
    color = BAND_STYLES[band]["color"]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": " / 10", "valueformat": ".1f", "font": {"size": 34, "color": "#1F1A3D"}},
        gauge={
            "axis": {"range": [1, 10], "tickvals": [1, 4, 7, 10], "tickcolor": "#999"},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [1, 4], "color": "#E6F5EE"},
                {"range": [4, 7], "color": "#FFF4E0"},
                {"range": [7, 10], "color": "#FDECEA"},
            ],
        },
    ))
    fig.update_layout(height=210, margin=dict(l=25, r=25, t=20, b=5),
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


def contribution_chart(result, inputs):
    rows = []
    for f, c in result["contributions"].items():
        tag = " (default)" if f in result["imputed_features"] else ""
        value = inputs.get(f)
        label = FEATURE_LABELS[f] + tag
        if value is not None:
            label += f" · {fmt_value(f, value)}"
        rows.append((label, c))
    rows.sort(key=lambda r: abs(r[1]))
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = ["#D9534F" if v > 0 else "#2E9E6B" for v in vals]
    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h", marker_color=colors,
        text=[f"{v:+.2f}" for v in vals], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>%{x:+.2f} points<extra></extra>",
    ))
    span = max(abs(v) for v in vals) * 1.35 + 0.1
    fig.update_layout(
        height=360, margin=dict(l=10, r=30, t=10, b=30),
        xaxis=dict(range=[-span, span], zeroline=True, zerolinecolor="#888",
                   title="← lowers fatigue · raises fatigue →", gridcolor="#EEE"),
        yaxis=dict(tickfont=dict(size=12)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ------------------------------------------------------------------
# Sidebar navigation
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand"><span class="moon">🌙</span>'
        '<span class="name">Sleep &amp; Fatigue<br>Predictor</span></div>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigation",
        ["🏠  Predict Fatigue", "ℹ️  About the Model", "📊  Insights", "🗂️  Dataset & Features"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("For educational use only. Not a medical or diagnostic tool.")


# ------------------------------------------------------------------
# Page: Predict
# ------------------------------------------------------------------
def page_predict():
    st.markdown(
        """
<div class="hero"><div class="icon">🛏️</div><div>
<h1>Next-Day Fatigue Predictor</h1>
<p>Estimate how fatigued you might feel tomorrow based on last night's sleep and your evening habits.</p>
</div></div>""",
        unsafe_allow_html=True,
    )

    left, right = st.columns([1, 1.15], gap="large")

    with left:
        with st.container(border=True):
            st.markdown('<div class="card-title">📝 Enter your daily habits</div>'
                        '<div class="card-sub">Tell us about last night and yesterday evening.</div>',
                        unsafe_allow_html=True)
            with st.form("habits_form", border=False):
                sleep = st.slider("🛏️ Sleep duration (hours)", 3.0, 10.0, 6.5, 0.25,
                                  help="Total hours of sleep last night.")
                latency = st.slider("⏱️ Time to fall asleep (minutes)", 0, 120, 25, 5,
                                    help="Sleep latency: minutes between lying down and falling asleep.")
                phone = st.slider("📱 Phone use in bed before sleep (minutes)", 0, 240, 90, 5,
                                  help="Minutes spent on your phone in bed before sleeping.")
                brightness = st.slider("🔆 Screen brightness (%)", 0, 100, 70, 5,
                                       help="Typical screen brightness while using the phone at night.")
                c1, c2 = st.columns(2)
                with c1:
                    caffeine = st.number_input("☕ Caffeine after 5 pm (mg)", 0, 1000, 100, 10,
                                               help="≈ 95 mg per cup of brewed coffee, ≈ 47 mg per cup of black tea.")
                with c2:
                    activity = st.number_input("🏃 Physical activity (min)", 0, 600, 30, 5,
                                               help="Minutes of exercise or active movement yesterday.")
                age = st.number_input("🎂 Age (years)", 10, 100, 25, 1)
                submitted = st.form_submit_button("✨ Predict my next-day fatigue",
                                                  use_container_width=True)

        inputs = {
            "age": float(age),
            "total_sleep_hours": float(sleep),
            "bedtime_phone_minutes": float(phone),
            "sleep_latency_min": float(latency),
            "caffeine_post_5pm_mg": float(caffeine),
            "physical_activity_min": float(activity),
            "screen_brightness_pct": float(brightness),
        }
        if submitted:
            st.session_state["saved_inputs"] = inputs

        outside = [
            f"{FEATURE_LABELS[f]} ({fmt_value(f, inputs[f])})"
            for f, (lo, hi) in TRAINING_RANGES.items()
            if not lo <= inputs[f] <= hi
        ]
        if outside:
            st.info("Outside the range seen in training: " + ", ".join(outside)
                    + ". The model will treat these like the nearest value it has seen, "
                      "so the prediction is less reliable.", icon="ℹ️")

    with right:
        with st.container(border=True):
            st.markdown('<div class="card-title">📈 Prediction result</div>', unsafe_allow_html=True)
            saved = st.session_state.get("saved_inputs")
            if saved is None:
                st.markdown(
                    '<div class="placeholder"><div class="zz">💤</div>'
                    "Fill in your habits and press <b>Predict</b> to see your result.</div>",
                    unsafe_allow_html=True,
                )
                return
            if saved != inputs:
                st.caption("⚠️ Inputs changed — press Predict to update the result.")

            result = explain_prediction(saved)
            band, score = result["band"], result["score"]
            style = BAND_STYLES[band]
            st.markdown(
                f"""
<div class="result" style="background:{style['bg']}">
  <div class="big-icon">{style['icon']}</div>
  <div><div class="label">Predicted fatigue level</div>
  <div class="band" style="color:{style['color']}">{band} fatigue</div></div>
  <div class="pill">Score: {score:.1f} / 10</div>
</div>""",
                unsafe_allow_html=True,
            )
            st.plotly_chart(gauge(score, band), use_container_width=True,
                            config={"displayModeBar": False})
            st.write(BAND_TEXT[band])

    if saved is None:
        return

    st.markdown("")
    c1, c2 = st.columns([1.3, 1], gap="large")
    with c1:
        with st.container(border=True):
            st.markdown('<div class="card-title">🎯 What drove your score</div>'
                        f'<div class="card-sub">Starting from the average prediction of '
                        f'{result["baseline"]:.2f}, each bar shows how much an input pushed your '
                        "score up (red) or down (green). Computed with TreeSHAP on the XGBoost model.</div>",
                        unsafe_allow_html=True)
            st.plotly_chart(contribution_chart(result, saved), use_container_width=True,
                            config={"displayModeBar": False})
            st.markdown('<div class="muted">"(default)" inputs are not asked in the form; '
                        "the model uses typical values from the training data for them.</div>",
                        unsafe_allow_html=True)
    with c2:
        with st.container(border=True):
            st.markdown('<div class="card-title">🔮 What if…</div>'
                        '<div class="card-sub">Predicted score if you changed one habit.</div>',
                        unsafe_allow_html=True)
            scenarios = what_if_scenarios(saved)
            if not scenarios:
                st.write("Your habits are already at the recommended levels.")
            grid = st.columns(2)
            for i, (name, change) in enumerate(scenarios.items()):
                new = explain_prediction({**saved, **change})["score"]
                with grid[i % 2]:
                    st.metric(name, f"{new:.1f}", f"{new - score:+.1f}", delta_color="inverse")
        tips = "".join(f"<li>{t}</li>" for t in build_tips(saved))
        st.markdown(f'<div class="tips"><h4>💡 Tips to reduce fatigue</h4><ul>{tips}</ul></div>',
                    unsafe_allow_html=True)


# ------------------------------------------------------------------
# Page: About
# ------------------------------------------------------------------
def page_about():
    st.title("About the model")
    model, config = get_model()
    params = model.get_params()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Algorithm", "XGBoost")
    c2.metric("Trees", params.get("n_estimators") or 500)
    c3.metric("Inputs from user", len(config["ui_features"]))
    c4.metric("Filled with defaults", len(config["imputed_features"]))

    st.subheader("How it works")
    st.markdown(
        """
1. **Data** — *Sleep Debt and Screen Time: Late Night Phone Habits* (Kaggle), 8,500 records.
2. **Cleaning** — type checks, range checks (e.g. deep + REM sleep ≤ 100%), duplicate removal.
   Nothing was removed from this dataset.
3. **Models compared** — Linear Regression written from scratch (gradient descent), Decision Tree,
   Random Forest and XGBoost, all trained on the same 10 features with an 80/20 split and
   5-fold cross-validation.
4. **Selection** — XGBoost had the lowest test error and highest R², so it is the model used here.
5. **Deployment** — this app collects 7 inputs. Blue-light filter, deep-sleep % and REM-sleep %
   are rarely known by users, so they are filled with the training median/mode.
"""
    )
    st.subheader("Fatigue levels")
    st.markdown(
        "| Score | Level |\n|---|---|\n| 1.0 – 3.9 | 🟢 Low |\n| 4.0 – 6.9 | 🟠 Moderate |\n| 7.0 – 10 | 🔴 High |"
    )
    st.subheader("Limitations")
    st.warning(
        "- The dataset may be synthetic; results show feasibility, not clinical validity.\n"
        "- Associations are not causes: the model learns patterns in this data only.\n"
        "- Fixed defaults for sleep stages cannot capture individual differences.\n"
        "- This tool is not medical advice. Persistent fatigue should be discussed with a doctor."
    )


# ------------------------------------------------------------------
# Page: Insights
# ------------------------------------------------------------------
# Values from project report/Sleep_Fatigue_Technical_Report.docx, used only
# when the training script's CSV outputs are not present.
REPORTED_TEST_METRICS = pd.DataFrame(
    {
        "Test MAE": [0.6892, 0.5443, 0.4757, 0.4683],
        "Test MSE": [0.7525, 0.6015, 0.4494, 0.4223],
        "Test R2": [0.8990, 0.9193, 0.9397, 0.9433],
    },
    index=pd.Index(["Linear Regression (scratch)", "Decision Tree", "Random Forest", "XGBoost"],
                   name="Model"),
)
REPORTED_IMPUTATION = pd.DataFrame(
    {
        "Scenario": ["All 10 actual features", "7 actual + 3 imputed"],
        "MAE": [0.4683, 0.5019], "MSE": [0.4223, 0.4731],
        "RMSE": [0.6498, 0.6878], "R2": [0.9433, 0.9365],
    }
)


def page_insights():
    st.title("Insights")

    results_csv = MODEL_DIR / "model_results.csv"
    cv_csv = MODEL_DIR / "cv_results.csv"
    imp_csv = MODEL_DIR / "xgb_imputation_results.csv"

    st.subheader("Model comparison (held-out test set)")
    if results_csv.exists():
        metrics = pd.read_csv(results_csv, index_col=0)
        metrics = metrics[[c for c in metrics.columns if c.startswith("Test")]]
    else:
        metrics = REPORTED_TEST_METRICS
        st.caption("Figures from the technical report. Re-run the training script to regenerate them.")
    st.dataframe(
        metrics.style.format("{:.4f}")
        .highlight_min(subset=[c for c in metrics.columns if "R2" not in c], color="#DFF3E8")
        .highlight_max(subset=[c for c in metrics.columns if "R2" in c], color="#DFF3E8"),
        use_container_width=True,
    )
    if cv_csv.exists():
        st.subheader("5-fold cross-validation (training set)")
        st.dataframe(pd.read_csv(cv_csv, index_col=0).style.format("{:.4f}"),
                     use_container_width=True)

    st.subheader("Cost of asking only 7 questions")
    imp = pd.read_csv(imp_csv) if imp_csv.exists() else REPORTED_IMPUTATION
    st.dataframe(imp.set_index("Scenario").style.format("{:.4f}"), use_container_width=True)
    st.caption("Filling three inputs with defaults increases the average error by only about "
               "0.03 fatigue points.")

    st.subheader("What the XGBoost model relies on")
    model, config = get_model()
    importance = pd.Series(model.feature_importances_, index=config["features"]).sort_values()
    fig = go.Figure(go.Bar(
        x=importance.values, y=[FEATURE_LABELS[f] for f in importance.index],
        orientation="h", marker_color=PURPLE,
        text=[f"{v:.1%}" for v in importance.values], textposition="outside", cliponaxis=False,
    ))
    fig.update_layout(height=380, margin=dict(l=10, r=40, t=10, b=10),
                      xaxis=dict(tickformat=".0%", gridcolor="#EEE"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.subheader("Charts from the analysis")
    images = [
        (EDA_DIR / "fatigue_distribution.png", "Distribution of next-day fatigue scores"),
        (EDA_DIR / "fatigue_feature_correlation.png", "Correlation of each input with fatigue"),
        (EDA_DIR / "fatigue_by_sleep_duration.png", "Average fatigue by sleep duration"),
        (MODEL_DIR / "metric_comparison.png", "Model metric comparison"),
        (MODEL_DIR / "actual_vs_predicted.png", "Actual vs predicted fatigue"),
        (MODEL_DIR / "feature_importances.png", "Tree-model feature importances"),
        (MODEL_DIR / "lr_loss_curve.png", "Gradient-descent loss curve (Linear Regression)"),
    ]
    images = [(p, c) for p, c in images if p.exists()]
    for i in range(0, len(images), 2):
        cols = st.columns(2)
        for col, (path, caption) in zip(cols, images[i:i + 2]):
            with col:
                st.image(str(path), caption=caption, use_container_width=True)


# ------------------------------------------------------------------
# Page: Dataset & features
# ------------------------------------------------------------------
DESCRIPTIONS = {
    "age": "Age of the participant.",
    "bedtime_phone_minutes": "Minutes on the phone in bed before sleeping.",
    "screen_brightness_pct": "Screen brightness during night-time phone use.",
    "blue_light_filter_active": "Whether a blue-light / night-mode filter was on (0/1).",
    "caffeine_post_5pm_mg": "Caffeine consumed after 5 pm.",
    "physical_activity_min": "Minutes of physical activity during the day.",
    "sleep_latency_min": "Minutes taken to fall asleep.",
    "total_sleep_hours": "Total hours slept.",
    "deep_sleep_pct": "Share of the night spent in deep sleep.",
    "rem_sleep_pct": "Share of the night spent in REM sleep.",
}


def page_dataset():
    st.title("Dataset & features")
    st.markdown(
        "**Source:** *Sleep Debt and Screen Time: Late Night Phone Habits* (Kaggle) — "
        "8,500 rows × 18 columns, no missing values or duplicates.  \n"
        "**Target:** `next_day_fatigue_score`, a continuous score from 1 to 10 "
        "(mean 3.79, median 3.20)."
    )
    _, config = get_model()
    rows = []
    for f in FEATURES:
        lo, hi = VALID_RANGES[f]
        rows.append({
            "Feature": f,
            "Meaning": DESCRIPTIONS[f],
            "Valid range": f"{lo:g} – {'∞' if hi == float('inf') else f'{hi:g}'} {FEATURE_UNITS[f]}".strip(),
            "Source in app": "User input" if f in UI_FEATURES
            else f"Default = {config['imputation_values'][f]:g}",
        })
    st.dataframe(pd.DataFrame(rows).set_index("Feature"), use_container_width=True, height=400)
    st.markdown(
        "Excluded from the model: user ID, demographic categories, bedtime app, sleep-debt "
        "category and morning alarm snoozes (a morning observation would not be available "
        "the night before)."
    )


PAGES = {
    "🏠  Predict Fatigue": page_predict,
    "ℹ️  About the Model": page_about,
    "📊  Insights": page_insights,
    "🗂️  Dataset & Features": page_dataset,
}
PAGES[page]()
