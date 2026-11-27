# Next-Day Fatigue Predictor

Predicts how fatigued someone will feel tomorrow (score 1–10) from last night's sleep and
evening habits, using an XGBoost model trained on the Kaggle dataset
*Sleep Debt and Screen Time: Late Night Phone Habits*. Includes a Streamlit dashboard.

![Prediction page](docs/screenshots/predict.png)

## Quick start

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The trained model is already in `results/model/`, so the app works without the dataset.

### Or run it from Jupyter Notebook

Open `fatigue_predictor.ipynb` and choose **Kernel → Restart & Run All**. It installs any
missing packages, predicts three example scenarios with charts, gives you sliders to try
your own values, starts the dashboard (click the link it prints), and runs the tests.

## Project structure

```text
ml-nextday-fatiguescore-predictor/
├── fatigue_predictor.ipynb       # Run everything from Jupyter
├── app/
│   └── streamlit_app.py          # Streamlit dashboard (4 pages)
├── Src/
│   ├── config.py                 # Shared paths, feature lists, ranges, fatigue bands
│   ├── Feature_engineering.py    # Cleaning, validation, EDA plots
│   ├── nextday_fatigue_score_prediction_Model.py   # Train, compare, export XGBoost
│   ├── nextday_fatigue_score_prediction_Model(approach1_no need to use).py
│   └── predict_fatigue.py        # Load saved model, predict + explain (also a CLI)
├── tests/
│   └── test_predict.py           # Prediction and input-validation tests
├── data/                         # Not committed: place the Kaggle CSV in data/raw/
├── results/
│   ├── feature_engineering/      # EDA plots
│   └── model/                    # Plots, xgb_fatigue_model.json, model_config.json
├── docs/screenshots/
├── project report/
├── .streamlit/config.toml        # App theme
└── requirements.txt
```

## The app

| Page | What it shows |
|---|---|
| **Predict Fatigue** | Form with 7 inputs → score, Low/Moderate/High level, gauge, per-input explanation (TreeSHAP), "what if" scenarios and personalised tips |
| **About the Model** | Pipeline, model choice, fatigue levels, limitations |
| **Insights** | Model comparison, cost of imputing 3 inputs, feature importance, all result charts |
| **Dataset & Features** | Every feature, its meaning, valid range, and whether it's asked or defaulted |

Fatigue levels: **Low** 1.0–3.9 · **Moderate** 4.0–6.9 · **High** 7.0–10.

Inputs outside the range the model saw in training are accepted but flagged, because tree
models just repeat their edge prediction beyond that range.

## Full pipeline (needs the dataset)

1. Download the Kaggle CSV to `data/raw/bedtime_screentime_sleep_debt.csv`.
2. Clean the data and make EDA plots:
   ```bash
   python Src/Feature_engineering.py
   ```
3. Train and compare Linear Regression (from scratch), Decision Tree, Random Forest and
   XGBoost; export XGBoost:
   ```bash
   python Src/nextday_fatigue_score_prediction_Model.py
   ```
   Writes metrics (`model_results.csv`, `cv_results.csv`, `xgb_imputation_results.csv`,
   `feature_importances.csv`), plots, the model and its config to `results/model/`.
   The Insights page picks up the CSVs automatically.

## Predicting from code or the command line

```python
import sys; sys.path.insert(0, "Src")
from predict_fatigue import predict_fatigue, explain_prediction

predict_fatigue({
    "age": 25, "total_sleep_hours": 6.5, "bedtime_phone_minutes": 90,
    "sleep_latency_min": 25, "caffeine_post_5pm_mg": 100,
    "physical_activity_min": 30, "screen_brightness_pct": 70,
})
```

```bash
python Src/predict_fatigue.py --age 25 --sleep 5 --phone 120 --latency 45 --caffeine 150 --activity 10 --brightness 80
```

The three inputs users rarely know (`blue_light_filter_active`, `deep_sleep_pct`,
`rem_sleep_pct`) are filled with the training median/mode stored in `model_config.json`.

## Tests

```bash
python -m pytest -q
```

## Results (from the technical report)

| Model | Test MAE | Test MSE | Test R² |
|---|---|---|---|
| Linear Regression (scratch) | 0.6892 | 0.7525 | 0.8990 |
| Decision Tree | 0.5443 | 0.6015 | 0.9193 |
| Random Forest | 0.4757 | 0.4494 | 0.9397 |
| **XGBoost** | **0.4683** | **0.4223** | **0.9433** |

Using 7 real inputs + 3 defaults raises XGBoost's MAE from 0.468 to 0.502.

## Changes in this version

- **Fixed:** `predict_fatigue.py` looked for the model in `results/` instead of `results/model/`.
- **Fixed:** cross-validation trained on misaligned labels (`y[idx]` instead of `y_train[idx]`),
  so earlier CV scores from the script were invalid.
- Added `config.py` so all scripts share one feature list and path layout.
- Added RMSE to the model results and saved feature importances to CSV.
- Added input validation, clipping to 1–10, and per-prediction explanations.
- Added the Streamlit app, tests and `requirements.txt`.

## Limitations

The dataset may be synthetic; results show feasibility, not clinical validity. Associations
are not causes. This tool is not medical advice.
