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
Open the link Streamlit prints (usually http://localhost:8501).

## Run the branch in VS Code

### One-time setup

1. Install [Python 3.10+](https://www.python.org/downloads/), [Git](https://git-scm.com/downloads)
   and [VS Code](https://code.visualstudio.com/).
2. In VS Code, open the **Extensions** panel (`Ctrl+Shift+X`, Mac `Cmd+Shift+X`) and install
   **Python** (by Microsoft).

### Get the code

3. Open a terminal (Git Bash on Windows, Terminal on Mac) and run:

   ```bash
   cd ~/Desktop
   git clone https://github.com/MounikaAmaraneni/ml-nextday-fatiguescore-predictor.git
   cd ml-nextday-fatiguescore-predictor
   git checkout streamlit-ui
   ```

   Already cloned? Just run `git checkout streamlit-ui` and `git pull` inside the folder.

4. In VS Code: **File → Open Folder…** and choose `ml-nextday-fatiguescore-predictor`.
   (Mac: **File → Open…**.) Click **Yes, I trust the authors** if asked.

### Create a virtual environment and install packages

5. Open the VS Code terminal: **Terminal → New Terminal** (`` Ctrl+` ``).
6. Create the environment:

   | Windows | Mac |
   |---|---|
   | `python -m venv .venv` | `python3 -m venv .venv` |

7. Select it: press `Ctrl+Shift+P` (Mac `Cmd+Shift+P`), type **Python: Select Interpreter**
   and pick the one marked **('.venv')**.
8. Close the terminal (trash-can icon) and open a new one (`` Ctrl+` ``). The prompt should now
   start with `(.venv)`. Then install the packages:

   ```bash
   pip install -r requirements.txt
   ```

   If the prompt doesn't show `(.venv)`, activate it manually:

   | Windows (PowerShell) | Windows (Git Bash) | Mac |
   |---|---|---|
   | `.venv\Scripts\Activate.ps1` | `source .venv/Scripts/activate` | `source .venv/bin/activate` |

   On Windows, if PowerShell says *"running scripts is disabled"*, run
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer **Y**, and try again.

### Run it

9. **Dashboard:** open the **Run and Debug** panel (`Ctrl+Shift+D`), choose
   **Run dashboard** and press **F5** (or the green ▶). Or type in the terminal:

   ```bash
   streamlit run app/streamlit_app.py
   ```

   Open http://localhost:8501. Stop it with the red ■ button, or `Ctrl+C` in the terminal.

10. **Tests:** choose **Run tests** in the Run and Debug panel, or:

    ```bash
    python -m pytest -q
    ```

11. **Single prediction from the terminal:**

    ```bash
    python Src/predict_fatigue.py --age 25 --sleep 6.5 --phone 90 --latency 25 --caffeine 100 --activity 30 --brightness 70
    ```

12. **Retrain (needs the Kaggle CSV in `data/raw/`):** choose **Clean data** and then
    **Train models** in the Run and Debug panel, or run the two scripts in
    [Full pipeline](#full-pipeline-needs-the-dataset).

## Project structure

```text
ml-nextday-fatiguescore-predictor/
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
├── .vscode/launch.json           # VS Code run buttons (dashboard, tests, training)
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
- Added the Streamlit app, tests, `requirements.txt` and VS Code run configurations.

## Limitations

The dataset may be synthetic; results show feasibility, not clinical validity. Associations
are not causes. This tool is not medical advice.
