"""
Predicting next-day fatigue score from sleep & bedtime-habit features.

Models:
  1. Linear Regression (from scratch, NumPy, batch gradient descent)
  2. Decision Tree Regressor (scikit-learn)
  3. Random Forest Regressor (scikit-learn)
  4. XGBoost Regressor (xgboost, sklearn-compatible API)

Metrics: MAE, MSE, R2
Install:  pip install numpy pandas scikit-learn xgboost matplotlib
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("xgboost not installed -> run `pip install xgboost`. Skipping XGBoost.")

RANDOM_STATE = 42

# Identify project root directory
ROOT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Cleaned dataset path
DATA_PATH = os.path.join(
    ROOT_DIR,"data", "cleaned", "sleep_data_cleaned.csv"
)

# Results directory
RESULTS_DIR = os.path.join(ROOT_DIR, "results","model")

# Create results directory if it does not exist
os.makedirs(RESULTS_DIR, exist_ok=True)


# ------------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------------
FEATURES = [
    "age",
    "bedtime_phone_minutes",
    "screen_brightness_pct",
    "blue_light_filter_active",
    "caffeine_post_5pm_mg",
    "physical_activity_min",
    "sleep_latency_min",
    "total_sleep_hours",
    "deep_sleep_pct",
    "rem_sleep_pct",
]
TARGET = "next_day_fatigue_score"

df = pd.read_csv(DATA_PATH)
df = df[FEATURES + [TARGET]].dropna()
print(f"Data shape: {df.shape}")
print(df.describe().T.round(2))

X = df[FEATURES].values.astype(float)
y = df[TARGET].values.astype(float)

# 80/20 train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

# get feature data from UI through userinput and impute rest of the features with median 
# for numerical features and mode for binary features.
UI_FEATURES = [
    "age",
    "total_sleep_hours",
    "bedtime_phone_minutes",
    "sleep_latency_min",
    "caffeine_post_5pm_mg",
    "physical_activity_min",
    "screen_brightness_pct"
]

BINARY_FEATURES = {
    "blue_light_filter_active"
}

IMPUTED_FEATURES = [
    f for f in FEATURES
    if f not in UI_FEATURES
]

# Convert training array into DataFrame
train_df = pd.DataFrame(
    X_train,
    columns=FEATURES
)

IMPUTATION_VALUES = {}

for feature in IMPUTED_FEATURES:

    if feature in BINARY_FEATURES:
        IMPUTATION_VALUES[feature] = float(
            train_df[feature].mode().iloc[0]
        )
    else:
        IMPUTATION_VALUES[feature] = float(
            train_df[feature].median()
        )

print("\nImputation values:")

for feature, value in IMPUTATION_VALUES.items():
    print(f"{feature}: {value}")

# Scaling: needed for gradient descent (trees don't need it)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)


# ------------------------------------------------------------------
# 2. Metrics (from scratch; cross-checked against sklearn below)
# ------------------------------------------------------------------
def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot


# ------------------------------------------------------------------
# 3. Linear Regression from scratch (batch gradient descent)
# ------------------------------------------------------------------
class LinearRegressionScratch:
    """
    y_hat = X w + b
    Loss  = (1/n) * sum (y_hat - y)^2       (MSE)
    dL/dw = (2/n) * X^T (y_hat - y)
    dL/db = (2/n) * sum (y_hat - y)
    """

    def __init__(self, lr=0.01, n_iters=5000, tol=1e-8, verbose=False):
        self.lr = lr
        self.n_iters = n_iters
        self.tol = tol
        self.verbose = verbose
        self.w = None
        self.b = 0.0
        self.loss_history = []

    def fit(self, X, y):
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0.0
        prev_loss = np.inf

        for i in range(self.n_iters):
            y_hat = X @ self.w + self.b
            error = y_hat - y

            loss = np.mean(error ** 2)
            self.loss_history.append(loss)

            dw = (2 / n) * (X.T @ error)
            db = (2 / n) * np.sum(error)

            self.w -= self.lr * dw
            self.b -= self.lr * db

            if self.verbose and i % 500 == 0:
                print(f"  iter {i:5d}  MSE = {loss:.4f}")

            if abs(prev_loss - loss) < self.tol:   # early stop on convergence
                if self.verbose:
                    print(f"  converged at iter {i}")
                break
            prev_loss = loss
        return self

    def predict(self, X):
        return X @ self.w + self.b


print("\nTraining Linear Regression (scratch)...")
lr_model = LinearRegressionScratch(lr=0.01, n_iters=10000, verbose=True)
lr_model.fit(X_train_s, y_train)

# Sanity check: compare with closed-form normal equation  w = (X^T X)^-1 X^T y
Xb = np.c_[np.ones(len(X_train_s)), X_train_s]
theta_closed = np.linalg.pinv(Xb.T @ Xb) @ Xb.T @ y_train
print("  max |w_GD - w_closed| =",
      np.max(np.abs(np.r_[lr_model.b, lr_model.w] - theta_closed)).round(6))


# ------------------------------------------------------------------
# 4. Tree-based models (sklearn / xgboost)
# ------------------------------------------------------------------
dt_model = DecisionTreeRegressor(
    max_depth=8, min_samples_leaf=10, random_state=RANDOM_STATE
)

rf_model = RandomForestRegressor(
    n_estimators=300, max_depth=None, min_samples_leaf=2,
    n_jobs=-1, random_state=RANDOM_STATE
)

models = {
    "Linear Regression (scratch)": (lr_model, True),   # (model, uses_scaled_X)
    "Decision Tree": (dt_model, False),
    "Random Forest": (rf_model, False),
}

if HAS_XGB:
    xgb_model = XGBRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=5,
        subsample=0.8, colsample_bytree=0.8,
        random_state=RANDOM_STATE, n_jobs=-1
    )
    models["XGBoost"] = (xgb_model, False)


# ------------------------------------------------------------------
# 5. Train + evaluate
# ------------------------------------------------------------------
results = []
predictions = {}

for name, (model, scaled) in models.items():
    Xtr = X_train_s if scaled else X_train
    Xte = X_test_s if scaled else X_test

    if name != "Linear Regression (scratch)":   # already fitted above
        print(f"\nTraining {name}...")
        model.fit(Xtr, y_train)

    y_pred_tr = model.predict(Xtr)
    y_pred_te = model.predict(Xte)
    predictions[name] = y_pred_te

    results.append({
        "Model": name,
        "Train MAE": mae(y_train, y_pred_tr),
        "Train MSE": mse(y_train, y_pred_tr),
        "Train R2": r2(y_train, y_pred_tr),
        "Test MAE": mae(y_test, y_pred_te),
        "Test MSE": mse(y_test, y_pred_te),
        "Test R2": r2(y_test, y_pred_te),
    })

    # Cross-check scratch metrics with sklearn
    assert np.isclose(mae(y_test, y_pred_te), mean_absolute_error(y_test, y_pred_te))
    assert np.isclose(mse(y_test, y_pred_te), mean_squared_error(y_test, y_pred_te))
    assert np.isclose(r2(y_test, y_pred_te), r2_score(y_test, y_pred_te))

results_df = pd.DataFrame(results).set_index("Model").round(4)
print("\n================ RESULTS ================")
print(results_df.to_string())
results_df.to_csv(os.path.join(RESULTS_DIR, "model_results.csv"))


# ------------------------------------------------------------------
# 5b. 5-fold cross-validation (more reliable model choice than 1 split)
# ------------------------------------------------------------------
from sklearn.model_selection import KFold

kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_rows = []
for name, (model, scaled) in models.items():
    fold_r2, fold_mae, fold_mse = [], [], []
    for tr_idx, va_idx in kf.split(X_train):
        Xtr = X_train[tr_idx]
        Xva = X_train[va_idx]
        if scaled:                                   # fit scaler on train fold only
            sc = StandardScaler().fit(Xtr)
            Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)
        if name == "Linear Regression (scratch)":
            m = LinearRegressionScratch(lr=0.01, n_iters=10000)
        else:
            from sklearn.base import clone
            m = clone(model)
        m.fit(Xtr, y[tr_idx])
        p = m.predict(Xva)
        fold_r2.append(r2(y[va_idx], p))
        fold_mae.append(mae(y[va_idx], p))
        fold_mse.append(mse(y[va_idx], p))
    cv_rows.append({
        "Model": name,
        "CV MAE": np.mean(fold_mae),
        "CV MSE": np.mean(fold_mse),
        "CV R2 (mean)": np.mean(fold_r2),
        "CV R2 (std)": np.std(fold_r2),
    })

cv_df = pd.DataFrame(cv_rows).set_index("Model").round(4)
print("\n========== 5-FOLD CROSS-VALIDATION ==========")
print(cv_df.to_string())
print(f"\nBest model by CV R2: {cv_df['CV R2 (mean)'].idxmax()}")
cv_df.to_csv(os.path.join(RESULTS_DIR, "cv_results.csv"))


# ------------------------------------------------------------------
# 6. Interpretability
# ------------------------------------------------------------------
# Linear regression coefficients (on standardized features -> comparable)
coef_df = pd.DataFrame({"feature": FEATURES, "coef": lr_model.w})
coef_df = coef_df.reindex(coef_df.coef.abs().sort_values(ascending=False).index)
print("\nLinear Regression coefficients (standardized features):")
print(coef_df.to_string(index=False))

# Feature importances for tree models
imp = pd.DataFrame(index=FEATURES)
for name, (model, _) in models.items():
    if hasattr(model, "feature_importances_"):
        imp[name] = model.feature_importances_
imp = imp.sort_values(imp.columns[-1], ascending=False).round(4)
print("\nTree-model feature importances:")
print(imp.to_string())

# ------------------------------------------------------------------
# 6b. XGBoost evaluation with imputed features
# ------------------------------------------------------------------

if HAS_XGB:

    # Preserve original test data
    X_test_imputed = X_test.copy()

    # Replace unavailable features with training defaults
    for feature, value in IMPUTATION_VALUES.items():

        col_index = FEATURES.index(feature)

        X_test_imputed[:, col_index] = value

    # Scenario 1: All 10 actual features
    y_pred_full = xgb_model.predict(X_test)

    # Scenario 2: 7 actual + 3 imputed features
    y_pred_imputed = xgb_model.predict(X_test_imputed)

    imputation_results = []

    scenarios = {
        "All 10 actual features": y_pred_full,
        "7 actual + 3 imputed": y_pred_imputed
    }

    for name, pred in scenarios.items():

        imputation_results.append({
            "Scenario": name,
            "MAE": mae(y_test, pred),
            "MSE": mse(y_test, pred),
            "RMSE": np.sqrt(mse(y_test, pred)),
            "R2": r2(y_test, pred)
        })

    imputation_df = pd.DataFrame(imputation_results)

    print("\n===== XGBOOST IMPUTATION RESULTS =====")
    print(imputation_df.round(4).to_string(index=False))

    imputation_df.to_csv(
        os.path.join(
            RESULTS_DIR,
            "xgb_imputation_results.csv"
        ),
        index=False
    )


# ------------------------------------------------------------------
# 7. Plots
# ------------------------------------------------------------------
# (a) GD loss curve
plt.figure(figsize=(6, 4))
plt.plot(lr_model.loss_history)
plt.xlabel("Iteration"); plt.ylabel("Train MSE")
plt.title("Linear Regression (scratch) - GD loss curve")
plt.tight_layout(); 
plt.savefig(os.path.join(RESULTS_DIR, "lr_loss_curve.png"), dpi=150)


# (b) Actual vs predicted for each model
n = len(predictions)
fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.2), sharex=True, sharey=True)
for ax, (name, yp) in zip(np.atleast_1d(axes), predictions.items()):
    ax.scatter(y_test, yp, s=6, alpha=0.4)
    lims = [y.min(), y.max()]
    ax.plot(lims, lims, "r--", lw=1)
    ax.set_title(f"{name}\nR2 = {r2(y_test, yp):.3f}", fontsize=10)
    ax.set_xlabel("Actual fatigue")
np.atleast_1d(axes)[0].set_ylabel("Predicted fatigue")
plt.tight_layout(); 
plt.savefig(os.path.join(RESULTS_DIR, "actual_vs_predicted.png"), dpi=150)

# (c) Metric comparison bar chart
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, m in zip(axes, ["Test MAE", "Test MSE", "Test R2"]):
    results_df[m].plot(kind="bar", ax=ax, color="steelblue")
    ax.set_title(m); ax.tick_params(axis="x", rotation=30)
plt.tight_layout(); 
plt.savefig(os.path.join(RESULTS_DIR, "metric_comparison.png"), dpi=150)

# (d) Feature importances
imp.plot(kind="barh", figsize=(8, 5))
plt.gca().invert_yaxis()
plt.title("Feature importances (tree models)")
plt.tight_layout(); 
plt.savefig(os.path.join(RESULTS_DIR, "feature_importances.png"), dpi=150)
#plt.show()
# ------------------------------------------------------------------
# 8. Export XGBoost model and deployment configuration
# ------------------------------------------------------------------

import json

if HAS_XGB:

    # Save trained XGBoost model
    xgb_model.save_model(
        os.path.join(
            RESULTS_DIR,
            "xgb_fatigue_model.json"
        )
    )

    # Save model input requirements
    model_config = {
        "features": FEATURES,
        "ui_features": UI_FEATURES,
        "imputed_features": IMPUTED_FEATURES,
        "imputation_values": IMPUTATION_VALUES
    }

    with open(
        os.path.join(
            RESULTS_DIR,
            "model_config.json"
        ),
        "w"
    ) as f:

        json.dump(model_config, f, indent=4)

    print("\nXGBoost model exported successfully.")
    print("Model configuration exported successfully.")


