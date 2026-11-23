#Implement Linear regression using 3 input paramters that have strong correlation to our target next day fatigue score.
# Input features         |   Correlation
#-----------------------------------------------------------------
# 1.Total Sleep hours    |       -0.879 strong negative corelation
# 2.Sleep Latency        |       +0.711 strong positive corelation
# 3.Bedtime phone minutes|       +0.745 strong negative corelation
#Implement DT using 2 additional features (Caffeine_intake , Deep sleep percentage) along with above features(LR)
#Implement RF using 3 additional features(rem sleep %",physical activity min,screen brightness %) along with above features(LR+DT)
#Implement XGboost using 2 additional features(Age, bluelight filter active) along with above features(LR+DT+RF)


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold

from xgboost import XGBRegressor

df = pd.read_csv("sleep_data_cleaned.csv")

print("Dataset shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())


#define features sets for each model 

features_lr = [
    "total_sleep_hours",
    "bedtime_phone_minutes",
    "sleep_latency_min"
]

features_dt = features_lr + [
    "caffeine_post_5pm_mg",
    "deep_sleep_pct"
]

features_rf = features_dt + [
    "rem_sleep_pct",
    "physical_activity_min",
    "screen_brightness_pct"
]

features_xgb = features_rf + [
    "age",
    "blue_light_filter_active"
]

target = "next_day_fatigue_score"

feature_sets = {
    "Linear Regression": features_lr,
    "Decision Tree": features_dt,
    "Random Forest": features_rf,
    "XGBoost": features_xgb
}

for model_name, features in feature_sets.items():
    print(f"{model_name}: {len(features)} features")


#common train-test split 

rng = np.random.default_rng(42)

indices = rng.permutation(len(df))
train_size = int(0.8 * len(df))

train_idx = indices[:train_size]
test_idx = indices[train_size:]

y = df[target].to_numpy(dtype=float)

y_train = y[train_idx]
y_test = y[test_idx]

print("Training records:", len(train_idx))
print("Testing records:", len(test_idx))


results = []
predictions = {}

def evaluate_model(model_name, y_true, y_pred, n_features):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    results.append({
        "Model": model_name,
        "Features": n_features,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    predictions[model_name] = y_pred

    print(f"\n{model_name}")
    print(f"MAE : {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2  : {r2:.4f}")


X_lr = df[features_lr].to_numpy(dtype=float)

X_lr_train = X_lr[train_idx]
X_lr_test = X_lr[test_idx]

# Fit standardisation using training data only
lr_mean = X_lr_train.mean(axis=0)
lr_std = X_lr_train.std(axis=0)

lr_std = np.where(lr_std == 0, 1, lr_std)

X_lr_train_scaled = (X_lr_train - lr_mean) / lr_std
X_lr_test_scaled = (X_lr_test - lr_mean) / lr_std

print("Training shape:", X_lr_train_scaled.shape)
print("Testing shape:", X_lr_test_scaled.shape)

results = []
predictions = {}

#model evaluation 
def evaluate_model(model_name, y_true, y_pred, n_features):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    results.append({
        "Model": model_name,
        "Features": n_features,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    predictions[model_name] = y_pred

    print(f"\n{model_name}")
    print(f"MAE : {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2  : {r2:.4f}")


# model 1 : Linear regression from scratch

X_lr = df[features_lr].to_numpy(dtype=float)

X_lr_train = X_lr[train_idx]
X_lr_test = X_lr[test_idx]

# Fit standardisation using training data only
lr_mean = X_lr_train.mean(axis=0)
lr_std = X_lr_train.std(axis=0)

lr_std = np.where(lr_std == 0, 1, lr_std)

X_lr_train_scaled = (X_lr_train - lr_mean) / lr_std
X_lr_test_scaled = (X_lr_test - lr_mean) / lr_std

print("Training shape:", X_lr_train_scaled.shape)
print("Testing shape:", X_lr_test_scaled.shape)


#train and evaluate Linear_regression
def train_linear_regression(X, y, learning_rate=0.05, epochs=2000):
    m, n = X.shape

    weights = np.zeros(n)
    bias = 0.0
    loss_history = []

    for epoch in range(epochs):
        # Forward pass
        y_pred = X @ weights + bias

        # Calculate errors
        error = y_pred - y

        # Mean squared error
        loss = np.mean(error ** 2)
        loss_history.append(loss)

        # Calculate gradients
        dw = (2 / m) * (X.T @ error)
        db = (2 / m) * np.sum(error)

        # Update parameters
        weights -= learning_rate * dw
        bias -= learning_rate * db

        if epoch % 200 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.4f}")

    return weights, bias, loss_history

#train
lr_weights, lr_bias, lr_losses = train_linear_regression(
    X_lr_train_scaled,
    y_train,
    learning_rate=0.05,
    epochs=2000
)

lr_pred = X_lr_test_scaled @ lr_weights + lr_bias
print("Weights:", lr_weights)
print("Bias:", lr_bias)

#evaluate
evaluate_model(
    "Linear Regression",
    y_test,
    lr_pred,
    len(features_lr)
)

#plot the loss curve 
plt.figure(figsize=(8, 5))
plt.plot(lr_losses)
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.title("Linear Regression - Training Loss")
plt.grid(True)
plt.show()


#Model 2 — Decision Tree Regressor (5 features)

X_dt = df[features_dt]

X_dt_train = X_dt.iloc[train_idx]
X_dt_test = X_dt.iloc[test_idx]

dt = DecisionTreeRegressor(random_state=42)

dt_params = {
    "max_depth": [3, 5, 8, 12],
    "min_samples_leaf": [5, 10, 20]
}

cv = KFold(n_splits=3, shuffle=True, random_state=42)

dt_search = GridSearchCV(
    dt,
    dt_params,
    scoring="neg_mean_absolute_error",
    cv=cv,
    n_jobs=-1
)

dt_search.fit(X_dt_train, y_train)

dt_best = dt_search.best_estimator_
dt_pred = dt_best.predict(X_dt_test)

print("Best parameters:", dt_search.best_params_)

evaluate_model(
    "Decision Tree",
    y_test,
    dt_pred,
    len(features_dt)
)

#Model 3 — Random Forest Regressor (8 features)


X_rf = df[features_rf]
X_rf_train = X_rf.iloc[train_idx]
X_rf_test = X_rf.iloc[test_idx]

rf = RandomForestRegressor(
    random_state=42,
    n_jobs=-1
)

rf_params = {
    "n_estimators": [100, 200],
    "max_depth": [10, 20, None],
    "min_samples_leaf": [1, 3, 5]
}

rf_search = GridSearchCV(
    rf,
    rf_params,
    scoring="neg_mean_absolute_error",
    cv=cv,
    n_jobs=-1
)

rf_search.fit(X_rf_train, y_train)

rf_best = rf_search.best_estimator_
rf_pred = rf_best.predict(X_rf_test)

print("Best parameters:", rf_search.best_params_)

evaluate_model(
    "Random Forest",
    y_test,
    rf_pred,
    len(features_rf)
)

#feature importance
rf_importance = pd.Series(
    rf_best.feature_importances_,
    index=features_rf
).sort_values()

rf_importance.plot(
    kind="barh",
    figsize=(8, 5),
    title="Random Forest Feature Importance"
)

plt.xlabel("Importance")
plt.show()
#====================================================================================================
#Model 4 — XGBoost Regressor (10 features)
X_xgb = df[features_xgb]

X_xgb_train = X_xgb.iloc[train_idx]
X_xgb_test = X_xgb.iloc[test_idx]

xgb = XGBRegressor(
    objective="reg:squarederror",
    random_state=42,
    n_jobs=1,
    tree_method="hist"
)

xgb_params = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5],
    "learning_rate": [0.05, 0.1],
    "subsample": [0.8, 1.0]
}

xgb_search = GridSearchCV(
    xgb,
    xgb_params,
    scoring="neg_mean_absolute_error",
    cv=cv,
    n_jobs=-1
)

xgb_search.fit(X_xgb_train, y_train)

xgb_best = xgb_search.best_estimator_
xgb_pred = xgb_best.predict(X_xgb_test)

print("Best parameters:", xgb_search.best_params_)

evaluate_model(
    "XGBoost",
    y_test,
    xgb_pred,
    len(features_xgb)
)
# XGboost feature importance

xgb_importance = pd.Series(
    xgb_best.feature_importances_,
    index=features_xgb
).sort_values()

xgb_importance.plot(
    kind="barh",
    figsize=(8, 5),
    title="XGBoost Feature Importance"
)

plt.xlabel("Importance")
plt.show()

#Model comparison table

comparison_df = pd.DataFrame(results)

comparison_df = comparison_df.sort_values(
    by="MAE",
    ascending=True
)

print(comparison_df)



