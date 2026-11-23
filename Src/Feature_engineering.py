import pandas as pd
import numpy as np

df = pd.read_csv("bedtime_screentime_sleep_debt.csv")
print(" %d rows ,%d columns", df.shape[0],df.shape[1])
print(df.head()) 

import matplotlib.pyplot as plt

# Inspect fatigue score distribution
print(df["next_day_fatigue_score"].describe())

plt.figure(figsize=(8, 5))
plt.hist(
    df["next_day_fatigue_score"],
    bins=20,
    edgecolor="black"
)
plt.xlabel("Next-Day Fatigue Score")
plt.ylabel("Number of Records")
plt.title("Distribution of Next-Day Fatigue")
plt.show()

# Create provisional fatigue classes
df["fatigue_category"] = pd.cut(
    df["next_day_fatigue_score"],
    bins=[0, 3, 6, 10],
    labels=["Low", "Moderate", "High"],
    include_lowest=True
)

print(df["fatigue_category"].value_counts())

#check for missing values

missing = pd.DataFrame({
    "Missing Count" : df.isnull().sum(),
    "Missing Percentage" : df.isnull().mean() * 100
})
print(missing)
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate user IDs:", df["user_id"].duplicated().sum())

#check for invalid columns
valid_ranges = {
    "age": (0, 120),
    "bedtime_phone_minutes": (0, 1440),
    "screen_brightness_pct": (0, 100),
    "blue_light_filter_active": (0, 1),
    "caffeine_post_5pm_mg": (0, None),
    "physical_activity_min": (0, 1440),
    "sleep_latency_min": (0, 1440),
    "total_sleep_hours": (0, 24),
    "deep_sleep_pct": (0, 100),
    "rem_sleep_pct": (0, 100),
    "morning_alarm_snoozes": (0, None),
    "next_day_fatigue_score": (1, 10)
}


validation_results = []

for column, (min_val, max_val) in valid_ranges.items():
    invalid = df[column] < min_val

    if max_val is not None:
        invalid |= df[column] > max_val

    validation_results.append({
        "Feature": column,
        "Invalid Count": int(invalid.sum())
    })

validation_df = pd.DataFrame(validation_results)
print(validation_df) 

#validate categorical columns 
categorical_columns = [
    "gender",
    "occupation_type",
    "chronotype",
    "primary_bedtime_app",
    "sleep_debt_category"
]
for col in categorical_columns:
    print(f"\n{col}")
    print(df[col].value_counts(dropna=False))

# check for any outliers in numerical columns 
numerical_cols = [
    "age",
    "bedtime_phone_minutes",
    "screen_brightness_pct",
    "caffeine_post_5pm_mg",
    "physical_activity_min",
    "sleep_latency_min",
    "total_sleep_hours",
    "deep_sleep_pct",
    "rem_sleep_pct",
    "morning_alarm_snoozes"
]

outlier_results = []


outlier_results = []

for col in numerical_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = (df[col] < lower) | (df[col] > upper)

    outlier_results.append({
        "Feature": col,
        "Lower Bound": round(lower, 2),
        "Upper Bound": round(upper, 2),
        "Outlier Count": int(outliers.sum()),
        "Outlier %": round(outliers.mean() * 100, 2)
    })

outlier_df = pd.DataFrame(outlier_results)
print(outlier_df)

#visualise outliers
features = [
    "bedtime_phone_minutes",
    "total_sleep_hours",
    "sleep_latency_min",
    "caffeine_post_5pm_mg"
]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for ax, col in zip(axes.flat, features):
    ax.boxplot(df[col].dropna())
    ax.set_title(col)
    ax.set_ylabel("Value")

plt.tight_layout()
##plt.show()

# Standardise categorical text
df_clean = df.copy()
categorical_cols = [
    "gender",
    "occupation_type",
    "chronotype",
    "primary_bedtime_app",
    "sleep_debt_category"
]

for col in categorical_cols:
    df_clean[col] = df_clean[col].str.strip()

# Remove identifier from modelling dataset
df_model = df_clean.drop(columns=["user_id"])

# Save cleaned data
df_clean.to_csv("sleep_data_cleaned.csv", index=False)

print("Cleaned dataset shape:", df_clean.shape)
print("Dataset saved successfully.")


features_to_inspect = [
    "bedtime_phone_minutes",
    "caffeine_post_5pm_mg",
    "physical_activity_min",
    "sleep_latency_min",
    "deep_sleep_pct",
    "rem_sleep_pct"
]

for col in features_to_inspect:
    print(f"\nFeature: {col}")

    print(
        df[col].describe(
            percentiles=[0.01, 0.05, 0.25, 0.5,
                         0.75, 0.95, 0.99]
        )
    )

    print("Top 5 highest values:")
    print(df[col].nlargest(5).values) 


    import matplotlib.pyplot as plt

features = [
    "bedtime_phone_minutes",
    "caffeine_post_5pm_mg",
    "sleep_latency_min"
]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, col in zip(axes, features):
    ax.scatter(
        df[col],
        df["next_day_fatigue_score"],
        alpha=0.3,
        s=12
    )

    ax.set_xlabel(col)
    ax.set_ylabel("Next-Day Fatigue Score")
    ax.set_title(f"{col} vs Fatigue")

plt.tight_layout()
#plt.show()

# Create a clean copy
df_clean = df.copy()

# Standardise categorical values
categorical_cols = [
    "gender",
    "occupation_type",
    "chronotype",
    "primary_bedtime_app",
    "sleep_debt_category"
]

for col in categorical_cols:
    df_clean[col] = df_clean[col].str.strip()

# Check sleep-stage percentages
invalid_sleep_stages = (
    (df_clean["deep_sleep_pct"] < 0) |
    (df_clean["rem_sleep_pct"] < 0) |
    (
        df_clean["deep_sleep_pct"] +
        df_clean["rem_sleep_pct"] > 100
    )
)

print(
    "Invalid sleep-stage combinations:",
    invalid_sleep_stages.sum()
)

# Check minimum values
print(df_clean.select_dtypes(include="number").min())

# Save validated dataset
df_clean.to_csv(
    "sleep_data_cleaned.csv",
    index=False
)

print("Final dataset shape:", df_clean.shape)

print(df_clean["next_day_fatigue_score"].describe())



import pandas as pd
import matplotlib.pyplot as plt

df_clean["fatigue_category"] = pd.cut(
    df_clean["next_day_fatigue_score"],
    bins=[0, 3, 6, 10],
    labels=["Low", "Moderate", "High"],
    include_lowest=True
)

class_counts = df_clean["fatigue_category"].value_counts().sort_index()
class_percent = (
    df_clean["fatigue_category"]
    .value_counts(normalize=True)
    .sort_index() * 100
)

print(pd.DataFrame({
    "Count": class_counts,
    "Percentage": class_percent.round(2)
}))

class_counts.plot(kind="bar", figsize=(7, 4))
plt.title("Distribution of Fatigue Categories")
plt.xlabel("Fatigue Category")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show() 


import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].scatter(
    df_clean["bedtime_phone_minutes"],
    df_clean["next_day_fatigue_score"],
    alpha=0.2,
    s=10
)
axes[0].set_xlabel("Bedtime Phone Usage (minutes)")
axes[0].set_ylabel("Next-Day Fatigue Score")
axes[0].set_title("Phone Usage vs Fatigue")

axes[1].scatter(
    df_clean["total_sleep_hours"],
    df_clean["next_day_fatigue_score"],
    alpha=0.2,
    s=10
)
axes[1].set_xlabel("Total Sleep Duration (hours)")
axes[1].set_ylabel("Next-Day Fatigue Score")
axes[1].set_title("Sleep Duration vs Fatigue")

plt.tight_layout()
#plt.show()

# Calculate correlations
features = [
    "bedtime_phone_minutes",
    "total_sleep_hours",
    "sleep_latency_min",
    "caffeine_post_5pm_mg",
    "physical_activity_min"
]

print(
    df_clean[features + ["next_day_fatigue_score"]]
    .corr()["next_day_fatigue_score"]
    .sort_values(ascending=False)
)


import pandas as pd

df_clean["sleep_duration_group"] = pd.cut(
    df_clean["total_sleep_hours"],
    bins=[0, 5, 7, 9, 24],
    labels=[
        "Short (≤5h)",
        "Moderate (5–7h)",
        "Adequate (7–9h)",
        "Long (>9h)"
    ],
    include_lowest=True
)

import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

groups = df_clean["sleep_duration_group"].cat.categories

for ax, group in zip(axes.flat, groups):
    subset = df_clean[
        df_clean["sleep_duration_group"] == group
    ]

    ax.scatter(
        subset["bedtime_phone_minutes"],
        subset["next_day_fatigue_score"],
        alpha=0.25,
        s=10
    )

    ax.set_title(f"{group} (n={len(subset)})")
    ax.set_xlabel("Bedtime Phone Usage (minutes)")
    ax.set_ylabel("Next-Day Fatigue Score")
    ax.set_ylim(0, 10.5)

plt.tight_layout()
#plt.show()


correlations = (
    df_clean
    .groupby("sleep_duration_group", observed=True)
    .apply(
        lambda x: x["bedtime_phone_minutes"].corr(
            x["next_day_fatigue_score"]
        ),
        include_groups=False
    )
)

print(correlations)



results = []

for group, subset in df_clean.groupby(
    "sleep_duration_group",
    observed=True
):
    correlation = subset[
        "bedtime_phone_minutes"
    ].corr(
        subset["next_day_fatigue_score"]
    )

    results.append({
        "Sleep Duration Group": group,
        "Records": len(subset),
        "Correlation": correlation,
        "Mean Fatigue": subset[
            "next_day_fatigue_score"
        ].mean()
    })

results_df = pd.DataFrame(results)

print(results_df)


fatigue = df_clean["next_day_fatigue_score"]

print("Fatigue score = 1:", (fatigue == 1).sum())
print("Fatigue score = 10:", (fatigue == 10).sum())

print(
    "Percentage at minimum:",
    round((fatigue == 1).mean() * 100, 2)
)

print(
    "Percentage at maximum:",
    round((fatigue == 10).mean() * 100, 2)
)

# Fatigue distribution by sleep duration group
print(
    df_clean.groupby(
        "sleep_duration_group",
        observed=True
    )["next_day_fatigue_score"].agg(
        ["count", "mean", "min", "max", "std"]
    )
)



import pandas as pd
import matplotlib.pyplot as plt

# Summary statistics by sleep debt category
sleep_debt_summary = (
    df_clean.groupby("sleep_debt_category")[
        "next_day_fatigue_score"
    ]
    .agg(["count", "mean", "median", "std"])
    .sort_values("mean")
)

print(sleep_debt_summary)

# Boxplot: Sleep debt vs fatigue
categories = sleep_debt_summary.index.tolist()

data = [
    df_clean.loc[
        df_clean["sleep_debt_category"] == category,
        "next_day_fatigue_score"
    ]
    for category in categories
]

plt.figure(figsize=(9, 5))
plt.boxplot(data, tick_labels=categories)

plt.xlabel("Sleep Debt Category")
plt.ylabel("Next-Day Fatigue Score")
plt.title("Sleep Debt vs Next-Day Fatigue")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()



import pandas as pd

summary = (
    df_clean.groupby("sleep_debt_category")
    .agg(
        Count=("total_sleep_hours", "count"),
        Mean_Sleep_Hours=("total_sleep_hours", "mean"),
        Min_Sleep_Hours=("total_sleep_hours", "min"),
        Max_Sleep_Hours=("total_sleep_hours", "max"),
        Mean_Fatigue=("next_day_fatigue_score", "mean")
    )
    .sort_values("Mean_Sleep_Hours")
)

print(summary)


import matplotlib.pyplot as plt
import numpy as np

numeric_df = df_clean.select_dtypes(include=np.number)

# Exclude identifier if present
numeric_df = numeric_df.drop(
    columns=["user_id"],
    errors="ignore"
)

corr_matrix = numeric_df.corr()

plt.figure(figsize=(12, 9))
plt.imshow(
    corr_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Pearson Correlation")

plt.xticks(
    range(len(corr_matrix.columns)),
    corr_matrix.columns,
    rotation=90
)

plt.yticks(
    range(len(corr_matrix.columns)),
    corr_matrix.columns
)

plt.title("Correlation Heatmap of Numerical Features")
plt.tight_layout()
plt.show()

# Correlation with fatigue
print(
    corr_matrix["next_day_fatigue_score"]
    .sort_values(ascending=False)
)

print(df_clean.columns.tolist())