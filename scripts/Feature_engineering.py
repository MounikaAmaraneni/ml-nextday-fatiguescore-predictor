import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Project paths
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT_DIR, 'data', 'raw', 'bedtime_screentime_sleep_debt.csv')
CLEANED_DIR = os.path.join(ROOT_DIR, 'data', 'cleaned')
RESULTS_DIR = os.path.join(ROOT_DIR, 'results' ,'feature_engineering')
TARGET = 'next_day_fatigue_score'
RANGES = {
    'age': (0, 120),
    'bedtime_phone_minutes': (0, 1440),
    'screen_brightness_pct': (0, 100),
    'blue_light_filter_active': (0, 1),
    'caffeine_post_5pm_mg': (0, np.inf),
    'physical_activity_min': (0, 1440),
    'sleep_latency_min': (0, 1440),
    'total_sleep_hours': (0, 24),
    'deep_sleep_pct': (0, 100),
    'rem_sleep_pct': (0, 100),
    TARGET: (1, 10)
}
FEATURES = [col for col in RANGES if col != TARGET]


def main():
    os.makedirs(CLEANED_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 2. Load and validate required columns
    df = pd.read_csv(DATA_PATH)
    print('Original shape:', df.shape)
    df.columns = df.columns.str.strip()
    missing = set(RANGES) - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')

    # 3. Standardise text and numeric types
    for col in df.select_dtypes(include=['object', 'string']).columns:
        df[col] = df[col].str.strip().replace('', np.nan)
    for col in RANGES:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    print('Missing values by column:\n', df.isna().sum())
    print('Duplicate rows:', df.duplicated().sum())
    if 'user_id' in df:
        print('Repeated user IDs:', df['user_id'].duplicated().sum())
    df = df.drop_duplicates().copy()

    # 4. Remove unusable model records (no global imputation)
    invalid = pd.Series(False, index=df.index)
    for col, (low, high) in RANGES.items():
        bad = ~np.isfinite(df[col]) | ~df[col].between(low, high)
        if col == 'blue_light_filter_active':
            bad |= ~df[col].isin([0, 1])
        print(f'{col}: {bad.sum()} missing or invalid')
        invalid |= bad
    bad_stages = df['deep_sleep_pct'] + df['rem_sleep_pct'] > 100
    print('Invalid sleep-stage combinations:', bad_stages.sum())
    invalid |= bad_stages
    print('Unusable records removed:', invalid.sum())
    df = df.loc[~invalid].copy()
    if df.empty:
        raise ValueError('No valid records remain')
    # Keep unused raw columns for team EDA; model selects its own features.
    df = df.drop(columns=['user_id'], errors='ignore')

    # 5. Save once to the cleaned folder
    output = os.path.join(CLEANED_DIR, 'sleep_data_cleaned.csv')
    df.to_csv(output, index=False)
    print('Cleaned shape:', df.shape)
    print('Saved:', output)
    print(df[TARGET].describe())

    # 6. Target distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df[TARGET], bins=20, edgecolor='black')
    ax.set(xlabel='Next-day fatigue score', ylabel='Records', title='Fatigue score distribution')
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, 'fatigue_distribution.png'), dpi=150)
    plt.close(fig)

    # 7. Correlation with target (not model-based importance)
    corr = df[FEATURES + [TARGET]].corr()[TARGET].drop(TARGET)
    corr = corr.reindex(corr.abs().sort_values().index)
    print('\nFeature correlations:\n', corr.round(3))
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(corr.index, corr, color=['#c56a59' if v < 0 else '#477da9' for v in corr])
    ax.bar_label(bars, fmt='%.2f', padding=3)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set(xlim=(-1.15, 1.15), xlabel='Pearson correlation', title='Model inputs vs fatigue score')
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, 'fatigue_feature_correlation.png'), dpi=150)
    plt.close(fig)

    # 8. Mean fatigue by sleep duration (EDA only)
    groups = pd.cut(df['total_sleep_hours'], bins=[0, 5, 7, 9, 24],
                    labels=['Short (<=5h)', 'Moderate (>5-7h)', 'Adequate (>7-9h)', 'Long (>9h)'],
                    include_lowest=True)
    summary = df.groupby(groups, observed=True)[TARGET].agg(['count', 'mean'])
    print('\nSleep duration summary:\n', summary.round(2))
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(summary.index.astype(str), summary['mean'])
    ax.bar_label(bars, fmt='%.2f', padding=3)
    ax.set(ylim=(0, 11), ylabel='Mean fatigue score', title='Fatigue by sleep duration')
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, 'fatigue_by_sleep_duration.png'), dpi=150)
    plt.close(fig)
    print('Three EDA plots saved to:', RESULTS_DIR)


if __name__ == '__main__':
    main()
