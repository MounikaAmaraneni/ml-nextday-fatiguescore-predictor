# Data drift check with Evidently

Stage 2 of the training pipeline ([data_validation.py](../src/components/data_validation.py)) compares the **train** split (reference) against the **test** split (current). If they come from different distributions, the test score no longer tells you how the model will do, so the run is stopped.

## How it works

1. **Schema check.** `validate_num_columns` checks both splits have the 12 columns from [schema.yaml](../data_schema/schema.yaml).
2. **Value ranges.** `validate_value_ranges` drops rows that are missing, duplicated, outside `value_ranges`, have `blue_light_filter_active` not in {0, 1}, or have `deep_sleep_pct + rem_sleep_pct > 100`. These are the same rules the original `scripts/Feature_engineering.py` used.
3. **Drift.** `detect_data_drift` runs Evidently's `DataDriftPreset` with every column marked **numerical** (the features are continuous measurements: hours, minutes, percentages).

```python
definition = DataDefinition(numerical_columns=list(base_df.columns))
report = Report([DataDriftPreset(num_method="wasserstein", num_threshold=0.1, drift_share=0.3)])
snapshot = report.run(current, reference)   # current first, reference second
```

## Settings ([constants](../src/constants/training_pipeline/__init__.py))

| Constant | Value | Meaning |
|---|---|---|
| `DATA_DRIFT_METHOD` | `wasserstein` | Normed Wasserstein distance per column. Fixed on purpose: Evidently's default switches test (and what the threshold means) with row count |
| `DATA_DRIFT_THRESHOLD` | `0.1` | A column drifts when its distance is >= 0.1 |
| `DATA_DRIFT_SHARE` | `0.3` | The dataset drifts when >= 30% of columns drift |
| `DATA_DRIFT_CRITICAL_COLUMNS` | `total_sleep_hours`, `sleep_latency_min` | Strongest predictors. If either drifts, the run fails even if the share is low |

The critical-columns rule exists because Evidently's dataset-level answer can be "no drift" while the one or two features the model relies on have moved.

## Output

Under `Artifacts/<timestamp>/data_validation/`:

- `drift_report/report.html`: the Evidently report, open in a browser.
- `drift_report/report.yaml`: summary (`drift_detected`, `drifted_columns`, `drifted_critical_columns`, `drift_share`) plus per-column distance.
- `validated/{train,test}.csv` when the check passes, or `invalid/{train,test}.csv` when it fails.

If validation fails, `DataTransformation` raises and names the report file, so the pipeline stops before training.

## Latest run

8,500 rows, 0 invalid rows removed, 0 of 11 columns drifted.

## Changing it

- New column: add it to `columns`, `numerical_columns` and `value_ranges` in schema.yaml.
- Too strict or too loose: change `DATA_DRIFT_THRESHOLD` / `DATA_DRIFT_SHARE`, re-run, and read `report.yaml`.
