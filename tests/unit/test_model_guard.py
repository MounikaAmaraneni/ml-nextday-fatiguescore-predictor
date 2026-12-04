import json

import pytest

import src.api.deps as deps


def test_old_report_without_input_columns_is_checked_by_its_stats(monkeypatch, tiny_model_dir):
    """Today's real case: a 7-input model on disk while the schema asks for other inputs."""
    monkeypatch.setattr(deps, "FINAL_MODEL_DIR", tiny_model_dir)
    report = json.loads((tiny_model_dir / "metrics.json").read_text())
    report.pop("input_columns", None)
    report["training_stats"] = {c: {"median": 1, "min": 0, "max": 2} for c in ("age", "x")}
    (tiny_model_dir / "metrics.json").write_text(json.dumps(report))
    with pytest.raises(deps.ModelMismatchError, match="Retrain"):
        deps._load_fatigue_model(["total_sleep_hours", "deep_sleep_pct"])


def test_matching_model_loads(monkeypatch, tiny_model_dir, ui_columns):
    monkeypatch.setattr(deps, "FINAL_MODEL_DIR", tiny_model_dir)
    assert deps._load_fatigue_model(ui_columns) is not None
