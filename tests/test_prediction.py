"""Tests for single-employee prediction and input validation."""
import pandas as pd
import pytest

from src import config
from src.prediction import (load_model, predict_batch, predict_employee,
                            validate_input)


def test_validate_input_accepts_good_payload(sample_payload):
    ok, errors = validate_input(sample_payload)
    assert ok, errors


def test_validate_input_missing_field(sample_payload):
    bad = dict(sample_payload)
    bad.pop("training_hours")
    ok, errors = validate_input(bad)
    assert not ok
    assert any("training_hours" in e for e in errors)


def test_validate_input_out_of_range(sample_payload):
    bad = dict(sample_payload)
    bad["on_time_delivery_rate"] = 1.7
    ok, errors = validate_input(bad)
    assert not ok
    assert any("on_time_delivery_rate" in e for e in errors)


def test_validate_input_bad_category(sample_payload):
    bad = dict(sample_payload)
    bad["department"] = "Marketing2000"
    ok, errors = validate_input(bad)
    assert not ok
    assert any("department" in e for e in errors)


def test_validate_input_non_numeric(sample_payload):
    bad = dict(sample_payload)
    bad["age"] = "thirty"
    ok, errors = validate_input(bad)
    assert not ok


def test_predict_employee_success(quick_training, sample_payload):
    model = quick_training["models"][quick_training["best_model_name"]]
    result = predict_employee(model, sample_payload)
    assert result["success"] is True
    assert result["predicted_band"] in config.CLASS_ORDER
    probs = result["probabilities"]
    assert set(probs) == set(config.CLASS_ORDER)
    assert abs(sum(probs.values()) - 1.0) < 1e-2
    assert "local_explanation" in result
    assert "recommendations" in result


def test_predict_employee_invalid_returns_errors(quick_training, sample_payload):
    model = quick_training["models"][quick_training["best_model_name"]]
    bad = dict(sample_payload)
    bad["bug_count"] = -3
    result = predict_employee(model, bad)
    assert result["success"] is False
    assert result["errors"]


def test_predict_batch(quick_training, small_clean_df):
    model = quick_training["models"][quick_training["best_model_name"]]
    df = small_clean_df.dropna(subset=[config.TARGET]).head(20)
    out = predict_batch(model, df)
    assert len(out) == 20
    assert out["predicted_band"].isin(config.CLASS_ORDER).all()
    proba_cols = [c for c in out.columns if c.startswith("proba_")]
    assert len(proba_cols) == 3
    assert ((out[proba_cols].sum(axis=1) - 1).abs() < 1e-2).all()


def test_load_model_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "nope.pkl")
