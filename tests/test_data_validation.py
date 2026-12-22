"""Tests for data validation and cleaning."""
import pandas as pd

from src import config
from src.data_validation import (clean_dataset, quality_report_frame,
                                 standardize_categoricals, validate_dataset)


def test_validate_detects_missing(small_raw_df):
    report = validate_dataset(small_raw_df)
    assert report["missing_values"], "expected injected missing values"
    assert all(0 <= v <= 100 for v in report["missing_pct"].values())


def test_validate_detects_duplicates(small_raw_df):
    report = validate_dataset(small_raw_df)
    assert report["duplicates"]["exact_duplicate_rows"] > 0


def test_validate_detects_invalid_values(small_raw_df):
    report = validate_dataset(small_raw_df)
    assert report["invalid_values"], "expected injected out-of-range values"
    for col, info in report["invalid_values"].items():
        lo, hi = config.VALIDATION_RULES[col]
        assert info["allowed_range"] == [lo, hi]


def test_validate_target_distribution(small_raw_df):
    report = validate_dataset(small_raw_df)
    total = sum(report["target_distribution"].values())
    assert total == len(small_raw_df)


def test_clean_dataset_removes_duplicates(small_raw_df):
    cleaned = clean_dataset(small_raw_df)
    assert cleaned.duplicated().sum() == 0
    assert len(cleaned) < len(small_raw_df)


def test_clean_dataset_coerces_invalid_to_nan(small_raw_df):
    cleaned = clean_dataset(small_raw_df)
    for col, (lo, hi) in config.VALIDATION_RULES.items():
        if col in cleaned.columns:
            vals = cleaned[col].dropna()
            if len(vals):
                assert vals.min() >= lo and vals.max() <= hi, col


def test_standardize_categoricals():
    df = pd.DataFrame({"education": ["bachelors ", " MASTERS", "phd"],
                       "department": ["engineering", "Sales", " unknown"],
                       "job_level": ["l1", "L3", "L5"]})
    out = standardize_categoricals(df)
    assert set(out["education"].dropna()) <= {"Bachelors", "Masters", "PhD"}
    assert set(out["job_level"].dropna()) <= {"L1", "L2", "L3", "L4", "L5"}
    assert out["department"].isna().sum() == 1      # 'unknown' -> NaN


def test_quality_report_frame(small_raw_df):
    report = validate_dataset(small_raw_df)
    frame = quality_report_frame(report)
    assert isinstance(frame, pd.DataFrame)
    assert {"check", "column", "detail", "status"} <= set(frame.columns)
    assert len(frame) > 0
