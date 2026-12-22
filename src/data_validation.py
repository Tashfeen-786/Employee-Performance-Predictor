"""
Data ingestion, validation and cleaning.

Responsibilities
----------------
* Load the raw CSV with enforced data types.
* Build a full data-quality report: missing values, duplicates, out-of-range
  values, cardinality, target balance.
* Clean the dataset: drop duplicates, standardise categoricals, convert
  out-of-range numerics to NaN (they are later imputed by the pipeline).
* Save the cleaned CSV and the machine-readable quality report.

Developed by Mohammad Tashfeen
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from src import config
from src.utils import save_json, Timer


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_raw_data(path=None) -> pd.DataFrame:
    """Load the raw employee dataset (raises FileNotFoundError with guidance)."""
    path = path or config.RAW_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python main.py data` first.")
    df = pd.read_csv(path)
    return df


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Run all data-quality checks and return a structured report."""
    report: Dict[str, Any] = {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "missing_values": {},
        "missing_pct": {},
        "duplicates": {},
        "invalid_values": {},
        "categorical_cardinality": {},
        "target_distribution": {},
        "dtype_issues": [],
    }

    # Missing values
    for col in df.columns:
        n_missing = int(df[col].isna().sum())
        if n_missing:
            report["missing_values"][col] = n_missing
            report["missing_pct"][col] = round(100 * n_missing / len(df), 2)

    # Duplicates
    n_dup = int(df.duplicated().sum())
    report["duplicates"] = {
        "exact_duplicate_rows": n_dup,
        "duplicate_employee_cycle_pairs": int(
            df.duplicated(subset=[c for c in ("employee_id", "cycle_id")
                                  if c in df.columns]).sum()),
    }

    # Out-of-range numeric values
    for col, (lo, hi) in config.VALIDATION_RULES.items():
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        bad = int(((vals < lo) | (vals > hi)).sum())
        if bad:
            report["invalid_values"][col] = {
                "out_of_range_count": bad, "allowed_range": [lo, hi]}

    # Categorical sanity
    for col, allowed in config.ALLOWED_CATEGORIES.items():
        if col not in df.columns:
            continue
        observed = set(df[col].dropna().astype(str).str.strip().unique())
        unexpected = sorted(observed - set(allowed))
        report["categorical_cardinality"][col] = {
            "unique_values": sorted(observed), "unexpected_values": unexpected}

    # Target
    if config.TARGET in df.columns:
        counts = df[config.TARGET].value_counts(dropna=False).to_dict()
        report["target_distribution"] = {str(k): int(v) for k, v in counts.items()}

    # Dtypes (informational)
    for col in config.NUMERIC_COLS:
        if col in df.columns and df[col].dtype == object:
            report["dtype_issues"].append(f"{col} loaded as object, expected numeric")

    report["quality_score_pct"] = round(100 * (1 - (
        sum(report["missing_values"].values())
        + n_dup + sum(v["out_of_range_count"] for v in report["invalid_values"].values())
    ) / max(1, len(df) * df.shape[1])), 2)
    return report


def quality_report_frame(report: Dict[str, Any]) -> pd.DataFrame:
    """Flatten the quality report into a friendly table for the dashboard."""
    rows = []
    for col, n in report["missing_values"].items():
        rows.append({"check": "Missing values", "column": col,
                     "detail": f"{n} rows ({report['missing_pct'][col]}%)",
                     "status": "warning" if report["missing_pct"][col] > 4 else "ok"})
    for col, info in report["invalid_values"].items():
        rows.append({"check": "Out-of-range values", "column": col,
                     "detail": (f"{info['out_of_range_count']} rows outside "
                                f"{info['allowed_range']}"),
                     "status": "warning"})
    d = report["duplicates"]
    rows.append({"check": "Duplicate rows", "column": "(all columns)",
                 "detail": f"{d['exact_duplicate_rows']} exact duplicates",
                 "status": "ok" if d["exact_duplicate_rows"] == 0 else "warning"})
    for col, info in report["categorical_cardinality"].items():
        rows.append({"check": "Categorical levels", "column": col,
                     "detail": f"{len(info['unique_values'])} values"
                               + (f"; unexpected: {info['unexpected_values']}"
                                  if info["unexpected_values"] else ""),
                     "status": "ok" if not info["unexpected_values"] else "warning"})
    for band, n in report["target_distribution"].items():
        rows.append({"check": "Target balance", "column": config.TARGET,
                     "detail": f"{band}: {n} rows", "status": "ok"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def standardize_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Trim + canonicalise category spelling."""
    df = df.copy()
    for col, allowed in config.ALLOWED_CATEGORIES.items():
        if col not in df.columns:
            continue
        cleaned = df[col].astype("string").str.strip()
        # map case-insensitively onto the canonical label
        lookup = {a.lower(): a for a in allowed}
        df[col] = cleaned.str.lower().map(lookup).astype(object)
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Produce the modelling-ready dataset:
    1. standardise categoricals,
    2. drop exact duplicate rows,
    3. coerce out-of-range numerics to NaN (imputed later by the pipeline),
    4. ensure numeric dtypes.
    """
    df = standardize_categoricals(df)
    df = df.drop_duplicates().reset_index(drop=True)

    for col, (lo, hi) in config.VALIDATION_RULES.items():
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        df[col] = vals.where((vals >= lo) & (vals <= hi))   # out-of-range -> NaN

    for col in config.NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def run_validation_pipeline(save: bool = True):
    """Load -> validate -> clean -> save processed data + quality report."""
    with Timer("Loading raw dataset"):
        df_raw = load_raw_data()

    with Timer("Validating dataset"):
        report = validate_dataset(df_raw)

    with Timer("Cleaning dataset"):
        df_clean = clean_dataset(df_raw)

    if save:
        config.ensure_directories()
        df_clean.to_csv(config.PROCESSED_DATA_PATH, index=False)
        save_json(report, config.QUALITY_REPORT_PATH)
        print(f"Processed dataset : {config.PROCESSED_DATA_PATH} ({len(df_clean)} rows)")
        print(f"Quality report    : {config.QUALITY_REPORT_PATH}")
        print(f"Quality score     : {report['quality_score_pct']}%")
    return df_raw, df_clean, report


if __name__ == "__main__":
    run_validation_pipeline()
