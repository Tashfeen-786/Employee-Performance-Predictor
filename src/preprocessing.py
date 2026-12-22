"""
Preprocessing: feature engineering, group-aware splitting and the
reproducible scikit-learn ColumnTransformer pipeline.

LEAKAGE PREVENTION
------------------
* `label_latent_score` (the simulated true score) and identifier/audit columns
  are excluded from model inputs.
* The preprocessing pipeline is FIT on training data only; the test set is
  transformed with the fitted pipeline (handled inside sklearn Pipelines).
* Train/test splitting is GROUP-AWARE: all rows of one employee stay in the
  same fold, so nothing about an individual leaks between train and test.

Developed by Mohammad Tashfeen
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src import config


# ---------------------------------------------------------------------------
# Feature engineering (derived from pre-cycle inputs only — no leakage)
# ---------------------------------------------------------------------------
def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add transparent derived features."""
    df = df.copy()

    # Combined feedback score (mean of manager & peer ratings)
    df["feedback_composite"] = (
        df["manager_score_prev"].fillna(df["peer_feedback_score"])
        + df["peer_feedback_score"].fillna(df["manager_score_prev"])) / 2.0

    # Delivery quality: on-time delivery weighted by code-review quality
    df["delivery_quality_index"] = (
        df["on_time_delivery_rate"] * df["code_review_score"] / 5.0).round(4)

    # Workload pressure: projects amplified by average delay
    df["workload_index"] = (
        df["projects_count"] * (1 + df["avg_task_delay_days"].clip(lower=0) / 30.0)).round(3)

    # Development engagement composite
    df["engagement_index"] = (
        df["training_hours"] / 40.0
        + df["certifications_count"]
        + df["internal_hackathons_participated"]).round(3)

    # Absence rate over a nominal 20-day window
    df["absence_rate"] = (
        (df["sick_days"] + df["unplanned_absences"]) / 20.0).clip(0, 1).round(3)

    # Share of career spent in current seniority band (guarded division)
    denom = (df["age"] - 18).replace(0, np.nan)
    df["career_progression_ratio"] = (df["experience_years"] / denom).clip(0, 1).round(3)

    return df


# ---------------------------------------------------------------------------
# Model-input definition
# ---------------------------------------------------------------------------
def get_feature_columns(df: pd.DataFrame):
    """Split the engineered frame into numeric / categorical model columns."""
    excluded = set(config.EXCLUDE_FROM_MODEL) | {"employee_id", "cycle_id"}
    feature_cols = [c for c in df.columns if c not in excluded]
    numeric = [c for c in feature_cols
               if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in feature_cols if c not in numeric]
    return feature_cols, numeric, categorical


def build_preprocessor(numeric_cols, categorical_cols) -> ColumnTransformer:
    """
    Numeric  -> median imputation + RobustScaler (robust to outliers).
    Categorical -> most-frequent imputation + OneHotEncoder (unknown-safe).
    """
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    pre = ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ])
    return pre


# ---------------------------------------------------------------------------
# Group-aware, stratified splitting
# ---------------------------------------------------------------------------
def split_data(df: pd.DataFrame, test_size: float = config.TEST_SIZE,
               seed: int = config.SEED):
    """
    Return X_train, X_test, y_train, y_test with NO employee appearing in
    both sets (StratifiedGroupKFold first fold ≈ 20% of employees).

    Returns the raw feature frames (with employee_id preserved for auditing)
    plus the group arrays.
    """
    df = df.dropna(subset=[config.TARGET]).reset_index(drop=True)
    groups = df["employee_id"].astype(str).to_numpy()
    y = df[config.TARGET].to_numpy()

    n_splits = int(round(1 / test_size))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(df, y, groups))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    return train_df, test_df


def make_xy(df: pd.DataFrame):
    """Separate features / target from an engineered dataframe."""
    feature_cols, _, _ = get_feature_columns(df)
    X = df[feature_cols].copy()
    y = df[config.TARGET].copy()
    return X, y


if __name__ == "__main__":
    from src.data_validation import run_validation_pipeline
    _, df_clean, _ = run_validation_pipeline(save=False)
    df_eng = add_engineered_features(df_clean)
    train_df, test_df = split_data(df_eng)
    print(f"Train rows: {len(train_df)}  Test rows: {len(test_df)}")
    print(f"Train employees: {train_df['employee_id'].nunique()}  "
          f"Test employees: {test_df['employee_id'].nunique()}")
    overlap = set(train_df["employee_id"]) & set(test_df["employee_id"])
    print(f"Employee overlap between train/test: {len(overlap)} (must be 0)")
