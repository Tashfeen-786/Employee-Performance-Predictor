"""Tests for preprocessing, feature engineering and leakage-safe splitting."""
import numpy as np

from src import config
from src.preprocessing import (add_engineered_features, build_preprocessor,
                               get_feature_columns, make_xy, split_data)


def test_engineered_features_created(small_clean_df):
    eng = add_engineered_features(small_clean_df)
    for col in ["feedback_composite", "delivery_quality_index",
                "workload_index", "engagement_index", "absence_rate",
                "career_progression_ratio"]:
        assert col in eng.columns


def test_leakage_columns_excluded(small_clean_df):
    eng = add_engineered_features(small_clean_df)
    feature_cols, _, _ = get_feature_columns(eng)
    for banned in config.EXCLUDE_FROM_MODEL + ["gender"]:
        assert banned not in feature_cols, f"{banned} must not be a model feature"


def test_group_split_no_employee_leakage(small_clean_df):
    eng = add_engineered_features(small_clean_df)
    train_df, test_df = split_data(eng, test_size=0.25, seed=13)
    overlap = set(train_df["employee_id"]) & set(test_df["employee_id"])
    assert len(overlap) == 0, f"employees leaked across split: {overlap}"


def test_split_is_stratified(small_clean_df):
    eng = add_engineered_features(small_clean_df)
    train_df, test_df = split_data(eng, test_size=0.25, seed=13)
    train_share = train_df[config.TARGET].value_counts(normalize=True)
    test_share = test_df[config.TARGET].value_counts(normalize=True)
    # approximate stratification (small fixture -> allow moderate sampling noise)
    assert (train_share - test_share).abs().max() < 0.20


def test_preprocessor_transforms(small_clean_df):
    eng = add_engineered_features(small_clean_df)
    train_df, test_df = split_data(eng, test_size=0.25, seed=13)
    X_train, y_train = make_xy(train_df)
    X_test, _ = make_xy(test_df)
    _, num, cat = get_feature_columns(eng)
    pre = build_preprocessor(num, cat)
    Xt = pre.fit_transform(X_train)
    Xte = pre.transform(X_test)
    assert Xt.shape[0] == len(X_train)
    assert Xte.shape[0] == len(X_test)
    assert Xt.shape[1] == Xte.shape[1]
    assert not np.isnan(Xt.toarray() if hasattr(Xt, "toarray") else Xt).any()


def test_imputation_handles_missing(small_clean_df):
    eng = add_engineered_features(small_clean_df)
    assert eng.isna().sum().sum() > 0        # fixture keeps some missing values
    train_df, _ = split_data(eng, test_size=0.25, seed=13)
    X_train, _ = make_xy(train_df)
    _, num, cat = get_feature_columns(eng)
    pre = build_preprocessor(num, cat)
    Xt = pre.fit_transform(X_train)
    dense = Xt.toarray() if hasattr(Xt, "toarray") else Xt
    assert not np.isnan(dense).any()
