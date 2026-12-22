"""Tests for synthetic dataset generation."""
import numpy as np
import pandas as pd

from src import config
from src.data_generation import (LATENT_SCORE_FORMULA, generate_clean_dataset,
                                 inject_data_issues)


def test_row_counts_and_columns():
    df = generate_clean_dataset(n_employees=50, n_cycles=2, seed=7)
    assert len(df) == 100
    for col in ["employee_id", "cycle_id", "department", "job_level",
                "training_hours", config.TARGET, "label_latent_score"]:
        assert col in df.columns


def test_reproducibility_same_seed():
    a = generate_clean_dataset(n_employees=40, n_cycles=2, seed=13)
    b = generate_clean_dataset(n_employees=40, n_cycles=2, seed=13)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_differs():
    a = generate_clean_dataset(n_employees=40, n_cycles=2, seed=13)
    b = generate_clean_dataset(n_employees=40, n_cycles=2, seed=99)
    assert not a["label_latent_score"].equals(b["label_latent_score"])


def test_target_classes_present_and_balanced():
    df = generate_clean_dataset(seed=config.SEED)
    counts = df[config.TARGET].value_counts()
    assert set(counts.index) == {"Low", "Medium", "High"}
    share = counts / len(df)
    # Low and High hold a meaningful minority share; Medium is the majority band
    assert 0.10 <= share["Low"] <= 0.40, dict(share)
    assert 0.10 <= share["High"] <= 0.40, dict(share)
    assert 0.35 <= share["Medium"] <= 0.75, dict(share)


def test_label_formula_documented():
    assert "latent" in LATENT_SCORE_FORMULA
    assert "z_delivery" in LATENT_SCORE_FORMULA


def test_target_not_trivially_predictable():
    """No single numeric feature may classify the band too well on its own."""
    from sklearn.metrics import accuracy_score
    from sklearn.tree import DecisionTreeClassifier

    df = generate_clean_dataset(seed=config.SEED)
    best = 0.0
    for col in config.NUMERIC_COLS:
        X = df[[col]].fillna(df[col].median())
        y = df[config.TARGET]
        stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
        acc = accuracy_score(y, stump.predict(X))
        best = max(best, acc)
    assert best < 0.75, f"single feature reached {best:.2f} — target too easy"


def test_issue_injection():
    clean = generate_clean_dataset(n_employees=100, n_cycles=2, seed=5)
    raw = inject_data_issues(clean, seed=5)
    assert len(raw) > len(clean)                       # duplicate rows added
    assert raw.isna().sum().sum() > clean.isna().sum().sum()   # missing added
    oor = ((raw["on_time_delivery_rate"] > 1)
           | (raw["training_hours"] < 0)).sum()
    assert oor > 0                                     # invalid values added


def test_gender_not_in_label_formula():
    assert "gender" not in LATENT_SCORE_FORMULA
