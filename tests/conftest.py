"""
Shared fixtures for the test suite.

A SMALL synthetic dataset and a QUICK trained model are created once per test
session so the suite stays fast while still exercising real code paths.

Developed by Mohammad Tashfeen
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_generation import generate_clean_dataset, inject_data_issues   # noqa: E402
from src.data_validation import clean_dataset                                # noqa: E402
from src.model_training import train_and_evaluate                            # noqa: E402


@pytest.fixture(scope="session")
def small_raw_df() -> pd.DataFrame:
    """Small raw dataset with injected issues (fast: 90 employees x 2 cycles)."""
    clean = generate_clean_dataset(n_employees=90, n_cycles=2, seed=42)
    return inject_data_issues(clean, seed=42)


@pytest.fixture(scope="session")
def small_clean_df(small_raw_df) -> pd.DataFrame:
    return clean_dataset(small_raw_df)


@pytest.fixture(scope="session")
def quick_training(small_clean_df):
    """Train the model quickly (reduced grid, no artefact saving)."""
    return train_and_evaluate(df=small_clean_df, quick=True, save=False)


@pytest.fixture(scope="session")
def sample_payload(small_clean_df) -> dict:
    """A valid single-employee prediction payload built from real data."""
    row = small_clean_df.dropna(subset=["perf_band_next"]).iloc[0]
    payload = row.to_dict()
    payload.pop("perf_band_next", None)
    payload.pop("label_latent_score", None)
    payload.pop("employee_id", None)
    payload.pop("cycle_id", None)
    payload.pop("gender", None)
    return payload
