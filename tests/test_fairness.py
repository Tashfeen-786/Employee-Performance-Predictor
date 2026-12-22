"""Tests for fairness auditing and report export helpers."""
import pandas as pd

from src import config
from src.fairness import (audit_report_frame, fairness_summary_text,
                          group_metrics, run_fairness_audit)


def _toy_frame():
    return pd.DataFrame({
        config.TARGET: ["High", "High", "Low", "Medium", "Low", "Medium",
                        "High", "Low"],
        "department": ["Engineering"] * 4 + ["Sales"] * 4,
        "job_level": ["L2", "L3", "L1", "L2", "L2", "L1", "L3", "L1"],
        "gender": ["Female", "Male", "Female", "Male",
                   "Non-binary", "Male", "Female", "Male"],
    })


def test_group_metrics_ranges():
    df = _toy_frame()
    pred = pd.Series(["High", "Medium", "Low", "Medium", "Low", "Low",
                      "High", "Medium"])
    out = group_metrics(df[config.TARGET], pred, df["department"])
    assert set(out.columns) >= {"group", "support", "selection_rate_high",
                                "accuracy", "macro_f1"}
    assert out["support"].sum() == len(df)
    assert out["selection_rate_high"].between(0, 1).all()
    assert out["accuracy"].between(0, 1).all()


def test_run_fairness_audit_all_groupings():
    df = _toy_frame()
    pred = pd.Series(["High"] * 4 + ["Low"] * 4)
    audit = run_fairness_audit(df, pred)
    assert set(audit) == {"department", "job_level", "gender"}
    stacked = audit_report_frame(audit)
    assert "grouping" in stacked.columns
    assert len(stacked) > 3


def test_fairness_summary_mentions_limits():
    df = _toy_frame()
    pred = pd.Series(["High"] * 4 + ["Low"] * 4)
    audit = run_fairness_audit(df, pred)
    text = fairness_summary_text(audit)
    assert "does NOT prove the model is unbiased" in text
    assert config.FOOTER_CREDIT in text


def test_audit_report_frame_empty():
    assert audit_report_frame({}).empty
