"""
Fairness and bias auditing.

WHAT THIS DOES
--------------
For every audited group (department, job level, and — audit-only — gender)
this module computes: support, selection rate for the "High" band, accuracy
and macro-F1 within the group.  Charts + CSV report are produced.

WHAT THIS DOES *NOT* DO
-----------------------
Passing a statistical check does NOT prove a model is unbiased.  Group
differences can hide inside groups, and the labels themselves may reflect
historical inequity.  Sensitive characteristics (gender) are excluded from
model inputs; they are used here ONLY for audit purposes and must never drive
individual employment decisions.

Developed by Mohammad Tashfeen
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src import config

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

AUDIT_GROUPS = ["department", "job_level", "gender"]


def group_metrics(y_true: pd.Series, y_pred: pd.Series,
                  groups: pd.Series, positive_class: str = "High") -> pd.DataFrame:
    """Per-group fairness table."""
    rows = []
    y_true = pd.Series(y_true).reset_index(drop=True)
    y_pred = pd.Series(y_pred).reset_index(drop=True)
    groups = pd.Series(groups).reset_index(drop=True)
    for g in sorted(groups.dropna().unique()):
        mask = groups == g
        if mask.sum() == 0:
            continue
        yt, yp = y_true[mask], y_pred[mask]
        rows.append({
            "group": g,
            "support": int(mask.sum()),
            "selection_rate_high": round(float((yp == positive_class).mean()), 4),
            "true_high_rate": round(float((yt == positive_class).mean()), 4),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["selection_rate_gap"] = (
            df["selection_rate_high"] - df["selection_rate_high"].mean()).round(4)
    return df


def run_fairness_audit(test_df: pd.DataFrame, y_pred: pd.Series,
                       group_cols: List[str] = None) -> Dict[str, pd.DataFrame]:
    """Run the audit across all requested group columns present in the frame."""
    group_cols = group_cols or [c for c in AUDIT_GROUPS if c in test_df.columns]
    out = {}
    for col in group_cols:
        out[col] = group_metrics(test_df[config.TARGET], y_pred, test_df[col])
    return out


def audit_report_frame(audit: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack all group tables into one exportable frame."""
    frames = []
    for col, df in audit.items():
        d = df.copy()
        d.insert(0, "grouping", col)
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def plot_selection_rates(audit: Dict[str, pd.DataFrame], out_path) -> str:
    """Grouped bar chart of 'High' selection rates per grouping."""
    frames = []
    for col, df in audit.items():
        d = df[["group", "selection_rate_high"]].copy()
        d.columns = ["group", "selection_rate"]
        d["grouping"] = col
        frames.append(d)
    plot_df = pd.concat(frames, ignore_index=True)
    n = len(audit)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.4), squeeze=False)
    for ax, (col, df) in zip(axes[0], audit.items()):
        sns.barplot(data=df, x="group", y="selection_rate_high", ax=ax,
                    color="#2c6e9e")
        ax.axhline(df["selection_rate_high"].mean(), color="#e74c3c",
                   linestyle="--", label="overall mean")
        ax.set_title(f"'High' selection rate by {col}")
        ax.set_ylabel("Predicted-High share")
        ax.set_xlabel("")
        ax.set_ylim(0, max(0.6, df["selection_rate_high"].max() * 1.35))
        ax.tick_params(axis="x", rotation=25)
        ax.legend(fontsize=8)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return str(out_path)


def fairness_summary_text(audit: Dict[str, pd.DataFrame]) -> str:
    """Plain-language summary of the largest observed gaps."""
    lines = ["# Fairness Audit — Summary", "",
             "Model: production classifier | Positive class = 'High' band", ""]
    for col, df in audit.items():
        if df.empty:
            continue
        widest = df.loc[df["selection_rate_high"].idxmax()]
        narrow = df.loc[df["selection_rate_high"].idxmin()]
        gap = float(widest["selection_rate_high"] - narrow["selection_rate_high"])
        lines += [
            f"## By {col}",
            f"- Highest 'High' selection rate: **{widest['group']}** "
            f"({widest['selection_rate_high']:.1%})",
            f"- Lowest : **{narrow['group']}** ({narrow['selection_rate_high']:.1%})",
            f"- Absolute gap: **{gap:.1%}**",
            ""]
    lines += [
        "## Important limitations",
        "- A small statistical gap does NOT prove the model is unbiased; a large "
        "gap is evidence of a problem, not of its cause.",
        "- Labels come from a synthetic process that itself contains a simulated "
        "historical inequity (see dataset provenance) — in production, biased "
        "labels produce biased models.",
        "- Gender is used ONLY for this audit and is excluded from model inputs.",
        "- Every model output must be reviewed by a human before any decision.",
        "",
        "---",
        config.FOOTER_CREDIT,
    ]
    return "\n".join(lines)
