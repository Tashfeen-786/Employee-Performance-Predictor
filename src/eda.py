"""
Exploratory Data Analysis — professional charts saved to images/graphs/.

Every chart is generated from the real dataset produced by the pipeline and
saved at 150 dpi with readable labels and captions.  Charts describe
*patterns and associations only* — correlation is never presented as causation.

Developed by Mohammad Tashfeen
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # headless-safe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config

BAND_COLORS = {"Low": "#e74c3c", "Medium": "#f39c12", "High": "#27ae60"}
BAND_ORDER = config.CLASS_ORDER

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 150, "figure.autolayout": True,
    "axes.titleweight": "bold", "axes.titlesize": 13, "axes.labelsize": 11,
    "font.size": 10,
})


def _save(fig, name: str, out_dir: Path) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _target_bar(df: pd.DataFrame, ax, title: str):
    counts = df[config.TARGET].value_counts().reindex(BAND_ORDER).fillna(0)
    bars = ax.bar(counts.index, counts.values,
                  color=[BAND_COLORS[b] for b in counts.index])
    ax.bar_label(bars, fmt="%.0f")
    ax.set_title(title)
    ax.set_xlabel("Performance band")
    ax.set_ylabel("Employees / rows")


# ---------------------------------------------------------------------------
# Individual chart builders
# ---------------------------------------------------------------------------
def chart_target_distribution(df: pd.DataFrame, out_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    _target_bar(df, ax, "Performance band distribution (next cycle)")
    return _save(fig, "01_target_distribution.png", out_dir)


def chart_department_performance(df: pd.DataFrame, out_dir: Path) -> str:
    ct = (pd.crosstab(df["department"], df[config.TARGET], normalize="index")
          .reindex(columns=BAND_ORDER, fill_value=0) * 100)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bottom = np.zeros(len(ct))
    for band in BAND_ORDER:
        ax.bar(ct.index, ct[band], bottom=bottom, label=band,
               color=BAND_COLORS[band])
        for i, val in enumerate(ct[band]):
            if val > 5:
                ax.text(i, bottom[i] + val / 2, f"{val:.0f}%",
                        ha="center", va="center", fontsize=9, color="white")
        bottom += ct[band].to_numpy()
    ax.set_title("Performance band mix by department (% of department)")
    ax.set_ylabel("% of department")
    ax.set_xlabel("")
    ax.legend(title="Band", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=20, ha="right")
    return _save(fig, "02_department_performance.png", out_dir)


def chart_joblevel_performance(df: pd.DataFrame, out_dir: Path) -> str:
    ct = (pd.crosstab(df["job_level"], df[config.TARGET], normalize="index")
          .reindex(columns=BAND_ORDER, fill_value=0) * 100)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ct.plot(kind="bar", stacked=True, color=[BAND_COLORS[b] for b in BAND_ORDER],
            ax=ax, width=0.7)
    ax.set_title("Performance band mix by job level")
    ax.set_ylabel("% of job level")
    ax.set_xlabel("Job level")
    ax.legend(title="Band", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=0)
    return _save(fig, "03_joblevel_performance.png", out_dir)


def chart_experience_distribution(df: pd.DataFrame, out_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for band in BAND_ORDER:
        subset = df.loc[df[config.TARGET] == band, "experience_years"].dropna()
        sns.kdeplot(subset, ax=ax, label=band, color=BAND_COLORS[band], fill=True,
                    alpha=0.25, linewidth=2)
    ax.set_title("Experience distribution by predicted performance band")
    ax.set_xlabel("Experience (years)")
    ax.set_ylabel("Density")
    ax.legend(title="Band")
    return _save(fig, "04_experience_distribution.png", out_dir)


def chart_training_hours(df: pd.DataFrame, out_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.boxplot(data=df, x=config.TARGET, y="training_hours",
                order=BAND_ORDER, palette=BAND_COLORS, ax=ax, fliersize=2)
    ax.set_title("Training hours by performance band")
    ax.set_xlabel("Performance band")
    ax.set_ylabel("Training hours (last 12 months)")
    return _save(fig, "05_training_hours_by_band.png", out_dir)


def chart_project_completion(df: pd.DataFrame, out_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.violinplot(data=df, x=config.TARGET, y="story_points_completed",
                   order=BAND_ORDER, palette=BAND_COLORS, ax=ax, inner="quartile")
    ax.set_title("Project output (story points completed) by band")
    ax.set_xlabel("Performance band")
    ax.set_ylabel("Story points completed")
    return _save(fig, "06_project_completion_by_band.png", out_dir)


def chart_delivery_rate(df: pd.DataFrame, out_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for band in BAND_ORDER:
        subset = df.loc[df[config.TARGET] == band, "on_time_delivery_rate"].dropna()
        sns.kdeplot(subset, ax=ax, label=band, color=BAND_COLORS[band], fill=True,
                    alpha=0.22, linewidth=2)
    ax.set_title("On-time delivery rate by performance band")
    ax.set_xlabel("On-time delivery rate (0-1)")
    ax.set_ylabel("Density")
    ax.legend(title="Band")
    return _save(fig, "07_delivery_rate_by_band.png", out_dir)


def chart_task_delays(df: pd.DataFrame, out_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.boxplot(data=df, x=config.TARGET, y="avg_task_delay_days",
                order=BAND_ORDER, palette=BAND_COLORS, ax=ax, fliersize=2)
    ax.set_title("Average task delay (days) by performance band")
    ax.set_xlabel("Performance band")
    ax.set_ylabel("Average task delay (days)")
    return _save(fig, "08_task_delay_by_band.png", out_dir)


def chart_attendance(df: pd.DataFrame, out_dir: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    sns.boxplot(data=df, x=config.TARGET, y="unplanned_absences", order=BAND_ORDER,
                palette=BAND_COLORS, ax=axes[0], fliersize=2)
    axes[0].set_title("Unplanned absences by band")
    axes[0].set_xlabel("Performance band")
    axes[0].set_ylabel("Unplanned absences")
    sns.boxplot(data=df, x=config.TARGET, y="avg_login_hours", order=BAND_ORDER,
                palette=BAND_COLORS, ax=axes[1], fliersize=2)
    axes[1].set_title("Avg login hours by band")
    axes[1].set_xlabel("Performance band")
    axes[1].set_ylabel("Avg login hours / day")
    return _save(fig, "09_attendance_by_band.png", out_dir)


def chart_feedback_indicators(df: pd.DataFrame, out_dir: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    sns.boxplot(data=df, x=config.TARGET, y="manager_score_prev", order=BAND_ORDER,
                palette=BAND_COLORS, ax=axes[0], fliersize=2)
    axes[0].set_title("Previous manager score by band")
    axes[0].set_xlabel("Performance band")
    sns.boxplot(data=df, x=config.TARGET, y="peer_feedback_score", order=BAND_ORDER,
                palette=BAND_COLORS, ax=axes[1], fliersize=2)
    axes[1].set_title("Peer feedback score by band")
    axes[1].set_xlabel("Performance band")
    return _save(fig, "10_feedback_by_band.png", out_dir)


def chart_workload_scatter(df: pd.DataFrame, out_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(8, 5))
    sample = df.sample(min(700, len(df)), random_state=config.SEED)
    for band in BAND_ORDER:
        sub = sample[sample[config.TARGET] == band]
        ax.scatter(sub["workload_index"] if "workload_index" in sub else sub["projects_count"],
                   sub["on_time_delivery_rate"], s=18, alpha=0.55,
                   label=band, color=BAND_COLORS[band])
    ax.set_title("Workload vs on-time delivery (association, not causation)")
    ax.set_xlabel("Workload index (projects x delay pressure)"
                  if "workload_index" in sample else "Projects count")
    ax.set_ylabel("On-time delivery rate")
    ax.legend(title="Band")
    return _save(fig, "11_workload_vs_delivery.png", out_dir)


def chart_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> str:
    num_cols = [c for c in config.NUMERIC_COLS if c in df.columns]
    corr = df[num_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, ax=ax, cbar_kws={"shrink": 0.7})
    ax.set_title("Numerical feature correlation (Pearson) — association only")
    return _save(fig, "12_correlation_heatmap.png", out_dir)


def chart_mutual_information(df: pd.DataFrame, out_dir: Path) -> str:
    from sklearn.feature_selection import mutual_info_classif
    num_cols = [c for c in config.NUMERIC_COLS if c in df.columns]
    X = df[num_cols].fillna(df[num_cols].median(numeric_only=True))
    y = df[config.TARGET]
    mi = mutual_info_classif(X, y, random_state=config.SEED)
    mi_series = pd.Series(mi, index=num_cols).sort_values(ascending=True).tail(10)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    mi_series.plot(kind="barh", ax=ax, color="#2c6e9e")
    ax.set_title("Top 10 numeric features by mutual information with the band")
    ax.set_xlabel("Mutual information (nats)")
    return _save(fig, "13_mutual_information.png", out_dir)


def chart_missingness(report: dict, out_dir: Path) -> str:
    miss = report.get("missing_pct", {})
    if not miss:
        return ""
    s = pd.Series(miss).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    s.plot(kind="barh", ax=ax, color="#8e44ad")
    ax.set_title("Missing values per column (raw dataset, %)")
    ax.set_xlabel("% missing")
    return _save(fig, "14_missing_values.png", out_dir)


def chart_class_balance_check(df: pd.DataFrame, out_dir: Path) -> str:
    """Departments x band counts (absolute) — companion to chart 02."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ct = pd.crosstab(df["department"], df[config.TARGET]).reindex(
        columns=BAND_ORDER, fill_value=0)
    ct.plot(kind="bar", ax=ax, color=[BAND_COLORS[b] for b in BAND_ORDER])
    ax.set_title("Employee counts by department and band")
    ax.set_xlabel("")
    ax.set_ylabel("Rows")
    ax.legend(title="Band")
    plt.xticks(rotation=20, ha="right")
    return _save(fig, "15_department_counts.png", out_dir)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def generate_all_charts(df: pd.DataFrame, report: dict,
                        out_dir: Path = None) -> list[str]:
    out_dir = out_dir or config.GRAPHS_DIR
    df = df.copy()
    if "workload_index" not in df.columns:
        from src.preprocessing import add_engineered_features
        df = add_engineered_features(df)

    paths = []
    builders = [
        lambda: chart_target_distribution(df, out_dir),
        lambda: chart_department_performance(df, out_dir),
        lambda: chart_joblevel_performance(df, out_dir),
        lambda: chart_experience_distribution(df, out_dir),
        lambda: chart_training_hours(df, out_dir),
        lambda: chart_project_completion(df, out_dir),
        lambda: chart_delivery_rate(df, out_dir),
        lambda: chart_task_delays(df, out_dir),
        lambda: chart_attendance(df, out_dir),
        lambda: chart_feedback_indicators(df, out_dir),
        lambda: chart_workload_scatter(df, out_dir),
        lambda: chart_correlation_heatmap(df, out_dir),
        lambda: chart_mutual_information(df, out_dir),
        lambda: chart_missingness(report, out_dir),
        lambda: chart_class_balance_check(df, out_dir),
    ]
    for fn in builders:
        try:
            p = fn()
            if p:
                paths.append(p)
        except Exception as exc:                      # keep the run alive
            print(f"  [chart warning] {fn.__name__ if hasattr(fn,'__name__') else fn}: {exc}")
    return paths


if __name__ == "__main__":
    from src.data_validation import run_validation_pipeline
    _, df_clean, report = run_validation_pipeline(save=False)
    paths = generate_all_charts(df_clean, report)
    print(f"Generated {len(paths)} charts in {config.GRAPHS_DIR}")
