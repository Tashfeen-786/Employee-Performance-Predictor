"""
Synthetic HR dataset generator — virtual simulation of a mid-size company.

WHY SYNTHETIC?
Real HR data is confidential, so this module simulates a realistic workforce of
~800 employees observed over 2 performance-review cycles (1600 rows).

LABEL GENERATION (documented, reproducible, non-trivial)
-------------------------------------------------------
1. Each employee gets persistent personal tendencies (ability, engagement,
   reliability, teamwork, manager affinity) drawn from Normal(0, 1).
2. Per-cycle work signals (delivery, quality, productivity, engagement,
   attendance, feedback) are sampled from realistic distributions that depend
   on those tendencies plus role context (department, job level) and noise.
3. A latent performance score is computed from the signals with the published
   weighting in `LATENT_SCORE_FORMULA` (kept in this file AND in the
   provenance document).
4. `perf_band_next` = "Low" if latent < 20th percentile, "High" if latent >
   80th percentile (see LOW_SHARE / HIGH_SHARE), else "Medium".

Because every driver contributes a small share AND independent per-row noise is
added, NO single feature can trivially reveal the target (verified in tests).

REALISM FEATURES
----------------
* Realistic missing values, a few exact duplicate rows and a handful of
  out-of-range values are injected so the data-quality / preprocessing stages
  have something genuine to clean.
* A small "legacy" gender pay-position shift is simulated in
  `salary_percentile_band` ONLY to make the fairness audit demonstrate a
  detectable disparity.  Gender itself never enters the label formula and is
  excluded from model inputs.

Developed by Mohammad Tashfeen
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.utils import save_text, Timer

# The published formula (also written to data/dataset_provenance.md).
LATENT_SCORE_FORMULA = (
    "latent = 0.22*z_delivery + 0.16*z_quality + 0.14*z_productivity "
    "+ 0.12*z_engagement + 0.18*z_feedback + 0.10*z_reliability "
    "+ 0.05*z_growth + 0.03*salary_percentile_band "
    "+ 0.08*employee_persistent_effect + 0.09*row_noise\n"
    "band = Low  if latent < q20 | Medium if q20 <= latent <= q80 | High if > q80"
)


def _clip(series: pd.Series, lo: float, hi: float) -> pd.Series:
    return series.clip(lo, hi)


def generate_clean_dataset(n_employees: int = config.N_EMPLOYEES,
                           n_cycles: int = config.N_CYCLES,
                           seed: int = config.SEED) -> pd.DataFrame:
    """Generate the fully-consistent synthetic dataset (before issue injection)."""
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # 1. Employee-level (time-invariant) attributes
    # ------------------------------------------------------------------
    emp = pd.DataFrame({"employee_id": [f"E{i:04d}" for i in range(1, n_employees + 1)]})
    emp["age"] = np.clip(rng.normal(34, 8, n_employees), 21, 60).round(0)
    emp["gender"] = rng.choice(
        ["Female", "Male", "Non-binary"], n_employees, p=[0.42, 0.55, 0.03])
    emp["education"] = rng.choice(
        ["Bachelors", "Masters", "PhD"], n_employees, p=[0.55, 0.37, 0.08])
    emp["department"] = rng.choice(
        ["Engineering", "Sales", "Marketing", "Human Resources", "Finance",
         "Operations", "Customer Support"],
        n_employees, p=[0.30, 0.15, 0.10, 0.08, 0.11, 0.14, 0.12])
    level_probs = [0.28, 0.27, 0.22, 0.15, 0.08]
    emp["job_level"] = rng.choice(["L1", "L2", "L3", "L4", "L5"],
                                  n_employees, p=level_probs)
    level_num = emp["job_level"].str[1].astype(int)

    # Experience broadly tracks age and level, with noise
    emp["experience_years"] = _clip(
        (emp["age"] - 22) * 0.55 + level_num * 1.4 + rng.normal(0, 2.2, n_employees),
        0, 45).round(1)
    emp["manager_tenure_years"] = _clip(
        rng.normal(3.2, 1.6, n_employees), 0.2, 12).round(1)

    # Persistent personal tendencies (the hidden 'random effects')
    ability = rng.normal(0, 1, n_employees)
    engagement_t = rng.normal(0, 1, n_employees)
    reliability_t = rng.normal(0, 1, n_employees)
    teamwork_t = rng.normal(0, 1, n_employees)
    manager_affinity = rng.normal(0, 1, n_employees)
    health_t = rng.normal(0, 1, n_employees)

    # Simulated LEGACY pay-position shift (for the fairness audit only):
    # women in this simulated company historically sit slightly lower in the
    # salary band; this is a *simulated historical artifact*, not a rule.
    legacy_shift = emp["gender"].map(
        {"Female": -0.045, "Male": 0.020, "Non-binary": -0.010}).fillna(0.0)

    rows = []
    for c in range(n_cycles):
        d = emp.copy()
        d["cycle_id"] = c
        n = n_employees
        lvl = level_num.to_numpy(float)
        ab = ability + rng.normal(0, 0.18, n)          # ability drifts a little
        eng = engagement_t + rng.normal(0, 0.18, n)
        rel = reliability_t + rng.normal(0, 0.18, n)
        team = teamwork_t + rng.normal(0, 0.18, n)

        # ------------------------------------------------------------------
        # 2. Work signals
        # ------------------------------------------------------------------
        d["projects_count"] = np.clip(
            rng.poisson(np.maximum(0.1, 1.6 + 0.9 * lvl + 0.35 * ab)), 0, 40)
        d["avg_task_delay_days"] = _clip(
            pd.Series(rng.gamma(2.0, 2.0, n) - 1.1 * ab + 0.55 * (d["projects_count"] - 3)),
            -8, 55).round(1)
        d["on_time_delivery_rate"] = _clip(
            pd.Series(0.80 + 0.085 * ab - 0.012 * d["avg_task_delay_days"]
                      + rng.normal(0, 0.055, n)),
            0.30, 1.0).round(3)
        d["bug_count"] = np.clip(rng.poisson(
            np.exp(1.45 - 0.36 * ab + 0.18 * (d["department"] == "Engineering"))),
            0, 60)
        d["code_review_score"] = _clip(
            pd.Series(3.35 + 0.55 * ab + 0.22 * team + rng.normal(0, 0.45, n)),
            0.5, 5.0).round(2)
        d["qa_defect_density"] = _clip(
            pd.Series(0.115 - 0.032 * ab + rng.gamma(1.6, 0.028, n)), 0.0, 0.6).round(3)
        d["story_points_completed"] = np.clip(rng.poisson(np.maximum(
            0.5, 17 + 5.5 * lvl + 3.2 * ab + 2.0 * eng)), 0, 220)
        d["billable_hours_ratio"] = _clip(
            pd.Series(0.74 + 0.05 * ab + 0.02 * rel + rng.normal(0, 0.075, n)),
            0.25, 1.0).round(3)

        # ------------------------------------------------------------------
        # 3. Engagement / development signals
        # ------------------------------------------------------------------
        d["training_hours"] = _clip(
            pd.Series(np.exp(2.55 + 0.30 * eng + 0.10 * ab + rng.normal(0, 0.42, n))),
            0, 170).round(1)
        d["certifications_count"] = np.clip(rng.poisson(np.maximum(
            0.05, 1.05 + 0.65 * eng + 0.12 * lvl)), 0, 15)
        d["internal_hackathons_participated"] = np.clip(rng.poisson(np.maximum(
            0.05, 0.55 + 0.42 * eng + 0.22 * ab)), 0, 12)

        # ------------------------------------------------------------------
        # 4. Attendance / reliability signals
        # ------------------------------------------------------------------
        d["sick_days"] = np.clip(rng.poisson(np.maximum(0.8, 3.4 - 0.55 * health_t + 0.02 * d["age"])), 0, 45)
        d["unplanned_absences"] = np.clip(rng.poisson(
            np.maximum(0.5, 2.3 - 0.62 * rel + 0.10 * (d["department"] == "Sales"))), 0, 30)
        d["avg_login_hours"] = _clip(
            pd.Series(8.1 + 0.52 * ab - 0.35 * (d["unplanned_absences"] - 2)
                      + rng.normal(0, 0.75, n)),
            4.0, 13.5).round(2)

        # ------------------------------------------------------------------
        # 5. Feedback / HR signals
        # ------------------------------------------------------------------
        d["peer_feedback_score"] = _clip(
            pd.Series(3.15 + 0.52 * team + 0.28 * ab + rng.normal(0, 0.5, n)),
            1.0, 5.0).round(2)
        d["manager_score_prev"] = _clip(
            pd.Series(2.95 + 0.62 * ab + 0.30 * manager_affinity + 0.18 * rel
                      + rng.normal(0, 0.55, n)),
            1.0, 5.0).round(2)
        d["kudos_count"] = np.clip(rng.poisson(
            np.maximum(0.3, 1.4 + 1.15 * team + 0.55 * ab)), 0, 40)
        d["promotions_in_2y"] = (rng.random(n) <
                                 1 / (1 + np.exp(-(-2.25 + 0.48 * ab + 0.22 * lvl)))).astype(int)
        d["salary_percentile_band"] = _clip(
            pd.Series(0.46 + 0.062 * lvl + 0.038 * ab
                      + 0.030 * (d["education"] == "Masters").astype(float)
                      + 0.055 * (d["education"] == "PhD").astype(float)
                      + legacy_shift.to_numpy() + rng.normal(0, 0.085, n)),
            0.02, 0.99).round(3)

        # ------------------------------------------------------------------
        # 6. Latent performance score -> target band (next-cycle performance)
        # ------------------------------------------------------------------
        z_delivery = d["on_time_delivery_rate"].to_numpy()
        z_quality = (0.45 * d["code_review_score"].to_numpy() / 5.0
                     + 0.30 * (1 - np.minimum(d["bug_count"].to_numpy() / 8.0, 1))
                     + 0.25 * (1 - np.minimum(d["qa_defect_density"].to_numpy() / 0.40, 1)))
        z_productivity = (0.5 * np.minimum(d["story_points_completed"].to_numpy()
                                           / (18 + 6 * lvl), 1.5) / 1.5
                          + 0.5 * d["billable_hours_ratio"].to_numpy())
        z_engagement = (0.5 * np.minimum(d["training_hours"].to_numpy() / 85.0, 1)
                        + 0.3 * np.minimum(d["certifications_count"].to_numpy() / 4.0, 1)
                        + 0.2 * np.minimum(d["internal_hackathons_participated"].to_numpy() / 3.0, 1))
        z_feedback = (0.5 * d["manager_score_prev"].to_numpy() / 5.0
                      + 0.35 * d["peer_feedback_score"].to_numpy() / 5.0
                      + 0.15 * np.minimum(d["kudos_count"].to_numpy() / 8.0, 1))
        z_reliability = (0.6 * (1 - np.minimum(d["unplanned_absences"].to_numpy() / 8.0, 1))
                         + 0.4 * (1 - np.minimum(d["sick_days"].to_numpy() / 14.0, 1)))
        z_growth = (0.5 * d["promotions_in_2y"].to_numpy()
                    + 0.5 * np.minimum(d["experience_years"].to_numpy() / 12.0, 1))

        latent = (0.22 * z_delivery + 0.16 * z_quality + 0.14 * z_productivity
                  + 0.12 * z_engagement + 0.18 * z_feedback + 0.10 * z_reliability
                  + 0.05 * z_growth + 0.03 * d["salary_percentile_band"].to_numpy()
                  + 0.08 * ab + rng.normal(0, 0.09, n))

        d["label_latent_score"] = latent.round(4)
        rows.append(d)

    df = pd.concat(rows, ignore_index=True)

    # Thresholds computed once on the pooled latent distribution
    q_low = df["label_latent_score"].quantile(config.LOW_SHARE)
    q_high = df["label_latent_score"].quantile(1 - config.HIGH_SHARE)
    df[TARGET_COL] = np.where(df["label_latent_score"] < q_low, "Low",
                              np.where(df["label_latent_score"] > q_high, "High", "Medium"))

    # Column order for readability
    ordered = (config.IDENTITY_COLS + ["age", "gender", "education", "department",
                                       "job_level", "experience_years", "manager_tenure_years"]
               + [c for c in config.NUMERIC_COLS
                  if c not in ("age", "experience_years", "manager_tenure_years")]
               + ["label_latent_score", config.TARGET])
    df = df[ordered]
    return df


TARGET_COL = config.TARGET


def inject_data_issues(df: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """Inject realistic imperfections: missing values, duplicates, invalid values."""
    rng = np.random.default_rng(seed + 7)
    df = df.copy()
    n = len(df)

    # Missing values at realistic rates
    missing_rates = {
        "training_hours": 0.050, "peer_feedback_score": 0.050,
        "manager_score_prev": 0.035, "bug_count": 0.030,
        "avg_task_delay_days": 0.025, "certifications_count": 0.020,
        "gender": 0.020, "avg_login_hours": 0.015,
    }
    for col, rate in missing_rates.items():
        idx = rng.choice(n, size=int(n * rate), replace=False)
        df.loc[df.index[idx], col] = np.nan

    # Out-of-range / invalid values (flagged later by validation)
    def set_invalid(col: str, value, count: int):
        idx = rng.choice(n, size=count, replace=False)
        df.loc[df.index[idx], col] = value

    set_invalid("on_time_delivery_rate", 1.18, 4)      # rate must be <= 1
    set_invalid("training_hours", -10.0, 3)            # negative hours
    set_invalid("avg_task_delay_days", -22.0, 2)       # below allowed floor
    set_invalid("manager_score_prev", 6.2, 2)          # above 5-point scale
    set_invalid("story_points_completed", -4, 2)       # negative output

    # Exact duplicate rows (double-entry errors)
    dup_idx = rng.choice(n, size=8, replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)
    return df


def build_provenance(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> str:
    """Human-readable dataset provenance + label-generation documentation."""
    dist = (df_raw[config.TARGET].value_counts(normalize=True)
            .reindex(config.CLASS_ORDER).round(4))
    lines = [
        "# Dataset Provenance — Employee Performance Predictor",
        "",
        "**This is a SYNTHETIC dataset. It does NOT describe real employees or a real company.**",
        "",
        f"* Generated by `src/data_generation.py` with random seed **{config.SEED}**.",
        f"* Structure: {config.N_EMPLOYEES} simulated employees x {config.N_CYCLES} review cycles "
        f"= {config.N_ROWS} rows (+ injected duplicate rows in the raw file).",
        f"* Raw rows (with injected issues): **{len(df_raw)}**  |  Clean rows after validation: **{len(df_clean)}**",
        "",
        "## Why synthetic data?",
        "Real HR records are confidential and legally protected. A virtual simulation lets us",
        "demonstrate the complete analytics workflow reproducibly while making clear that the",
        "records are fictional. The same pipeline accepts any lawful CSV with the documented schema.",
        "",
        "## Schema (feature groups)",
        "| Group | Columns |",
        "|---|---|",
        "| Identity | employee_id, cycle_id |",
        "| Demographics | age, gender (audit only), education |",
        "| Role context | department, job_level, experience_years, manager_tenure_years |",
        "| Work signals | projects_count, avg_task_delay_days, on_time_delivery_rate |",
        "| Quality | bug_count, code_review_score, qa_defect_density |",
        "| Productivity | story_points_completed, billable_hours_ratio |",
        "| Engagement | training_hours, certifications_count, internal_hackathons_participated |",
        "| Attendance | sick_days, unplanned_absences, avg_login_hours |",
        "| Feedback | peer_feedback_score, manager_score_prev, kudos_count |",
        "| HR signals | promotions_in_2y, salary_percentile_band |",
        f"| Target | {config.TARGET} (Low / Medium / High) |",
        "",
        "## How the label is generated (exact formula)",
        "Each employee has persistent tendencies (ability, engagement, reliability, teamwork,",
        "manager affinity). Per-cycle signals are sampled from realistic distributions built on",
        "those tendencies. The next-cycle performance band is derived from a latent score:",
        "",
        "```",
        LATENT_SCORE_FORMULA,
        "```",
        "",
        f"* Band cut-points: Low < 20th percentile, High > {int((1-config.HIGH_SHARE)*100)}th percentile, "
        "the rest Medium (computed on the pooled latent distribution).",
        "* No single feature can trivially predict the band: weights are spread across seven "
        "driver groups and independent per-row noise (sigma = 0.09) is added.",
        "",
        "## Target distribution (raw file)",
        "| Band | Share |",
        "|---|---|",
    ]
    for band in config.CLASS_ORDER:
        lines.append(f"| {band} | {dist.get(band, float('nan')):.2%} |")

    lines += [
        "",
        "## Deliberately injected data-quality issues (raw file only)",
        "| Issue | Count |",
        "|---|---|",
        "| Missing values (training_hours, feedback, bug_count, ...) | ~5% per column |",
        "| Exact duplicate rows | 8 |",
        "| Out-of-range values (rates > 1, negative hours/scores) | 13 |",
        "",
        "These exist so the data-quality report and preprocessing pipeline have genuine",
        "cleaning work to demonstrate. The validation stage detects them; the cleaning",
        "stage removes duplicates and converts out-of-range values to NaN for imputation.",
        "",
        "## Fairness note",
        "A small legacy gender shift is simulated inside `salary_percentile_band` **only** so the",
        "fairness audit has a realistic disparity to detect and discuss. Gender is excluded from",
        "model inputs; it is retained solely for the audit. This mirrors responsible practice:",
        "sensitive attributes are not used to make individual employment decisions.",
        "",
        "## Reproducibility",
        "```python",
        "from src.data_generation import generate_clean_dataset, inject_data_issues",
        "df = inject_data_issues(generate_clean_dataset(seed=13), seed=13)",
        "```",
        "",
        "---",
        config.FOOTER_CREDIT,
    ]
    return "\n".join(lines)


def generate_dataset_files() -> None:
    """Generate raw + processed datasets and the provenance document."""
    config.ensure_directories()
    with Timer("Generating synthetic dataset"):
        df_clean = generate_clean_dataset()
        df_raw = inject_data_issues(df_clean)
        df_raw.to_csv(config.RAW_DATA_PATH, index=False)

    with Timer("Writing provenance document"):
        prov = build_provenance(df_raw, df_clean)
        save_text(prov, config.PROVENANCE_PATH)

    print(f"Raw dataset       : {config.RAW_DATA_PATH}  ({len(df_raw)} rows, "
          f"{df_raw.shape[1]} cols)")
    print(f"Label distribution: {dict(df_raw[config.TARGET].value_counts())}")
    print(f"Provenance        : {config.PROVENANCE_PATH}")


if __name__ == "__main__":
    generate_dataset_files()
