# Virtual Simulation Explanation

**Employee Performance Predictor using Data Analytics**
Developed by Mohammad Tashfeen

Because genuine HR records are confidential and legally protected, this project
simulates a **fictional mid-size company** — a "virtual simulation" — with the
same data shapes and dynamics a real people-analytics team would see.

---

## 1. The simulated company

* **800 employees**, each with an ID (`E0001`…), observed over **2 performance
  review cycles** → 1600 rows (one row per employee per cycle).
* Departments: Engineering, Sales, Marketing, Human Resources, Finance,
  Operations, Customer Support — with realistic staffing shares (Engineering
  largest).
* Job levels L1–L5, skewed toward junior levels, like real org charts.
* Demographics (age, education) and role context (experience, manager tenure).

## 2. How employee behaviour is simulated

Each employee gets hidden, persistent **personal tendencies** (ability,
engagement, reliability, teamwork, manager affinity, health) drawn from normal
distributions. Every work signal is then sampled from realistic distributions
built on those tendencies:

| Signal group | Examples | Realism detail |
|---|---|---|
| Work | projects, task delay, on-time delivery | delays rise with workload; delivery falls with delays |
| Quality | bugs, code-review score, defect density | higher ability → fewer defects; engineering sees more raw bugs |
| Productivity | story points, billable ratio | grows with level and engagement |
| Engagement | training hours, certifications, hackathons | lognormal training hours; engagement tendency persists |
| Attendance | sick days, unplanned absences, login hours | absences rise when reliability is low |
| Feedback | manager score, peer score, kudos | manager score reflects ability + manager affinity |
| HR signals | promotions, salary percentile | promotions follow a logistic function of ability & level |

## 3. How the performance label is produced

A **latent performance score** is computed from the signals with published
weights (delivery 0.22, quality 0.16, productivity 0.14, engagement 0.12,
feedback 0.18, reliability 0.10, growth 0.05, salary band 0.03, plus a
persistent employee effect 0.08 and per-row noise σ = 0.09). The
`perf_band_next` label is the score's 20th/80th percentile cut:

* below q20 → **Low** (~20%) · above q80 → **High** (~22%) · otherwise
  **Medium** (~58%)

Two design rules matter:
1. **No trivial prediction** — the weights are spread across seven groups and
   noise is added, so no single column reveals the label (a test enforces
   best-single-feature accuracy < 0.75).
2. **No leakage** — the latent score itself (`label_latent_score`) is stored
   for transparency but explicitly excluded from model features.

## 4. Deliberate imperfections (for the cleaning demo)

The raw file contains realistic messiness: ~5% missing values in selected
columns, 8 exact duplicate rows, 13 out-of-range values (delivery rate 1.18,
negative training hours, scores above 5 …). The validation step detects each
class of issue; the cleaning step resolves them.

## 5. A simulated historical inequity (for the fairness audit)

A small legacy shift is embedded in `salary_percentile_band` (women sit
slightly lower in the band in this fictional company's "history"). This makes
the fairness audit detect a realistic small disparity to discuss — while
gender itself never enters the label formula or the model inputs.

## 6. How "AI predicts performance" in the simulation

Identical to a real deployment: the cleaned rows go through the sklearn
pipeline (imputation → scaling → one-hot encoding → classifier) and produce
band probabilities. The dashboard's Prediction Simulator lets you play an HR
analyst: change any indicator and watch the estimated band, probabilities,
local drivers and development suggestions update.

## 7. How HR would use this system (simulation script)

1. Open the **Overview Dashboard** at the start of the cycle.
2. Review **Data Quality** before trusting anything.
3. Explore **Performance Distribution** to spot department patterns.
4. Score employees (batch CSV or **Prediction Simulator**).
5. Read **Explainability** drivers per employee — bring them to the manager
   conversation as questions, not verdicts.
6. Run the **Fairness Analysis** and share it with HR governance.
7. Export **Development Recommendations** as one-pagers for coaching — every
   suggestion reviewed and adapted by a human.

## 8. Proof artefacts to save

* `data/dataset_provenance.md` — methodology transparency.
* `images/graphs/` — 21 analytical charts.
* `images/screenshots/` — 18 genuine app captures (Playwright).
* `reports/evaluation_report.md`, `reports/fairness_report.md`.
* `outputs/metrics.json`, `outputs/test_predictions.csv`,
  `outputs/recommendations_batch.csv`.

---
Developed by Mohammad Tashfeen
