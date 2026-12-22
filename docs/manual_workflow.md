# Manual Workflow Explanation

**Employee Performance Predictor using Data Analytics**
Developed by Mohammad Tashfeen

This guide walks through the *exact* steps the pipeline performs, what each
step produces, and why it exists — so you can explain or re-run any part by
hand.

---

## Phase 1 — Environment setup
*Do:* create a virtual environment, `pip install -r requirements.txt`.
*Why:* reproducible dependencies; nothing is pre-installed on a fresh machine.
*Output:* working Python environment. *Common mistake:* forgetting to activate
the venv before installing.

## Phase 2 — Data creation (virtual simulation)
*Do:* `python main.py data`
*Why:* confidential HR data is unavailable; a seeded synthetic company gives a
realistic, lawful, reproducible demonstration.
*Output:*
* `data/raw/employee_data_raw.csv` — 1608 rows (1600 generated + 8 injected
  duplicates), 30 columns, with injected missing/invalid values.
* `data/dataset_provenance.md` — the exact label formula and distributions.
*Common mistake:* leaking the label-defining score into features (we exclude
`label_latent_score` explicitly).

## Phase 3 — Data validation & cleaning
*Do:* `python main.py validate`
*Why:* garbage in → garbage out; every issue is detected before modelling.
*Output:*
* `outputs/data_quality_report.json` — missing %, duplicates, out-of-range
  counts per column (quality score 99.14% on the raw file).
* `data/processed/employee_data_clean.csv` — 1600 rows: duplicates removed,
  categoricals standardised, out-of-range values converted to NaN for
  imputation.
*Common mistake:* filling missing values using information from the test set —
imputation happens later, inside the pipeline, on training data only.

## Phase 4 — Exploratory data analysis
*Do:* `python main.py eda`
*Why:* understand distributions and associations; they shape feature
engineering and modelling choices.
*Output:* 15 charts in `images/graphs/` (band distribution, department/level
mixes, experience, training, projects, delivery, delays, attendance, feedback,
correlation heatmap, mutual information, missingness).
*Common mistake:* writing "X causes Y" from a correlation chart — every chart
is labelled *association only*.

## Phase 5 — Feature engineering & preprocessing
*Do:* automatically inside training (`src/preprocessing.py`).
*Why:* one sklearn Pipeline guarantees the same transformations at training and
serving time, and prevents leakage (it is fit on training data only).
*Output:* six engineered features + numeric scaling + one-hot encoding.
*Common mistake:* splitting rows instead of employees — one person's two cycles
must never land in both train and test. We split by `employee_id`.

## Phase 6 — Model building
*Do:* `python main.py train` (~40 seconds)
*Why:* compare an interpretable baseline (Logistic Regression) against a tuned
ensemble (Random Forest) with class-imbalance handling.
*Output:* `models/employee_perf_model.pkl`, `outputs/metrics.json`,
`outputs/cv_results.csv`, `outputs/test_predictions.csv`.
*Common mistake:* optimising accuracy on imbalanced classes — we select on
**macro-F1** with stratified group-aware CV.

## Phase 7 — Evaluation
*Do:* automatic at the end of training.
*Why:* trustworthy numbers require an untouched test set and per-class detail.
*Output:* `reports/evaluation_report.md` + confusion-matrix/comparison charts
in `images/graphs/`. Test macro-F1 = **0.736** (Random Forest).
*Common mistake:* reporting CV scores as test scores — the report keeps them in
separate sections.

## Phase 8 — Explainability
*Do:* `python main.py explain`
*Why:* managers need human-readable drivers; black boxes don't build trust.
*Output:* `outputs/permutation_importance.csv`,
`images/graphs/model_feature_importance.png`,
`outputs/local_explanation_example.json`.
*Common mistake:* treating importance as causation — the report and app state
the limitations every time.

## Phase 9 — Fairness audit
*Do:* `python main.py fairness`
*Why:* HR models must not amplify bias; we need evidence, not vibes.
*Output:* `outputs/fairness_report.csv`, `reports/fairness_report.md`,
`images/graphs/fairness_selection_rates.png`.
*Common mistake:* claiming "our fairness metric passed, so the model is fair" —
the report explicitly denies that inference.

## Phase 10 — Recommendations & reports
*Do:* `python main.py reports`
*Why:* predictions without actions don't move outcomes — but actions must stay
supportive and human-reviewed.
*Output:* `outputs/recommendations_batch.csv` (with reasons) + automated safety
check confirming no disciplinary language.

## Phase 11 — Dashboard & screenshots
*Do:* `streamlit run app/streamlit_app.py`, then
`python scripts/capture_screenshots.py`
*Why:* stakeholders need a usable interface; genuine screenshots are proof the
app really works.
*Output:* dashboard on `http://localhost:8501`, 18 screenshots in
`images/screenshots/`.

## Phase 12 — Testing & publishing
*Do:* `python -m pytest tests/ -q`, then follow `docs/github_guide.md`.
*Why:* verified code, then shareable proof for recruiters.

---
Developed by Mohammad Tashfeen
