# Technical Documentation

**Employee Performance Predictor using Data Analytics**
Developed by Mohammad Tashfeen

---

## 1. System overview

The system estimates an employee's next-cycle performance band
(`Low` / `Medium` / `High`) from historical work, quality, engagement,
attendance and feedback signals. It is a **classification** system built with a
reproducible scikit-learn pipeline, wrapped in a Streamlit dashboard with
explainability, fairness auditing and a rule-based recommendation engine.

## 2. Module reference

### 2.1 `src/config.py`
Single source of truth: seed (13), paths, target name, class order, feature
lists, validation ranges, allowed categories, dataset sizes. `EXCLUDE_FROM_MODEL`
pins the columns that must never become model inputs:

* `employee_id`, `cycle_id` — identifiers (no signal, risk of memorisation)
* `gender` — **audit-only**; excluded from the model by policy
* `label_latent_score` — the simulated true score; excluding it prevents target
  leakage
* `perf_band_next` — the target itself

### 2.2 `src/data_generation.py`
Generates the synthetic company. Employee-level tendencies (ability,
engagement, reliability, teamwork, manager affinity, health) are drawn from
Normal(0,1); per-cycle signals are sampled from realistic distributions built
on those tendencies plus role context and noise. The label comes from the
published latent-score formula:

```
latent = 0.22*z_delivery + 0.16*z_quality + 0.14*z_productivity
       + 0.12*z_engagement + 0.18*z_feedback + 0.10*z_reliability
       + 0.05*z_growth + 0.03*salary_percentile_band
       + 0.08*employee_persistent_effect + 0.09*row_noise

band = Low  if latent < q20 | Medium if q20 <= latent <= q80 | High if > q80
```

`inject_data_issues` adds realism: ~5% missing values in selected columns, 8
exact duplicate rows, 13 out-of-range values. `build_provenance` writes
`data/dataset_provenance.md` documenting all of the above.

### 2.3 `src/data_validation.py`
* `validate_dataset` — missing values, duplicates, out-of-range values (against
  `VALIDATION_RULES`), categorical cardinality, target balance, dtype issues;
  produces a quality score.
* `clean_dataset` — standardises categoricals (case-insensitive mapping onto
  canonical labels), drops exact duplicates, converts out-of-range numerics to
  NaN (imputed later **inside** the training pipeline).

### 2.4 `src/preprocessing.py`
* `add_engineered_features` — six transparent derived features
  (`feedback_composite`, `delivery_quality_index`, `workload_index`,
  `engagement_index`, `absence_rate`, `career_progression_ratio`), all computed
  from pre-cycle inputs only.
* `build_preprocessor` — `ColumnTransformer`: numeric → median impute +
  RobustScaler; categorical → most-frequent impute + OneHotEncoder
  (`handle_unknown='ignore'`).
* `split_data` — **StratifiedGroupKFold** split keyed on `employee_id`: no
  employee ever appears in both train and test (verified by tests).

### 2.5 `src/model_training.py`
* Baseline: `LogisticRegression(max_iter=1000, class_weight='balanced')`.
* Candidate: `RandomForestClassifier(class_weight='balanced')` inside
  `GridSearchCV` over 18 parameter combinations with group-aware 5-fold CV,
  scoring `f1_macro`.
* `compute_metrics` — accuracy, macro precision/recall/F1, per-class report,
  confusion matrix.
* Artefacts: `models/employee_perf_model.pkl`, `models/model_metadata.json`,
  `outputs/metrics.json`, `outputs/cv_results.csv`,
  `outputs/test_predictions.csv`, evaluation markdown, confusion-matrix and
  comparison charts.

### 2.6 `src/explainability.py`
* **Global:** `sklearn.inspection.permutation_importance` on the untouched test
  set (shuffles raw feature columns, measures macro-F1 drop). Secondary view:
  RF impurity importances on transformed features.
* **Local:** single-feature perturbation sensitivity — each numeric feature is
  shifted by ±1 training standard deviation and the change in the predicted
  class probability is recorded.
* Stated limitations: importance ≠ causation; correlated features share credit;
  local sensitivity ≠ counterfactual fact.

### 2.7 `src/fairness.py`
`group_metrics` computes, per group: support, selection rate for `High`, true
`High` rate, accuracy, macro-F1, and the gap from the overall selection rate.
Audited groupings: department, job level, gender (audit-only).
`fairness_summary_text` prints the largest observed gaps **plus explicit
limitations** (a passing check never proves the absence of bias).

### 2.8 `src/recommendations.py`
12 transparent rules map indicator thresholds to supportive development
suggestions, each with an explicit `reason` quoting the triggering metric.
A safety layer (`safety_check`, `FORBIDDEN_TERMS`) guarantees no
disciplinary/termination language ever appears. Rules never produce automatic
employment decisions.

### 2.9 `src/prediction.py`
`validate_input` (ranges, categories, required fields) → `predict_employee`
(band + probabilities + local explanation + recommendations) and
`predict_batch` (bulk scoring).

### 2.10 `app/streamlit_app.py`
12 sections: Overview · Employee Dataset · Data Quality · Exploratory Analysis ·
Performance Distribution · Model Training & Evaluation · Prediction Simulator ·
Explainability · Fairness Analysis · Development Recommendations · Reports and
Exports · Project Information. Cached loaders (`st.cache_data` /
`st.cache_resource`) keep it responsive; a functional retrain button re-runs the
full grid search; every page carries the footer credit.

### 2.11 `main.py`
CLI orchestrator: `python main.py all|data|validate|eda|train|explain|fairness|
reports|screenshots`.

## 3. Data flow

```
generate_clean_dataset() → inject_data_issues() → employee_data_raw.csv
    → validate_dataset() → clean_dataset() → employee_data_clean.csv
    → add_engineered_features() → split_data() [group-aware]
    → Pipeline(preprocessor, classifier) fit on train
    → evaluate on untouched test → persist artefacts
    → explainability / fairness / recommendations → dashboard + exports
```

## 4. Reproducibility

* Global seed 13 (data generation, splitting, CV, models).
* Preprocessing fitted on training data only (sklearn Pipeline).
* Every reported number is computed at runtime and written to `outputs/` and
  `reports/` — nothing is hard-coded.
* `python main.py all` regenerates every artefact from scratch.

## 5. Model selection rationale

* **Macro-F1** is the selection metric: the three bands carry equal decision
  weight, and class imbalance (~20/58/22) would flatter plain accuracy.
* Logistic Regression provides an interpretable linear baseline; Random Forest
  captures non-linearities (threshold effects, interactions) with modest
  compute. No deep learning: unnecessary for tabular data of this size, and it
  would reduce interpretability and raise resource requirements.

## 6. Results (executed 2026-12-21)

| Metric | Logistic Regression | Random Forest (tuned) |
|---|---|---|
| Accuracy | 0.711 | 0.752 |
| Macro precision | 0.696 | 0.742 |
| Macro recall | 0.764 | 0.731 |
| Macro F1 | 0.713 | **0.736** |
| CV macro-F1 | 0.709 ± 0.020 | 0.724 ± 0.023 |

Per-class (RF): Low F1 0.708 · Medium F1 0.780 · High F1 0.720. Confusion only
between adjacent bands. Top permutation drivers: `on_time_delivery_rate`,
`delivery_quality_index`, `bug_count`, `qa_defect_density`,
`feedback_composite`.

## 7. Responsible-AI guardrails

1. Sensitive attributes (race, religion, etc.) are never collected or used.
2. `gender` is excluded from model inputs; retained solely for the documented
   fairness audit.
3. No automated high-impact decisions; recommendation engine is supportive only
   and enforced by a term-level safety check.
4. Every prediction page displays decision-support disclaimers.
5. Fairness reporting always includes its own limitations.

## 8. Testing strategy

57 pytest checks in `tests/`: generation reproducibility, target non-triviality
(stump-accuracy guard), validation logic, cleaning invariants, leakage-proof
group splitting, preprocessor behaviour on missing data, training + persistence
round-trip, prediction input validation (5 negative cases), recommendation
safety, fairness maths, export integrity, and a live Streamlit startup smoke
test against the app's health endpoint.

## 9. Performance notes

* Full GridSearchCV (18 candidates × 5 folds) trains in ~40 s on a laptop CPU.
* The dashboard loads cached artefacts and responds in under ~2 s per page.
* Total disk footprint of artefacts is under 25 MB.

---
Developed by Mohammad Tashfeen
