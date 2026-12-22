# Future Improvements

**Employee Performance Predictor using Data Analytics**
Developed by Mohammad Tashfeen

Realistic, high-value next steps — deliberately scoped to what adds genuine
analytical value rather than costly infrastructure.

---

## 1. Better data
* Use a lawful public HR dataset where licensing permits (e.g. published
  attrition/performance datasets) as an optional input — the pipeline already
  accepts any CSV with the documented schema.
* Collect richer longitudinal signals (multi-cycle trajectories rather than
  two snapshots): trend features such as *improving vs declining* delivery.

## 2. Modelling improvements
* **Probability calibration** (isotonic/Platt) so HR partners can trust the
  73%-Medium style statements as real probabilities.
* Gradient-boosted trees (XGBoost/LightGBM) as a third candidate, still with
  class weighting and macro-F1 selection.
* Ordinal classification: treat the bands as ordered (Low < Medium < High) and
  penalise Low↔High errors more than adjacent mistakes.
* Cost-sensitive thresholds: tune decision thresholds per band (e.g. raise
  recall on `Low` so timely support reaches more people who need it).

## 3. Model monitoring & MLOps (lightweight)
* Data-drift detection (PSI/KS on key features) before each appraisal cycle.
* Scheduled retraining with recorded metrics history; alert if macro-F1 drops.
* Model registry with versioned artefacts (the current metadata JSON is the
  starting point).

## 4. Fairness & explainability
* Group-aware thresholds or reweighting if audits show material gaps.
* Intersectional audits (department × job level) with minimum-support guards.
* SHAP-based local explanations (waterfall plots) as an upgrade to the current
  perturbation-sensitivity method.
* Calibration-by-group reporting.

## 5. Product
* Batch scoring page for whole departments with sortable risk tables.
* Manager-facing one-pager PDF export per employee (band estimate, drivers,
  suggestions, review date).
* Integration with **authorised** HR systems (read-only, consented, audited) —
  including attrition analytics as a deliberately separate project, since it is
  a different prediction problem with its own ethical profile.

## 6. Engineering
* Small FastAPI scoring service (`POST /score`) for internal tooling.
* CI pipeline (GitHub Actions) running `pytest` on every push.
* Config-driven rule engine for recommendations (YAML) so HR can review edits
  without touching Python.

---
Developed by Mohammad Tashfeen
