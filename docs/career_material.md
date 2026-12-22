# Career Material — Resume & LinkedIn

**Employee Performance Predictor using Data Analytics**
Developed by Mohammad Tashfeen

---

## 1. Resume project description (copy-paste)

### Employee Performance Predictor using Data Analytics
*Python · scikit-learn · Streamlit · pandas · responsible AI*

* Built an end-to-end people-analytics application estimating employee
  next-cycle performance bands (High/Medium/Low) from 25+ work, quality,
  engagement and feedback indicators, serving results through a 12-section
  Streamlit dashboard.
* Engineered a reproducible synthetic HR dataset (800 employees × 2 cycles)
  with a published label-generation formula and realistic data-quality issues;
  automated validation, cleaning and 15-exploratory-chart reporting.
* Trained and compared class-balanced Logistic Regression vs GridSearchCV-tuned
  Random Forest under leakage-safe, employee-group-aware cross-validation;
  selected on macro-F1 and reached **0.736 macro-F1 / 0.752 accuracy** on an
  untouched test set with error analysis (confusion confined to adjacent bands).
* Implemented permutation feature importance, per-employee prediction
  explanations, and fairness audits across department/job level (sensitive
  attributes excluded from inputs), plus a rule-based development
  recommendation engine with built-in safety guardrails.
* Verified the system with **57 automated pytest checks** (including a live
  dashboard startup test) and captured 18 genuine UI screenshots via Playwright
  browser automation; delivered full documentation and interview material.

*Keywords:* classification, macro-F1, group-aware CV, leakage prevention,
permutation importance, fairness audit, Streamlit, pytest, Playwright.

## 2. Shorter CV bullet (single line)

> Built a responsible-AI employee performance band classifier (Random Forest,
> macro-F1 0.74) with explainability, fairness audits and a Streamlit dashboard
> on a reproducible synthetic HR dataset — 57 tests, full documentation.

## 3. LinkedIn project showcase post (draft)

**📊 New project: Employee Performance Predictor using Data Analytics**

Happy to share my latest data-science project — an end-to-end people-analytics
application that estimates employee performance bands (High / Medium / Low)
from work, quality, engagement and feedback signals.

A few things I deliberately built in from day one:

🧠 **Real ML workflow** — leakage-safe, employee-group-aware train/test
splitting; Logistic Regression baseline vs tuned Random Forest selected on
macro-F1 (0.736 on an untouched test set).

🔍 **Explainability** — permutation feature importance and per-employee
prediction explanations, with limitations stated honestly (importance ≠
causation).

⚖️ **Fairness auditing** — selection-rate and per-group performance checks
across department and job level; sensitive attributes excluded from model
inputs.

🌱 **Responsible recommendations** — a rule-based engine that only suggests
supportive development actions, each with its stated reason, always
human-reviewable.

🧪 **Proof, not claims** — 57 automated tests, 15 analytical charts, 18 genuine
app screenshots captured with Playwright, and complete documentation.

Because real HR data is confidential, everything runs on a clearly-labelled
synthetic company — the value is in the *workflow and the guardrails*, which
transfer directly to real deployments.

Would love feedback from people-analytics and ML folks! 🙌

#DataScience #MachineLearning #PeopleAnalytics #ResponsibleAI #Python
#Streamlit #HRAnalytics #ExplainableAI

## 4. One-line bio additions

* GitHub repo description: see `docs/github_guide.md`.
* Portfolio blurb: "Employee Performance Predictor — responsible ML for people
  analytics: classification, explainability, fairness audits and a Streamlit
  dashboard on reproducible synthetic data."

---
Developed by Mohammad Tashfeen
